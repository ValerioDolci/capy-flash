// The Mistral 5 expert backends on the synthetic checkpoint of the reference: one
// MoE layer's 512 mxfp4 experts read from the checkpoint into a page-locked host bank, its latent
// input, routing and FP32 partial from the reference's Op vectors
// (ops/moe_relu2/<case>.safetensors).
//
//   ninfer_m5_experts_synth_test <consolidated.safetensors> <ops vector .safetensors>
//
// Checks, on all 320 tokens of the vector:
//   - mapped (the relu2 Ops reading the host bank in place) against FP64 on a spread of tokens,
//   with
//     the rigorous per-element bound of the relu2 suite (relu2_fixture.h), and its normwise
//     distance to the reference's partial (another rounding profile: reported, bounded by 1e-2);
//   - offload: a prompt window of the whole sequence (every expert on the CPU, the prompt's experts
//     made resident), then decode windows of one token each: every column against mapped (resident
//     columns bit for bit, CPU columns within 1e-3, the CPU and GPU differing only in the order of
//     their FP32 sums);
//   - resident at one GPU: mapped's bits;
//   - tp 2 with two devices (tp2_checks): mapped, resident and offload (rank 0 owning the cache of
//     both GPUs and the CPU path, rank 1 its slots) against mapped at tp 2 and FP64.
// Exit 77 without arguments, a CUDA device or AVX2; the tp 2 checks are skipped with one device.

#include "core/settled_copy.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "models/mistral5/execution/m5_experts.h"
#include "ninfer/ops/moe_relu2.h"
#include "ops/host_relu2/host_relu2_executor.h"
#include "ops/moe_relu2/neuron_major_rows.h"
#include "../../ops/relu2_fixture.h"

#include <nlohmann/json.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models::mistral5::execution;
namespace fx = ninfer::test::relu2;

constexpr std::int32_t kExperts = 512;
constexpr std::int32_t H        = ops::kMoeM5Nano.hidden;
constexpr std::int32_t I        = ops::kMoeM5Nano.intermediate;
constexpr std::int32_t K        = ops::kMoeM5Nano.top_k;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

// A safetensors file: its header and the byte ranges of its tensors.
struct Safetensors {
    std::string path;
    std::uint64_t data_begin = 0;
    nlohmann::json header;

    explicit Safetensors(std::string file) : path(std::move(file)) {
        std::ifstream in(path, std::ios::binary);
        std::uint64_t n = 0;
        if (!in.read(reinterpret_cast<char*>(&n), 8)) {
            throw std::runtime_error("cannot read " + path);
        }
        std::string text(n, '\0');
        in.read(text.data(), static_cast<std::streamsize>(n));
        header     = nlohmann::json::parse(text);
        data_begin = 8 + n;
    }

    // Reads tensor `name` (expected bytes) into `out`.
    void read(const std::string& name, void* out, std::uint64_t bytes) const {
        const auto& entry = header.at(name);
        const auto begin  = entry.at("data_offsets")[0].get<std::uint64_t>();
        const auto end    = entry.at("data_offsets")[1].get<std::uint64_t>();
        if (end - begin != bytes) {
            throw std::runtime_error(name + ": " + std::to_string(end - begin) +
                                     " bytes, expected " + std::to_string(bytes));
        }
        std::ifstream in(path, std::ios::binary);
        in.seekg(static_cast<std::streamoff>(data_begin + begin));
        if (!in.read(static_cast<char*>(out), static_cast<std::streamsize>(bytes))) {
            throw std::runtime_error("short read of " + name);
        }
    }

    template <class T>
    std::vector<T> vector(const std::string& name) const {
        const auto& entry  = header.at(name);
        const auto n_bytes = entry.at("data_offsets")[1].get<std::uint64_t>() -
                             entry.at("data_offsets")[0].get<std::uint64_t>();
        std::vector<T> out(n_bytes / sizeof(T));
        read(name, out.data(), n_bytes);
        return out;
    }
};

// One layer's bank in mapped page-locked memory (the four planes, experts in id order), with the
// down planes by rows as the checkpoint stores them and by neurons for the offload backend.
struct Bank {
    std::array<std::byte*, 4> plane{};
    std::array<std::byte*, 2> neurons{}; // the down planes by neurons
    M5ExpertBank by_rows, by_neurons;

    Bank(const Safetensors& ckpt, const std::string& prefix) {
        const auto& g                           = ops::kMoeM5Nano;
        const std::array<std::int64_t, 4> bytes = {g.up_code_bytes(), g.up_scale_bytes(),
                                                   g.down_code_bytes(), g.down_scale_bytes()};
        const std::array<const char*, 4> names  = {"w1.weight", "w1.weight_scale", "w2.weight",
                                                   "w2.weight_scale"};
        for (std::size_t q = 0; q < 4; ++q) {
            void* p = nullptr;
            CUDA_CHECK(cudaHostAlloc(&p, static_cast<std::size_t>(bytes[q]) * kExperts,
                                     cudaHostAllocMapped | cudaHostAllocPortable));
            plane[q] = static_cast<std::byte*>(p);
            for (std::int32_t e = 0; e < kExperts; ++e) {
                ckpt.read(prefix + "experts." + std::to_string(e) + "." + names[q],
                          plane[q] + static_cast<std::int64_t>(e) * bytes[q],
                          static_cast<std::uint64_t>(bytes[q]));
            }
            if (q < 2) { continue; }
            CUDA_CHECK(cudaHostAlloc(&p, static_cast<std::size_t>(bytes[q]) * kExperts,
                                     cudaHostAllocMapped | cudaHostAllocPortable));
            neurons[q - 2] = static_cast<std::byte*>(p);
            const auto apply =
                q == 2 ? ops::neuron_major::codes_from_rows : ops::neuron_major::scales_from_rows;
            for (std::int32_t e = 0; e < kExperts; ++e) {
                apply(plane[q] + e * bytes[q], neurons[q - 2] + e * bytes[q]);
            }
        }
        by_rows.bank = ops::Relu2SlotPool{
            .up_codes    = {plane[0], bytes[0]},
            .up_scales   = {plane[1], bytes[1]},
            .down_codes  = {plane[2], bytes[2]},
            .down_scales = {plane[3], bytes[3]},
            .slots       = kExperts,
        };
        by_neurons                       = by_rows;
        by_neurons.bank.down_codes.base  = neurons[0];
        by_neurons.bank.down_scales.base = neurons[1];
        by_neurons.bank.down_layout      = ops::Relu2DownLayout::NeuronMajor;
    }

    ~Bank() {
        for (std::byte* p : plane) { (void)cudaFreeHost(p); }
        for (std::byte* p : neurons) { (void)cudaFreeHost(p); }
    }

    Bank(const Bank&)            = delete;
    Bank& operator=(const Bank&) = delete;

    // Expert e as the FP64 oracle's host expert.
    fx::HostExpert expert(std::int32_t e) const {
        const auto& g = ops::kMoeM5Nano;
        const auto at = [&](std::size_t q, std::int64_t bytes) {
            const auto* p = reinterpret_cast<const std::uint8_t*>(plane[q] + e * bytes);
            return std::vector<std::uint8_t>(p, p + bytes);
        };
        return {at(0, g.up_code_bytes()), at(1, g.up_scale_bytes()), at(2, g.down_code_bytes()),
                at(3, g.down_scale_bytes())};
    }
};

double column_distance(const std::vector<float>& a, const std::vector<float>& b, std::int32_t t) {
    double d = 0.0, n = 0.0;
    for (std::int32_t h = 0; h < H; ++h) {
        const std::size_t i = static_cast<std::size_t>(t) * H + h;
        d += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
        n += static_cast<double>(b[i]) * b[i];
    }
    return n > 0.0 ? std::sqrt(d / n) : (d > 0.0 ? INFINITY : 0.0);
}

bool column_equal(const std::vector<float>& a, const std::vector<float>& b, std::int32_t t) {
    return std::memcmp(a.data() + static_cast<std::size_t>(t) * H,
                       b.data() + static_cast<std::size_t>(t) * H, H * sizeof(float)) == 0;
}

struct Device {
    int device = 0;
    std::vector<void*> owned;

    explicit Device(int d = 0) : device(d) {}

    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;

    void* alloc(std::size_t bytes) {
        const ScopedCurrentDevice current(device);
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, bytes));
        owned.push_back(p);
        return p;
    }

    ~Device() {
        const ScopedCurrentDevice current(device);
        for (void* p : owned) { (void)cudaFree(p); }
    }
};

// Columns [first, first + count) of the routing on the device.
struct Inputs {
    Tensor x, ids, weights;
};

Inputs slice(WorkspaceArena& work, const std::vector<std::uint16_t>& x,
             const std::vector<std::int32_t>& ids, const std::vector<float>& w, std::int32_t first,
             std::int32_t count, cudaStream_t s) {
    Inputs in;
    in.x       = work.alloc(DType::BF16, {H, count});
    in.ids     = work.alloc(DType::I32, {K, count});
    in.weights = work.alloc(DType::FP32, {K, count});
    CUDA_CHECK(cudaMemcpyAsync(in.x.data, x.data() + static_cast<std::size_t>(first) * H,
                               static_cast<std::size_t>(count) * H * 2, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(in.ids.data, ids.data() + static_cast<std::size_t>(first) * K,
                               static_cast<std::size_t>(count) * K * 4, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(in.weights.data, w.data() + static_cast<std::size_t>(first) * K,
                               static_cast<std::size_t>(count) * K * 4, cudaMemcpyHostToDevice, s));
    return in;
}

std::vector<float> call(M5RoutedExperts& backend, const M5ExpertBank& bank, WorkspaceArena& work,
                        const std::vector<std::uint16_t>& x, const std::vector<std::int32_t>& ids,
                        const std::vector<float>& w, std::int32_t first, std::int32_t count,
                        cudaStream_t s) {
    auto scope      = work.scope();
    const Inputs in = slice(work, x, ids, w, first, count, s);
    Tensor partial  = work.alloc(DType::FP32, {H, count});
    backend.routed(0, bank, in.x, in.ids, in.weights, work, s);
    backend.run(0, bank, in.x, in.ids, in.weights, partial, work, s);
    std::vector<float> out(static_cast<std::size_t>(count) * H);
    CUDA_CHECK(
        cudaMemcpyAsync(out.data(), partial.data, out.size() * 4, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    return out;
}

// One rank of a tp 2 pair: its device, stream, workspace and backend.
struct Rank {
    int device               = 0;
    cudaStream_t stream      = nullptr;
    WorkspaceArena* work     = nullptr;
    M5RoutedExperts* experts = nullptr;
};

// Columns [first, first + count) through both ranks as the tp 2 MoE block runs them (rank 0's
// routed() and run() on device 0, rank 1's on device 1, each on its own copy of the inputs); the
// partials and their FP32 sum (the block's all-reduce).
struct Tp2Out {
    std::array<std::vector<float>, 2> rank;
    std::vector<float> sum;
};

Tp2Out call_tp2(const std::array<Rank, 2>& ranks, const M5ExpertBank& bank,
                const std::vector<std::uint16_t>& x, const std::vector<std::int32_t>& ids,
                const std::vector<float>& w, std::int32_t first, std::int32_t count) {
    Tp2Out out;
    std::array<Tensor, 2> partial;
    auto scope0 = ranks[0].work->scope();
    auto scope1 = ranks[1].work->scope();
    for (std::size_t r = 0; r < 2; ++r) {
        const Rank& rk = ranks[r];
        const ScopedCurrentDevice current(rk.device);
        const Inputs in = slice(*rk.work, x, ids, w, first, count, rk.stream);
        partial[r]      = rk.work->alloc(DType::FP32, {H, count});
        rk.experts->routed(0, bank, in.x, in.ids, in.weights, *rk.work, rk.stream);
        rk.experts->run(0, bank, in.x, in.ids, in.weights, partial[r], *rk.work, rk.stream);
        out.rank[r].resize(static_cast<std::size_t>(count) * H);
        CUDA_CHECK(cudaMemcpyAsync(out.rank[r].data(), partial[r].data, out.rank[r].size() * 4,
                                   cudaMemcpyDeviceToHost, rk.stream));
    }
    for (const Rank& rk : ranks) { CUDA_CHECK(cudaStreamSynchronize(rk.stream)); }
    out.sum.resize(out.rank[0].size());
    for (std::size_t i = 0; i < out.sum.size(); ++i) {
        out.sum[i] = out.rank[0][i] + out.rank[1][i];
    }
    return out;
}

// I32 [512] expert table of rank `rank` at tp 2: the ID-parity partition read in place (e or -1).
std::vector<std::int32_t> parity_table(std::int32_t rank) {
    std::vector<std::int32_t> t(kExperts);
    for (std::int32_t e = 0; e < kExperts; ++e) {
        t[static_cast<std::size_t>(e)] = e % 2 == rank ? e : -1;
    }
    return t;
}

// Worst normwise distance of the columns of `got` ([H, count]) to columns [first, first + count)
// of `want`.
double worst_distance(const std::vector<float>& got, const std::vector<float>& want,
                      std::int32_t first, std::int32_t count) {
    double worst = 0.0;
    for (std::int32_t c = 0; c < count; ++c) {
        double d = 0.0, n = 0.0;
        for (std::int32_t h = 0; h < H; ++h) {
            const double a = got[static_cast<std::size_t>(c) * H + h];
            const double b = want[static_cast<std::size_t>(first + c) * H + h];
            d += (a - b) * (a - b);
            n += b * b;
        }
        worst = std::max(worst, n > 0.0 ? std::sqrt(d / n) : (d > 0.0 ? INFINITY : 0.0));
    }
    return worst;
}

// Columns [c0, c0 + count) of `a` ([H, *]) equal columns [c1, c1 + count) of `b` bit for bit.
bool columns_equal(const std::vector<float>& a, std::int32_t c0, const std::vector<float>& b,
                   std::int32_t c1, std::int32_t count) {
    return std::memcmp(a.data() + static_cast<std::size_t>(c0) * H,
                       b.data() + static_cast<std::size_t>(c1) * H,
                       static_cast<std::size_t>(count) * H * sizeof(float)) == 0;
}

// tp 2 on two GPUs (rank 0 on device 0, rank 1 on device 1), each rank holding the experts of its
// ID parity:
//   - mapped (each rank reading its partition in place) against FP64 and against mapped at tp 1;
//   - resident: mapped's bits on each rank;
//   - offload (M5OffloadExperts on rank 0 owning both GPUs' cache, the mailbox and the CPU path,
//     M5OffloadPeerExperts on rank 1): a prompt window of the whole sequence (every expert on the
//     CPU), then decode windows of 1 and of 4 columns. Every column within 1e-3 of mapped at tp 2
//     (CPU and GPU differ only in the order of their FP32 sums); a window whose routes all hit the
//     GPUs equals mapped's bits on each rank; the decoded columns against FP64.
void tp2_checks(const Bank& bank, const fx::Routing& routing, const std::vector<float>& p_tp1,
                const std::vector<std::uint16_t>& x, const std::vector<std::int32_t>& ids,
                const std::vector<float>& w, std::int32_t T, cudaStream_t s0,
                WorkspaceArena& work0) {
    cudaStream_t s1 = nullptr;
    std::optional<WorkspaceArena> work1;
    {
        const ScopedCurrentDevice d1(1);
        CUDA_CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
        work1.emplace(std::size_t(1) << 30);
    }
    std::vector<bool> present(kExperts, true);
    {
        Device dev0(0), dev1(1);
        const std::array<Device*, 2> dev         = {&dev0, &dev1};
        const std::array<cudaStream_t, 2> stream = {s0, s1};
        const auto pair                          = [&](M5RoutedExperts& r0, M5RoutedExperts& r1) {
            return std::array<Rank, 2>{Rank{0, s0, &work0, &r0}, Rank{1, s1, &*work1, &r1}};
        };

        // Mapped at tp 2: the reference of the other tp 2 backends.
        std::array<std::unique_ptr<M5MappedExperts>, 2> mapped;
        for (std::int32_t r = 0; r < 2; ++r) {
            auto* t = static_cast<std::int32_t*>(
                dev[static_cast<std::size_t>(r)]->alloc(sizeof(std::int32_t) * kExperts));
            const auto table = parity_table(r);
            const ScopedCurrentDevice current(r);
            CUDA_CHECK(ninfer::try_copy_to_device(t, table.data(), table.size() * 4));
            mapped[static_cast<std::size_t>(r)] =
                std::make_unique<M5MappedExperts>(Tensor(t, DType::I32, {kExperts}));
        }
        const Tp2Out m2 = call_tp2(pair(*mapped[0], *mapped[1]), bank.by_rows, x, ids, w, 0, T);
        const std::vector<int> spread = {0, 1, 2, 3, 64, 160, 255, T - 1};
        for (const int t : spread) {
            for (std::int32_t j = 0; j < K; ++j) {
                const std::int32_t e = ids[static_cast<std::size_t>(t) * K + j];
                if (e >= 0) { fx::install_expert(e, bank.expert(e)); }
            }
        }
        failures +=
            fx::verify("synthetic mapped tp 2 vs fp64", routing, m2.sum, T, spread, present);
        std::int32_t rank1_columns = 0;
        for (std::int32_t t = 0; t < T; ++t) {
            bool any = false;
            for (std::int32_t h = 0; h < H; ++h) {
                any = any || m2.rank[1][static_cast<std::size_t>(t) * H + h] != 0.0F;
            }
            rank1_columns += any ? 1 : 0;
        }
        const double vs_tp1 = worst_distance(m2.sum, p_tp1, 0, T);
        std::printf("mapped tp 2: worst column distance to mapped tp 1 %.3e, rank 1 contributes to "
                    "%d of %d columns\n",
                    vs_tp1, rank1_columns, T);
        check(vs_tp1 < 1e-5, "mapped tp 2 vs tp 1: only the order of the FP32 sums differs");
        check(rank1_columns > 0, "mapped tp 2: rank 1 computes its partition");

        // Resident at tp 2.
        {
            const auto& g                         = ops::kMoeM5Nano;
            const auto bytes                      = M5ResidentExperts::pool_plane_bytes(g, 1, 2);
            const std::vector<M5ExpertBank> banks = {bank.by_rows};
            std::array<std::unique_ptr<M5ResidentExperts>, 2> resident;
            for (std::int32_t r = 0; r < 2; ++r) {
                Device& d = *dev[static_cast<std::size_t>(r)];
                M5ResidentExperts::DeviceMemory m;
                for (std::size_t q = 0; q < 4; ++q) {
                    m.pool[q] =
                        static_cast<std::byte*>(d.alloc(static_cast<std::size_t>(bytes[q])));
                }
                m.table = Tensor(d.alloc(sizeof(std::int32_t) * kExperts), DType::I32, {kExperts});
                const ScopedCurrentDevice current(r);
                resident[static_cast<std::size_t>(r)] = std::make_unique<M5ResidentExperts>(
                    g, banks, m, r, 2, stream[static_cast<std::size_t>(r)]);
            }
            const Tp2Out p =
                call_tp2(pair(*resident[0], *resident[1]), bank.by_rows, x, ids, w, 0, T);
            const bool same = p.rank[0] == m2.rank[0] && p.rank[1] == m2.rank[1];
            std::printf("resident tp 2: %s mapped tp 2's bits on each rank\n",
                        same ? "equals" : "differs from");
            check(same, "resident tp 2: mapped tp 2's bits on each rank");
        }

        // Offload at tp 2.
        M5OffloadOptions o{RoutedExpertOptions{}};
        o.slots_per_layer       = 128; // per GPU: 256 slots of the layer over the pair
        o.cpu_threads           = 6;
        o.prompt_tokens         = T;
        o.text_layers           = 1;
        o.stream_min_tokens     = 0;
        o.freeze_after_prompt   = false; // decode windows reach the policy
        o.keep_decode_residency = false; // the prompt's routed experts become resident
        const auto offsets      = M5OffloadExperts::slot_plane_offsets();
        const auto pool_bytes =
            static_cast<std::size_t>(M5OffloadExperts::slot_bytes(1) * o.slots_per_layer);
        M5OffloadExperts::DeviceMemory m;
        auto* pool0 = static_cast<std::byte*>(dev0.alloc(pool_bytes));
        for (std::size_t q = 0; q < 4; ++q) { m.pool[q] = pool0 + offsets[q]; }
        m.table  = static_cast<std::int32_t*>(dev0.alloc(sizeof(std::int32_t) * kExperts));
        m.reads  = static_cast<std::int32_t*>(dev0.alloc(sizeof(std::int32_t) * K * 8));
        m.mirror = static_cast<std::int32_t*>(dev0.alloc(sizeof(std::int32_t) * kExperts));
        M5OffloadExperts::Peer peer_memory;
        peer_memory.device = 1;
        peer_memory.stream = s1;
        auto* pool1        = static_cast<std::byte*>(dev1.alloc(pool_bytes));
        for (std::size_t q = 0; q < 4; ++q) { peer_memory.pool[q] = pool1 + offsets[q]; }
        peer_memory.table = static_cast<std::int32_t*>(dev1.alloc(sizeof(std::int32_t) * kExperts));
        const std::vector<M5ExpertBank> banks = {bank.by_neurons};
        M5OffloadExperts offload(banks, o, m, 0, s0, &peer_memory);
        M5OffloadPeerExperts peer(1, o.slots_per_layer, peer_memory, &offload, o.elastic_columns);
        const auto ranks = pair(offload, peer);
        const auto sync  = [&] {
            CUDA_CHECK(cudaStreamSynchronize(s0));
            const ScopedCurrentDevice d1(1);
            CUDA_CHECK(cudaStreamSynchronize(s1));
        };

        offload.begin_window(s0, M5Window::Prompt);
        const Tp2Out prompt = call_tp2(ranks, bank.by_neurons, x, ids, w, 0, T);
        offload.observe_window(s0);
        sync();
        offload.end_window(s0);
        const double prompt_worst = worst_distance(prompt.sum, m2.sum, 0, T);
        std::printf("offload tp 2 prompt window (CPU on rank 0): worst column distance to mapped "
                    "tp 2 %.3e, inserts %lld\n",
                    prompt_worst, static_cast<long long>(offload.last_window().inserts));
        check(prompt_worst < 1e-3, "offload tp 2 prompt window: within 1e-3 of mapped tp 2");
        const std::int64_t inserted = offload.counters().inserts;
        for (int i = 0; i < 2000 && offload.counters().published < inserted; ++i) {
            offload.begin_window(s0, M5Window::Decode);
            offload.end_window(s0);
            sync();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        check(offload.counters().published == inserted,
              "offload tp 2: the prompt's fills were published");

        // Decode windows: 32 of one column, then 16 of four (an MTP round's width).
        std::vector<float> decoded(static_cast<std::size_t>(T) * H, 0.0F);
        std::vector<int> decoded_tokens;
        std::int64_t hits = 0, routes = 0, windows = 0, all_hit = 0, all_hit_exact = 0;
        std::int32_t rank1_served = 0;
        double worst              = 0.0;
        std::vector<std::pair<std::int32_t, std::int32_t>> plan;
        for (std::int32_t t = 0; t < 32; ++t) { plan.emplace_back(t, 1); }
        for (std::int32_t t = 32; t + 4 <= std::min<std::int32_t>(T, 96); t += 4) {
            plan.emplace_back(t, 4);
        }
        for (const auto& [first, count] : plan) {
            offload.begin_window(s0, M5Window::Decode);
            const Tp2Out p = call_tp2(ranks, bank.by_neurons, x, ids, w, first, count);
            offload.observe_window(s0);
            sync();
            offload.end_window(s0);
            const auto& lw = offload.last_window();
            ++windows;
            hits += lw.device_hits;
            routes += lw.accesses;
            worst = std::max(worst, worst_distance(p.sum, m2.sum, first, count));
            for (std::int32_t c = 0; c < count; ++c) {
                bool any = false;
                for (std::int32_t h = 0; h < H; ++h) {
                    any = any || p.rank[1][static_cast<std::size_t>(c) * H + h] != 0.0F;
                }
                rank1_served += any ? 1 : 0;
                std::copy_n(p.sum.begin() + static_cast<std::ptrdiff_t>(c) * H, H,
                            decoded.begin() + static_cast<std::ptrdiff_t>(first + c) * H);
                decoded_tokens.push_back(first + c);
            }
            if (lw.accesses > 0 && lw.device_hits == lw.accesses) {
                ++all_hit;
                const bool exact = columns_equal(p.rank[0], 0, m2.rank[0], first, count) &&
                                   columns_equal(p.rank[1], 0, m2.rank[1], first, count) &&
                                   columns_equal(p.sum, 0, m2.sum, first, count);
                all_hit_exact += exact ? 1 : 0;
                check(exact, "offload tp 2 decode: an all-resident window is mapped tp 2's bits");
            }
        }
        std::printf("offload tp 2 decode: %lld windows (%zu columns), %lld device hits of %lld "
                    "routes, rank 1 serves %d columns, %lld of %lld all-resident windows "
                    "bit-exact, worst column distance to mapped tp 2 %.3e\n",
                    static_cast<long long>(windows), decoded_tokens.size(),
                    static_cast<long long>(hits), static_cast<long long>(routes), rank1_served,
                    static_cast<long long>(all_hit_exact), static_cast<long long>(all_hit), worst);
        check(hits > 0 && hits < routes,
              "offload tp 2 decode: the GPUs serve some routes, the CPU the others");
        check(rank1_served > 0, "offload tp 2 decode: rank 1's slots serve some columns");
        check(worst < 1e-3, "offload tp 2 decode: every column within 1e-3 of mapped tp 2");
        std::vector<int> checked;
        for (std::size_t i = 0; i < decoded_tokens.size(); i += 6) {
            checked.push_back(decoded_tokens[i]);
        }
        checked.push_back(decoded_tokens.back());
        for (const int t : checked) {
            for (std::int32_t j = 0; j < K; ++j) {
                const std::int32_t e = ids[static_cast<std::size_t>(t) * K + j];
                if (e >= 0) { fx::install_expert(e, bank.expert(e)); }
            }
        }
        failures += fx::verify("synthetic offload tp 2 decode vs fp64", routing, decoded, T,
                               checked, present);
        sync();
    }
    {
        const ScopedCurrentDevice d1(1);
        work1.reset();
        CUDA_CHECK(cudaStreamDestroy(s1));
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cout << "SKIP: usage: " << argv[0]
                  << " <consolidated.safetensors> <ops/moe_relu2 vector .safetensors>\n";
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (!ops::host::host_relu2_isa_supported(ops::host::HostRelu2Isa::Avx2)) {
        std::cout << "SKIP: the host expert executor needs AVX2 + FMA\n";
        return 77;
    }
    try {
        CUDA_CHECK(cudaSetDevice(0));
        const Safetensors vector(argv[2]);
        const auto meta =
            nlohmann::json::parse(vector.header.at("__metadata__").at("json").get<std::string>());
        const std::string prefix = meta.at("weights_prefix").get<std::string>();
        const auto T             = meta.at("tokens").get<std::int32_t>();
        const auto z             = vector.vector<float>("in.z");
        const auto ids           = vector.vector<std::int32_t>("out.ids");
        const auto w             = vector.vector<float>("out.w");
        const auto ref           = vector.vector<float>("out.partial");
        if (static_cast<std::int64_t>(z.size()) != std::int64_t{T} * H ||
            static_cast<std::int64_t>(ids.size()) != std::int64_t{T} * K) {
            throw std::runtime_error("unexpected vector shapes");
        }
        std::printf("case %s, block %d, %s, %d tokens\n",
                    meta.at("case").get<std::string>().c_str(), meta.at("block").get<int>(),
                    prefix.c_str(), T);
        std::vector<std::uint16_t> x(z.size());
        for (std::size_t i = 0; i < z.size(); ++i) { x[i] = test::f32_to_bf16(z[i]); }

        const Safetensors ckpt(argv[1]);
        const Bank bank(ckpt, prefix);
        cudaStream_t s = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        WorkspaceArena work(std::size_t(1) << 30);
        Device device;

        // Mapped (identity table): the reference route.
        auto* identity = static_cast<std::int32_t*>(device.alloc(sizeof(std::int32_t) * kExperts));
        {
            std::vector<std::int32_t> e(kExperts);
            for (std::int32_t i = 0; i < kExperts; ++i) { e[static_cast<std::size_t>(i)] = i; }
            CUDA_CHECK(ninfer::try_copy_to_device(identity, e.data(), e.size() * 4));
        }
        M5MappedExperts mapped(Tensor(identity, DType::I32, {kExperts}));
        const auto p_map = call(mapped, bank.by_rows, work, x, ids, w, 0, T, s);

        // Mapped against FP64 on a spread of tokens, and against the reference's partial.
        fx::Routing routing;
        routing.x.resize(z.size());
        for (std::size_t i = 0; i < z.size(); ++i) { routing.x[i] = test::bf16_to_f32(x[i]); }
        routing.ids     = ids;
        routing.weights = w;
        // The fixture's oracle reads its experts by id through fx::expert(): load the routed ones.
        std::vector<bool> present(kExperts, true);
        {
            int fx_failures               = 0;
            const std::vector<int> tokens = {0, 1, 2, 3, 64, 160, 255, T - 1};
            // Replace the fixture's generated experts by the checkpoint's (cache keyed by id).
            for (const int t : tokens) {
                for (std::int32_t j = 0; j < K; ++j) {
                    const std::int32_t e = ids[static_cast<std::size_t>(t) * K + j];
                    if (e >= 0) { fx::install_expert(e, bank.expert(e)); }
                }
            }
            fx_failures =
                fx::verify("synthetic mapped vs fp64", routing, p_map, T, tokens, present);
            failures += fx_failures;
        }
        double worst_ref = 0.0, mean_ref = 0.0;
        for (std::int32_t t = 0; t < T; ++t) {
            const double d = column_distance(p_map, ref, t);
            worst_ref      = std::max(worst_ref, d);
            mean_ref += d / T;
        }
        std::printf("mapped vs reference partial (ideal): worst column distance %.3e, mean %.3e\n",
                    worst_ref, mean_ref);
        check(worst_ref < 1e-2, "mapped vs reference partial within 1e-2");

        // Offload: a prompt window of the whole sequence, then decode windows of one token each.
        {
            M5OffloadOptions o{RoutedExpertOptions{}};
            o.slots_per_layer       = 256;
            o.cpu_threads           = 6;
            o.prompt_tokens         = T;
            o.text_layers           = 1;
            o.stream_min_tokens     = 0;
            o.freeze_after_prompt   = false; // decode windows reach the policy
            o.keep_decode_residency = false; // the prompt's routed experts become resident
            M5OffloadExperts::DeviceMemory m;
            auto* pool         = static_cast<std::byte*>(device.alloc(
                static_cast<std::size_t>(M5OffloadExperts::slot_bytes(1) * o.slots_per_layer)));
            const auto offsets = M5OffloadExperts::slot_plane_offsets();
            for (std::size_t q = 0; q < 4; ++q) { m.pool[q] = pool + offsets[q]; }
            m.table = static_cast<std::int32_t*>(device.alloc(sizeof(std::int32_t) * kExperts));
            m.reads = static_cast<std::int32_t*>(device.alloc(sizeof(std::int32_t) * K * 8));
            const std::vector<M5ExpertBank> banks = {bank.by_neurons};
            M5OffloadExperts offload(banks, o, m, 0, s);
            offload.begin_window(s, M5Window::Prompt);
            const auto p_prompt = call(offload, bank.by_neurons, work, x, ids, w, 0, T, s);
            offload.observe_window(s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            offload.end_window(s);
            double worst = 0.0;
            for (std::int32_t t = 0; t < T; ++t) {
                worst = std::max(worst, column_distance(p_prompt, p_map, t));
            }
            std::printf(
                "offload prompt window (CPU): worst column distance to mapped %.3e, inserts %lld\n",
                worst, static_cast<long long>(offload.last_window().inserts));
            check(worst < 1e-3, "offload prompt window: CPU columns within 1e-3 of mapped");
            // A fill publishes at the first window that begins after it completed.
            const std::int64_t inserted = offload.counters().inserts;
            for (int i = 0; i < 2000 && offload.counters().published < inserted; ++i) {
                offload.begin_window(s, M5Window::Decode);
                offload.end_window(s);
                CUDA_CHECK(cudaStreamSynchronize(s));
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            check(offload.counters().published == inserted,
                  "offload: the prompt's fills were published");
            std::int64_t hits = 0, exact = 0, decoded = 0, resident_columns = 0;
            double worst_decode = 0.0;
            for (std::int32_t t = 0; t < 32; ++t) {
                offload.begin_window(s, M5Window::Decode);
                const auto p = call(offload, bank.by_neurons, work, x, ids, w, t, 1, s);
                offload.observe_window(s);
                CUDA_CHECK(cudaStreamSynchronize(s));
                offload.end_window(s);
                const auto& lw = offload.last_window();
                hits += lw.device_hits;
                std::vector<float> one(p_map.begin() + static_cast<std::ptrdiff_t>(t) * H,
                                       p_map.begin() + static_cast<std::ptrdiff_t>(t + 1) * H);
                ++decoded;
                worst_decode = std::max(worst_decode, column_distance(p, one, 0));
                if (lw.accesses > 0 && lw.device_hits == lw.accesses) {
                    ++resident_columns;
                    exact += column_equal(p, one, 0) ? 1 : 0;
                    check(column_equal(p, one, 0),
                          "offload decode: an all-resident column is mapped's bits");
                }
            }
            std::printf(
                "offload decode windows: %lld tokens, %lld device hits of %lld routes, %lld of "
                "%lld all-resident columns bit-exact, worst column distance to mapped %.3e\n",
                static_cast<long long>(decoded), static_cast<long long>(hits),
                static_cast<long long>(decoded * K), static_cast<long long>(exact),
                static_cast<long long>(resident_columns), worst_decode);
            check(hits > 0, "offload decode: the resident experts serve some routes");
            check(worst_decode < 1e-3, "offload decode: every column within 1e-3 of mapped");
        }

        // Resident at one GPU.
        {
            const auto& g    = ops::kMoeM5Nano;
            const auto bytes = M5ResidentExperts::pool_plane_bytes(g, 1, 1);
            M5ResidentExperts::DeviceMemory m;
            Device local;
            for (std::size_t q = 0; q < 4; ++q) {
                m.pool[q] =
                    static_cast<std::byte*>(local.alloc(static_cast<std::size_t>(bytes[q])));
            }
            m.table = Tensor(local.alloc(sizeof(std::int32_t) * kExperts), DType::I32, {kExperts});
            const std::vector<M5ExpertBank> banks = {bank.by_rows};
            M5ResidentExperts resident(g, banks, m, 0, 1, s);
            const auto p_res = call(resident, bank.by_rows, work, x, ids, w, 0, T, s);
            const bool same  = p_res == p_map;
            std::printf("resident: %s mapped's bits\n", same ? "equals" : "differs from");
            check(same, "resident: mapped's bits");
        }

        if (devices < 2) {
            std::printf("tp 2: SKIP (one CUDA device)\n");
        } else {
            tp2_checks(bank, routing, p_map, x, ids, w, T, s, work);
        }
        CUDA_CHECK(cudaStreamDestroy(s));
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::printf("m5 experts on the synthetic checkpoint: all checks passed\n");
    return 0;
}
