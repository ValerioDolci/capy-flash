// Hidden-6656 NVFP4 Ops: the NVFP4 Linear problems, glimmer_head and glimmer_embedding_nvfp4.
//
// chain:   64 calls of one Op in one CUDA Graph after an L2 flush, each on its own copy of the
//          weights (rotated over as many copies as fit in 6 GiB, at least 16, so a weight is never
//          in L2 when read); the row is the graph time / 64 against the decode rule
//          B / 684 GB/s + 0.40 us. The host-mapped embedding rows compare the same chain with
//          ops::embedding over an FP8 [248320, 5120] table in mapped host memory.
// prefill: one cold call (L2 flushed before each) at T = 4096 of the A4 FFN problems and at C = 64
//          of the head, against the reference problem of the same family in the same binary:
//          FLOP/s ratio against [17408,5120] (gate|up), [5120,8704] (down) and the NVFP4
//          [124160,2560] head.
//
// Usage: ninfer_glimmer_head_bench [chain|prefill] [--repeat N]
#include "ninfer_bench_common.h"
#include "quantized_weight.cuh"

#include "core/arena.h"
#include "core/weight.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/glimmer_head.h"
#include "ninfer/ops/linear.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace ninfer;

namespace {

constexpr int kChain             = 64;
constexpr std::int32_t kHidden   = 6656;
constexpr std::int32_t kRowBytes = kHidden / 2 + kHidden / 16;
constexpr std::int32_t kVocab    = 202048;
int g_repeat                     = 7;

double limit_us(double bytes) { return bytes / 684.0e3 + 0.40; }

void row(const std::string& name, double us, double bytes) {
    const double limit = limit_us(bytes);
    std::printf("chain %-44s %10.3f us  limit %10.3f us  %s\n", name.c_str(), us, limit,
                us <= limit ? "PASS" : "FAIL");
    std::fflush(stdout);
}

double chain_us(bench::L2FlushBuffer& flush, cudaStream_t stream,
                const std::function<void(int, cudaStream_t)>& call) {
    bench::TimedGraph graph;
    graph.capture(stream, [&](cudaStream_t s) {
        for (int i = 0; i < kChain; ++i) call(i, s);
    });
    return bench::measure_cold_graph(graph, flush, stream, 3, g_repeat).median_us / kChain;
}

double cold_us(bench::L2FlushBuffer& flush, cudaStream_t stream,
               const std::function<void(cudaStream_t)>& call) {
    return bench::measure_cold_launch(call, flush, stream, 3, g_repeat * 3).median_us;
}

std::vector<bench::PackedQuantizedWeight> nvfp4_copies(std::int32_t n, std::int32_t k) {
    const std::size_t bytes  = static_cast<std::size_t>(n) * k * 9 / 16;
    const std::size_t budget = 6ULL << 30;
    const int copies         = static_cast<int>(
        std::clamp<std::size_t>(budget / bytes, 16, static_cast<std::size_t>(kChain)));
    std::vector<bench::PackedQuantizedWeight> weights;
    for (int c = 0; c < copies; ++c)
        weights.push_back(bench::make_nvfp4_weight(n, k, 0x51U + static_cast<std::uint64_t>(c)));
    return weights;
}

struct LinearCase {
    std::int32_t n, k;
    ops::LinearPolicy policy;
};

void chain_linear(bench::L2FlushBuffer& flush, cudaStream_t stream) {
    const LinearCase cases[] = {
        {4352, 6656, ops::LinearPolicy::A16Only},
        {6656, 2048, ops::LinearPolicy::A16Only},
        {19968, 6656, ops::LinearPolicy::AllowA4Decode},
        {6656, 9984, ops::LinearPolicy::AllowA4Decode},
        {2048, 6656, ops::LinearPolicy::A16Only},
        {1024, 6656, ops::LinearPolicy::A16Only},
        {6656, 33280, ops::LinearPolicy::A16Only},
    };
    for (const auto& c : cases) {
        const auto weights = nvfp4_copies(c.n, c.k);
        DeviceBuffer x = bench::make_bf16(static_cast<std::size_t>(c.k) * 16, 101U, -1.0F, 1.0F);
        DeviceBuffer out(static_cast<std::size_t>(c.n) * 16 * 2);
        DeviceArena workspace(std::max<std::size_t>(
            256, ops::linear_workspace_capacity_bytes(QType::NVFP4, c.n, c.k, c.policy, 1, 16)));
        for (const std::int32_t t : {1, 16}) {
            Tensor tx(x.p, DType::BF16, {c.k, t});
            Tensor to(out.p, DType::BF16, {c.n, t});
            const double us    = chain_us(flush, stream, [&](int i, cudaStream_t s) {
                ops::linear(tx, weights[static_cast<std::size_t>(i) % weights.size()].weight, to,
                               c.policy, workspace, s);
            });
            const double bytes = double(c.n) * c.k * 9 / 16 + 2.0 * t * (c.k + c.n);
            row("linear " + std::to_string(c.n) + "x" + std::to_string(c.k) +
                    " T=" + std::to_string(t) + " (" + std::to_string(weights.size()) + " copies)",
                us, bytes);
        }
    }
}

void chain_head(bench::L2FlushBuffer& flush, cudaStream_t stream) {
    constexpr std::int32_t rows = 101120;
    const auto weights          = nvfp4_copies(rows, kHidden);
    DeviceBuffer x = bench::make_bf16(static_cast<std::size_t>(kHidden) * 16, 103U, -2.0F, 2.0F);
    DeviceBuffer out(static_cast<std::size_t>(rows) * 16 * 4);
    WorkspaceArena workspace(256);
    const ops::GlimmerHeadParams capped{0.19611613513818404F, 20.0F, 100928,
                                        ops::GlimmerHeadEpilogue::CappedF32};
    const ops::GlimmerHeadParams raw{1.0F, 0.0F, 100928, ops::GlimmerHeadEpilogue::RawBf16};
    for (const auto& [params, columns] : {std::pair{capped, 1}, std::pair{raw, 15}}) {
        const bool f32 = params.epilogue == ops::GlimmerHeadEpilogue::CappedF32;
        Tensor tx(x.p, DType::BF16, {kHidden, columns});
        Tensor to(out.p, f32 ? DType::FP32 : DType::BF16, {rows, columns});
        const double us    = chain_us(flush, stream, [&](int i, cudaStream_t s) {
            ops::glimmer_head(tx, weights[static_cast<std::size_t>(i) % weights.size()].weight,
                                 params, workspace, to, s);
        });
        const double bytes = double(rows) * kHidden * 9 / 16 +
                             double(columns) * (double(rows) * (f32 ? 4 : 2) + kHidden * 2.0);
        row(std::string("glimmer_head 101120x6656 ") + (f32 ? "CappedF32" : "RawBf16") + " C=" +
                std::to_string(columns) + " (" + std::to_string(weights.size()) + " copies)",
            us, bytes);
    }
}

// One id list per chained call, distinct rows across the whole chain.
DeviceBuffer chain_ids(std::int32_t columns, std::int32_t vocab, std::uint32_t seed) {
    std::vector<std::int32_t> ids(static_cast<std::size_t>(columns) * kChain);
    for (std::size_t i = 0; i < ids.size(); ++i)
        ids[i] = static_cast<std::int32_t>((static_cast<std::uint64_t>(i) * 2654435761U + seed) %
                                           static_cast<std::uint64_t>(vocab));
    DeviceBuffer device(ids.size() * 4);
    device.copy_from_host(ids.data(), ids.size() * 4);
    return device;
}

struct MappedHost {
    void* host   = nullptr;
    void* device = nullptr;

    explicit MappedHost(std::size_t bytes) {
        CUDA_CHECK(cudaHostAlloc(&host, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(host, 0, bytes);
        CUDA_CHECK(cudaHostGetDevicePointer(&device, host, 0));
    }

    ~MappedHost() { cudaFreeHost(host); }

    MappedHost(const MappedHost&)            = delete;
    MappedHost& operator=(const MappedHost&) = delete;
};

void fill_nvfp4_rows(std::uint8_t* table, std::size_t bytes) {
    for (std::size_t i = 0; i < bytes; ++i)
        table[i] = static_cast<std::uint8_t>((i * 2654435761U) >> 13) & 0x77U;
}

Weight fp8_table(void* base) {
    constexpr std::int32_t vocab = 248320, d = 5120;
    const std::size_t codes = static_cast<std::size_t>(vocab) * d;
    Weight w{};
    w.qtype         = QType::FP8_E4M3FN_ROW_BF16;
    w.layout        = QuantLayout::RowScale;
    w.scale_dtype   = DType::BF16;
    w.payload       = base;
    w.payload_bytes = codes + static_cast<std::size_t>(vocab) * 2;
    w.qdata         = base;
    w.scales        = static_cast<std::uint8_t*>(base) + codes;
    w.group_size    = d;
    w.group         = d;
    w.ndim          = 2;
    w.shape[0] = w.padded_shape[0] = w.n = vocab;
    w.shape[1] = w.padded_shape[1] = w.k = d;
    w.scale_ne[0]                        = vocab;
    w.scale_nb[0]                        = 2;
    w.scale_nb[1]                        = static_cast<std::int64_t>(vocab) * 2;
    w.scale_nb[2]                        = w.scale_nb[1];
    w.scale_nb[3]                        = w.scale_nb[1];
    return w;
}

void chain_embedding(bench::L2FlushBuffer& flush, cudaStream_t stream) {
    constexpr std::size_t kNvfp4Bytes = static_cast<std::size_t>(kVocab) * kRowBytes;
    constexpr std::size_t kFp8Bytes   = 248320ULL * 5120 + 248320ULL * 2;
    DeviceBuffer device_table(kNvfp4Bytes);
    {
        std::vector<std::uint8_t> host(kNvfp4Bytes);
        fill_nvfp4_rows(host.data(), host.size());
        device_table.copy_from_host(host.data(), host.size());
    }
    MappedHost nvfp4_host(kNvfp4Bytes);
    fill_nvfp4_rows(static_cast<std::uint8_t*>(nvfp4_host.host), kNvfp4Bytes);
    MappedHost fp8_host(kFp8Bytes);
    std::memset(fp8_host.host, 0x38, 248320ULL * 5120);
    const Weight fp8 = fp8_table(fp8_host.device);
    DeviceBuffer out(static_cast<std::size_t>(kHidden) * 4096 * 2);
    const float scale = 0.0071718F;

    for (const std::int32_t columns : {1, 16, 4096}) {
        const DeviceBuffer ids     = chain_ids(columns, kVocab, 17U);
        const DeviceBuffer fp8_ids = chain_ids(columns, 248320, 17U);
        Tensor to(out.p, DType::BF16, {kHidden, columns});
        Tensor fp8_out(out.p, DType::BF16, {5120, columns});
        const auto ids_at = [&](const DeviceBuffer& buffer, int i) {
            return Tensor(static_cast<std::int32_t*>(buffer.p) +
                              static_cast<std::size_t>(i) * columns,
                          DType::I32, {columns});
        };
        const double write = 2.0 * kHidden * columns;
        if (columns == 1) {
            Tensor table(device_table.p, DType::U8, {kRowBytes, kVocab});
            const double us = chain_us(flush, stream, [&](int i, cudaStream_t s) {
                ops::glimmer_embedding_nvfp4(ids_at(ids, i), table, scale, true, 1e-5F, to, s);
            });
            row("glimmer_embedding_nvfp4 device C=1", us, kRowBytes + write);
            // The same chain over the existing gather with its table in device memory: the floor of
            // a gather whose row address is a value the previous kernel may have written.
            DeviceBuffer fp8_device(kFp8Bytes);
            fp8_device.fill(0x38);
            const Weight fp8_on_device = fp8_table(fp8_device.p);
            const double fp8_us        = chain_us(flush, stream, [&](int i, cudaStream_t s) {
                ops::embedding(ids_at(fp8_ids, i), fp8_on_device, fp8_out, s);
            });
            row("ops::embedding FP8 [248320,5120] device C=1", fp8_us, 5120 + 2 + 2.0 * 5120);
        }
        Tensor host_table(nvfp4_host.device, DType::U8, {kRowBytes, kVocab});
        // The two placements alternate so that both see the same bus state.
        double nvfp4_us = 0.0, fp8_us = 0.0;
        for (int pass = 0; pass < 2; ++pass) {
            const double a = chain_us(flush, stream, [&](int i, cudaStream_t s) {
                ops::glimmer_embedding_nvfp4(ids_at(ids, i), host_table, scale, true, 1e-5F, to, s);
            });
            const double b = chain_us(flush, stream, [&](int i, cudaStream_t s) {
                ops::embedding(ids_at(fp8_ids, i), fp8, fp8_out, s);
            });
            nvfp4_us += a / 2;
            fp8_us += b / 2;
        }
        std::printf(
            "chain glimmer_embedding_nvfp4 host-mapped C=%-5d %10.3f us  ops::embedding FP8 "
            "host-mapped %10.3f us  ratio %.3f (limit 1.10)  %s\n",
            columns, nvfp4_us, fp8_us, nvfp4_us / fp8_us,
            nvfp4_us <= 1.10 * fp8_us ? "PASS" : "FAIL");
        std::fflush(stdout);
    }
}

double linear_cold_us(bench::L2FlushBuffer& flush, cudaStream_t stream, std::int32_t n,
                      std::int32_t k, std::int32_t t, ops::LinearPolicy policy) {
    const auto weight = bench::make_nvfp4_weight(n, k);
    DeviceBuffer x    = bench::make_bf16(static_cast<std::size_t>(k) * t, 107U, -1.0F, 1.0F);
    DeviceBuffer out(static_cast<std::size_t>(n) * t * 2);
    DeviceArena workspace(std::max<std::size_t>(
        256, ops::linear_workspace_capacity_bytes(QType::NVFP4, n, k, policy, t, t)));
    Tensor tx(x.p, DType::BF16, {k, t});
    Tensor to(out.p, DType::BF16, {n, t});
    return cold_us(flush, stream, [&](cudaStream_t s) {
        ops::linear(tx, weight.weight, to, policy, workspace, s);
    });
}

void prefill(bench::L2FlushBuffer& flush, cudaStream_t stream) {
    constexpr std::int32_t T = 4096;

    struct Pair {
        const char* name;
        std::int32_t n, k, ref_n, ref_k;
    };

    for (const Pair& p :
         {Pair{"gate|up", 19968, 6656, 17408, 5120}, Pair{"down", 6656, 9984, 5120, 8704}}) {
        double ours = 0.0, ref = 0.0;
        for (int pass = 0; pass < 2; ++pass) {
            ours += linear_cold_us(flush, stream, p.n, p.k, T, ops::LinearPolicy::AllowA4) / 2;
            ref +=
                linear_cold_us(flush, stream, p.ref_n, p.ref_k, T, ops::LinearPolicy::AllowA4) / 2;
        }
        const double ours_tf = 2.0 * p.n * p.k * T / ours / 1e6,
                     ref_tf  = 2.0 * p.ref_n * p.ref_k * T / ref / 1e6;
        std::printf(
            "prefill A4 %-8s %dx%d T=%d %9.1f us %7.1f TFLOP/s | %dx%d %9.1f us %7.1f TFLOP/s | "
            "ratio %.3f (limit 0.90)  %s\n",
            p.name, p.n, p.k, T, ours, ours_tf, p.ref_n, p.ref_k, ref, ref_tf, ours_tf / ref_tf,
            ours_tf >= 0.90 * ref_tf ? "PASS" : "FAIL");
        std::fflush(stdout);
    }

    constexpr std::int32_t C = 64, rows = 101120;
    const auto head = bench::make_nvfp4_weight(rows, kHidden);
    DeviceBuffer x  = bench::make_bf16(static_cast<std::size_t>(kHidden) * C, 109U, -2.0F, 2.0F);
    DeviceBuffer out(static_cast<std::size_t>(rows) * C * 4);
    WorkspaceArena workspace(256);
    Tensor tx(x.p, DType::BF16, {kHidden, C});
    Tensor to(out.p, DType::FP32, {rows, C});
    const ops::GlimmerHeadParams capped{0.19611613513818404F, 20.0F, 100928,
                                        ops::GlimmerHeadEpilogue::CappedF32};
    double ours = 0.0, ref = 0.0;
    for (int pass = 0; pass < 2; ++pass) {
        ours += cold_us(flush, stream,
                        [&](cudaStream_t s) {
                            ops::glimmer_head(tx, head.weight, capped, workspace, to, s);
                        }) /
                2;
        ref += linear_cold_us(flush, stream, 124160, 2560, C, ops::LinearPolicy::A16Only) / 2;
    }
    const double ours_tf = 2.0 * rows * kHidden * C / ours / 1e6,
                 ref_tf  = 2.0 * 124160.0 * 2560 * C / ref / 1e6;
    std::printf("prefill glimmer_head 101120x6656 C=%d %9.1f us %7.2f TFLOP/s | linear 124160x2560 "
                "%9.1f us %7.2f TFLOP/s | ratio %.3f (limit 0.90)  %s\n",
                C, ours, ours_tf, ref, ref_tf, ours_tf / ref_tf,
                ours_tf >= 0.90 * ref_tf ? "PASS" : "FAIL");
}

} // namespace

int main(int argc, char** argv) {
    std::string section = "all";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--repeat" && i + 1 < argc)
            g_repeat = std::max(1, std::atoi(argv[++i]));
        else if (arg == "chain" || arg == "prefill" || arg == "embedding")
            section = arg;
        else {
            std::fprintf(
                stderr,
                "usage: ninfer_glimmer_head_bench [chain|embedding|prefill] [--repeat N]\n");
            return 2;
        }
    }
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    bench::L2FlushBuffer flush(256ULL << 20);
    if (section == "all" || section == "chain") {
        chain_linear(flush, stream);
        chain_head(flush, stream);
    }
    if (section == "all" || section == "chain" || section == "embedding")
        chain_embedding(flush, stream);
    if (section == "all" || section == "prefill") prefill(flush, stream);
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
