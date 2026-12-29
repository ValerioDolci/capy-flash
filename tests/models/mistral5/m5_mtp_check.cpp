// Teacher-forcing check of the Mistral 5 MTP layer (execution/forward/mtp.h) and the output head
// against a reference tfdump/1 directory (written by a reference implementation): row p of
// mtp_logits reads the target's x_final at p (hidden/final) and tokens[p+1], and predicts
// tokens[p+2]. The layer runs at tp 1 over every row in one prefill call (positions 0..R-1 of its
// own pool), then one row per decode call; prints rel L2, KL(ref || ours) and top-1 agreement
// against the reference, the same for a baseline directory against the reference, and the
// decode-vs-prefill difference.
// Usage: ninfer_mistral5_mtp_check --artifact A --ref DIR --baseline DIR [--rows N]
// Exit 77 without the artifact or a CUDA device.

#include "core/settled_copy.h"
#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "models/mistral5/execution/forward/mtp.h"
#include "models/mistral5/execution/parameters.h"
#include "models/mistral5/load.h"
#include "models/mistral5/state/decoder_state.h"
#include "ninfer/ops/m5_head.h"
#include "ops/common/split_bf16_weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace m5   = ninfer::models::mistral5;
namespace exec = ninfer::models::mistral5::execution;

struct Npy {
    std::string dtype;
    std::vector<std::size_t> shape;
    std::vector<char> data;

    [[nodiscard]] std::size_t count() const {
        std::size_t n = 1;
        for (const auto s : shape) { n *= s; }
        return n;
    }
};

// A C-order .npy file (version 1 or 2 header).
Npy read_npy(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path.string()); }
    char magic[8];
    in.read(magic, 8);
    std::uint32_t header_len = 0;
    if (magic[6] == 1) {
        std::uint16_t h = 0;
        in.read(reinterpret_cast<char*>(&h), 2);
        header_len = h;
    } else {
        in.read(reinterpret_cast<char*>(&header_len), 4);
    }
    std::string header(header_len, ' ');
    in.read(header.data(), header_len);
    Npy out;
    const auto descr = header.find("'descr': '");
    out.dtype        = header.substr(descr + 11, 2); // after the byte-order mark
    if (header.find("'fortran_order': True") != std::string::npos) {
        throw std::runtime_error("Fortran-order npy: " + path.string());
    }
    const auto open  = header.find('(', header.find("'shape'"));
    const auto close = header.find(')', open);
    std::string dims = header.substr(open + 1, close - open - 1);
    std::size_t pos  = 0;
    while (pos < dims.size()) {
        const auto comma = dims.find(',', pos);
        const std::string item =
            dims.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (item.find_first_of("0123456789") != std::string::npos) {
            out.shape.push_back(std::stoull(item));
        }
        if (comma == std::string::npos) { break; }
        pos = comma + 1;
    }
    const std::size_t element = out.dtype.back() == '8' ? 8 : 4;
    out.data.resize(out.count() * element);
    in.read(out.data.data(), static_cast<std::streamsize>(out.data.size()));
    return out;
}

std::vector<std::int64_t> as_i64(const Npy& npy) {
    std::vector<std::int64_t> out(npy.count());
    if (npy.dtype == "i8") {
        std::memcpy(out.data(), npy.data.data(), out.size() * 8);
    } else {
        const auto* p = reinterpret_cast<const std::int32_t*>(npy.data.data());
        for (std::size_t i = 0; i < out.size(); ++i) { out[i] = p[i]; }
    }
    return out;
}

const float* as_f32(const Npy& npy) {
    if (npy.dtype != "f4") { throw std::runtime_error("expected float32 npy"); }
    return reinterpret_cast<const float*>(npy.data.data());
}

std::uint16_t bf16_rne(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, 4);
    bits += 0x7FFFU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

float bf16_to_float(std::uint16_t bits) {
    const std::uint32_t word = static_cast<std::uint32_t>(bits) << 16U;
    float value;
    std::memcpy(&value, &word, 4);
    return value;
}

struct Metrics {
    double rel_mean = 0, rel_max = 0, kl_mean = 0, kl_max = 0, top1 = 0;
};

// Rows of `ours` [R][V] against `ref` [R][V].
Metrics compare(const float* ours, const float* ref, std::size_t rows, std::size_t vocab) {
    Metrics m;
    for (std::size_t r = 0; r < rows; ++r) {
        const float* a = ours + r * vocab;
        const float* b = ref + r * vocab;
        double diff = 0, norm = 0, ma = -1e300, mb = -1e300;
        std::size_t ia = 0, ib = 0;
        for (std::size_t v = 0; v < vocab; ++v) {
            diff += (double(a[v]) - b[v]) * (double(a[v]) - b[v]);
            norm += double(b[v]) * b[v];
            if (a[v] > ma) {
                ma = a[v];
                ia = v;
            }
            if (b[v] > mb) {
                mb = b[v];
                ib = v;
            }
        }
        double za = 0, zb = 0;
        for (std::size_t v = 0; v < vocab; ++v) {
            za += std::exp(double(a[v]) - ma);
            zb += std::exp(double(b[v]) - mb);
        }
        const double la = ma + std::log(za), lb = mb + std::log(zb);
        double kl = 0;
        for (std::size_t v = 0; v < vocab; ++v) {
            const double pb = std::exp(double(b[v]) - lb);
            kl += pb * ((double(b[v]) - lb) - (double(a[v]) - la));
        }
        const double rel = std::sqrt(diff / std::max(norm, 1e-300));
        m.rel_mean += rel;
        m.rel_max = std::max(m.rel_max, rel);
        m.kl_mean += kl;
        m.kl_max = std::max(m.kl_max, kl);
        m.top1 += ia == ib ? 1.0 : 0.0;
    }
    m.rel_mean /= double(rows);
    m.kl_mean /= double(rows);
    m.top1 = 100.0 * m.top1 / double(rows);
    return m;
}

void print(const char* label, const Metrics& m) {
    std::printf("%-28s rel L2 mean %.4e max %.4e | KL mean %.4e max %.4e | top-1 %.1f %%\n", label,
                m.rel_mean, m.rel_max, m.kl_mean, m.kl_max, m.top1);
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path artifact_path;
        std::filesystem::path ref_dir;
        std::filesystem::path baseline_dir;
        std::size_t max_rows = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            const auto next       = [&] {
                if (i + 1 >= argc) { throw std::invalid_argument(arg + " needs a value"); }
                return std::string(argv[++i]);
            };
            if (arg == "--artifact") {
                artifact_path = next();
            } else if (arg == "--ref") {
                ref_dir = next();
            } else if (arg == "--baseline") {
                baseline_dir = next();
            } else if (arg == "--rows") {
                max_rows = std::stoull(next());
            } else {
                throw std::invalid_argument("unknown option " + arg);
            }
        }
        if (ref_dir.empty() || baseline_dir.empty()) {
            throw std::invalid_argument("--ref and --baseline name the tfdump/1 directories");
        }
        int devices = 0;
        if (artifact_path.empty() || !std::filesystem::exists(artifact_path) ||
            cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
            std::printf("SKIP: artifact or CUDA device missing\n");
            return 77;
        }

        // Reference: tokens, x_final rows, MTP logits rows (row p: h[p], tokens[p+1]).
        const auto tokens   = as_i64(read_npy(ref_dir / "tokens.npy"));
        const Npy final_npy = read_npy(ref_dir / "hidden" / "final.npy");
        const auto mtp_rows = as_i64(read_npy(ref_dir / "mtp_rows.npy"));
        const Npy ref_npy   = read_npy(ref_dir / "mtp_logits.npy");
        const std::size_t H = final_npy.shape[1];
        const std::size_t V = ref_npy.shape[1];
        std::size_t R       = mtp_rows.size();
        for (std::size_t i = 0; i < R; ++i) {
            if (mtp_rows[i] != static_cast<std::int64_t>(i)) {
                throw std::runtime_error("mtp_rows are not 0..R-1");
            }
        }
        if (max_rows != 0) { R = std::min(R, max_rows); }
        const auto T = static_cast<std::int32_t>(R);

        ExecutionContext execution(std::vector<int>{0});
        DeviceContext& device = *execution.dev[0];
        artifact::Reader reader(artifact_path);
        models::LoadOptions load;
        load.tp          = 1;
        load.speculative = SpeculativeBackend::Mtp;
        auto model       = m5::materialize_model(m5::plan_load(reader, load), execution);
        const m5::TextConfig& config = model->config().text;
        if (!model->config().mtp) { throw std::runtime_error("artifact has no MTP component"); }
        if (config.hidden_size != H || config.vocab_size != V) {
            throw std::runtime_error("reference geometry does not match the artifact");
        }
        const exec::Parameters parameters = exec::make_parameters(*model, 0);
        cudaStream_t stream               = device.stream;

        // The MTP pool: one sequence, table row of R positions.
        const std::uint32_t capacity = static_cast<std::uint32_t>(R) + 64;
        LayoutBuilder kv_builder;
        const auto kv_layout =
            m5::plan_decoder_state(kv_builder, m5::decoder_state_spec(config, capacity, 1, true));
        DeviceBuffer kv_backing(kv_builder.finish(256));
        m5::DecoderState state(DeviceSpan{kv_backing.p, kv_backing.bytes}, kv_layout);
        m5::DsaKvCache& pool = *state.mtp_kv;
        const auto pages     = kv_pages_for_tokens(capacity);
        auto reservation     = pool.page_pool().reserve(pages);
        if (!reservation) { throw std::runtime_error("MTP pool reservation failed"); }
        std::vector<DeviceKVPageLease> leases;
        leases.reserve(pages);
        pool.page_pool().materialize(*reservation, pages, leases);
        KVExecutionRowLease row = pool.execution_tables().acquire(0);
        pool.execution_tables().publish(row.handle(), 0, leases, stream);

        // Workspace of the widest call (prefill over R columns) and of one decode column.
        std::size_t work_bytes = 0;
        for (const bool prefill : {true, false}) {
            WorkspaceLayoutBuilder builder;
            std::array<exec::MtpForward<WorkspaceLayoutBuilder>::Rank, 2> ranks{};
            ranks[0].config              = &config;
            ranks[0].parameters          = &parameters;
            ranks[0].work                = &builder;
            ranks[0].columns.width       = prefill ? T : 1;
            ranks[0].columns.batch       = 1;
            ranks[0].columns.max_visible = capacity;
            ranks[0].columns.prefill     = prefill;
            exec::MtpForward<WorkspaceLayoutBuilder> planning(config, ranks, 1, {}, prefill ? T : 1,
                                                              prefill ? T : 1);
            planning.plan(false);
            work_bytes = std::max(work_bytes, builder.peak_bytes());
        }
        DeviceBuffer work_backing(work_bytes + (8U << 20));
        DeviceArena work(DeviceSpan{work_backing.p, work_backing.bytes});

        // Operands: ids = tokens[p+1], h = BF16(x_final[p]), positions p.
        const auto Hi = static_cast<std::int32_t>(H);
        const auto Vi = static_cast<std::int32_t>(V);
        DeviceBuffer operand_backing(std::size_t(4) * (3 * R + 8) + std::size_t(2) * H * R * 2 +
                                     std::size_t(2) * V * R + (1U << 16));
        DeviceArena operands(DeviceSpan{operand_backing.p, operand_backing.bytes});
        Tensor ids        = operands.alloc(DType::I32, {T});
        Tensor positions  = operands.alloc(DType::I32, {T});
        Tensor table_row  = operands.alloc(DType::I32, {1});
        Tensor hidden     = operands.alloc(DType::BF16, {Hi, T});
        Tensor out        = operands.alloc(DType::BF16, {Hi, T});
        Tensor logits     = operands.alloc(DType::BF16, {Vi, T});
        Tensor logits_f32 = operands.alloc(DType::FP32, {Vi, T});
        {
            std::vector<std::int32_t> host_ids(R), host_positions(R);
            for (std::size_t p = 0; p < R; ++p) {
                host_ids[p]       = static_cast<std::int32_t>(tokens[p + 1]);
                host_positions[p] = static_cast<std::int32_t>(p);
            }
            std::vector<std::uint16_t> host_hidden(H * R);
            const float* x = as_f32(final_npy);
            for (std::size_t i = 0; i < H * R; ++i) { host_hidden[i] = bf16_rne(x[i]); }
            const std::int32_t row_index = row.row_index();
            CUDA_CHECK(ninfer::try_copy_to_device(ids.data, host_ids.data(), 4 * R));
            CUDA_CHECK(ninfer::try_copy_to_device(positions.data, host_positions.data(), 4 * R));
            CUDA_CHECK(ninfer::try_copy_to_device(table_row.data, &row_index, 4));
            CUDA_CHECK(ninfer::try_copy_to_device(hidden.data, host_hidden.data(), 2 * H * R));
        }

        const auto run = [&](std::int32_t first, std::int32_t n, bool prefill) {
            work.reset();
            Tensor cache = positions.slice(0, first, n).view({n, 1});
            std::array<exec::MtpForward<WorkspaceArena>::Rank, 2> ranks{};
            ranks[0].config                  = &config;
            ranks[0].parameters              = &parameters;
            ranks[0].work                    = &work;
            ranks[0].stream                  = stream;
            ranks[0].device                  = 0;
            ranks[0].columns.width           = n;
            ranks[0].columns.batch           = 1;
            ranks[0].columns.cache_positions = &cache;
            ranks[0].columns.table_rows      = &table_row;
            ranks[0].columns.max_visible     = static_cast<std::uint32_t>(first + n);
            ranks[0].columns.prefill         = prefill;
            ranks[0].kv                      = &pool;
            exec::MtpForward<WorkspaceArena> forward(config, ranks, 1, {}, n, n);
            std::array<Tensor, 2> i{ids.slice(0, first, n), Tensor{}};
            std::array<Tensor, 2> h{hidden.slice(1, first, n), Tensor{}};
            std::array<Tensor, 2> o{out.slice(1, first, n), Tensor{}};
            forward.run(i, h, o, false);
            Tensor l = logits.slice(1, first, n);
            Tensor f = logits_f32.slice(1, 0, n);
            ops::head_f32(ops::detail::split_bf16_planes(parameters.text.output_head.weight), o[0],
                          f, stream);
            ops::convert_f32_to_bf16(f, l, stream);
        };
        const auto fetch = [&] {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<std::uint16_t> host(V * R);
            CUDA_CHECK(
                cudaMemcpy(host.data(), logits.data, host.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<float> f(V * R);
            for (std::size_t i = 0; i < f.size(); ++i) { f[i] = bf16_to_float(host[i]); }
            return f;
        };

        run(0, T, true);
        const std::vector<float> batched = fetch();
        const float* ref                 = as_f32(ref_npy);
        std::printf("MTP check: %zu rows, H %zu, V %zu, ref %s\n", R, H, V, ref_dir.c_str());
        print("prefill vs ref", compare(batched.data(), ref, R, V));
        if (std::filesystem::exists(baseline_dir / "mtp_logits.npy")) {
            const Npy base = read_npy(baseline_dir / "mtp_logits.npy");
            print("baseline vs ref", compare(as_f32(base), ref, R, V));
        }

        // One row per decode call, positions 0..R-1 rewritten in order.
        for (std::int32_t p = 0; p < T; ++p) { run(p, 1, false); }
        const std::vector<float> stepped = fetch();
        print("decode vs ref", compare(stepped.data(), ref, R, V));
        print("decode vs prefill", compare(stepped.data(), batched.data(), R, V));
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
