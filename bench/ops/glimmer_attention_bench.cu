// Public-Op benchmark for include/ninfer/ops/glimmer_attention.h and glimmer_attention_k8v4.h. A
// measured graph holds a chain of --chain calls of one public Op (programmatic dependent launches
// back to back, as in a decode step); every call reads its own copy of the inputs and of the K/V
// store, cycling over enough copies that each call finds its K/V outside L2, and L2 is evicted
// before each graph launch. Prefill points also run relative_sink_attention_windowed / _paged (D128
// 12/4) in the same binary for the FLOP/s comparison.

#include "ninfer/ops/glimmer_attention.h"
#include "ninfer/ops/glimmer_attention_k8v4.h"
#include "ninfer/ops/relative_sink_attention.h"

#include "core/cyclic_kv_cache.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "ninfer_bench_common.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <vector>

using namespace ninfer;

namespace {

constexpr std::int32_t D          = 128;
constexpr std::int32_t kWindow    = 2048;
constexpr std::int32_t kCapacity  = 2063;
constexpr std::int32_t kPadded    = 2176;
constexpr std::int32_t kPage      = 64;
constexpr std::size_t kFlushBytes = std::size_t{256} << 20;
// A chain cycles over copies totalling at least this many K/V bytes (several times L2).
constexpr std::size_t kColdBytes  = std::size_t{256} << 20;
constexpr double kBudgetBandwidth = 684e9; // 0.8 x 855 GB/s
constexpr double kBudgetLaunchUs  = 0.40;
// One arrival word per (column, KV head) of the widest decode-route call.
constexpr std::int32_t kArrivalWords = 8 * 16 * 2;

enum class Op { QkPrep, Local, Global, GlobalK8v4, RsaWindowed, RsaPaged };

template <class T>
DeviceBuffer to_device(const std::vector<T>& host) {
    DeviceBuffer buffer(host.size() * sizeof(T));
    buffer.copy_from_host(host.data(), buffer.bytes);
    return buffer;
}

struct Options {
    Op op                     = Op::Local;
    std::int32_t query_heads  = 16;
    std::int32_t kv_heads     = 1;
    std::int32_t batch        = 1;
    bool gate                 = true;
    bool shared_inputs        = false; // every call reads the same q/k/v/gate and writes one out
    int chain                 = 64;
    std::int32_t envelope_max = 0; // global envelope [1, N]; 0: exactly the call's keys
    std::int32_t route_tokens = 0; // the global envelope's
    std::vector<std::int32_t> tokens{1};
    std::vector<std::int32_t> contexts{4096};
    int warmup = 5;
    int repeat = 30;
};

[[noreturn]] void usage(const char* message) {
    std::fprintf(
        stderr,
        "error: %s\n"
        "usage: ninfer_glimmer_attention_bench --op qk_prep|local|global|global_k8v4|"
        "rsa_windowed|rsa_paged [--heads 16/1|32/2] [--batch B] [--no-gate] [--shared-inputs] "
        "[--chain N] [--tokens T,...] [--context L,...] [--envelope-max N] [--route-tokens N] "
        "[--warmup N] [--repeat N]\n",
        message);
    std::exit(2);
}

std::vector<std::int32_t> parse_list(const char* text, const char* flag) {
    std::vector<std::int32_t> result;
    std::string_view remaining(text);
    while (!remaining.empty()) {
        const std::size_t comma = remaining.find(',');
        const std::string item(remaining.substr(0, comma));
        errno            = 0;
        char* end        = nullptr;
        const long value = std::strtol(item.c_str(), &end, 10);
        if (errno != 0 || end == item.c_str() || *end != '\0' || value < 0 || value > (1 << 21))
            usage(flag);
        result.push_back(static_cast<std::int32_t>(value));
        if (comma == std::string_view::npos) break;
        remaining.remove_prefix(comma + 1);
    }
    if (result.empty()) usage(flag);
    return result;
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        const auto next = [&](const char* flag) -> const char* {
            if (++index == argc) usage(flag);
            return argv[index];
        };
        if (argument == "--op") {
            const std::string_view value(next("--op requires a value"));
            if (value == "qk_prep")
                options.op = Op::QkPrep;
            else if (value == "local")
                options.op = Op::Local;
            else if (value == "global")
                options.op = Op::Global;
            else if (value == "global_k8v4")
                options.op = Op::GlobalK8v4;
            else if (value == "rsa_windowed")
                options.op = Op::RsaWindowed;
            else if (value == "rsa_paged")
                options.op = Op::RsaPaged;
            else
                usage("--op qk_prep|local|global|global_k8v4|rsa_windowed|rsa_paged");
        } else if (argument == "--heads") {
            const std::string_view value(next("--heads requires a value"));
            if (value == "16/1") {
                options.query_heads = 16;
                options.kv_heads    = 1;
            } else if (value == "32/2") {
                options.query_heads = 32;
                options.kv_heads    = 2;
            } else {
                usage("--heads 16/1|32/2");
            }
        } else if (argument == "--batch") {
            options.batch = parse_list(next("--batch requires a value"), "--batch").front();
        } else if (argument == "--no-gate") {
            options.gate = false;
        } else if (argument == "--shared-inputs") {
            options.shared_inputs = true;
        } else if (argument == "--chain") {
            options.chain = parse_list(next("--chain requires a value"), "--chain").front();
        } else if (argument == "--tokens") {
            options.tokens = parse_list(next("--tokens requires a value"), "--tokens");
        } else if (argument == "--context") {
            options.contexts = parse_list(next("--context requires a value"), "--context");
        } else if (argument == "--envelope-max") {
            options.envelope_max =
                parse_list(next("--envelope-max requires a value"), "--envelope-max").front();
        } else if (argument == "--route-tokens") {
            options.route_tokens =
                parse_list(next("--route-tokens requires a value"), "--route-tokens").front();
        } else if (argument == "--warmup") {
            options.warmup = parse_list(next("--warmup requires a value"), "--warmup").front();
        } else if (argument == "--repeat") {
            options.repeat = parse_list(next("--repeat requires a value"), "--repeat").front();
        } else {
            usage("unknown argument");
        }
    }
    if (options.op == Op::RsaWindowed || options.op == Op::RsaPaged) {
        options.query_heads = 12;
        options.kv_heads    = 4;
    }
    if (options.repeat < 1 || options.chain < 1 || options.batch < 1)
        usage("--repeat, --chain and --batch must be positive");
    for (const std::int32_t context : options.contexts)
        for (const std::int32_t tokens : options.tokens)
            if (options.envelope_max != 0 && context + tokens > options.envelope_max)
                usage("--envelope-max is below a context plus its tokens");
    return options;
}

// One call's operands; `Case` holds as many copies as the chain cycles over.
struct Copy {
    DeviceBuffer q, parent, out, k_store, v_store;
};

class Case {
public:
    Case(const Options& options, std::int32_t tokens, std::int32_t context)
        : o_(options), T_(tokens), L_(context), Hq_(options.query_heads), Hkv_(options.kv_heads),
          B_(options.batch), columns_(static_cast<std::int64_t>(2 * Hq_ + 2 * Hkv_) * D) {
        const std::int32_t C = T_ * B_;
        std::vector<std::int32_t> positions(static_cast<std::size_t>(C)), rows(B_);
        for (int b = 0; b < B_; ++b) {
            rows[b] = b;
            for (int t = 0; t < T_; ++t) positions[t + static_cast<std::size_t>(T_) * b] = L_ + t;
        }
        positions_ = to_device(positions);
        rows_      = to_device(rows);
        arrivals_  = bench::make_zeros(kArrivalWords * sizeof(std::int32_t));
        std::vector<float> inv(D / 2);
        for (int i = 0; i < D / 2; ++i)
            inv[i] = 1.0f / static_cast<float>(std::pow(5e5, (2.0 * i) / D));
        inv_freq_ = to_device(inv);
        if (rsa()) {
            // relative_sink_attention store: BF16 K, FP16 V (small values are finite in both).
            rsa_slots_ = 1024 + 7;
        }
        pages_per_row_ = (L_ + T_ + kPage - 1) / kPage;
        if (o_.op == Op::Global || o_.op == Op::GlobalK8v4 || o_.op == Op::RsaPaged) {
            std::vector<std::int32_t> table(static_cast<std::size_t>(pages_per_row_) * B_);
            std::iota(table.begin(), table.end(), 0);
            table_ = to_device(table);
        }
        const std::size_t store = store_bytes();
        const int copies        = static_cast<int>(std::min<std::size_t>(
            o_.chain,
            std::max<std::size_t>(1, (kColdBytes + store - 1) / std::max<std::size_t>(store, 1))));
        copies_.resize(copies);
        for (int i = 0; i < copies; ++i) {
            Copy& c = copies_[i];
            c.q = bench::make_bf16(static_cast<std::size_t>(C) * Hq_ * D, 101U + i, -2.0F, 2.0F);
            c.parent =
                bench::make_bf16(static_cast<std::size_t>(C) * columns_, 103U + i, -2.0F, 2.0F);
            c.out = bench::make_zeros(static_cast<std::size_t>(C) * Hq_ * D * 2);
            if (o_.op == Op::GlobalK8v4) {
                c.k_store = k8v4_side(true, store / key_bytes(), 105U + i);
                c.v_store = k8v4_side(false, store / key_bytes(), 107U + i);
            } else if (store != 0) {
                c.k_store = bench::make_bf16(store / 4, 105U + i, -0.1F, 0.1F);
                c.v_store = bench::make_bf16(store / 4, 107U + i, -0.1F, 0.1F);
            }
        }
        if (o_.op == Op::Local || o_.op == Op::Global) {
            const ops::AttentionHeadGeometry geometry{D, Hq_, Hkv_};
            workspace_bytes_ =
                o_.op == Op::Local
                    ? ops::glimmer_local_attention_workspace_bytes(geometry, B_, T_, T_)
                    : ops::glimmer_global_attention_workspace_bytes(geometry, envelope(), B_, T_,
                                                                    T_);
        } else if (o_.op == Op::GlobalK8v4) {
            workspace_bytes_ = ops::glimmer_global_attention_k8v4_workspace_bytes(
                {D, Hq_, Hkv_}, envelope(), B_, T_, T_);
        } else if (rsa()) {
            workspace_bytes_ = ops::relative_sink_attention_workspace_capacity_bytes({D, Hq_, Hkv_},
                                                                                     16, 1, T_, T_);
            rsa_q_scale_ = bench::make_bf16(static_cast<std::size_t>(D) * Hq_, 111U, 0.5F, 2.0F);
            rsa_r_scale_ = bench::make_bf16(static_cast<std::size_t>(16) * Hq_, 113U, 0.5F, 2.0F);
            rsa_rel_proj_ =
                bench::make_bf16(static_cast<std::size_t>(1024) * 16, 115U, -1.0F, 1.0F);
            rsa_r_ = bench::make_bf16(static_cast<std::size_t>(16) * Hq_ * T_, 117U, -2.0F, 2.0F);
            rsa_sink_ = bench::make_bf16(static_cast<std::size_t>(Hq_) * T_, 119U);
        }
        workspace_storage_ = DeviceBuffer(std::max<std::size_t>(workspace_bytes_, 1));
        workspace_         = std::make_unique<WorkspaceArena>(
            DeviceSpan{workspace_storage_.p, std::max<std::size_t>(workspace_bytes_, 1)});
    }

    int copies() const { return static_cast<int>(copies_.size()); }

    void launch(int call, cudaStream_t stream) {
        // The K/V store always cycles over the copies; with --shared-inputs the activations come
        // from copy 0, warm in L2 after the first call as a producer kernel would leave them.
        Copy& c              = copies_[call % copies_.size()];
        Copy& a              = o_.shared_inputs ? copies_[0] : c;
        const std::int32_t C = T_ * B_;
        auto* parent         = static_cast<std::uint16_t*>(a.parent.p);
        const auto view      = [&](std::uint16_t* base, std::int32_t heads) {
            Tensor t(base, DType::BF16, {D, heads, T_, B_});
            t.nb[2] = columns_ * 2;
            t.nb[3] = columns_ * 2 * T_;
            return t;
        };
        Tensor q(a.q.p, DType::BF16, {D, Hq_, T_, B_}), out(a.out.p, DType::BF16, {D, Hq_, T_, B_});
        Tensor positions(positions_.p, DType::I32, {T_, B_}), rows(rows_.p, DType::I32, {B_});
        Tensor k = view(parent + static_cast<std::size_t>(Hq_) * D, Hkv_);
        Tensor v = view(parent + static_cast<std::size_t>(Hq_ + Hkv_) * D, Hkv_);
        Tensor g = view(parent + static_cast<std::size_t>(Hq_ + 2 * Hkv_) * D, Hq_);
        const ops::AttentionHeadGeometry geometry{D, Hq_, Hkv_};
        const float scale = 0.08838834764831845F;
        switch (o_.op) {
        case Op::QkPrep: {
            Tensor qi(parent, DType::BF16, {D, Hq_, C});
            qi.nb[2] = columns_ * 2;
            qi.nb[3] = columns_ * 2 * C;
            Tensor ki(parent + static_cast<std::size_t>(Hq_) * D, DType::BF16, {D, Hkv_, C});
            ki.nb[2] = columns_ * 2;
            ki.nb[3] = columns_ * 2 * C;
            Tensor qo(a.out.p, DType::BF16, {D, Hq_, C});
            Tensor ko(static_cast<std::uint16_t*>(a.q.p), DType::BF16, {D, Hkv_, C});
            Tensor p(positions_.p, DType::I32, {C});
            ops::glimmer_qk_prep(qi, ki, p, Tensor(inv_freq_.p, DType::FP32, {D / 2}), 3.87F, 1e-5F,
                                 qo, ko, stream);
            break;
        }
        case Op::Local: {
            ops::GlimmerRingView ring;
            ring.k        = Tensor(c.k_store.p, DType::BF16, {D, kPadded, Hkv_, B_});
            ring.v        = Tensor(c.v_store.p, DType::BF16, {D, kPadded, Hkv_, B_});
            ring.capacity = kCapacity;
            ring.arrivals = Tensor(arrivals_.p, DType::I32, {kArrivalWords});
            ops::glimmer_local_attention(q, k, v, o_.gate ? &g : nullptr, positions, rows, geometry,
                                         scale, kWindow, ring, *workspace_, out, stream);
            break;
        }
        case Op::Global: {
            ops::GlimmerPagedView pages;
            const std::int32_t frames = pages_per_row_ * B_;
            pages.k_pages             = Tensor(c.k_store.p, DType::BF16, {D, kPage, Hkv_, frames});
            pages.v_pages             = Tensor(c.v_store.p, DType::BF16, {D, kPage, Hkv_, frames});
            pages.block_tables        = Tensor(table_.p, DType::I32, {pages_per_row_, B_});
            pages.arrivals            = Tensor(arrivals_.p, DType::I32, {kArrivalWords});
            ops::glimmer_global_attention(q, k, v, o_.gate ? &g : nullptr, positions, rows,
                                          geometry, scale, pages, envelope(), *workspace_, out,
                                          stream);
            break;
        }
        case Op::GlobalK8v4: {
            ops::GlimmerK8v4PagedView pages;
            const std::int32_t frames = pages_per_row_ * B_;
            const auto plane          = [&](const DeviceBuffer& side, std::size_t at, DType dtype,
                                   std::int32_t row) {
                return Tensor(static_cast<std::uint8_t*>(side.p) + at, dtype,
                                       {row, kPage, Hkv_, frames});
            };
            pages.k_codes      = plane(c.k_store, 0, DType::U8, D);
            pages.k_scales     = plane(c.k_store, pages.k_codes.bytes(), DType::FP16, D / 64);
            pages.v_codes      = plane(c.v_store, 0, DType::U8, D / 2);
            pages.v_scales     = plane(c.v_store, pages.v_codes.bytes(), DType::U8, D / 16);
            pages.block_tables = Tensor(table_.p, DType::I32, {pages_per_row_, B_});
            ops::glimmer_global_attention_k8v4(q, k, v, o_.gate ? &g : nullptr, positions, rows,
                                               geometry, scale, pages, envelope(), *workspace_, out,
                                               stream);
            break;
        }
        case Op::RsaWindowed:
        case Op::RsaPaged: {
            ops::RelativeSinkAttentionParams params;
            params.relative_dim    = 16;
            params.relative_extent = 1024;
            params.qk_clip         = 22.627416997969522F;
            params.relative_clip   = 8.0F;
            params.clip_epsilon    = 1e-6F;
            params.value_epsilon   = 1e-6F;
            params.scale           = scale;
            params.log_scale_alpha = o_.op == Op::RsaPaged ? 0.1F : 0.0F;
            params.log_scale_floor = 8192.0F;
            Tensor kc(parent + static_cast<std::size_t>(Hq_) * D, DType::BF16, {D, Hkv_, T_, 1});
            Tensor vc(parent + static_cast<std::size_t>(Hq_ + Hkv_) * D, DType::BF16,
                      {D, Hkv_, T_, 1});
            Tensor r(rsa_r_.p, DType::BF16, {16, Hq_, T_, 1}),
                sink(rsa_sink_.p, DType::BF16, {Hq_, T_, 1}),
                qs(rsa_q_scale_.p, DType::BF16, {D, Hq_}),
                rs(rsa_r_scale_.p, DType::BF16, {16, Hq_}),
                rp(rsa_rel_proj_.p, DType::BF16, {1024, 16});
            if (o_.op == Op::RsaPaged) {
                PagedKVBatchLayerView cache;
                cache.k_pages = Tensor(c.k_store.p, DType::BF16, {D, kPage, Hkv_, pages_per_row_});
                cache.v_pages = Tensor(c.v_store.p, DType::FP16, {D, kPage, Hkv_, pages_per_row_});
                cache.block_tables = Tensor(table_.p, DType::I32, {pages_per_row_, 1});
                cache.head_dim     = D;
                cache.num_kv_heads = Hkv_;
                cache.storage      = KvCacheStorage::BFloat16;
                ops::relative_sink_attention_paged(q, kc, vc, r, sink, positions, rows, qs, rs, rp,
                                                   geometry, params, cache, nullptr, *workspace_,
                                                   out, stream);
            } else {
                const CyclicKVCacheLayerView cache{
                    .k               = Tensor(c.k_store.p, DType::BF16, {D, rsa_slots_, Hkv_, 1}),
                    .v               = Tensor(c.v_store.p, DType::FP16, {D, rsa_slots_, Hkv_, 1}),
                    .capacity        = static_cast<std::uint32_t>(rsa_slots_),
                    .padded_capacity = static_cast<std::uint32_t>(rsa_slots_),
                    .num_kv_heads    = Hkv_,
                    .head_dim        = D,
                    .lane_capacity   = 1};
                ops::relative_sink_attention_windowed(q, kc, vc, r, sink, positions, rows, qs, rs,
                                                      rp, geometry, params, 1024, cache, nullptr,
                                                      *workspace_, out, stream);
            }
            break;
        }
        }
    }

    // Bytes the decode budget counts for one call: inputs, output, gate and every visible K/V row.
    [[nodiscard]] double budget_bytes() const {
        const double C = static_cast<double>(T_) * B_;
        if (o_.op == Op::QkPrep) return C * (Hq_ + Hkv_) * D * 2.0 * 2.0;
        const double io = C * (2.0 * Hq_ + 2.0 * Hkv_ + (o_.gate ? Hq_ : 0)) * D * 2.0;
        return io + static_cast<double>(unique_keys()) * B_ * Hkv_ * key_bytes();
    }

    // q.k and p.v multiply-adds of every query over its visible keys, two FLOP each.
    [[nodiscard]] double flops() const {
        if (o_.op == Op::QkPrep) return 0.0;
        const int window = o_.op == Op::Local ? kWindow : o_.op == Op::RsaWindowed ? 1024 : 0;
        double keys      = 0.0;
        for (int t = 0; t < T_; ++t) {
            const int p = L_ + t;
            keys += window != 0 ? std::min(p + 1, window) : p + 1;
        }
        return 4.0 * D * Hq_ * keys * B_;
    }

    [[nodiscard]] std::size_t workspace_bytes() const { return workspace_bytes_; }

private:
    bool rsa() const { return o_.op == Op::RsaWindowed || o_.op == Op::RsaPaged; }

    // K and V of one position and KV head.
    std::int32_t key_bytes() const {
        return o_.op == Op::GlobalK8v4 ? D + 2 * (D / 64) + D / 2 + D / 16 : 4 * D;
    }

    // [codes | scales] of the rows of K, with FP16 scales from 2^-8 to 2^-5, or of V, with E4M3
    // ones from 2^-3 to 2^2; any code.
    static DeviceBuffer k8v4_side(bool key, std::size_t rows, std::uint32_t seed) {
        std::mt19937 generator(seed);
        const std::size_t codes = rows * (key ? D : D / 2);
        std::vector<std::uint8_t> host(codes + rows * (key ? 2 * (D / 64) : D / 16));
        for (std::size_t i = 0; i < host.size(); ++i) {
            const unsigned any = generator();
            if (i < codes || (key && i % 2 == 0))
                host[i] = static_cast<std::uint8_t>(any);
            else
                host[i] = static_cast<std::uint8_t>(key ? 0x1c + any % 12 : 0x20 + any % 0x28);
        }
        return to_device(host);
    }

    ops::GlimmerAttentionEnvelope envelope() const {
        const auto top   = static_cast<std::uint32_t>(L_ + T_);
        const auto route = static_cast<std::uint32_t>(o_.route_tokens);
        if (o_.envelope_max == 0) return {top, top, route};
        return {1, static_cast<std::uint32_t>(o_.envelope_max), route};
    }

    std::int64_t unique_keys() const {
        const std::int64_t first = o_.op == Op::Local         ? std::max(0, L_ - kWindow + 1)
                                   : o_.op == Op::RsaWindowed ? std::max(0, L_ - 1024 + 1)
                                                              : 0;
        return std::min<std::int64_t>(static_cast<std::int64_t>(L_) - first,
                                      o_.op == Op::Local ? kWindow - 1 : (1LL << 40)) +
               T_;
    }

    std::size_t store_bytes() const {
        switch (o_.op) {
        case Op::QkPrep:
            return 0;
        case Op::Local:
            return static_cast<std::size_t>(D) * kPadded * Hkv_ * B_ * 4;
        case Op::RsaWindowed:
            return static_cast<std::size_t>(D) * rsa_slots_ * Hkv_ * 4;
        default:
            return static_cast<std::size_t>(key_bytes()) * kPage * pages_per_row_ * Hkv_ * B_;
        }
    }

    Options o_;
    std::int32_t T_, L_, Hq_, Hkv_, B_;
    std::int64_t columns_;
    std::int32_t pages_per_row_ = 0, rsa_slots_ = 0;
    DeviceBuffer positions_, rows_, inv_freq_, table_, arrivals_;
    DeviceBuffer rsa_q_scale_, rsa_r_scale_, rsa_rel_proj_, rsa_r_, rsa_sink_;
    std::vector<Copy> copies_;
    std::size_t workspace_bytes_ = 0;
    DeviceBuffer workspace_storage_;
    std::unique_ptr<WorkspaceArena> workspace_;
};

const char* op_name(Op op) {
    switch (op) {
    case Op::QkPrep:
        return "qk_prep";
    case Op::Local:
        return "local";
    case Op::Global:
        return "global";
    case Op::GlobalK8v4:
        return "global_k8v4";
    case Op::RsaWindowed:
        return "rsa_windowed";
    case Op::RsaPaged:
        return "rsa_paged";
    }
    return "?";
}

} // namespace

int main(int argc, char** argv) {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::printf("SKIP: no usable CUDA device\n");
            return 0;
        }
        const Options options = parse_options(argc, argv);
        DeviceContext device;
        bench::L2FlushBuffer flush(kFlushBytes);
        for (const std::int32_t context : options.contexts) {
            for (const std::int32_t tokens : options.tokens) {
                Case data(options, tokens, context);
                data.launch(0, device.stream);
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                // Single cold call (reported, not deciding), then the chain.
                bench::TimedGraph single;
                single.capture(device.stream, [&](cudaStream_t s) { data.launch(0, s); });
                const auto one = bench::measure_cold_graph(single, flush, device.stream,
                                                           options.warmup, options.repeat);
                bench::TimedGraph chain;
                chain.capture(device.stream, [&](cudaStream_t s) {
                    for (int call = 0; call < options.chain; ++call) data.launch(call, s);
                });
                const auto all        = bench::measure_cold_graph(chain, flush, device.stream,
                                                                  options.warmup, options.repeat);
                const double per_call = all.median_us / options.chain;
                const double bytes    = data.budget_bytes();
                const double budget   = bytes / kBudgetBandwidth * 1e6 + kBudgetLaunchUs;
                std::printf(
                    "op=%s heads=%d/%d B=%d T=%d L=%d envelope_max=%d route=%d gate=%d shared=%d "
                    "chain=%d "
                    "copies=%d "
                    "workspace=%zu per_call=%.3f us (min %.3f p95 %.3f) single=%.3f us "
                    "bytes=%.0f GB/s=%.1f budget=%.3f us TFLOP/s=%.2f\n",
                    op_name(options.op), options.query_heads, options.kv_heads, options.batch,
                    tokens, context, options.envelope_max, options.route_tokens,
                    options.gate ? 1 : 0, options.shared_inputs ? 1 : 0, options.chain,
                    data.copies(), data.workspace_bytes(), per_call, all.min_us / options.chain,
                    all.p95_us / options.chain, one.median_us, bytes,
                    bytes / (per_call * 1e-6) / 1e9, budget,
                    data.flops() / (per_call * 1e-6) / 1e12);
                std::fflush(stdout);
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "glimmer_attention_bench: %s\n", error.what());
        return 1;
    }
}
