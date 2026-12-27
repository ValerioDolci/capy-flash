// The INT8 attention kernel of 9..16 columns (int8_kv_wide_mma_kernel: one read of the K/V, the new
// rows encoded by the same kernel) against the grouped kernel run as tiles of 8 columns behind a
// separate append. Both split a row's keys the same way, so every column must have the same bits:
// the partials of each split, the output, and the cache the call leaves.
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ninfer/ops/softmax_attention.h"
#include "ops/kv_cache/append/launch.h"
#include "ops/softmax_attention/dense/causal_cache/int8/instances.h"
#include "ops/softmax_attention/dense/causal_cache/int8/plan.h"
#include "ops/softmax_attention/dense/causal_cache/int8/template_launch.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::detail;

namespace {

constexpr float kScale = 0.0625F;

template <class T>
class DeviceVector {
public:
    explicit DeviceVector(std::size_t size) : size_(size) {
        CUDA_CHECK(cudaMalloc(&data_, size * sizeof(T)));
    }

    explicit DeviceVector(const std::vector<T>& host) : DeviceVector(host.size()) { upload(host); }

    ~DeviceVector() { cudaFree(data_); }

    DeviceVector(const DeviceVector&)            = delete;
    DeviceVector& operator=(const DeviceVector&) = delete;

    void upload(const std::vector<T>& host) {
        CUDA_CHECK(cudaMemcpy(data_, host.data(), size_ * sizeof(T), cudaMemcpyHostToDevice));
    }

    [[nodiscard]] std::vector<T> read() const {
        std::vector<T> host(size_);
        CUDA_CHECK(cudaMemcpy(host.data(), data_, size_ * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }

    [[nodiscard]] T* get() const { return data_; }

private:
    T* data_          = nullptr;
    std::size_t size_ = 0;
};

struct Case {
    int width;
    std::vector<int> contexts; // cached tokens of each row
    std::vector<int> valid;    // valid columns of each row; empty: no mask
};

struct CacheBytes {
    std::vector<std::int8_t> k, v;
    std::vector<__half> k_scale, v_scale;
};

struct DeviceCache {
    DeviceVector<std::int8_t> k, v;
    DeviceVector<__half> k_scale, v_scale;

    explicit DeviceCache(const CacheBytes& from)
        : k(from.k), v(from.v), k_scale(from.k_scale), v_scale(from.v_scale) {}
};

struct Outcome {
    std::vector<float> acc, maximum, sum;
    std::vector<__nv_bfloat16> out;
    CacheBytes cache;
};

template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

template <class G>
int run_case(const Case& c, unsigned seed, cudaStream_t stream) {
    const int batch   = static_cast<int>(c.contexts.size());
    const int longest = *std::max_element(c.contexts.begin(), c.contexts.end()) + c.width;
    const int logical = (longest + kPagedKVPageSize - 1) / kPagedKVPageSize;
    const int pages   = logical * batch + 3;
    std::mt19937 random(seed);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> unit(-1.0F, 1.0F);

    CacheBytes initial;
    const std::size_t codes = static_cast<std::size_t>(pages) * G::KVHeads * kPagedKVPageSize * 256;
    initial.k.resize(codes);
    initial.v.resize(codes);
    initial.k_scale.resize(codes / 64);
    initial.v_scale.resize(codes / 64);
    for (auto& x : initial.k) { x = static_cast<std::int8_t>(code(random)); }
    for (auto& x : initial.v) { x = static_cast<std::int8_t>(code(random)); }
    for (auto& x : initial.k_scale) { x = __float2half(0.006F + 0.004F * unit(random)); }
    for (std::size_t i = 0; i < initial.v_scale.size(); ++i) {
        // One group in 16 decodes to subnormal FP16 values.
        const float range  = i % 16 == 5 ? 1e-4F : 1.0F;
        initial.v_scale[i] = __float2half(range * (0.02F + 0.015F * unit(random)));
    }

    // Every row's pages scattered over the pool.
    std::vector<int> frames(static_cast<std::size_t>(pages));
    std::iota(frames.begin(), frames.end(), 0);
    std::shuffle(frames.begin(), frames.end(), random);
    const std::vector<int> table(frames.begin(), frames.begin() + logical * batch);
    std::vector<int> table_rows(static_cast<std::size_t>(batch));
    for (int b = 0; b < batch; ++b) { table_rows[b] = batch - 1 - b; }

    const std::size_t columns = static_cast<std::size_t>(c.width) * batch;
    std::vector<__nv_bfloat16> q(columns * G::QHeads * 256), k(columns * G::KVHeads * 256),
        v(columns * G::KVHeads * 256);
    for (auto& x : q) { x = __float2bfloat16(3.0F * unit(random)); }
    for (auto& x : k) { x = __float2bfloat16(unit(random)); }
    for (auto& x : v) { x = __float2bfloat16(2.0F * unit(random)); }
    std::vector<int> positions(columns);
    for (int b = 0; b < batch; ++b) {
        const int valid = c.valid.empty() ? c.width : c.valid[b];
        for (int t = 0; t < c.width; ++t) {
            positions[b * c.width + t] = c.contexts[b] + std::min(t, std::max(valid - 1, 0));
        }
    }

    const DeviceVector<__nv_bfloat16> dq(q), dk(k), dv(v);
    const DeviceVector<int> dpos(positions), dtable(table), drows(table_rows);
    const DeviceVector<int> dvalid(c.valid.empty() ? std::vector<int>{0} : c.valid);
    const CausalAttentionExecutionEnvelope envelope{1, static_cast<std::uint32_t>(longest)};
    const auto plan =
        make_int8_kv_causal_plan(G::QHeads, c.width, batch, envelope, causal_attention_sm_count());
    if (plan.family != Int8KvFamily::Wide) {
        std::printf("FAIL %d columns do not plan the wide kernel\n", c.width);
        return 1;
    }

    const auto run = [&](bool wide) {
        const DeviceCache cache(initial);
        const std::size_t stats = columns * G::QHeads * plan.partition.capacity;
        const DeviceVector<float> acc(stats * 256), maximum(stats), sum(stats);
        const DeviceVector<__nv_bfloat16> out(q.size());
        const CausalAttentionOperands operands{dq.get(), dpos.get(), out.get(), kScale,   c.width,
                                               batch,    longest,    256,       G::QHeads};
        const CausalPartialView partial{acc.get(), maximum.get(), sum.get()};
        const int* valid = c.valid.empty() ? nullptr : dvalid.get();
        using Tiles      = typename Int8KvGroupedInstance<G, 8>::Schedule;
        using Wide       = typename Int8KvWideInstance<G>::Schedule;
        using Merge      = typename Int8KvWideInstance<G>::Merge;
        const Int8KvCacheView<true> writable{
            cache.k.get(),       cache.v.get(), cache.k_scale.get(),
            cache.v_scale.get(), dtable.get(),  valid,
            drows.get(),         logical,       G::KVHeads};
        const Int8KvReadView readable{cache.k.get(),       cache.v.get(), cache.k_scale.get(),
                                      cache.v_scale.get(), dtable.get(),  valid,
                                      drows.get(),         logical,       G::KVHeads};
        if (!wide) {
            const std::vector<int> all(static_cast<std::size_t>(batch), c.width);
            const DeviceVector<int> dall(all);
            PagedKVBatchLayerView view;
            const auto planes = [&](auto* data, DType type, int extent) {
                return Tensor(data, type, {extent, G::KVHeads, kPagedKVPageSize, pages});
            };
            view.k_pages       = planes(cache.k.get(), DType::I8, 256);
            view.v_pages       = planes(cache.v.get(), DType::I8, 256);
            view.k_scale_pages = planes(cache.k_scale.get(), DType::FP16, 4);
            view.v_scale_pages = planes(cache.v_scale.get(), DType::FP16, 4);
            view.block_tables  = Tensor(dtable.get(), DType::I32, {logical, batch});
            view.head_dim      = 256;
            view.num_kv_heads  = G::KVHeads;
            view.storage       = KvCacheStorage::Int8Group64;
            kv_cache_append_batch_launch(
                Tensor(dk.get(), DType::BF16, {256, G::KVHeads, c.width, batch}),
                Tensor(dv.get(), DType::BF16, {256, G::KVHeads, c.width, batch}),
                Tensor(dpos.get(), DType::I32, {c.width, batch}),
                Tensor(c.valid.empty() ? dall.get() : dvalid.get(), DType::I32, {batch}),
                Tensor(drows.get(), DType::I32, {batch}), view, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        dispatch_causal_batch_mask(operands, valid, [&]<bool MultiBatch, bool Masked>() {
            if (wide) {
                launch_int8_kv_wide_mma<G, Wide, MultiBatch, Masked>(
                    operands, writable, CausalAppendInput{dk.get(), dv.get()}, plan.partition,
                    partial, stream);
            } else {
                launch_int8_kv_grouped_mma<G, Tiles, MultiBatch, Masked, false, CausalCachedInput,
                                           true>(operands, readable, {}, plan.partition, partial,
                                                 stream);
            }
            launch_causal_natural_merge<G, Merge, MultiBatch, Masked, false>(
                operands, valid, plan.partition, partial, stream);
        });
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return Outcome{
            acc.read(),
            maximum.read(),
            sum.read(),
            out.read(),
            {cache.k.read(), cache.v.read(), cache.k_scale.read(), cache.v_scale.read()}};
    };
    const Outcome tiles = run(false), wide = run(true);

    // The partials of a valid column in the splits its row uses; the others are not read.
    bool partials = true;
    for (int b = 0; b < batch; ++b) {
        const int valid = c.valid.empty() ? c.width : c.valid[b];
        if (valid == 0) { continue; }
        const int visible = positions[(b + 1) * c.width - 1] + 1;
        for (int split = 0; split < plan.partition.active(visible); ++split) {
            for (int t = 0; t < valid; ++t) {
                const std::size_t at =
                    ((static_cast<std::size_t>(b) * plan.partition.capacity + split) * c.width +
                     t) *
                    G::QHeads;
                partials =
                    partials &&
                    std::memcmp(&tiles.maximum[at], &wide.maximum[at], G::QHeads * 4) == 0 &&
                    std::memcmp(&tiles.sum[at], &wide.sum[at], G::QHeads * 4) == 0 &&
                    std::memcmp(&tiles.acc[at * 256], &wide.acc[at * 256], G::QHeads * 1024) == 0;
            }
        }
    }
    const bool out   = same_bits(tiles.out, wide.out);
    const bool cache = same_bits(tiles.cache.k, wide.cache.k) &&
                       same_bits(tiles.cache.v, wide.cache.v) &&
                       same_bits(tiles.cache.k_scale, wide.cache.k_scale) &&
                       same_bits(tiles.cache.v_scale, wide.cache.v_scale);
    const bool ok = partials && out && cache;
    std::printf("%s h%d width %2d rows %d context %6d%s: partials %s, output %s, cache %s\n",
                ok ? "ok  " : "FAIL", G::QHeads, c.width, batch, c.contexts[0],
                c.valid.empty() ? "" : " masked", partials ? "same" : "differ",
                out ? "same" : "differ", cache ? "same" : "differ");
    return ok ? 0 : 1;
}

template <class G>
int run_geometry(cudaStream_t stream) {
    int failures   = 0;
    unsigned seed  = 1;
    const auto run = [&](const Case& c) { failures += run_case<G>(c, seed++, stream); };
    for (int width = 9; width <= 16; ++width) {
        // An empty cache, a call inside a page, across two pages and from the first key of one, one
        // key tile per split, and splits of several tiles whose last one ends inside a key tile.
        for (const int context : {0, 20, 57, 64, 1101, 9001}) { run({width, {context}, {}}); }
        run({width, {5000}, {width - 2}});
        run({width, {3000, 17, 6500}, {width, 1, width - 1}});
    }
    for (const int width : {9, 16}) {
        for (const int context : {4096, 33000}) { run({width, {context}, {}}); }
    }
    run({16, {2500, 0, 700, 1800}, {16, 0, 9, 3}});
    return failures;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device\n");
        return 77;
    }
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    const int failures =
        run_geometry<CausalD256H12Kv2>(stream) + run_geometry<CausalD256H24Kv4>(stream);
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("int8_wide_attention: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
