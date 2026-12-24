// DeepSeek Sparse Attention (Mistral 5) microbenchmark: dsa_append, dsa_select and dsa_attention
// at the decode and prefill extents of their budgets, with qsa_select
// and qsa_attention (Int8Group64) as same-session references for the prefill ratios.
//
// One layer of one sequence over contiguous pages. Planes hold random finite codes; timing does not
// depend on the values. Each measured call runs as a captured CUDA Graph; timings are medians of
// per-replay CUDA event intervals, cold (a 256 MiB read evicts L2 before each replay, outside the
// timed interval) and warm. `--only chain` times the decode chains of the budget rule: 64 calls
// on distinct plane copies in one graph with programmatic dependent launches.
#include "ninfer/ops/dsa.h"
#include "ninfer/ops/sparse_attention.h"
#include "ninfer_bench_common.h"

#include "core/arena.h"
#include "core/paged_kv_storage.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;

namespace {

constexpr int kPage = kPagedKVPageSize;

struct Options {
    int warmup = 5;
    int repeat = 30;
};

// Random E4M3 codes without the NaN encodings (bit 3 cleared).
__global__ void finite_codes(std::uint8_t* codes, std::size_t bytes) {
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < bytes;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        codes[i] &= 0xF7;
    }
}

__global__ void fill_f32(float* x, std::size_t n, float value) {
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        x[i] = value;
    }
}

DeviceBuffer codes(std::size_t bytes, std::uint64_t seed) {
    DeviceBuffer b(bytes);
    CUDA_CHECK(bench::fixture::fill_bytes(b.p, bytes, seed));
    finite_codes<<<256, 256>>>(static_cast<std::uint8_t*>(b.p), bytes);
    CUDA_CHECK(cudaDeviceSynchronize());
    return b;
}

DeviceBuffer constant_f32(std::size_t n, float value) {
    DeviceBuffer b(n * 4);
    fill_f32<<<256, 256>>>(static_cast<float*>(b.p), n, value);
    CUDA_CHECK(cudaDeviceSynchronize());
    return b;
}

DeviceBuffer i32(const std::vector<int>& v) {
    DeviceBuffer b(v.size() * 4);
    b.copy_from_host(v.data(), v.size() * 4);
    return b;
}

// An FP8 G128 DSA layer of one lane holding `tokens` keys over contiguous pages.
struct Layer {
    int pages;
    DeviceBuffer k, v, ks, vs, ic, is, tables, rows;
    ops::DsaKvLayerView view;

    // `kv` and `index` choose which planes exist (a chain of copies holds only what its Op reads).
    explicit Layer(int tokens, bool kv = true, bool index = true, std::uint64_t seed = 1)
        : pages((tokens + kPage - 1) / kPage + 1) {
        const std::size_t r = static_cast<std::size_t>(pages) * kPage;
        if (kv) {
            k  = codes(r * 256, seed);
            v  = codes(r * 256, seed + 1);
            ks = constant_f32(r * 2, 1.0F / 64.0F);
            vs = constant_f32(r * 2, 1.0F / 64.0F);
        }
        if (index) {
            ic = codes(r * 128, seed + 2);
            is = constant_f32(r, 1.0F / 32.0F);
        }
        std::vector<int> table(static_cast<std::size_t>(pages));
        std::iota(table.begin(), table.end(), 0);
        tables            = i32(table);
        rows              = i32({0});
        view.k_codes      = Tensor(k.p, DType::U8, {256, kPage, 1, pages});
        view.v_codes      = Tensor(v.p, DType::U8, {256, kPage, 1, pages});
        view.k_scales     = Tensor(ks.p, DType::FP32, {2, kPage, 1, pages});
        view.v_scales     = Tensor(vs.p, DType::FP32, {2, kPage, 1, pages});
        view.index_codes  = Tensor(ic.p, DType::U8, {128, kPage, 1, pages});
        view.index_scales = Tensor(is.p, DType::FP32, {1, kPage, 1, pages});
        view.block_tables = Tensor(tables.p, DType::I32, {pages, 1});
    }

    Tensor table_rows() const { return Tensor(rows.p, DType::I32, {1}); }
};

struct Timing {
    double warm, cold;
};

Timing time_graph(const std::function<void(cudaStream_t)>& body, bench::L2FlushBuffer& flush,
                  cudaStream_t stream, const Options& o) {
    bench::TimedGraph graph;
    body(stream); // eager warm-up configures kernel attributes outside capture
    CUDA_CHECK(cudaStreamSynchronize(stream));
    graph.capture(stream, body);
    const double warm = bench::measure_graph(graph, stream, o.warmup, o.repeat).median_us;
    std::vector<double> samples;
    for (int i = 0; i < o.warmup + o.repeat; ++i) {
        bench::flush_l2(flush, stream);
        const double us = graph.launch_timed(stream);
        if (i >= o.warmup) { samples.push_back(us); }
    }
    return {warm, bench::summarize_timings(samples).median_us};
}

void report(const char* op, int tokens, int width, const Timing& t) {
    std::printf("%s,%d,%d,%.2f,%.2f\n", op, tokens, width, t.warm, t.cold);
    std::fflush(stdout);
}

// Ascending random selections of `top_k` keys among `tokens`, per column.
std::vector<int> selection(int columns, int tokens, int top_k, std::uint32_t seed) {
    std::vector<int> out(static_cast<std::size_t>(columns) * top_k);
    std::mt19937 rng(seed);
    std::vector<int> keys(static_cast<std::size_t>(tokens));
    for (int c = 0; c < columns; ++c) {
        std::iota(keys.begin(), keys.end(), 0);
        for (int i = 0; i < top_k; ++i) {
            std::uniform_int_distribution<int> pick(i, tokens - 1);
            std::swap(keys[static_cast<std::size_t>(i)], keys[static_cast<std::size_t>(pick(rng))]);
        }
        std::sort(keys.begin(), keys.begin() + top_k);
        std::copy(keys.begin(), keys.begin() + top_k,
                  out.begin() + static_cast<std::ptrdiff_t>(c) * top_k);
    }
    return out;
}

void bench_append(bench::L2FlushBuffer& flush, cudaStream_t stream, const Options& o) {
    const int tokens = 4096;
    Layer layer(tokens);
    DeviceBuffer k = bench::make_bf16(256, 11), v = bench::make_bf16(256, 12),
                 x = bench::make_bf16(128, 13), w = bench::make_bf16(128, 14),
                 b = bench::make_bf16(128, 15), pos = i32({tokens - 1});
    const auto body = [&](cudaStream_t s) {
        ops::dsa_append(Tensor(k.p, DType::BF16, {256, 1, 1}),
                        Tensor(v.p, DType::BF16, {256, 1, 1}),
                        Tensor(x.p, DType::BF16, {128, 1, 1}), Tensor(w.p, DType::BF16, {128}),
                        Tensor(b.p, DType::BF16, {128}), Tensor(pos.p, DType::I32, {1, 1}),
                        Tensor{}, layer.table_rows(), layer.view, s);
    };
    report("dsa_append", tokens, 1, time_graph(body, flush, stream, o));
}

void bench_select(int tokens, int width, bench::L2FlushBuffer& flush, cudaStream_t stream,
                  const Options& o) {
    Layer layer(tokens);
    std::vector<int> positions(static_cast<std::size_t>(width));
    std::iota(positions.begin(), positions.end(), tokens - width);
    DeviceBuffer q   = bench::make_bf16(static_cast<std::size_t>(width) * 512, 21, -2.0F, 2.0F),
                 hw  = bench::make_bf16(static_cast<std::size_t>(width) * 4, 22, -1.0F, 1.0F),
                 pos = i32(positions), sel(static_cast<std::size_t>(width) * 2048 * 4),
                 cnt(static_cast<std::size_t>(width) * 4);
    WorkspaceArena arena(
        ops::dsa_select_workspace_bytes(static_cast<std::uint32_t>(tokens), width, 1, 2048));
    Tensor selected(sel.p, DType::I32, {2048, width, 1}), counts(cnt.p, DType::I32, {width, 1});
    const auto body = [&](cudaStream_t s) {
        ops::dsa_select(
            Tensor(q.p, DType::BF16, {128, 4, width, 1}), Tensor(hw.p, DType::BF16, {4, width, 1}),
            Tensor(pos.p, DType::I32, {width, 1}), Tensor{}, layer.table_rows(), layer.view, 2048,
            static_cast<std::uint32_t>(tokens), arena, selected, counts, s);
    };
    report("dsa_select", tokens, width, time_graph(body, flush, stream, o));
}

// qsa_select of Qwen3.8-Flash-Next at the same extent, over random index planes.
void bench_qsa_select(int tokens, int width, bench::L2FlushBuffer& flush, cudaStream_t stream,
                      const Options& o) {
    const ops::QsaGeometry g = ops::qwen3_8_flash_next_qsa_geometry();
    const int pages          = (tokens + kPage - 1) / kPage + 1;
    const std::size_t rows   = static_cast<std::size_t>(pages) * kPage;
    DeviceBuffer records    = bench::make_bf16(rows * ops::qsa_index_record_words(g.index_dim), 31),
                 block_keys = bench::make_bf16(rows * ops::qsa_block_key_words(g.index_dim), 32);
    std::vector<int> table(static_cast<std::size_t>(pages));
    std::iota(table.begin(), table.end(), 0);
    DeviceBuffer tables = i32(table), rows_buf = i32({0});
    ops::QsaIndexPlanes index{};
    index.records =
        Tensor(records.p, DType::BF16, {ops::qsa_index_record_words(g.index_dim), kPage, 1, pages});
    index.block_keys =
        Tensor(block_keys.p, DType::BF16, {ops::qsa_block_key_words(g.index_dim), kPage, 1, pages});
    index.block_tables = Tensor(tables.p, DType::I32, {pages, 1});
    std::vector<int> positions(static_cast<std::size_t>(width));
    std::iota(positions.begin(), positions.end(), tokens - width);
    DeviceBuffer q    = bench::make_bf16(static_cast<std::size_t>(width) * 512, 33, -2.0F, 2.0F),
                 norm = bench::make_bf16(128, 34), pos = i32(positions), rope = i32(positions),
                 sel(static_cast<std::size_t>(width) * g.max_selected() * 4),
                 cnt(static_cast<std::size_t>(width) * 4);
    WorkspaceArena arena(
        ops::qsa_select_workspace_bytes(g, static_cast<std::uint32_t>(tokens), width, 1));
    Tensor selected(sel.p, DType::I32, {g.max_selected(), width, 1}),
        counts(cnt.p, DType::I32, {width, 1});
    const auto body = [&](cudaStream_t s) {
        ops::qsa_select(Tensor(q.p, DType::BF16, {512, width, 1}),
                        Tensor(rope.p, DType::I32, {width, 1}),
                        Tensor(pos.p, DType::I32, {width, 1}), Tensor{},
                        Tensor(rows_buf.p, DType::I32, {1}), Tensor(norm.p, DType::BF16, {128}),
                        index, g, static_cast<std::uint32_t>(tokens), arena, selected, counts, s);
    };
    report("qsa_select", tokens, width, time_graph(body, flush, stream, o));
}

// dsa_attention (FP8 G128) and qsa_attention (Int8Group64, 16 heads on one KV head) over the same
// selections of 2048 keys.
void bench_attention(int tokens, int width, bool reference, bench::L2FlushBuffer& flush,
                     cudaStream_t stream, const Options& o) {
    Layer layer(tokens);
    const std::vector<int> picks = selection(width, tokens, 2048, 41);
    DeviceBuffer sel             = i32(picks),
                 cnt             = i32(std::vector<int>(static_cast<std::size_t>(width), 2048)),
                 q = bench::make_bf16(static_cast<std::size_t>(width) * 16 * 256, 42, -1.0F, 1.0F),
                 out(static_cast<std::size_t>(width) * 16 * 256 * 2);
    const Tensor qt(q.p, DType::BF16, {256, 16, width, 1}), st(sel.p, DType::I32, {2048, width, 1}),
        ct(cnt.p, DType::I32, {width, 1});
    Tensor ot(out.p, DType::BF16, {256, 16, width, 1});
    {
        WorkspaceArena arena(ops::dsa_attention_workspace_bytes(16, width, 2048));
        const auto body = [&](cudaStream_t s) {
            ops::dsa_attention(qt, st, ct, layer.table_rows(), layer.view, 1.0F / 16.0F, arena, ot,
                               s);
        };
        report("dsa_attention", tokens, width, time_graph(body, flush, stream, o));
    }
    if (!reference) { return; }
    const PagedKVStorageLayout lay = paged_kv_storage_layout(KvCacheStorage::Int8Group64, 256);
    const std::size_t rows         = static_cast<std::size_t>(layer.pages) * kPage;
    DeviceBuffer kc                = bench::make_zeros(rows * lay.key.data_leading_extent),
                 vc                = bench::make_zeros(rows * lay.value.data_leading_extent);
    CUDA_CHECK(bench::fixture::fill_bytes(kc.p, kc.bytes, 51));
    CUDA_CHECK(bench::fixture::fill_bytes(vc.p, vc.bytes, 52));
    DeviceBuffer ksc(rows * lay.key.scale_leading_extent * 2),
        vsc(rows * lay.value.scale_leading_extent * 2);
    CUDA_CHECK(cudaMemset(ksc.p, 0x1F, ksc.bytes));
    CUDA_CHECK(cudaMemset(vsc.p, 0x1F, vsc.bytes));
    CUDA_CHECK(cudaDeviceSynchronize());
    PagedKVBatchLayerView kv{};
    kv.k_pages =
        Tensor(kc.p, lay.key.data_dtype, {lay.key.data_leading_extent, kPage, 1, layer.pages});
    kv.v_pages =
        Tensor(vc.p, lay.value.data_dtype, {lay.value.data_leading_extent, kPage, 1, layer.pages});
    kv.k_scale_pages =
        Tensor(ksc.p, lay.key.scale_dtype, {lay.key.scale_leading_extent, kPage, 1, layer.pages});
    kv.v_scale_pages   = Tensor(vsc.p, lay.value.scale_dtype,
                                {lay.value.scale_leading_extent, kPage, 1, layer.pages});
    kv.block_tables    = layer.view.block_tables;
    kv.head_dim        = 256;
    kv.num_kv_heads    = 1;
    kv.storage         = KvCacheStorage::Int8Group64;
    ops::QsaGeometry g = ops::qwen3_8_flash_next_qsa_geometry();
    g.query_heads      = 16;
    g.kv_heads         = 1;
    WorkspaceArena arena(ops::qsa_attention_workspace_bytes(g, width));
    const auto body = [&](cudaStream_t s) {
        ops::qsa_attention(qt, st, ct, layer.table_rows(), kv, 1.0F / 16.0F, arena, ot, s);
    };
    report("qsa_attention_int8g64", tokens, width, time_graph(body, flush, stream, o));
}

// ---------------------------------------------------------------------------------------------
// Decode chains (the budget rule): kChain calls of one Op in one CUDA Graph, consecutive kernels
// launched as programmatic dependents, each call on its own copy of the planes and inputs (so the
// planes come from DRAM, as layers do in a decode step). Reported: graph time / kChain.

constexpr int kChain = 64;

void report_chain(const char* op, int tokens, double graph_us) {
    std::printf("chain_%s,%d,%d,%.3f,%.1f\n", op, tokens, kChain, graph_us / kChain, graph_us);
    std::fflush(stdout);
}

double time_chain(const std::function<void(cudaStream_t)>& body, cudaStream_t stream,
                  const Options& o) {
    bench::TimedGraph graph;
    body(stream); // eager warm-up configures kernel attributes outside capture
    CUDA_CHECK(cudaStreamSynchronize(stream));
    graph.capture(stream, body);
    return bench::measure_graph(graph, stream, o.warmup, o.repeat).median_us;
}

void chain_append(cudaStream_t stream, const Options& o) {
    const int tokens = 4096;
    std::vector<Layer> layers;
    std::vector<DeviceBuffer> inputs;
    for (int i = 0; i < kChain; ++i) {
        layers.emplace_back(tokens, true, true, 100 + 4 * i);
        inputs.push_back(bench::make_bf16(256 + 256 + 128, 200 + i));
    }
    DeviceBuffer w = bench::make_bf16(128, 14), b = bench::make_bf16(128, 15),
                 pos = i32({tokens - 1});
    const auto body  = [&](cudaStream_t s) {
        for (int i = 0; i < kChain; ++i) {
            auto* x = static_cast<std::uint16_t*>(inputs[static_cast<std::size_t>(i)].p);
            ops::dsa_append(
                Tensor(x, DType::BF16, {256, 1, 1}), Tensor(x + 256, DType::BF16, {256, 1, 1}),
                Tensor(x + 512, DType::BF16, {128, 1, 1}), Tensor(w.p, DType::BF16, {128}),
                Tensor(b.p, DType::BF16, {128}), Tensor(pos.p, DType::I32, {1, 1}), Tensor{},
                layers[static_cast<std::size_t>(i)].table_rows(),
                layers[static_cast<std::size_t>(i)].view, s);
        }
    };
    report_chain("dsa_append", tokens, time_chain(body, stream, o));
}

void chain_select(int tokens, cudaStream_t stream, const Options& o) {
    std::vector<Layer> layers;
    std::vector<DeviceBuffer> queries;
    for (int i = 0; i < kChain; ++i) {
        layers.emplace_back(tokens, false, true, 300 + 4 * i);
        queries.push_back(bench::make_bf16(512 + 4, 400 + i, -1.0F, 1.0F));
    }
    DeviceBuffer pos = i32({tokens - 1}), sel(2048 * 4), cnt(4);
    WorkspaceArena arena(
        ops::dsa_select_workspace_bytes(static_cast<std::uint32_t>(tokens), 1, 1, 2048));
    Tensor selected(sel.p, DType::I32, {2048, 1, 1}), counts(cnt.p, DType::I32, {1, 1});
    const auto body = [&](cudaStream_t s) {
        for (int i = 0; i < kChain; ++i) {
            auto* q = static_cast<std::uint16_t*>(queries[static_cast<std::size_t>(i)].p);
            ops::dsa_select(Tensor(q, DType::BF16, {128, 4, 1, 1}),
                            Tensor(q + 512, DType::BF16, {4, 1, 1}),
                            Tensor(pos.p, DType::I32, {1, 1}), Tensor{},
                            layers[static_cast<std::size_t>(i)].table_rows(),
                            layers[static_cast<std::size_t>(i)].view, 2048,
                            static_cast<std::uint32_t>(tokens), arena, selected, counts, s);
        }
    };
    report_chain("dsa_select", tokens, time_chain(body, stream, o));
}

void chain_attention(cudaStream_t stream, const Options& o) {
    const int tokens = 4096;
    std::vector<Layer> layers;
    std::vector<DeviceBuffer> queries, outputs;
    for (int i = 0; i < kChain; ++i) {
        layers.emplace_back(tokens, true, false, 500 + 4 * i);
        queries.push_back(bench::make_bf16(16 * 256, 600 + i, -1.0F, 1.0F));
        outputs.emplace_back(16 * 256 * 2);
    }
    DeviceBuffer sel = i32(selection(1, tokens, 2048, 41)), cnt = i32({2048});
    WorkspaceArena arena(ops::dsa_attention_workspace_bytes(16, 1, 2048));
    const Tensor st(sel.p, DType::I32, {2048, 1, 1}), ct(cnt.p, DType::I32, {1, 1});
    const auto body = [&](cudaStream_t s) {
        for (int i = 0; i < kChain; ++i) {
            Tensor out(outputs[static_cast<std::size_t>(i)].p, DType::BF16, {256, 16, 1, 1});
            ops::dsa_attention(
                Tensor(queries[static_cast<std::size_t>(i)].p, DType::BF16, {256, 16, 1, 1}), st,
                ct, layers[static_cast<std::size_t>(i)].table_rows(),
                layers[static_cast<std::size_t>(i)].view, 1.0F / 16.0F, arena, out, s);
        }
    };
    report_chain("dsa_attention", 2048, time_chain(body, stream, o));
}

int run(const Options& o, const std::string& only) {
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    bench::L2FlushBuffer flush(std::size_t{256} << 20);
    std::printf("op,tokens,W,warm_us,cold_us\n");
    // Without --only: the single cold calls and the prefill ratios; the chains run with --only
    // chain.
    const auto want = [&](const char* name) {
        return only == name || (only.empty() && std::strcmp(name, "chain") != 0);
    };
    if (want("append")) { bench_append(flush, stream, o); }
    if (want("select")) {
        bench_select(131072, 1, flush, stream, o);
        bench_select(262144, 1, flush, stream, o);
    }
    if (want("attention")) { bench_attention(131072, 1, false, flush, stream, o); }
    if (want("chain")) {
        std::printf("op,tokens,calls,us_per_call,graph_us\n");
        chain_append(stream, o);
        chain_select(131072, stream, o);
        chain_select(262144, stream, o);
        chain_attention(stream, o);
    }
    if (want("prefill")) {
        bench_select(65536, 2048, flush, stream, o);
        bench_select(524288, 2048, flush, stream, o);
        bench_qsa_select(65536, 2048, flush, stream, o);
        bench_attention(65536, 2048, true, flush, stream, o);
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        Options o;
        std::string only;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) {
                o.repeat = std::atoi(argv[++i]);
            } else if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) {
                only = argv[++i];
            }
        }
        return run(o, only);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "dsa_bench: %s\n", error.what());
        return 1;
    }
}
