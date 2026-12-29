// Active KV in RAM for Mistral 5 (docs/maintainer/active-kv-in-ram.md): dsa_attention over the
// device region filled by dsa_stage_selected_blocks (decode, MTP windows), dsa_stage_visible_pages
// (prefill) or dsa_stage_selected_union (a prompt chunk beyond the region) from pinned,
// device-mapped Host planes must equal dsa_attention over the same pages in device memory bit for
// bit, for both DSA profiles and both query head counts, across steps that hit, miss, collide and
// share blocks, after rewrites of uncommitted positions, a truncation, invalidation, and under
// CUDA Graph replay; batched calls of several lanes (concurrent requests, distinct table rows
// sharing the layer's slots) must keep each row's blocks apart. Selections follow dsa_select's
// contract: distinct positions in ascending order, so a 4-token block holds one to four entries.
#include "ninfer/ops/dsa_staging.h"

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "ninfer/ops/dsa.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kHeadDim = 256;
constexpr std::int32_t kPage    = kPagedKVPageSize;
constexpr std::int32_t kTopK    = 2048;

std::uint32_t lcg(std::uint32_t& state) {
    state = state * 1664525U + 1013904223U;
    return state >> 8;
}

// One plane in device memory and the same bytes in pinned, mapped Host memory.
struct TwinPlane {
    DeviceBuffer device;
    void* host           = nullptr;
    std::size_t bytes    = 0;
    std::size_t row      = 0; // bytes of one token row
    bool scale           = false;
    DType dtype          = DType::U8;
    std::int32_t leading = 0;

    TwinPlane()                            = default;
    TwinPlane(const TwinPlane&)            = delete;
    TwinPlane& operator=(const TwinPlane&) = delete;

    ~TwinPlane() {
        if (host != nullptr) { (void)cudaFreeHost(host); }
    }
};

// Bytes of a plane that decode to finite values: E4M3 codes without NaN, FP32 scales that are
// powers of two, BF16 values in [-2, 2).
void fill_row(const TwinPlane& plane, std::uint8_t* out, std::uint32_t& state) {
    if (plane.dtype == DType::FP32) {
        for (std::size_t i = 0; i < plane.row; i += 4) {
            const float s = std::ldexp(1.0F, -1 - static_cast<int>(lcg(state) % 6));
            std::memcpy(out + i, &s, 4);
        }
    } else if (plane.dtype == DType::BF16) {
        for (std::size_t i = 0; i < plane.row; i += 2) {
            const float x = -2.0F + 4.0F * static_cast<float>(lcg(state) % 65536) / 65536.0F;
            const std::uint16_t bits = f32_to_bf16(x);
            std::memcpy(out + i, &bits, 2);
        }
    } else {
        for (std::size_t i = 0; i < plane.row; ++i) {
            out[i] = static_cast<std::uint8_t>(lcg(state) & 0xF7U);
        }
    }
}

struct Pool {
    std::int32_t pages;
    std::int32_t rows;
    ops::DsaKvProfile profile;
    std::vector<int> table; // [rows][pages / rows]: logical -> physical
    DeviceBuffer d_table, d_row;
    TwinPlane k, ks, v, vs;
    ops::DsaKvLayerView device{}, host{};

    // `rows` table rows of pages / rows logical pages each; lane b of a call uses row rows - 1 - b.
    Pool(std::int32_t pages_, ops::DsaKvProfile profile_, std::int32_t rows_ = 1)
        : pages(pages_), rows(rows_), profile(profile_) {
        table.resize(static_cast<std::size_t>(pages));
        std::iota(table.begin(), table.end(), 0);
        std::shuffle(table.begin(), table.end(), std::mt19937(0x5EED + pages));
        d_table = to_device_i32(table);
        std::vector<int> lane_rows(static_cast<std::size_t>(rows));
        for (int b = 0; b < rows; ++b) { lane_rows[static_cast<std::size_t>(b)] = rows - 1 - b; }
        d_row              = to_device_i32(lane_rows);
        std::uint32_t seed = 0x51U + static_cast<std::uint32_t>(profile) * 13U;
        const auto make    = [&](TwinPlane& plane, DType dtype, std::int32_t leading,
                              Tensor& device_view, Tensor& host_view) {
            plane.dtype   = dtype;
            plane.leading = leading;
            plane.row     = static_cast<std::size_t>(leading) * dtype_size(dtype);
            plane.bytes   = plane.row * kPage * static_cast<std::size_t>(pages);
            std::vector<std::uint8_t> bytes(plane.bytes);
            for (std::size_t at = 0; at < bytes.size(); at += plane.row) {
                fill_row(plane, bytes.data() + at, seed);
            }
            plane.device = DeviceBuffer(plane.bytes);
            plane.device.copy_from_host(bytes.data(), bytes.size());
            cuda_check(cudaHostAlloc(&plane.host, plane.bytes,
                                        cudaHostAllocMapped | cudaHostAllocPortable),
                          "cudaHostAlloc");
            std::memcpy(plane.host, bytes.data(), bytes.size());
            device_view = Tensor(plane.device.p, dtype, {leading, kPage, 1, pages});
            host_view   = Tensor(plane.host, dtype, {leading, kPage, 1, pages});
        };
        if (profile == ops::DsaKvProfile::Fp8E4M3G128) {
            make(k, DType::U8, kHeadDim, device.k_codes, host.k_codes);
            make(ks, DType::FP32, 2, device.k_scales, host.k_scales);
            make(v, DType::U8, kHeadDim, device.v_codes, host.v_codes);
            make(vs, DType::FP32, 2, device.v_scales, host.v_scales);
        } else {
            make(k, DType::BF16, kHeadDim, device.k_codes, host.k_codes);
            make(v, DType::BF16, kHeadDim, device.v_codes, host.v_codes);
        }
        for (ops::DsaKvLayerView* view : {&device, &host}) {
            view->block_tables = Tensor(d_table.p, DType::I32, {pages / rows, rows});
            view->profile      = profile;
        }
    }

    Tensor row(int lanes = 1) const { return Tensor(d_row.p, DType::I32, {lanes}); }

    [[nodiscard]] int physical(int row, int t) const {
        return table[static_cast<std::size_t>(row) * static_cast<std::size_t>(pages / rows) +
                     static_cast<std::size_t>(t / kPage)];
    }

    // Rewrites the K/V rows of tokens [first, first + count) of table row `row` in both copies.
    void rewrite(int first, int count, std::uint32_t salt, int row = 0) {
        for (TwinPlane* plane : {&k, &ks, &v, &vs}) {
            if (plane->bytes == 0) { continue; }
            std::uint32_t seed = salt + static_cast<std::uint32_t>(plane->row);
            for (int t = first; t < first + count; ++t) {
                const std::size_t at =
                    (static_cast<std::size_t>(physical(row, t)) * kPage + t % kPage) * plane->row;
                auto* bytes = static_cast<std::uint8_t*>(plane->host) + at;
                fill_row(*plane, bytes, seed);
                plane->device.copy_from_host(bytes, plane->row, at);
            }
        }
    }
};

// The device region (ops::DsaStagingRegion) for `layers` DSA layers.
struct Region {
    DeviceBuffer k, ks, v, vs, table, row, tags, claims, counters, row_starts, stats;
    ops::DsaStagingRegion region;

    Region(const Pool& pool, std::int32_t layers, std::int32_t cache_blocks, std::int32_t window,
           std::int32_t page_blocks = 0) {
        region.layers            = layers;
        region.table_rows        = pool.rows;
        region.cache_blocks      = cache_blocks;
        region.overflow_blocks   = (window * pool.rows * kTopK + 15) / 16 * 16;
        region.page_blocks       = page_blocks;
        const std::int32_t pages = region.total_pages();
        const auto plane         = [&](DeviceBuffer& buffer, const Tensor& like) {
            if (like.data == nullptr) { return Tensor(); }
            buffer = DeviceBuffer(static_cast<std::size_t>(like.ne[0]) * kPage * pages *
                                          dtype_size(like.dtype));
            buffer.fill(0x7B); // stale garbage: every read slot must have been written
            return Tensor(buffer.p, like.dtype, {like.ne[0], kPage, 1, pages});
        };
        region.pages.k_codes  = plane(k, pool.host.k_codes);
        region.pages.k_scales = plane(ks, pool.host.k_scales);
        region.pages.v_codes  = plane(v, pool.host.v_codes);
        region.pages.v_scales = plane(vs, pool.host.v_scales);
        region.pages.profile  = pool.profile;
        std::vector<int> identity(static_cast<std::size_t>(pages));
        std::iota(identity.begin(), identity.end(), 0);
        table = to_device_i32(identity);
        row   = to_device_i32(std::vector<int>(static_cast<std::size_t>(pool.rows), 0));
        region.pages.block_tables = Tensor(table.p, DType::I32, {pages, 1});
        region.table_row          = Tensor(row.p, DType::I32, {pool.rows});
        const std::size_t slots   = static_cast<std::size_t>(layers) * cache_blocks;
        tags                      = DeviceBuffer(slots * 8);
        tags.fill(0xFF);
        claims = DeviceBuffer(slots * 8);
        claims.fill(0);
        constexpr int kWords = kKvStagingCounterWords;
        std::vector<int> counter_words(static_cast<std::size_t>(layers) * kWords, 0);
        for (int l = 0; l < layers; ++l) {
            counter_words[static_cast<std::size_t>(l) * kWords] = 1;
        }
        counters = to_device_i32(counter_words);
        row_starts =
            to_device_i32(std::vector<int>(static_cast<std::size_t>(layers) * pool.rows, 0));
        stats = DeviceBuffer(static_cast<std::size_t>(layers) * ops::kDsaStagingStatCount * 8);
        stats.fill(0);
        region.tags       = Tensor(tags.p, DType::I64, {static_cast<std::int32_t>(slots)});
        region.claims     = Tensor(claims.p, DType::I64, {static_cast<std::int32_t>(slots)});
        region.counters   = Tensor(counters.p, DType::I32, {layers * kWords});
        region.row_starts = Tensor(row_starts.p, DType::I32, {layers * pool.rows});
        region.stats      = Tensor(stats.p, DType::I64, {layers * ops::kDsaStagingStatCount});
    }

    // Whether region row `u` differs from source position `t` of table row `table_row`.
    bool row_differs(const Pool& pool, int t, int u, int table_row = 0) const {
        const TwinPlane* sources[]   = {&pool.k, &pool.ks, &pool.v, &pool.vs};
        const DeviceBuffer* staged[] = {&k, &ks, &v, &vs};
        for (int i = 0; i < 4; ++i) {
            if (sources[i]->bytes == 0) { continue; }
            const std::size_t row = sources[i]->row;
            const std::size_t src =
                (static_cast<std::size_t>(pool.physical(table_row, t)) * kPage + t % kPage) * row;
            const std::size_t dst = static_cast<std::size_t>(u) * row;
            std::vector<unsigned char> got(row);
            staged[i]->copy_to_host(got.data(), row, dst);
            if (std::memcmp(got.data(), static_cast<const unsigned char*>(sources[i]->host) + src,
                            row) != 0) {
                return true;
            }
        }
        return false;
    }

    // Exact oracle of dsa_stage_visible_pages: region page i < pages holds source page table[i]
    // (every plane), region page `pages` keeps its fill (not written).
    int check_pages(const Pool& pool, int pages, const std::string& label) const {
        const TwinPlane* sources[]   = {&pool.k, &pool.ks, &pool.v, &pool.vs};
        const DeviceBuffer* staged[] = {&k, &ks, &v, &vs};
        int bad                      = 0;
        for (int i = 0; i < 4; ++i) {
            if (sources[i]->bytes == 0) { continue; }
            const std::size_t page = sources[i]->row * kPage;
            std::vector<unsigned char> got(page);
            for (int g = 0; g <= pages && g < region.total_pages(); ++g) {
                staged[i]->copy_to_host(got.data(), page, page * static_cast<std::size_t>(g));
                if (g < pages) {
                    bad += std::memcmp(got.data(),
                                       static_cast<const unsigned char*>(sources[i]->host) +
                                           page * static_cast<std::size_t>(pool.table[g]),
                                       page) != 0
                               ? 1
                               : 0;
                } else {
                    bad += std::any_of(got.begin(), got.end(),
                                       [](unsigned char b) { return b != 0x7B; })
                               ? 1
                               : 0;
                }
            }
        }
        if (bad != 0) { std::cerr << label << ": " << bad << " staged pages differ\n"; }
        return bad != 0 ? 1 : 0;
    }

    std::vector<long long> totals() const {
        const auto all = from_device<long long>(stats, static_cast<std::size_t>(region.layers) *
                                                           ops::kDsaStagingStatCount);
        std::vector<long long> sum(ops::kDsaStagingStatCount, 0);
        for (int l = 0; l < region.layers; ++l) {
            for (int s = 0; s < ops::kDsaStagingStatCount; ++s) {
                sum[static_cast<std::size_t>(s)] +=
                    all[static_cast<std::size_t>(l) * ops::kDsaStagingStatCount + s];
            }
        }
        return sum;
    }
};

// dsa_select's contract for a column that sees [0, n): [0, n) when n <= top_k, else top_k
// distinct positions in ascending order. Blocks of the first `common` entries of `shared` are kept
// (overlap across columns and steps), the rest are drawn from `seed`; each chosen block gives one
// to four of its positions; the last 6 positions (the window) are always chosen.
std::vector<int> selection(int n, const std::vector<int>& shared, int common, std::uint32_t seed) {
    std::vector<int> out;
    if (n <= kTopK) {
        out.resize(static_cast<std::size_t>(n));
        std::iota(out.begin(), out.end(), 0);
        return out;
    }
    std::vector<char> taken(static_cast<std::size_t>(n), 0);
    int count       = 0;
    const auto take = [&](int t) {
        if (t >= 0 && t < n && taken[static_cast<std::size_t>(t)] == 0 && count < kTopK) {
            taken[static_cast<std::size_t>(t)] = 1;
            ++count;
        }
    };
    for (int t = std::max(0, n - 6); t < n; ++t) { take(t); }
    const auto block = [&](int b, std::uint32_t& state) {
        const std::uint32_t mask = 1U + lcg(state) % 15U; // a non-empty subset of the 4 positions
        for (int j = 0; j < 4; ++j) {
            if ((mask >> j) & 1U) { take(4 * b + j); }
        }
    };
    std::uint32_t state = seed;
    for (int i = 0; i < common && i < static_cast<int>(shared.size()); ++i) {
        std::uint32_t fixed = 0xC0FFEEU + static_cast<std::uint32_t>(shared[i]);
        block(shared[i], fixed); // the same positions of a shared block in every column
    }
    const int blocks = (n + 3) / 4;
    while (count < kTopK) {
        block(static_cast<int>(lcg(state) % static_cast<std::uint32_t>(blocks)), state);
    }
    for (int t = 0; t < n; ++t) {
        if (taken[static_cast<std::size_t>(t)] != 0) { out.push_back(t); }
    }
    return out;
}

struct Window {
    std::vector<int> positions; // W * lanes cache positions, lane-major
    std::vector<int> sel;       // [top_k, W, lanes]
    std::vector<int> cnt;       // [W, lanes]
    int lanes = 1;
};

Window window(const std::vector<int>& positions, const std::vector<int>& shared, int common,
              std::uint32_t seed) {
    Window w{
        positions, std::vector<int>(static_cast<std::size_t>(kTopK) * positions.size(), 0), {}};
    for (std::size_t c = 0; c < positions.size(); ++c) {
        const auto list =
            selection(positions[c] + 1, shared, common, seed + static_cast<std::uint32_t>(c));
        std::copy(list.begin(), list.end(), w.sel.begin() + static_cast<std::ptrdiff_t>(c) * kTopK);
        w.cnt.push_back(static_cast<int>(list.size()));
    }
    return w;
}

Window lanes_window(const std::vector<Window>& lanes) {
    Window out;
    for (const Window& w : lanes) {
        out.positions.insert(out.positions.end(), w.positions.begin(), w.positions.end());
        out.sel.insert(out.sel.end(), w.sel.begin(), w.sel.end());
        out.cnt.insert(out.cnt.end(), w.cnt.begin(), w.cnt.end());
    }
    out.lanes = static_cast<int>(lanes.size());
    return out;
}

std::vector<int> random_blocks(int m, int count, std::uint32_t seed) {
    std::vector<int> out;
    for (int i = 0; i < count; ++i) {
        out.push_back(static_cast<int>(lcg(seed) % static_cast<std::uint32_t>(m)));
    }
    return out;
}

struct Attention {
    std::int32_t query_heads;
    std::int32_t width; // every column of every lane
    std::int32_t lanes;
    DeviceBuffer q, sel, cnt, cache, rewritten, out_ref, out_act;
    std::unique_ptr<WorkspaceArena> workspace;

    Attention(const Window& w, std::int32_t heads, std::uint32_t seed)
        : query_heads(heads), width(static_cast<std::int32_t>(w.positions.size())), lanes(w.lanes) {
        std::vector<std::uint16_t> qb(static_cast<std::size_t>(kHeadDim) * query_heads * width);
        std::uint32_t state = seed;
        for (auto& x : qb) {
            x = f32_to_bf16(-1.0F + 2.0F * static_cast<float>(lcg(state) % 4096) / 4096.0F);
        }
        q         = to_device(qb);
        sel       = to_device_i32(w.sel);
        cnt       = to_device_i32(w.cnt);
        cache     = to_device_i32(w.positions);
        rewritten = DeviceBuffer(w.sel.size() * 4);
        out_ref   = DeviceBuffer(qb.size() * 2);
        out_act   = DeviceBuffer(qb.size() * 2);
        workspace = std::make_unique<WorkspaceArena>(
            ops::dsa_attention_workspace_bytes(query_heads, width, kTopK) + (1U << 20));
    }

    [[nodiscard]] std::int32_t W() const { return width / lanes; }

    Tensor tq() const { return Tensor(q.p, DType::BF16, {kHeadDim, query_heads, W(), lanes}); }

    Tensor tsel() const { return Tensor(sel.p, DType::I32, {kTopK, W(), lanes}); }

    Tensor tcnt() const { return Tensor(cnt.p, DType::I32, {W(), lanes}); }

    Tensor tcache() const { return Tensor(cache.p, DType::I32, {W(), lanes}); }

    Tensor rewritten_view() { return Tensor(rewritten.p, DType::I32, {kTopK, W(), lanes}); }

    void reference(const Pool& pool, cudaStream_t stream) {
        Tensor out(out_ref.p, DType::BF16, {kHeadDim, query_heads, W(), lanes});
        ops::dsa_attention(tq(), tsel(), tcnt(), pool.row(lanes), pool.device, 1.0F / 16.0F,
                           *workspace, out, stream);
    }

    void decode(const Pool& pool, Region& region, int layer, cudaStream_t stream) {
        Tensor rew = rewritten_view();
        // Entries past each count must stay untouched: start from -1.
        cuda_check(cudaMemsetAsync(rewritten.p, 0xFF, rewritten.bytes, stream), "memset");
        ops::dsa_stage_selected_blocks(tsel(), tcnt(), tcache(), pool.row(lanes), pool.host,
                                       region.region, layer, true, rew, stream);
        Tensor out(out_act.p, DType::BF16, {kHeadDim, query_heads, W(), lanes});
        ops::dsa_attention(tq(), rew, tcnt(), region.region.table_row.slice(0, 0, lanes),
                           region.region.pages, 1.0F / 16.0F, *workspace, out, stream);
    }

    // One lane's wide window in ranges of `step` columns, all with the window's first position
    // (the composition of execution/kv_staging.cpp).
    void decode_ranges(const Pool& pool, Region& region, int layer, std::int32_t step,
                       cudaStream_t stream) {
        cuda_check(cudaMemsetAsync(rewritten.p, 0xFF, rewritten.bytes, stream), "memset");
        Tensor rew = rewritten_view();
        Tensor out(out_act.p, DType::BF16, {kHeadDim, query_heads, width, 1});
        for (std::int32_t w0 = 0; w0 < width; w0 += step) {
            const std::int32_t n = std::min(step, width - w0);
            Tensor part          = rew.slice(1, w0, n);
            Tensor out_part      = out.slice(2, w0, n);
            ops::dsa_stage_selected_blocks(tsel().slice(1, w0, n), tcnt().slice(0, w0, n),
                                           tcache().slice(0, 0, n), pool.row(), pool.host,
                                           region.region, layer, true, part, stream);
            ops::dsa_attention(tq().slice(2, w0, n), part, tcnt().slice(0, w0, n),
                               region.region.table_row.slice(0, 0, 1), region.region.pages,
                               1.0F / 16.0F, *workspace, out_part, stream, width);
        }
    }

    void prefill(const Pool& pool, Region& region, std::uint32_t max_visible, cudaStream_t stream) {
        ops::dsa_stage_visible_pages(pool.host, tcache(), Tensor(), pool.row(), max_visible,
                                     region.region, true, stream);
        Tensor out(out_act.p, DType::BF16, {kHeadDim, query_heads, width, 1});
        ops::dsa_attention(tq(), tsel(), tcnt(), region.region.table_row.slice(0, 0, 1),
                           region.region.pages, 1.0F / 16.0F, *workspace, out, stream);
    }

    // Prompt chunk beyond the region: the union of the selections of `step` columns at a time,
    // then their attention (the composition of execution/kv_staging.cpp).
    void union_prefill(const Pool& pool, Region& region, std::uint32_t max_visible,
                       std::int32_t step, cudaStream_t stream) {
        cuda_check(cudaMemsetAsync(rewritten.p, 0xFF, rewritten.bytes, stream), "memset");
        WorkspaceArena union_work(ops::dsa_stage_selected_union_workspace_bytes(max_visible));
        Tensor out(out_act.p, DType::BF16, {kHeadDim, query_heads, width, 1});
        Tensor rew = rewritten_view();
        for (std::int32_t w0 = 0; w0 < width; w0 += step) {
            const std::int32_t n = std::min(step, width - w0);
            Tensor part          = rew.slice(1, w0, n);
            Tensor out_part      = out.slice(2, w0, n);
            ops::dsa_stage_selected_union(tsel().slice(1, w0, n), tcnt().slice(0, w0, n),
                                          pool.row(), pool.host, max_visible, region.region, true,
                                          union_work, part, stream);
            ops::dsa_attention(tq().slice(2, w0, n), part, tcnt().slice(0, w0, n),
                               region.region.table_row.slice(0, 0, 1), region.region.pages,
                               1.0F / 16.0F, *workspace, out_part, stream, width);
        }
    }

    // Exact oracle of the rewrite: every rewritten entry addresses region rows holding the source
    // rows of its selected position, entries past a count are untouched, and the low two bits are
    // the position's offset in its block.
    int check_rows(const Pool& pool, const Region& region, const Window& w,
                   const std::string& label) const {
        const auto rew    = from_device<int>(rewritten, w.sel.size());
        const auto lane_w = w.positions.size() / static_cast<std::size_t>(w.lanes);
        int bad           = 0;
        for (std::size_t c = 0; c < w.positions.size(); ++c) {
            const int row = pool.rows - 1 - static_cast<int>(c / lane_w);
            for (int j = 0; j < kTopK; ++j) {
                const std::size_t at = c * kTopK + static_cast<std::size_t>(j);
                if (j >= w.cnt[c]) {
                    bad += rew[at] != -1 ? 1 : 0;
                    continue;
                }
                const int t = w.sel[at], u = rew[at];
                if ((u & 3) != (t & 3) || u < 0 || u / kPage >= region.region.total_pages()) {
                    ++bad;
                    continue;
                }
                bad += region.row_differs(pool, t, u, row) ? 1 : 0;
            }
        }
        if (bad != 0) {
            std::cerr << label << ": " << bad << " staged rows differ from the source\n";
        }
        return bad != 0 ? 1 : 0;
    }

    int compare(const std::string& label) const {
        const std::size_t n = static_cast<std::size_t>(kHeadDim) * query_heads * width;
        return verify_exact(label.c_str(), from_device<std::uint16_t>(out_act, n),
                            from_device<std::uint16_t>(out_ref, n));
    }
};

const char* profile_name(ops::DsaKvProfile p) {
    return p == ops::DsaKvProfile::Fp8E4M3G128 ? "FP8-G128" : "BF16";
}

// Decode/MTP steps over a deep context: hits, shared blocks, collisions, uncommitted tails.
int test_decode(ops::DsaKvProfile profile, std::int32_t heads) {
    int failures             = 0;
    constexpr int kTokens    = 12000;
    constexpr int kLayers    = 3;
    constexpr int kCache     = 1024; // blocks per layer: a deep context collides
    const std::string prefix = std::string("stage selected blocks ") + profile_name(profile) +
                               " heads " + std::to_string(heads);
    Pool pool((kTokens + 64 + kPage - 1) / kPage, profile);
    Region region(pool, kLayers, kCache, 4);
    const auto shared = random_blocks((kTokens - 8) / 4, 900, 0x777U);
    int p0            = kTokens - 8;
    for (int step = 0; step < 6; ++step) {
        // MTP verify (W=4) on even steps, plain decode (W=1) on odd ones; most blocks repeat
        // across steps, the columns of a window overlap.
        std::vector<int> positions;
        const int width = step % 2 == 0 ? 4 : 1;
        for (int w = 0; w < width; ++w) { positions.push_back(p0 + w); }
        const Window w = window(positions, shared, 800, 0x100U + static_cast<std::uint32_t>(step));
        Attention a(w, heads, 0x200U + static_cast<std::uint32_t>(step));
        // A rejected speculative row is re-appended with other bytes at the same positions.
        pool.rewrite(p0, width + 2, 0x300U + static_cast<std::uint32_t>(step));
        a.reference(pool, nullptr);
        a.decode(pool, region, step % kLayers, nullptr);
        cuda_synchronize();
        failures += a.compare(prefix + " step " + std::to_string(step));
        failures += a.check_rows(pool, region, w, prefix + " step " + std::to_string(step));
        p0 += width == 4 ? 2 : 1;
    }
    const auto totals = region.totals();
    std::cout << prefix << ": hits " << totals[ops::kDsaStagingHits] << " misses "
              << totals[ops::kDsaStagingMisses] << " shared " << totals[ops::kDsaStagingShared]
              << " uncacheable " << totals[ops::kDsaStagingUncacheable] << " collisions "
              << totals[ops::kDsaStagingCollisions] << '\n';
    if (totals[ops::kDsaStagingHits] == 0 || totals[ops::kDsaStagingShared] == 0 ||
        totals[ops::kDsaStagingUncacheable] == 0 || totals[ops::kDsaStagingCollisions] == 0 ||
        totals[ops::kDsaStagingBlockCalls] != 6) {
        std::cerr << prefix << ": a cache path was not exercised\n";
        ++failures;
    }
    // A truncation inside the same binding: the first position goes back to `cut`, the rows
    // after it are rewritten, then decode moves past them again. Without the generation bump the
    // blocks in [cut, p0) cached earlier would be served stale.
    {
        const int cut = p0 - 400;
        std::vector<int> around; // the blocks just below and after the cut
        for (int b = cut / 4 - 200; b < p0 / 4 - 2; ++b) { around.push_back(b); }
        const Window warm = window({p0}, around, 400, 0x450U);
        Attention a0(warm, heads, 0x451U);
        a0.decode(pool, region, 2, nullptr); // caches them
        pool.rewrite(cut, p0 + 8 - cut, 0x460U);
        for (const int position : {cut, p0 + 4}) {
            const Window w =
                window({position}, around, 400, 0x470U + static_cast<std::uint32_t>(position));
            Attention a(w, heads, 0x480U);
            a.reference(pool, nullptr);
            a.decode(pool, region, 2, nullptr);
            cuda_synchronize();
            failures +=
                a.compare(prefix + " after truncation, position " + std::to_string(position));
            failures +=
                a.check_rows(pool, region, w,
                             prefix + " after truncation, position " + std::to_string(position));
        }
    }
    // A committed rewrite (e.g. a page copy) followed by invalidation: no stale block survives.
    {
        const Window w = window({p0}, shared, 900, 0x400U);
        pool.rewrite(0, p0 - 16, 0x500U);
        ops::dsa_staging_invalidate(region.region, nullptr);
        Attention a(w, heads, 0x401U);
        a.reference(pool, nullptr);
        a.decode(pool, region, 0, nullptr);
        cuda_synchronize();
        failures += a.compare(prefix + " after invalidation");
        failures += a.check_rows(pool, region, w, prefix + " after invalidation");
    }
    return failures;
}

// Prompt-lookup windows of one lane, 32 columns in ranges of 8 over an overflow area for 8: the
// next window starts inside the last one (its later drafts were rejected) and still finds the
// committed blocks the last one cached.
int test_ranges(ops::DsaKvProfile profile, std::int32_t heads) {
    int failures             = 0;
    constexpr int kTokens    = 12000;
    constexpr int kWidth     = 32;
    const std::string prefix = std::string("stage window ranges ") + profile_name(profile) +
                               " heads " + std::to_string(heads);
    Pool pool((kTokens + 64 + kPage - 1) / kPage, profile);
    Region region(pool, 1, 4096, 8);
    const auto shared = random_blocks((kTokens - 64) / 4, 900, 0xE00U);
    int p0            = kTokens - 32;
    long long first = 0, before = 0;
    for (int round = 0; round < 3; ++round) {
        std::vector<int> positions;
        for (int w = 0; w < kWidth; ++w) { positions.push_back(p0 + w); }
        const Window w = window(positions, shared, 800, 0xE10U + static_cast<std::uint32_t>(round));
        Attention a(w, heads, 0xE20U + static_cast<std::uint32_t>(round));
        pool.rewrite(p0, kWidth, 0xE30U + static_cast<std::uint32_t>(round));
        a.reference(pool, nullptr);
        a.decode_ranges(pool, region, 0, 8, nullptr);
        cuda_synchronize();
        // Not check_rows: the ranges share the overflow area, so only the last one's rows are left.
        failures += a.compare(prefix + " round " + std::to_string(round));
        const long long misses = region.totals()[ops::kDsaStagingMisses];
        std::cout << prefix << " round " << round << ": misses " << misses - before << '\n';
        if (round == 0) {
            first = misses;
        } else if (4 * (misses - before) > first) {
            std::cerr << prefix << ": the window forgot the blocks of the one before\n";
            ++failures;
        }
        before = misses;
        p0 += 5;
    }
    return failures;
}

// Prefill staging: a 300-column chunk over 16000 visible tokens, then a decode reusing the region;
// a short chunk (count = n <= top_k) at the start of a sequence.
int test_stage(ops::DsaKvProfile profile, std::int32_t heads) {
    int failures             = 0;
    const std::string prefix = std::string("stage visible pages ") + profile_name(profile) +
                               " heads " + std::to_string(heads);
    constexpr int kFirst = 15700, kWidth = 300, kMaxVisible = 16384;
    Pool pool(kMaxVisible / kPage, profile);
    // 2*64 + 2048 blocks for selections (8704 tokens), the rest of the context in page_blocks.
    Region region(pool, 2, 64, 1, 2048);
    std::vector<int> positions;
    for (int w = 0; w < kWidth; ++w) { positions.push_back(kFirst + w); }
    const auto shared = random_blocks(kFirst / 4, 900, 0x88U);
    const Window w    = window(positions, shared, 600, 0x600U);
    Attention a(w, heads, 0x601U);
    a.reference(pool, nullptr);
    a.prefill(pool, region, kMaxVisible, nullptr);
    cuda_synchronize();
    failures += a.compare(prefix);
    failures += region.check_pages(pool, (kFirst + kWidth - 1) / kPage + 1, prefix);
    // The staging overwrote cache slots: a following decode must not hit stale blocks.
    const Window d = window({kFirst + kWidth}, shared, 800, 0x700U);
    Attention b(d, heads, 0x701U);
    b.reference(pool, nullptr);
    b.decode(pool, region, 1, nullptr);
    cuda_synchronize();
    failures += b.compare(prefix + " then decode");
    failures += b.check_rows(pool, region, d, prefix + " then decode");
    // The first chunk of a sequence: every column sees fewer keys than top_k.
    std::vector<int> early;
    for (int w = 0; w < 100; ++w) { early.push_back(900 + w); }
    const Window e = window(early, shared, 0, 0x710U);
    Attention c(e, heads, 0x711U);
    c.reference(pool, nullptr);
    c.prefill(pool, region, 1000, nullptr);
    cuda_synchronize();
    failures += c.compare(prefix + " short context");
    const auto totals = region.totals();
    if (totals[ops::kDsaStagingPageCalls] != 2 ||
        totals[ops::kDsaStagingPages] != (kFirst + kWidth - 1) / kPage + 1 + 1000 / kPage + 1 ||
        totals[ops::kDsaStagingHits] != 0) {
        std::cerr << prefix << ": staging counters are wrong (pages "
                  << totals[ops::kDsaStagingPages] << ", hits " << totals[ops::kDsaStagingHits]
                  << ")\n";
        ++failures;
    }
    return failures;
}

// Concurrent requests: batched decode/verify calls of three lanes at different depths, whose
// table rows map the same logical blocks to different pages and share the layer's slots; a call of
// a subset of the lanes; a truncation of one lane.
int test_lanes(ops::DsaKvProfile profile, std::int32_t heads) {
    int failures          = 0;
    constexpr int kLanes  = 3;
    constexpr int kPerRow = 120; // logical pages per row (7,680 tokens)
    const std::string prefix =
        std::string("stage lanes ") + profile_name(profile) + " heads " + std::to_string(heads);
    Pool pool(kLanes * kPerRow, profile, kLanes);
    Region region(pool, 2, 1024, 4);
    int p0[kLanes] = {7000, 3100, 5300};
    // The same block numbers in every lane: a key without the row would serve another row's
    // bytes.
    const auto shared = random_blocks(3000 / 4, 900, 0x1234U);
    for (int step = 0; step < 6; ++step) {
        const int width = step % 2 == 0 ? 4 : 1;
        // Step 3 is a call of the first two lanes only (a request between turns).
        const int lanes = step == 3 ? 2 : kLanes;
        std::vector<Window> per_lane;
        for (int b = 0; b < lanes; ++b) {
            std::vector<int> positions;
            for (int w = 0; w < width; ++w) { positions.push_back(p0[b] + w); }
            per_lane.push_back(
                window(positions, shared, 800, 0xA00U + static_cast<std::uint32_t>(step * 8 + b)));
            pool.rewrite(p0[b], width + 2, 0xB00U + static_cast<std::uint32_t>(step * 8 + b),
                         kLanes - 1 - b);
        }
        const Window w = lanes_window(per_lane);
        Attention a(w, heads, 0xC00U + static_cast<std::uint32_t>(step));
        a.reference(pool, nullptr);
        a.decode(pool, region, step % 2, nullptr);
        cuda_synchronize();
        failures += a.compare(prefix + " step " + std::to_string(step));
        failures += a.check_rows(pool, region, w, prefix + " step " + std::to_string(step));
        for (int b = 0; b < lanes; ++b) { p0[b] += width == 4 ? 2 : 1; }
    }
    const auto totals = region.totals();
    std::cout << prefix << ": hits " << totals[ops::kDsaStagingHits] << " misses "
              << totals[ops::kDsaStagingMisses] << " shared " << totals[ops::kDsaStagingShared]
              << " collisions " << totals[ops::kDsaStagingCollisions] << '\n';
    if (totals[ops::kDsaStagingHits] == 0 || totals[ops::kDsaStagingCollisions] == 0) {
        std::cerr << prefix << ": a cache path was not exercised\n";
        ++failures;
    }
    // Lane 1 truncates: its first position goes back and its rows after the cut change; lanes 0
    // and 2 keep decoding in the same calls.
    {
        const int cut = p0[1] - 300;
        std::vector<int> around;
        for (int b = cut / 4 - 150; b < p0[1] / 4 - 2; ++b) { around.push_back(b); }
        std::vector<Window> warm;
        for (int b = 0; b < kLanes; ++b) {
            warm.push_back(window({p0[b]}, around, 400, 0xD00U + static_cast<std::uint32_t>(b)));
        }
        Attention a0(lanes_window(warm), heads, 0xD10U);
        a0.decode(pool, region, 0, nullptr); // caches every lane's blocks
        pool.rewrite(cut, p0[1] + 8 - cut, 0xD20U, kLanes - 2);
        p0[1] = cut;
        std::vector<Window> next;
        for (int b = 0; b < kLanes; ++b) {
            next.push_back(window({p0[b]}, around, 400, 0xD30U + static_cast<std::uint32_t>(b)));
        }
        const Window w = lanes_window(next);
        Attention a(w, heads, 0xD40U);
        a.reference(pool, nullptr);
        a.decode(pool, region, 0, nullptr);
        cuda_synchronize();
        failures += a.compare(prefix + " after one lane's truncation");
        failures += a.check_rows(pool, region, w, prefix + " after one lane's truncation");
    }
    return failures;
}

// A prompt chunk whose visible context the region cannot hold: the union of the chunk's
// selections, whole and in column ranges, against the attention over device pages.
int test_union(ops::DsaKvProfile profile, std::int32_t heads) {
    int failures             = 0;
    const std::string prefix = std::string("stage selected union ") + profile_name(profile) +
                               " heads " + std::to_string(heads);
    constexpr int kFirst = 31994, kWidth = 6, kMaxVisible = 32064;
    Pool pool(kMaxVisible / kPage, profile);
    // 1024 cache blocks and an overflow for 6 columns: the union of 6 columns fits whatever they
    // select (the op's bound), though the region could hold the visible pages too.
    Region region(pool, 1, 1024, kWidth);
    std::vector<int> positions;
    for (int w = 0; w < kWidth; ++w) { positions.push_back(kFirst + w); }
    const auto shared = random_blocks(kFirst / 4, 900, 0x9A1U);
    const Window w    = window(positions, shared, 700, 0x9B0U);
    for (const std::int32_t step : {kWidth, 2}) {
        Attention a(w, heads, 0x9C0U + static_cast<std::uint32_t>(step));
        a.reference(pool, nullptr);
        a.union_prefill(pool, region, kMaxVisible, step, nullptr);
        cuda_synchronize();
        const std::string label = prefix + " step " + std::to_string(step);
        failures += a.compare(label);
        if (step == kWidth) { failures += a.check_rows(pool, region, w, label); }
    }
    const auto totals = region.totals();
    if (totals[ops::kDsaStagingUnionCalls] != 1 + 3 || totals[ops::kDsaStagingUnionStaged] <= 512 ||
        totals[ops::kDsaStagingUnionStaged] >= 4 * (kMaxVisible / 4)) {
        std::cerr << prefix << ": union counters are wrong (calls "
                  << totals[ops::kDsaStagingUnionCalls] << ", blocks "
                  << totals[ops::kDsaStagingUnionStaged] << ")\n";
        ++failures;
    }
    return failures;
}

// The fetch + attention pair captured once and replayed over changing selections.
int test_graph() {
    int failures = 0;
    Pool pool(200, ops::DsaKvProfile::Fp8E4M3G128);
    Region region(pool, 2, 1024, 4);
    const auto shared = random_blocks(12000 / 4, 900, 0x99U);
    Window w          = window({12000, 12001, 12002, 12003}, shared, 800, 0x800U);
    Attention a(w, 16, 0x801U);
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
    a.decode(pool, region, 0, stream); // eager warm-up
    cuda_synchronize(stream);
    cudaGraph_t graph          = nullptr;
    cudaGraphExec_t executable = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    a.decode(pool, region, 1, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "instantiate");
    for (int round = 0; round < 4; ++round) {
        w = window({12000 + round, 12001 + round, 12002 + round, 12003 + round}, shared, 780,
                   0x900U + static_cast<std::uint32_t>(round));
        a.sel.copy_from_host(w.sel.data(), w.sel.size() * 4);
        a.cnt.copy_from_host(w.cnt.data(), w.cnt.size() * 4);
        a.cache.copy_from_host(w.positions.data(), w.positions.size() * 4);
        a.reference(pool, stream);
        cuda_check(cudaGraphLaunch(executable, stream), "replay");
        cuda_synchronize(stream);
        failures += a.compare("staging graph replay round " + std::to_string(round));
        failures +=
            a.check_rows(pool, region, w, "staging graph replay round " + std::to_string(round));
    }
    cuda_check(cudaGraphExecDestroy(executable), "destroy executable");
    cuda_check(cudaGraphDestroy(graph), "destroy graph");
    cuda_check(cudaStreamDestroy(stream), "destroy stream");
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        int failures = 0;
        for (const ops::DsaKvProfile profile :
             {ops::DsaKvProfile::Fp8E4M3G128, ops::DsaKvProfile::BFloat16}) {
            for (const std::int32_t heads : {16, 8}) {
                failures += test_decode(profile, heads);
                failures += test_ranges(profile, heads);
                failures += test_stage(profile, heads);
                failures += test_lanes(profile, heads);
                failures += test_union(profile, heads);
            }
        }
        failures += test_graph();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " dsa_staging\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "dsa_staging: " << error.what() << '\n';
        return 1;
    }
}
