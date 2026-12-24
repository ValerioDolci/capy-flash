#include "core/kv_staging.h"

#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "core/settled_copy.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ninfer {
namespace {

constexpr std::uint32_t kDefaultCacheBlocks = 4096;
constexpr std::int32_t kBlocksPerPage       = kPagedKVPageSize / 4;

std::int32_t checked(std::uint64_t value) {
    if (value == 0 ||
        value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("K/V staging region extent is outside int32");
    }
    return static_cast<std::int32_t>(value);
}

std::int32_t whole_pages(std::uint64_t blocks) {
    return checked((blocks + kBlocksPerPage - 1) / kBlocksPerPage *
                   static_cast<std::uint64_t>(kBlocksPerPage));
}

} // namespace

KvStagingState KvStagingLayout::bind(DeviceSpan backing) const {
    KvStagingState state;
    state.table_row       = table_row.bind(backing);
    state.tags            = tags.bind(backing);
    state.claims          = claims.bind(backing);
    state.counters        = counters.bind(backing);
    state.row_starts      = row_starts.bind(backing);
    state.stats           = stats.bind(backing);
    state.layers          = layers;
    state.table_rows      = table_rows;
    state.cache_blocks    = cache_blocks;
    state.overflow_blocks = overflow_blocks;
    state.page_blocks     = page_blocks;
    return state;
}

KvStagingLayout plan_kv_staging(LayoutBuilder& builder, const KvStagingSpec& spec,
                                const std::function<void(std::int32_t pages)>& add_planes) {
    if (spec.layers == 0 || spec.window <= 0 || spec.column_blocks <= 0 || spec.table_rows <= 0 ||
        spec.statistics <= 0) {
        throw std::invalid_argument(
            "K/V staging region needs the layers, the decode window, the selection and the table "
            "rows");
    }
    KvStagingLayout out;
    out.layers     = checked(spec.layers);
    out.table_rows = spec.table_rows;
    const auto u64 = [](auto value) { return static_cast<std::uint64_t>(value); };
    out.overflow_blocks =
        whole_pages(u64(spec.window) * u64(spec.table_rows) * u64(spec.column_blocks));
    const std::uint64_t region = (u64(spec.region_tokens) + 3U) / 4U;
    const std::uint64_t needed =
        region > u64(out.overflow_blocks)
            ? (region - u64(out.overflow_blocks) + spec.layers - 1U) / spec.layers
            : 1U;
    out.cache_blocks          = whole_pages(std::max<std::uint64_t>(
        needed, spec.cache_blocks != 0 ? spec.cache_blocks : kDefaultCacheBlocks));
    const std::uint64_t fixed = u64(out.layers) * u64(out.cache_blocks) + u64(out.overflow_blocks);
    const std::uint64_t whole = u64(kv_pages_for_tokens(spec.page_tokens)) * u64(kBlocksPerPage);
    if (whole > fixed) { out.page_blocks = whole_pages(whole - fixed); }
    const std::int32_t pages = checked((fixed + u64(out.page_blocks)) / kBlocksPerPage);
    add_planes(pages);
    const auto add = [&](DType dtype, std::initializer_list<std::int32_t> shape,
                         const char* label) {
        return builder.add_tensor(dtype, shape, 256, label);
    };
    const std::int32_t slots = out.layers * out.cache_blocks;
    out.block_table          = add(DType::I32, {pages, 1}, "K/V staging identity table");
    out.table_row            = add(DType::I32, {out.table_rows}, "K/V staging identity rows");
    out.tags                 = add(DType::I64, {slots}, "K/V staging tags");
    out.claims               = add(DType::I64, {slots}, "K/V staging claims");
    out.counters   = add(DType::I32, {out.layers * kKvStagingCounterWords}, "K/V staging counters");
    out.row_starts = add(DType::I32, {out.layers * out.table_rows}, "K/V staging row starts");
    out.stats      = add(DType::I64, {out.layers * spec.statistics}, "K/V staging statistics");
    return out;
}

void initialize_kv_staging(const KvStagingState& state, const Tensor& block_tables) {
    std::vector<std::int32_t> identity(static_cast<std::size_t>(state.total_pages()));
    std::iota(identity.begin(), identity.end(), 0);
    copy_to_device(block_tables.data, identity.data(), identity.size() * sizeof(std::int32_t));
    CUDA_CHECK(cudaMemset(state.table_row.data, 0, state.table_row.bytes()));
    CUDA_CHECK(cudaMemset(state.tags.data, 0xFF, state.tags.bytes()));
    CUDA_CHECK(cudaMemset(state.claims.data, 0, state.claims.bytes()));
    CUDA_CHECK(cudaMemset(state.row_starts.data, 0, state.row_starts.bytes()));
    CUDA_CHECK(cudaMemset(state.stats.data, 0, state.stats.bytes()));
    std::vector<std::int32_t> counters(
        static_cast<std::size_t>(state.layers) * kKvStagingCounterWords, 0);
    for (std::size_t epoch = 0; epoch < counters.size(); epoch += kKvStagingCounterWords) {
        counters[epoch] = 1;
    }
    copy_to_device(state.counters.data, counters.data(), counters.size() * sizeof(std::int32_t));
}

} // namespace ninfer
