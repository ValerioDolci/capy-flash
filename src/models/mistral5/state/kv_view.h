#pragma once

// The Program's names for the DSA pools of state/decoder_state.h: one paged pool (Main or MTP) and
// one sequence's execution row of it. The forward reads the pool through the batched execution
// tables and a row selector (I32 [B]); a sequence view names that row.

#include "core/paged_kv_cache.h"
#include "models/mistral5/state/decoder_state.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::models::mistral5 {

using PagedKVCache       = DsaKvCache;
using PagedKVCacheLayout = DsaKvCacheLayout;

class PagedKVCacheView {
public:
    PagedKVCacheView() noexcept = default;

    PagedKVCacheView(const PagedKVCache& cache, std::int32_t row) noexcept
        : cache_(&cache), row_(row) {}

    [[nodiscard]] bool valid() const noexcept { return cache_ != nullptr; }

    [[nodiscard]] const PagedKVCache* cache() const noexcept { return cache_; }

    // The sequence's row of the pool's execution tables.
    [[nodiscard]] std::int32_t row() const noexcept { return row_; }

    [[nodiscard]] std::uint32_t max_context() const noexcept {
        return cache_ == nullptr ? 0 : cache_->max_context();
    }

private:
    const PagedKVCache* cache_ = nullptr;
    std::int32_t row_          = -1;
};

[[nodiscard]] inline PagedKVCacheView execution_view(const PagedKVCache& cache,
                                                     const KVExecutionRowLease& row) {
    if (!row.belongs_to(cache.execution_tables())) {
        throw std::invalid_argument("DSA KV execution row belongs to another pool");
    }
    return {cache, row.row_index()};
}

} // namespace ninfer::models::mistral5
