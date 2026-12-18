#pragma once

// The Mistral 5 MTP proposal head over a draft token shortlist (EngineOptions draft_shortlist).
//
// The verification head stays the full-vocabulary output head, so the greedy output does not
// depend on the drafts; only which tokens the MTP proposes does. A shortlist S (sorted, completed
// to a multiple of 8 rows by qwen3_5::execution::split_draft_shortlist) is two row blocks of the
// output head's BF16 weights:
//   * first: rows [0, P) of rank 0's output head, a view (no copy), where [0, P) is the longest ID
//     prefix in S (Tekken IDs are 1000 + BPE rank, so the low IDs are the frequent tokens);
//   * second: the other IDs of S ascending, their head rows copied byte-exact at construction, on
//     rank 1 at tp 2 (each rank scores one block) and on rank 0 at tp 1.
// One proposal (TextContext::propose): FP32 logits of both blocks with ops::head_f32 (a row's
// logit is the full head's), the greedy row over them, the row's log-probability on request,
// then row -> token ID through `token_ids`. A token outside S is never proposed.

#include "core/arena.h"
#include "core/device.h"
#include "core/weight.h"

#include <cstdint>
#include <memory>

namespace ninfer::models::mistral5::execution {

struct DraftShortlistHead {
    Weight first;  // rank 0: a view of its output-head rows [0, first_rows)
    Weight second; // rank 1 at tp 2, rank 0 at tp 1: the gathered rows (second_rows 0: none)
    std::int32_t first_rows       = 0;
    std::int32_t second_rows      = 0;
    const std::int32_t* token_ids = nullptr; // rank 0, device I32 [rows()]: row -> token ID

    [[nodiscard]] std::int32_t rows() const noexcept { return first_rows + second_rows; }
};

class DraftShortlist {
public:
    // Reads the shortlist file `path` (token IDs, '#' comment lines; `keep` > 0 keeps the first
    // `keep` IDs) and builds the head over rank 0's output head `head0` on `rank0` and, at tp 2,
    // rank 1's `head1` (the vocabulary's upper rows) on `rank1`. Both heads BF16 [rows, K].
    DraftShortlist(const char* path, std::uint32_t keep, std::int32_t vocabulary,
                   const Weight& head0, DeviceContext& rank0, const Weight* head1 = nullptr,
                   DeviceContext* rank1 = nullptr);

    [[nodiscard]] const DraftShortlistHead& head() const noexcept { return head_; }

    // Device bytes the shortlist adds on rank 0 and on the gathered rows' device.
    [[nodiscard]] std::size_t ids_bytes() const noexcept { return ids_.bytes; }

    [[nodiscard]] std::size_t rows_bytes() const noexcept { return rows_.bytes; }

private:
    DeviceBuffer ids_;
    DeviceBuffer rows_;
    DraftShortlistHead head_;
};

} // namespace ninfer::models::mistral5::execution
