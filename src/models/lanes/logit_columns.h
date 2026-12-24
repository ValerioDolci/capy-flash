#pragma once

// The Host sampler (core/host_sampler.h) over the FP32 logit columns of a decode step or of a
// verification round, on one device.
//
// A row without penalties and mask draws from the columns' top candidates (ops::top_candidates_f32
// writes those of every bound column to page-locked Host memory at once); any other row, and a
// column with more candidates than there is room for, from the whole column. The token is the same
// either way.

#include "core/arena.h"
#include "core/host_sampler.h"
#include "core/tensor.h"
#include "ninfer/types.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace ninfer::models::lanes {

class LogitColumns {
public:
    // Columns of `vocab` tokens (the columns' rows past it are padding), at most `max_columns` of
    // them, in the memory of `device`, whose `stream` runs the kernel. `rule`: the family's
    // sampler; `model` names the model in the messages.
    LogitColumns(int device, cudaStream_t stream, std::int32_t vocab, std::int32_t max_columns,
                 const HostSamplerRule& rule, std::string_view model);

    // The columns [rows, C] that the next draws read. The work that writes them has completed, and
    // they do not change until the last of those draws.
    void bind(const Tensor& logits);

    // sample_host over column `column`.
    [[nodiscard]] TokenId draw(std::int32_t column, const ResolvedSamplingParameters& sampling,
                               std::span<const TokenId> generated, std::uint32_t position,
                               std::span<const std::uint32_t> allowed);

private:
    void find_candidates();

    int device_;
    cudaStream_t stream_;
    std::int32_t vocab_, max_columns_;
    HostSamplerRule rule_;
    std::string model_;
    Tensor logits_;
    bool found_ = false; // candidates_ holds the bound columns'
    PinnedHostBuffer counts_, candidates_;
    std::unique_ptr<PinnedHostBuffer> column_; // one whole column, once a draw needs it
};

} // namespace ninfer::models::lanes
