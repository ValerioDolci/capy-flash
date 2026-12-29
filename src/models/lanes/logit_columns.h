#pragma once

// The Host sampler (core/host_sampler.h) over the FP32 logit columns of a decode step or of a
// verification round, on one device or with their rows split over two.
//
// A row without penalties and mask draws from the columns' top candidates (ops::top_candidates_f32
// writes those of every bound column to page-locked Host memory at once); any other row, and a
// column with more candidates than there is room for, from the whole column. The token is the same
// either way, and wherever the rows are: each device finds the candidates among its own, and those
// of both hold the best of the column.

#include "core/arena.h"
#include "core/host_sampler.h"
#include "core/tensor.h"
#include "ninfer/types.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::lanes {

class LogitColumns {
public:
    // A device that holds columns, and the stream of it that runs the kernel.
    struct Device {
        int device          = 0;
        cudaStream_t stream = nullptr;
    };

    // Columns of `vocab` tokens (the columns' rows past it are padding), at most `max_columns` of
    // them, in the memory of `device`, or split over it and `peer`. `rule`: the family's sampler;
    // `model` names the model in the messages.
    LogitColumns(const Device& device, std::int32_t vocab, std::int32_t max_columns,
                 const HostSamplerRule& rule, std::string_view model,
                 const std::optional<Device>& peer = std::nullopt);

    // The columns [rows, C] that the next draws read. The work that writes them has completed, and
    // they do not change until the last of those draws.
    void bind(const Tensor& logits);
    // The same with the columns' rows split: `logits` holds the first ones, `peer` the others in
    // the peer's memory.
    void bind(const Tensor& logits, const Tensor& peer);

    // sample_host over column `column`.
    [[nodiscard]] TokenId draw(std::int32_t column, const ResolvedSamplingParameters& sampling,
                               std::span<const TokenId> generated, std::uint32_t position,
                               std::span<const std::uint32_t> allowed);

private:
    // The rows [first, first + rows) of the vocabulary on one device.
    struct Part {
        Device at;
        std::unique_ptr<PinnedHostBuffer> counts, candidates;
        Tensor logits;
        std::int32_t first = 0, rows = 0;
    };

    void add_part(const Device& device);
    void bind_part(std::size_t part, const Tensor& logits, std::int32_t first);
    void find_candidates();
    // The candidates of a column over every part; nothing when one had no room for its own.
    [[nodiscard]] std::optional<std::vector<std::pair<TokenId, float>>>
    candidates_of(std::int32_t column) const;

    std::int32_t vocab_, max_columns_;
    HostSamplerRule rule_;
    std::string model_;
    std::vector<Part> parts_;
    std::size_t bound_ = 0;                    // parts of the bound columns
    bool found_        = false;                // the parts hold the bound columns' candidates
    std::unique_ptr<PinnedHostBuffer> column_; // one whole column, once a draw needs it
};

} // namespace ninfer::models::lanes
