#include "models/lanes/logit_columns.h"

#include "core/device.h"
#include "core/device_scope.h"
#include "ninfer/ops/top_candidates.h"

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::lanes {
namespace {

// Candidates per column there is room for: the kernel finds one to a few times the sampler's most,
// more only among many equal logits.
constexpr std::int32_t kCapacity = 1024;

} // namespace

LogitColumns::LogitColumns(int device, cudaStream_t stream, std::int32_t vocab,
                           std::int32_t max_columns, const HostSamplerRule& rule,
                           std::string_view model)
    : device_(device), stream_(stream), vocab_(vocab), max_columns_(max_columns), rule_(rule),
      model_(model), counts_(std::size_t(max_columns) * sizeof(std::int32_t)),
      candidates_(std::size_t(max_columns) * kCapacity * sizeof(ops::TopCandidate)) {}

void LogitColumns::bind(const Tensor& logits) {
    if (logits.data == nullptr || logits.dtype != DType::FP32 || !logits.is_contiguous() ||
        logits.ne[0] < vocab_ || logits.ne[1] < 1 || logits.ne[1] > max_columns_) {
        throw std::logic_error(model_ + " logit columns outside their planned extent");
    }
    logits_ = logits;
    found_  = false;
}

void LogitColumns::find_candidates() {
    const std::int32_t columns = logits_.ne[1];
    Tensor counts(counts_.data(), DType::I32, {columns});
    Tensor candidates(candidates_.data(), DType::U8,
                      {static_cast<std::int32_t>(sizeof(ops::TopCandidate)) * kCapacity * columns});
    const ScopedCurrentDevice scope(device_);
    ops::top_candidates_f32(logits_, vocab_, rule_.max_candidates, kCapacity, counts, candidates,
                            stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    found_ = true;
}

TokenId LogitColumns::draw(std::int32_t column, const ResolvedSamplingParameters& sampling,
                           std::span<const TokenId> generated, std::uint32_t position,
                           std::span<const std::uint32_t> allowed) {
    if (column < 0 || column >= logits_.ne[1]) {
        throw std::logic_error(model_ + " draw outside the bound logit columns");
    }
    if (allowed.empty() && samples_from_candidates(sampling)) {
        if (!found_) { find_candidates(); }
        const std::int32_t count = static_cast<const std::int32_t*>(counts_.data())[column];
        if (count >= 0) {
            const auto* first = static_cast<const ops::TopCandidate*>(candidates_.data()) +
                                std::size_t(column) * kCapacity;
            std::vector<std::pair<TokenId, float>> candidates;
            candidates.reserve(std::size_t(count));
            for (std::int32_t i = 0; i < count; ++i) {
                candidates.emplace_back(first[i].row, first[i].value);
            }
            return sample_host_candidates(candidates, sampling, position, rule_);
        }
    }
    if (!column_) {
        column_ = std::make_unique<PinnedHostBuffer>(std::size_t(vocab_) * sizeof(float));
    }
    {
        const ScopedCurrentDevice scope(device_);
        CUDA_CHECK(cudaMemcpy(column_->data(), logits_.slice(1, column, 1).data,
                              std::size_t(vocab_) * sizeof(float), cudaMemcpyDeviceToHost));
    }
    return sample_host({static_cast<const float*>(column_->data()), std::size_t(vocab_)}, sampling,
                       generated, position, rule_, allowed);
}

} // namespace ninfer::models::lanes
