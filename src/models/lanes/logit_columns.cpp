#include "models/lanes/logit_columns.h"

#include "core/device.h"
#include "core/device_scope.h"
#include "ninfer/ops/top_candidates.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::lanes {
namespace {

// Candidates per column and device there is room for: the kernel finds one to a few times the
// sampler's most, more only among many equal logits.
constexpr std::int32_t kCapacity = 1024;

} // namespace

LogitColumns::LogitColumns(const Device& device, std::int32_t vocab, std::int32_t max_columns,
                           const HostSamplerRule& rule, std::string_view model,
                           const std::optional<Device>& peer)
    : vocab_(vocab), max_columns_(max_columns), rule_(rule), model_(model) {
    add_part(device);
    if (peer) { add_part(*peer); }
}

void LogitColumns::add_part(const Device& device) {
    const ScopedCurrentDevice scope(device.device);
    const auto columns = std::size_t(max_columns_);
    parts_.push_back({.at     = device,
                      .counts = std::make_unique<PinnedHostBuffer>(columns * sizeof(std::int32_t)),
                      .candidates = std::make_unique<PinnedHostBuffer>(columns * kCapacity *
                                                                       sizeof(ops::TopCandidate))});
}

void LogitColumns::bind_part(std::size_t part, const Tensor& logits, std::int32_t first) {
    if (part >= parts_.size() || logits.data == nullptr || logits.dtype != DType::FP32 ||
        !logits.is_contiguous() || logits.ne[1] < 1 || logits.ne[1] > max_columns_ ||
        first >= vocab_) {
        throw std::logic_error(model_ + " logit columns outside their planned extent");
    }
    parts_[part].logits = logits;
    parts_[part].first  = first;
    parts_[part].rows   = std::min(logits.ne[0], vocab_ - first);
}

void LogitColumns::bind(const Tensor& logits) {
    bind_part(0, logits, 0);
    if (parts_[0].rows != vocab_) {
        throw std::logic_error(model_ + " logit columns outside their planned extent");
    }
    bound_ = 1;
    found_ = false;
}

void LogitColumns::bind(const Tensor& logits, const Tensor& peer) {
    bind_part(0, logits, 0);
    bind_part(1, peer, logits.ne[0]);
    if (parts_[0].rows + parts_[1].rows != vocab_ || peer.ne[1] != logits.ne[1]) {
        throw std::logic_error(model_ + " logit columns outside their planned extent");
    }
    bound_ = 2;
    found_ = false;
}

void LogitColumns::find_candidates() {
    const std::int32_t columns = parts_[0].logits.ne[1];
    for (std::size_t p = 0; p < bound_; ++p) {
        Part& part = parts_[p];
        Tensor counts(part.counts->data(), DType::I32, {columns});
        Tensor candidates(
            part.candidates->data(), DType::U8,
            {static_cast<std::int32_t>(sizeof(ops::TopCandidate)) * kCapacity * columns});
        const ScopedCurrentDevice scope(part.at.device);
        ops::top_candidates_f32(part.logits, part.rows, rule_.max_candidates, kCapacity, counts,
                                candidates, part.at.stream);
    }
    for (std::size_t p = 0; p < bound_; ++p) {
        const ScopedCurrentDevice scope(parts_[p].at.device);
        CUDA_CHECK(cudaStreamSynchronize(parts_[p].at.stream));
    }
    found_ = true;
}

std::optional<std::vector<std::pair<TokenId, float>>>
LogitColumns::candidates_of(std::int32_t column) const {
    std::vector<std::pair<TokenId, float>> out;
    for (std::size_t p = 0; p < bound_; ++p) {
        const Part& part         = parts_[p];
        const std::int32_t count = static_cast<const std::int32_t*>(part.counts->data())[column];
        if (count < 0) { return std::nullopt; }
        const auto* first = static_cast<const ops::TopCandidate*>(part.candidates->data()) +
                            std::size_t(column) * kCapacity;
        for (std::int32_t i = 0; i < count; ++i) {
            out.emplace_back(part.first + first[i].row, first[i].value);
        }
    }
    return out;
}

TokenId LogitColumns::draw(std::int32_t column, const ResolvedSamplingParameters& sampling,
                           std::span<const TokenId> generated, std::uint32_t position,
                           std::span<const std::uint32_t> allowed) {
    if (column < 0 || column >= parts_[0].logits.ne[1]) {
        throw std::logic_error(model_ + " draw outside the bound logit columns");
    }
    if (allowed.empty() && samples_from_candidates(sampling)) {
        if (!found_) { find_candidates(); }
        if (const auto candidates = candidates_of(column)) {
            return sample_host_candidates(*candidates, sampling, position, rule_);
        }
    }
    if (!column_) {
        column_ = std::make_unique<PinnedHostBuffer>(std::size_t(vocab_) * sizeof(float));
    }
    auto* whole = static_cast<float*>(column_->data());
    for (std::size_t p = 0; p < bound_; ++p) {
        const Part& part = parts_[p];
        const ScopedCurrentDevice scope(part.at.device);
        CUDA_CHECK(cudaMemcpy(whole + part.first, part.logits.slice(1, column, 1).data,
                              std::size_t(part.rows) * sizeof(float), cudaMemcpyDeviceToHost));
    }
    return sample_host({whole, std::size_t(vocab_)}, sampling, generated, position, rule_, allowed);
}

} // namespace ninfer::models::lanes
