#include "models/vision/weight_stream.h"

#include "core/device.h"
#include "core/device_scope.h"
#include "models/vision/prefill_session.h"

#include <algorithm>

namespace ninfer::models::vision {

Weight staged_weight(const std::byte* slot, const StagedPiece& piece) {
    Weight w;
    w.payload       = slot + piece.offset;
    w.payload_bytes = piece.bytes();
    w.qtype         = QType::BF16;
    w.layout        = QuantLayout::Contiguous;
    w.ndim          = 2;
    w.n = w.shape[0] = w.padded_shape[0] = piece.n;
    w.k = w.shape[1] = w.padded_shape[1] = piece.k;
    w.qdata                              = w.payload;
    return w;
}

Tensor staged_vector(const std::byte* slot, const StagedPiece& piece) {
    return Tensor(const_cast<std::byte*>(slot + piece.offset), DType::BF16, {piece.n});
}

StagedPiece WeightStages::add(const void* source, std::int32_t n, std::int32_t k) {
    const StagedPiece piece{cursor_, n, k};
    copies_.push_back({source, piece.offset, piece.bytes()});
    cursor_ = (cursor_ + piece.bytes() + kWorkspaceAlignment - 1) / kWorkspaceAlignment *
              kWorkspaceAlignment;
    slot_bytes_ = std::max(slot_bytes_, cursor_);
    return piece;
}

void WeightStages::close() {
    ends_.push_back(copies_.size());
    cursor_ = 0;
}

WeightStream::WeightStream(int device) : device_(device) {
    const ScopedCurrentDevice guard(device_);
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&copied_[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&slot_free_[i], cudaEventDisableTiming));
    }
}

WeightStream::~WeightStream() {
    // Unchecked calls: a destructor must not throw.
    int saved = 0;
    const bool restore =
        cudaGetDevice(&saved) == cudaSuccess && cudaSetDevice(device_) == cudaSuccess;
    for (int i = 0; i < 2; ++i) {
        if (copied_[i] != nullptr) { cudaEventDestroy(copied_[i]); }
        if (slot_free_[i] != nullptr) { cudaEventDestroy(slot_free_[i]); }
    }
    if (copy_stream_ != nullptr) { cudaStreamDestroy(copy_stream_); }
    if (restore) { cudaSetDevice(saved); }
}

WeightStream::Pass::Pass(WeightStream& owner, const WeightStages& stages,
                         std::array<std::byte*, 2> slots, cudaStream_t stream)
    : owner_(owner), stages_(stages), slots_(slots), stream_(stream) {
    CUDA_CHECK(cudaEventRecord(owner_.slot_free_[0], stream_));
    CUDA_CHECK(cudaStreamWaitEvent(owner_.copy_stream_, owner_.slot_free_[0], 0));
    try {
        for (std::size_t s = 0; s < std::min<std::size_t>(2, stages_.size()); ++s) { copy(s); }
    } catch (...) {
        cudaStreamSynchronize(owner_.copy_stream_);
        throw;
    }
}

WeightStream::Pass::~Pass() {
    if (released_ != stages_.size()) { cudaStreamSynchronize(owner_.copy_stream_); }
}

void WeightStream::Pass::copy(std::size_t s) {
    const std::size_t i = s % 2;
    if (s >= 2) { CUDA_CHECK(cudaStreamWaitEvent(owner_.copy_stream_, owner_.slot_free_[i], 0)); }
    for (std::size_t c = s == 0 ? 0 : stages_.ends_[s - 1]; c < stages_.ends_[s]; ++c) {
        const WeightStages::Copy& piece = stages_.copies_[c];
        CUDA_CHECK(cudaMemcpyAsync(slots_[i] + piece.offset, piece.source, piece.bytes,
                                   cudaMemcpyHostToDevice, owner_.copy_stream_));
    }
    CUDA_CHECK(cudaEventRecord(owner_.copied_[i], owner_.copy_stream_));
}

const std::byte* WeightStream::Pass::begin(std::size_t s) {
    CUDA_CHECK(cudaStreamWaitEvent(stream_, owner_.copied_[s % 2], 0));
    return slots_[s % 2];
}

void WeightStream::Pass::end(std::size_t s) {
    CUDA_CHECK(cudaEventRecord(owner_.slot_free_[s % 2], stream_));
    ++released_;
    if (s + 2 < stages_.size()) { copy(s + 2); }
}

} // namespace ninfer::models::vision
