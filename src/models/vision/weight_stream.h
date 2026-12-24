#pragma once

// The weights of an image tower that stay in page-locked host memory and stream through two slots
// of the encode workspace, one stage at a time: a copy stream fills the next stage's slot while the
// tower's stream computes the current one, so the tower holds no VRAM between images. Shared by the
// families whose towers stream.

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::models::vision {

// A staged BF16 matrix [n, k] (row-major) or vector [n]: its offset in its stage's slot.
struct StagedPiece {
    std::size_t offset = 0;
    std::int32_t n     = 0;
    std::int32_t k     = 1;

    [[nodiscard]] std::size_t bytes() const {
        return static_cast<std::size_t>(n) * static_cast<std::size_t>(k) * 2;
    }
};

// The piece in the slot that holds its stage, as the operand of a projection or of a norm.
[[nodiscard]] Weight staged_weight(const std::byte* slot, const StagedPiece& piece);
[[nodiscard]] Tensor staged_vector(const std::byte* slot, const StagedPiece& piece);

// The stages of a tower in the order it runs them, each a list of pieces and their host sources.
class WeightStages {
public:
    // Adds a piece to the current stage: `source` its BF16 words in page-locked host memory (null
    // when the stages only size the slots).
    StagedPiece add(const void* source, std::int32_t n, std::int32_t k = 1);
    // Closes the current stage: the next piece starts the following one, at its slot's beginning.
    void close();

    [[nodiscard]] std::size_t size() const noexcept { return ends_.size(); }

    // Bytes of a slot that holds any one stage.
    [[nodiscard]] std::size_t slot_bytes() const noexcept { return slot_bytes_; }

private:
    friend class WeightStream;

    struct Copy {
        const void* source = nullptr;
        std::size_t offset = 0;
        std::size_t bytes  = 0;
    };

    std::vector<Copy> copies_;
    std::vector<std::size_t> ends_; // per stage, the end of its copies
    std::size_t cursor_     = 0;
    std::size_t slot_bytes_ = 0;
};

// The copy stream of one device and the events of its two slots. Not thread-safe; one Pass at a
// time.
class WeightStream {
public:
    explicit WeightStream(int device);
    ~WeightStream();
    WeightStream(const WeightStream&)            = delete;
    WeightStream& operator=(const WeightStream&) = delete;

    // One encode: stage s uses slot s % 2. Its copy waits until the tower has released the stage
    // two before, and the tower's stream waits for the copy in begin(). Two consecutive stages may
    // be held at once.
    class Pass {
    public:
        // Starts the copies of the first two stages, after everything already enqueued on `stream`
        // (the workspace's last user). `stages` outlives the pass.
        Pass(WeightStream& owner, const WeightStages& stages, std::array<std::byte*, 2> slots,
             cudaStream_t stream);
        // Waits for the queued copies when a stage was never released: they would still write the
        // slots, and the workspace's next user must not run before them.
        ~Pass();
        Pass(const Pass&)            = delete;
        Pass& operator=(const Pass&) = delete;

        // The slot of stage `s`; what is enqueued on the tower's stream from here on may read it.
        [[nodiscard]] const std::byte* begin(std::size_t s);
        // Releases stage `s` after the work enqueued so far and queues the copy of stage s + 2.
        void end(std::size_t s);

    private:
        void copy(std::size_t s);

        WeightStream& owner_;
        const WeightStages& stages_;
        std::array<std::byte*, 2> slots_;
        cudaStream_t stream_;
        std::size_t released_ = 0; // stages released so far
    };

private:
    int device_               = 0;
    cudaStream_t copy_stream_ = nullptr;
    cudaEvent_t copied_[2]    = {nullptr, nullptr};
    cudaEvent_t slot_free_[2] = {nullptr, nullptr};
};

} // namespace ninfer::models::vision
