#pragma once

// The one or two ranks a block drafter computes on: each rank's stream, device, device state and
// workspace, and what the two exchange. The families' drafters hold one and compose their Ops over
// it (drafters/dflash2_core.h, inkling2/draft/draft.h).

#include "core/arena.h"
#include "core/device_scope.h"
#include "core/tensor.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/weight_input.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <vector>

namespace ninfer {
struct ExecutionContext;
} // namespace ninfer

namespace ninfer::models::drafters {

using LinearParameters = ops::SingleProjectionWeight;

// One value per rank; the second is empty at width 1.
template <class T>
using PerRank = std::array<T, 2>;

[[nodiscard]] constexpr std::size_t at(int rank) { return static_cast<std::size_t>(rank); }

// The transport of the ranks' exchanges (null at width 1).
struct Collectives {
    const ExecutionContext* execution = nullptr;
    const ops::PeerEvents* events     = nullptr;
};

class Ranks {
public:
    struct Rank {
        cudaStream_t stream = nullptr;
        int device          = 0;
    };

    Ranks(PerRank<Rank> ranks, int width, Collectives collectives)
        : ranks_(ranks), width_(width), tp_(collectives) {}

    [[nodiscard]] int width() const noexcept { return width_; }

    [[nodiscard]] cudaStream_t stream(int r) const { return ranks_[at(r)].stream; }

    [[nodiscard]] WorkspaceArena& work(int r) const { return *memory_[at(r)].work; }

    // Runs `body(r)` for every rank with its device current.
    template <class Body>
    void each(Body&& body) const {
        const ScopedCurrentDevice restore;
        for (int r = 0; r < width_; ++r) {
            ScopedCurrentDevice::select(ranks_[at(r)].device);
            body(r);
        }
    }

    // A buffer of rank r's device state, BF16 or of four-byte elements (its device current).
    [[nodiscard]] Tensor buffer(int r, DType dtype, std::initializer_list<std::int32_t> shape);
    // Rank r's workspace (its device current).
    void reserve_workspace(int r, std::size_t bytes);

    // Device bytes of the buffers and of the workspace on each rank.
    [[nodiscard]] std::size_t state_bytes() const noexcept { return memory_[0].bytes; }

    [[nodiscard]] std::size_t workspace_bytes() const noexcept { return memory_[0].reserved; }

    // Empties every workspace.
    void reset() const;
    void synchronize() const;
    // Eager: `value` in each rank's I32 [1], after what its stream still reads.
    void write_word(const PerRank<Tensor>& word, std::int32_t value) const;

    // The row-parallel projection of `x` by every rank's `weight` into `out` (BF16): one Linear at
    // width 1, the ranks' partials and one all-reduce at width 2.
    void project_rows(const PerRank<Tensor>& x, PerRank<const LinearParameters*> weight,
                      PerRank<Tensor>& out) const;
    // The FP32 sum over the ranks, in place; nothing at width 1.
    void sum(PerRank<Tensor>& values) const;

private:
    struct Memory {
        std::vector<std::unique_ptr<DeviceBuffer>> buffers;
        std::unique_ptr<WorkspaceArena> work;
        std::size_t bytes = 0, reserved = 0;
    };

    PerRank<Rank> ranks_;
    int width_;
    Collectives tp_;
    PerRank<Memory> memory_;
};

} // namespace ninfer::models::drafters
