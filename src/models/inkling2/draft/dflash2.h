#pragma once

// The DFlash2 block drafter of Inkling 2 over one sequence: the shared core
// (drafters/dflash2_core.h: context, layers, candidates and walk, on one or two ranks) with the
// Inkling states, embedding and output head. Mathematics: the drafter checkpoint's (SGLang
// DFlash2DraftModel with the Inkling 2 selector soft cap after the correction).
//
//   Context: the target's four states of the columns a call licensed, the pending features, written
//   by the forward through sink(). In arrears: they become context at the start of the next call.
//   Block (propose): X = [bf16(rms(embedding[anchor], embedding_norm)), the same of the mask token
//   x 7] at positions P..P+7. The unary scores of the candidates are the output head's BF16 logits
//   (the soft cap after the correction does not move an argmax) and the walk is greedy.
//
// The drafter owns its device state (rings, pending features, buffers) and its workspace; the
// caller owns the operands, the transport, the ordering with the target's forward and graphs.

#include "core/tensor.h"
#include "core/weight.h"
#include "models/drafters/dflash2_core.h"
#include "models/inkling2/draft/config.h"
#include "models/inkling2/draft/parameters.h"
#include "models/inkling2/draft/proposer.h"
#include "models/inkling2/execution/forward.h"
#include "models/inkling2/execution/parameters.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <memory>

namespace ninfer::models::inkling2::draft {

// One rank's operands: its drafter geometry (shard_dflash2_config) and Parameters, the target's
// Parameters of the same rank (token embedding, embedding norm, output head), stream and device.
struct DFlash2Rank {
    const DFlash2Config* config         = nullptr;
    const DFlash2Parameters* parameters = nullptr;
    const execution::Parameters* target = nullptr;
    cudaStream_t stream                 = nullptr;
    int device                          = 0;
};

class DFlash2Drafter final : public Proposer {
public:
    // `config` is the logical drafter config; `max_width` the widest call whose features the
    // drafter consumes (prefill blocks and verification calls).
    // `features`: every rank's pending features shared with another drafter of the same target
    // states and `max_width` (BF16 [H, max_width, 4], the DSpark drafter's sink(r, max_width)),
    // which the forward then writes once for both; empty, the drafter holds its own.
    DFlash2Drafter(const DFlash2Config& config, std::array<DFlash2Rank, 2> ranks, int width,
                   execution::ForwardCollectives collectives, std::int32_t max_width,
                   bool with_image = false, std::array<Tensor, 2> features = {});
    ~DFlash2Drafter() override;

    [[nodiscard]] std::uint32_t proposals() const noexcept override { return config_.proposals(); }

    [[nodiscard]] const execution::FeatureSink* sink(int rank, std::int32_t width) override;
    void append(std::int32_t first, std::int32_t width) override;
    void propose(const std::array<Tensor, 2>& anchor, const std::array<Tensor, 2>& frontier,
                 const std::array<Tensor, 2>& drafts, std::int32_t width,
                 std::int32_t proposals) override;
    void follow(const std::array<Tensor, 2>& frontier, std::int32_t width) override;
    void commit(const std::array<Tensor, 2>& count) override;
    // The image is every layer's ring.
    void save_image() override;
    void restore_image() override;
    void clear_pending() override;
    void catch_up(std::int32_t frontier, std::int32_t width) override;

    // Device bytes per rank of the state (with the image when `image`, with its own pending
    // features when `own_features`) and of the workspace of a drafter of rank geometry `rank`
    // (shard_dflash2_config of `config`) over `rows` output-head rows.
    [[nodiscard]] static std::size_t planned_bytes(const DFlash2Config& config,
                                                   const DFlash2Config& rank, std::int32_t rows,
                                                   std::int32_t max_width, bool image,
                                                   bool own_features = true);

    [[nodiscard]] std::size_t state_bytes() const noexcept override {
        return core_.ranks().state_bytes();
    }

    [[nodiscard]] std::size_t workspace_bytes() const noexcept override {
        return core_.ranks().workspace_bytes();
    }

private:
    void check_width(std::int32_t width) const;
    void materialize(const std::array<Tensor, 2>& frontier, std::int32_t width);

    DFlash2Config config_;
    std::array<DFlash2Rank, 2> ranks_;
    std::int32_t max_width_;
    std::array<Weight, 2> embedding_;
    drafters::DFlash2Core core_;
    // Per rank: BF16 [H, max_width, 4], the last call's states; I32 [1], how many of its columns
    // are not context yet; the walk's greedy configuration.
    std::array<Tensor, 2> pending_, count_, sampling_;
    std::array<execution::FeatureSink, 2> sink_;
};

} // namespace ninfer::models::inkling2::draft
