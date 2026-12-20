#pragma once

// The Vision part of a prompt's prefill, shared by the families with a Vision tower: the Vision
// regions of each rank's workspace and the session that encodes each item once, when the first
// chunk that reads it runs, and hands its merged embeddings to the chunks.

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "models/vision/prefill_plan.h"
#include "models/vision/prompt_media.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::vision {

inline constexpr std::size_t kWorkspaceAlignment = 256;

// The Vision regions of one rank's workspace. On the encoding rank the encode region overlays the
// general prefix (the forward's capacity, `general_capacity_bytes`), as the encode runs alone, and
// the item-output handoff follows from `handoff_offset_bytes`: the merged embeddings [H, merged]
// of one item, kept for the chunks that read them. The other rank at tp 2 holds the general prefix
// and the handoff only (encode_peak_bytes 0).
struct WorkspacePlan {
    std::int32_t output_hidden         = 0;
    std::uint32_t max_merged_tokens    = 0;
    std::size_t general_capacity_bytes = 0;
    std::size_t encode_peak_bytes      = 0;
    std::size_t handoff_offset_bytes   = 0;
    std::size_t handoff_capacity_bytes = 0;
    std::size_t capacity_bytes         = 0;
    // A multi-item handoff (reserve_multi_item_handoff): the merged tokens it holds for the
    // items of one chunk, side by side; 0 for one item of up to max_merged_tokens.
    std::uint32_t handoff_tokens = 0;
};

// The encoding rank's plan for items of up to `max_merged_tokens` merged tokens of width
// `output_hidden`, before its encode region: the handoff starts past the general prefix and past
// `encoder_floor_bytes` (what the encoder still reads while it writes the handoff), aligned. The
// family computes its encode peak with the handoff at plan.handoff_offset_bytes and completes the
// plan with complete_encoder_workspace.
[[nodiscard]] WorkspacePlan plan_encoder_workspace(std::int32_t output_hidden,
                                                   std::uint32_t max_merged_tokens,
                                                   std::size_t general_capacity_bytes,
                                                   std::size_t encoder_floor_bytes);
void complete_encoder_workspace(WorkspacePlan& plan, std::size_t encode_peak_bytes);
// A completed encoder plan whose handoff holds `tokens` merged tokens of several items: the
// handoff moves past the encode region (an item encodes while the chunk's earlier items stay).
void reserve_multi_item_handoff(WorkspacePlan& plan, std::uint32_t tokens);
// The workspace of a tensor-parallel rank that receives the encoder's item output without
// encoding: the same general prefix and handoff extent, with the handoff right after the prefix
// and no encode region.
[[nodiscard]] WorkspacePlan plan_receiver_workspace(const WorkspacePlan& encoder);
// The handoff of `merged_tokens` merged embeddings, BF16 [output_hidden, merged_tokens], in
// `workspace` planned by `plan`.
[[nodiscard]] Tensor bind_handoff(DeviceSpan workspace, const WorkspacePlan& plan,
                                  std::size_t merged_tokens, std::size_t token_offset = 0);

// One tensor-parallel rank's part in a Vision prefill: its device, its workspace and that
// workspace's Vision plan.
struct Rank {
    DeviceContext* device = nullptr;
    DeviceSpan workspace;
    const WorkspacePlan* plan = nullptr;
};

// The family's encode of item `item` from its patch rows `patches` into `output`, the item's
// handoff in `encoder`'s workspace, on `encoder`'s stream (its device is current).
using EncodeItem = std::function<void(std::uint32_t item, std::span<const std::uint16_t> patches,
                                      Tensor& output, const Rank& encoder)>;

// The Vision part of one prefill chunk.
struct Chunk {
    std::int32_t length = 0;
    // The item the chunk reads, if any (multi-item mode: the first of them).
    std::optional<std::uint32_t> item;
    // The prompt positions of the item's rows, in the order of its merged embeddings (multi-item
    // mode: of every item the chunk reads, in prompt order; valid until the next prepare_chunk).
    std::span<const std::int32_t> token_positions;
    // The merged embeddings [H, merged] of those rows in rank 0's handoff, and at tp 2 the same
    // values in rank 1's handoff; empty otherwise.
    Tensor embeddings;
    Tensor peer_embeddings;
};

// Encodes each item of the prefill's use spans once, through the family's EncodeItem. At tp 1
// `ranks` holds rank 0 alone and the item is encoded in its handoff. At tp 2 (`ranks` holds ranks
// 0 and 1) rank `vision_rank` encodes it in its own handoff, then the other rank's stream waits
// for the encode and copies the merged embeddings into its own handoff (the driver stages the copy
// through host memory without peer access), and the encoding rank's stream waits for that copy
// before it may overwrite its handoff. Each rank's text prefill reads its own copy in stream order.
//
// `items` and `payloads` are the prompt's (one payload per item, `patch_features` values per patch
// row), `uses` the prefill's suffix_uses over a prompt of `prompt_tokens` tokens. An item's payload
// is released (release_encoded_payloads) once the chunk that encoded it has run. With
// NINFER_VISION_DUMP=<directory> each encoded item's patches and merged embeddings are written
// there (docs/capy-flash/diagnostics.md).
class PrefillSession {
public:
    PrefillSession(std::span<const Rank> ranks, int vision_rank, const std::vector<Item>& items,
                   std::vector<std::shared_ptr<const Payload>>& payloads, std::size_t prompt_tokens,
                   std::vector<UseSpan> uses, std::size_t patch_features, EncodeItem encode,
                   std::size_t& handoff_peak_bytes);

    // The chunk from `begin`, at most `nominal_length` tokens, cut before the next item's use
    // span; encodes the chunk's item when it is not the one in the handoff.
    [[nodiscard]] Chunk prepare_chunk(std::uint32_t begin, std::uint32_t nominal_length);
    // Several items per chunk (the plans' handoff_tokens on every rank): a chunk reads every item
    // whose span starts in it while their merged tokens fit `tokens`, side by side in the
    // handoff in prompt order, and Chunk::token_positions / embeddings cover all of them. An item
    // a chunk reads on from the previous one moves to the handoff's start.
    void enable_multi_item(std::uint32_t tokens);
    // Whether one of the prefill's use spans begins at prompt position `position` (a chunk that
    // ends there was cut before that span's item).
    [[nodiscard]] bool use_begins_at(std::uint32_t position) const noexcept;
    void release_encoded_payloads() noexcept;
    void retire_handoff() noexcept;
    [[nodiscard]] double elapsed_seconds() const;

    [[nodiscard]] std::size_t active_handoff_bytes() const noexcept {
        return active_handoff_bytes_;
    }

private:
    [[nodiscard]] Tensor bind_rank_output(int rank, std::size_t merged_tokens) const;
    void encode_on_ranks(std::uint32_t item, std::span<const std::uint16_t> patches,
                         Tensor& rank0_output, Tensor& peer_output);
    void encode_item(std::uint32_t item, Tensor& output, Tensor& peer_output);
    [[nodiscard]] Chunk prepare_multi(std::uint32_t begin, std::uint32_t end);
    // Moves `tokens` merged tokens of the handoff from token `from` to token `to` (< from) on
    // every rank's stream, in pieces that do not overlap.
    void move_rows(std::size_t from, std::size_t to, std::size_t tokens);

    // ranks_[0] is rank 0 (the only rank at tp 1); ranks_[1] is rank 1 at tp 2.
    std::array<Rank, 2> ranks_;
    bool tensor_parallel_ = false;
    int vision_rank_      = 0;
    const std::vector<Item>& items_;
    std::vector<std::shared_ptr<const Payload>>& payloads_;
    std::size_t prompt_tokens_ = 0;
    std::vector<UseSpan> uses_;
    // The prompt positions of each use span's item rows, indexed like uses_.
    std::vector<std::vector<std::int32_t>> positions_;
    EncodeItem encode_;
    std::size_t& handoff_peak_bytes_;
    // tp 2: `encoded_` is recorded on the encoding rank's stream after an item's encode and
    // `copied_` on the other rank's stream after its copy of the item output.
    std::optional<CudaCompletionEvent> encoded_;
    std::optional<CudaCompletionEvent> copied_;
    std::size_t next_use_ = 0;
    std::optional<std::uint32_t> active_item_;
    std::size_t active_handoff_bytes_ = 0;
    std::vector<std::uint32_t> encoded_payloads_pending_release_;
    std::vector<CudaEventTimer> timers_;
    // Multi-item mode: the handoff's token capacity (0: one item per chunk), the items in the
    // handoff (use span index, token offset, merged tokens) and the chunk's positions.
    struct Placed {
        std::size_t use     = 0;
        std::size_t offset  = 0;
        std::size_t tokens  = 0;
    };
    std::uint32_t multi_tokens_ = 0;
    std::vector<Placed> placed_;
    std::vector<std::int32_t> chunk_positions_;
};

} // namespace ninfer::models::vision
