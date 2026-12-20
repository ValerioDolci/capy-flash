#include "models/vision/prefill_session.h"

#include "core/device_scope.h"
#include "core/layout.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::vision {
namespace {

// Validation (NINFER_VISION_DUMP=<directory>): each encoded item's patches as the tower received
// them (BF16 [patches, patch features]) and its merged embeddings (BF16 [merged, H]) with its
// grid, so the tower can be compared with an independent reference on the same inputs.
// Synchronizes the encoding device; off unless set.
void dump_encoded_item(const Item& item, std::span<const std::uint16_t> patches,
                       const Tensor& output, const DeviceContext& device) {
    static const char* directory = std::getenv("NINFER_VISION_DUMP");
    if (directory == nullptr || *directory == '\0') { return; }
    static std::atomic<int> sequence{0};
    const int index = sequence++;
    device.synchronize();
    std::vector<std::uint16_t> merged(static_cast<std::size_t>(output.numel()));
    CUDA_CHECK(cudaMemcpy(merged.data(), output.data, output.bytes(), cudaMemcpyDeviceToHost));
    const std::string stem = std::string(directory) + "/item" + std::to_string(index);
    const auto write       = [](const std::string& path, const void* data, std::size_t bytes) {
        if (FILE* file = std::fopen(path.c_str(), "wb")) {
            (void)std::fwrite(data, 1, bytes, file);
            (void)std::fclose(file);
        }
    };
    write(stem + ".patches.bf16", patches.data(), patches.size_bytes());
    write(stem + ".merged.bf16", merged.data(), merged.size() * sizeof(std::uint16_t));
    if (FILE* file = std::fopen((stem + ".json").c_str(), "w")) {
        std::fprintf(file,
                     "{\"grid_thw\": [%d, %d, %d], \"patches\": %zu, \"merged\": %zu, "
                     "\"hidden\": %d}\n",
                     item.grid.temporal, item.grid.height, item.grid.width, item.patch_count,
                     static_cast<std::size_t>(output.ne[1]), output.ne[0]);
        (void)std::fclose(file);
    }
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* label) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(std::string("Vision ") + label + " overflows size_t");
    }
    return a * b;
}

std::size_t checked_add(std::size_t a, std::size_t b, const char* label) {
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw std::overflow_error(std::string("Vision ") + label + " overflows size_t");
    }
    return a + b;
}

std::size_t align_up(std::size_t value, std::size_t alignment, const char* label) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        throw std::invalid_argument(std::string("Vision ") + label +
                                    " alignment must be a power of two");
    }
    return checked_add(value, alignment - 1, label) & ~(alignment - 1);
}

std::size_t output_handoff_bytes(std::int32_t output_hidden, std::size_t merged_tokens) {
    if (merged_tokens == 0 ||
        merged_tokens > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Vision output handoff extent must fit positive int32");
    }
    LayoutBuilder layout;
    (void)layout.add_tensor(DType::BF16, {output_hidden, static_cast<std::int32_t>(merged_tokens)},
                            kWorkspaceAlignment, "Vision item output handoff");
    return layout.finish(kWorkspaceAlignment, "Vision item output handoff layout");
}

// The prompt positions of an item's rows, span after span.
std::vector<std::int32_t> token_positions(const Item& item) {
    std::vector<std::int32_t> positions;
    positions.reserve(merged_tokens(item));
    for (const TokenSpan& span : item.token_spans) {
        for (std::size_t i = 0; i < span.count; ++i) {
            if (span.begin + i >
                static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
                throw std::overflow_error("Vision item token position exceeds int32");
            }
            positions.push_back(static_cast<std::int32_t>(span.begin + i));
        }
    }
    return positions;
}

} // namespace

WorkspacePlan plan_encoder_workspace(std::int32_t output_hidden, std::uint32_t max_merged_tokens,
                                     std::size_t general_capacity_bytes,
                                     std::size_t encoder_floor_bytes) {
    if (max_merged_tokens == 0 || general_capacity_bytes == 0) {
        throw std::invalid_argument("Vision workspace extents must be positive");
    }
    WorkspacePlan out;
    out.output_hidden          = output_hidden;
    out.max_merged_tokens      = max_merged_tokens;
    out.general_capacity_bytes = general_capacity_bytes;
    out.handoff_offset_bytes   = align_up(std::max(general_capacity_bytes, encoder_floor_bytes),
                                          kWorkspaceAlignment, "handoff offset");
    out.handoff_capacity_bytes = output_handoff_bytes(out.output_hidden, max_merged_tokens);
    out.capacity_bytes =
        checked_add(out.handoff_offset_bytes, out.handoff_capacity_bytes, "workspace capacity");
    return out;
}

void complete_encoder_workspace(WorkspacePlan& plan, std::size_t encode_peak_bytes) {
    plan.encode_peak_bytes = encode_peak_bytes;
    plan.capacity_bytes =
        std::max(encode_peak_bytes, checked_add(plan.handoff_offset_bytes,
                                                plan.handoff_capacity_bytes, "workspace capacity"));
}

void reserve_multi_item_handoff(WorkspacePlan& plan, std::uint32_t tokens) {
    if (plan.encode_peak_bytes == 0) {
        throw std::logic_error("Vision multi-item handoff needs a completed encoder plan");
    }
    if (plan.general_capacity_bytes == 0 || tokens < plan.max_merged_tokens) {
        throw std::invalid_argument("Vision multi-item handoff is smaller than one item");
    }
    plan.handoff_tokens       = tokens;
    plan.handoff_offset_bytes = align_up(std::max(plan.handoff_offset_bytes, plan.encode_peak_bytes),
                                         kWorkspaceAlignment, "multi-item handoff offset");
    plan.handoff_capacity_bytes = output_handoff_bytes(plan.output_hidden, tokens);
    plan.capacity_bytes = checked_add(plan.handoff_offset_bytes, plan.handoff_capacity_bytes,
                                      "workspace capacity");
}

WorkspacePlan plan_receiver_workspace(const WorkspacePlan& encoder) {
    if (encoder.general_capacity_bytes == 0 || encoder.handoff_capacity_bytes == 0) {
        throw std::invalid_argument("Vision receiver needs a complete encode workspace plan");
    }
    WorkspacePlan out     = encoder;
    out.encode_peak_bytes = 0;
    out.handoff_offset_bytes =
        align_up(encoder.general_capacity_bytes, kWorkspaceAlignment, "receiver handoff offset");
    out.capacity_bytes = checked_add(out.handoff_offset_bytes, out.handoff_capacity_bytes,
                                     "receiver workspace capacity");
    return out;
}

Tensor bind_handoff(DeviceSpan workspace, const WorkspacePlan& plan, std::size_t merged_tokens,
                    std::size_t token_offset) {
    const std::size_t limit = plan.handoff_tokens != 0 ? plan.handoff_tokens : plan.max_merged_tokens;
    if (workspace.data == nullptr || workspace.bytes < plan.capacity_bytes || merged_tokens == 0 ||
        token_offset > limit || merged_tokens > limit - token_offset) {
        throw std::invalid_argument("Vision output binding exceeds its workspace plan");
    }
    const std::size_t token_bytes = static_cast<std::size_t>(plan.output_hidden) * 2U;
    const std::size_t offset      = checked_mul(token_offset, token_bytes, "handoff offset");
    const std::size_t bytes = checked_mul(merged_tokens, token_bytes, "handoff binding");
    if (offset + bytes > plan.handoff_capacity_bytes) {
        throw std::logic_error("Vision output binding exceeds its handoff region");
    }
    TensorRegion region;
    region.region = LayoutRegion{plan.handoff_offset_bytes + offset, bytes, 2};
    region.dtype  = DType::BF16;
    region.shape  = {plan.output_hidden, static_cast<std::int32_t>(merged_tokens), 1, 1};
    return region.bind(workspace);
}

PrefillSession::PrefillSession(std::span<const Rank> ranks, int vision_rank,
                               const std::vector<Item>& items,
                               std::vector<std::shared_ptr<const Payload>>& payloads,
                               std::size_t prompt_tokens, std::vector<UseSpan> uses,
                               std::size_t patch_features, EncodeItem encode,
                               std::size_t& handoff_peak_bytes)
    : tensor_parallel_(ranks.size() == 2), vision_rank_(vision_rank), items_(items),
      payloads_(payloads), prompt_tokens_(prompt_tokens), uses_(std::move(uses)),
      encode_(std::move(encode)), handoff_peak_bytes_(handoff_peak_bytes) {
    if (ranks.empty() || ranks.size() > ranks_.size()) {
        throw std::invalid_argument("Vision prefill rank binding is incomplete");
    }
    std::copy(ranks.begin(), ranks.end(), ranks_.begin());
    const int rank_count = static_cast<int>(ranks.size());
    if (vision_rank_ < 0 || vision_rank_ >= rank_count) {
        throw std::invalid_argument("Vision prefill names no encoding rank");
    }
    for (int rank = 0; rank < rank_count; ++rank) {
        const Rank& binding = ranks_[static_cast<std::size_t>(rank)];
        if (binding.device == nullptr || binding.plan == nullptr) {
            throw std::invalid_argument("Vision prefill rank binding is incomplete");
        }
    }
    if (!encode_) { throw std::invalid_argument("Vision prefill has no item encoder"); }
    if (uses_.empty()) {
        throw std::invalid_argument("Vision prefill plan has no suffix item spans");
    }
    std::size_t max_merged     = 0;
    std::uint32_t previous_end = 0;
    std::optional<std::uint32_t> previous_item;
    positions_.reserve(uses_.size());
    for (const UseSpan& use : uses_) {
        if (use.begin >= use.end || use.begin < previous_end || use.end > prompt_tokens_) {
            throw std::invalid_argument("Vision suffix item spans are invalid or unordered");
        }
        if (use.item >= items_.size() || use.item >= payloads_.size() ||
            (previous_item && use.item <= *previous_item)) {
            throw std::invalid_argument("Vision suffix item indices are invalid or unordered");
        }
        // The span starts at the item's first row, or one token before it for a shifted consumer.
        std::vector<std::int32_t> positions = token_positions(items_[use.item]);
        if (positions.empty() || use.end != static_cast<std::uint32_t>(positions.back()) + 1U ||
            (use.begin != static_cast<std::uint32_t>(positions.front()) &&
             use.begin + 1U != static_cast<std::uint32_t>(positions.front()))) {
            throw std::invalid_argument("Vision suffix plan does not describe the prepared item");
        }
        max_merged = std::max(max_merged, positions.size());
        positions_.push_back(std::move(positions));
        previous_end  = use.end;
        previous_item = use.item;
    }
    for (int rank = 0; rank < rank_count; ++rank) {
        const Rank& binding = ranks_[static_cast<std::size_t>(rank)];
        if (binding.workspace.data == nullptr ||
            binding.workspace.bytes < binding.plan->capacity_bytes ||
            max_merged > binding.plan->max_merged_tokens) {
            throw std::invalid_argument("Vision prefill workspace plan is invalid");
        }
    }
    if (tensor_parallel_) {
        // The copy moves one item output from the encoding rank's handoff into the other's.
        const WorkspacePlan& first  = *ranks_[0].plan;
        const WorkspacePlan& second = *ranks_[1].plan;
        if (ranks_[0].device == ranks_[1].device || first.output_hidden != second.output_hidden ||
            first.max_merged_tokens != second.max_merged_tokens ||
            first.handoff_capacity_bytes != second.handoff_capacity_bytes) {
            throw std::invalid_argument("tensor-parallel Vision ranks disagree on the item output");
        }
        const Rank& encoder  = ranks_[static_cast<std::size_t>(vision_rank_)];
        const Rank& receiver = ranks_[static_cast<std::size_t>(1 - vision_rank_)];
        // Each event belongs to the device of the stream that records it; creating one makes its
        // device current, which the scope restores.
        const ScopedCurrentDevice restore;
        encoded_.emplace(*encoder.device);
        copied_.emplace(*receiver.device);
    }
    for (std::size_t index = 0; index < uses_.size(); ++index) {
        const UseSpan& use = uses_[index];
        const std::size_t patch_elements =
            checked_mul(items_[use.item].patch_count, patch_features, "item patch elements");
        const auto& payload = payloads_[use.item];
        bool handoff_fits   = true;
        for (int rank = 0; rank < rank_count; ++rank) {
            const Tensor output = bind_rank_output(rank, positions_[index].size());
            handoff_fits        = handoff_fits &&
                           output.bytes() <=
                               ranks_[static_cast<std::size_t>(rank)].plan->handoff_capacity_bytes;
        }
        if (!handoff_fits || !payload || payload->patch_elements != patch_elements) {
            throw std::invalid_argument("Vision suffix item storage has an invalid shape");
        }
    }
    encoded_payloads_pending_release_.reserve(uses_.size());
    timers_.reserve(uses_.size());
}

Tensor PrefillSession::bind_rank_output(int rank, std::size_t merged_tokens) const {
    const Rank& binding = ranks_[static_cast<std::size_t>(rank)];
    return bind_handoff(binding.workspace, *binding.plan, merged_tokens);
}

void PrefillSession::encode_on_ranks(std::uint32_t item, std::span<const std::uint16_t> patches,
                                     Tensor& rank0_output, Tensor& peer_output) {
    const Rank& encoder    = ranks_[static_cast<std::size_t>(vision_rank_)];
    const Rank& receiver   = ranks_[static_cast<std::size_t>(1 - vision_rank_)];
    Tensor& encoded        = vision_rank_ == 0 ? rank0_output : peer_output;
    const Tensor& received = vision_rank_ == 0 ? peer_output : rank0_output;
    // Kernel launches, events and timers follow the current device.
    const ScopedCurrentDevice restore(encoder.device->device);
    timers_.emplace_back(*encoder.device);
    timers_.back().start();
    encode_(item, patches, encoded, encoder);
    timers_.back().record_stop();
    dump_encoded_item(items_[item], patches, encoded, *encoder.device);
    encoded_->record(encoder.device->stream);

    ScopedCurrentDevice::select(receiver.device->device);
    encoded_->wait(receiver.device->stream);
    CUDA_CHECK(::ninfer::memcpy_device_async(received.data, encoded.data, encoded.bytes(),
                                             receiver.device->stream));
    copied_->record(receiver.device->stream);

    // The next item's encode overwrites the encoding rank's handoff only after the copy read it.
    ScopedCurrentDevice::select(encoder.device->device);
    copied_->wait(encoder.device->stream);
}

void PrefillSession::enable_multi_item(std::uint32_t tokens) {
    const int rank_count = tensor_parallel_ ? 2 : 1;
    for (int rank = 0; rank < rank_count; ++rank) {
        const WorkspacePlan& plan = *ranks_[static_cast<std::size_t>(rank)].plan;
        if (tokens == 0 || plan.handoff_tokens < tokens) {
            throw std::invalid_argument("Vision multi-item chunks exceed a rank's handoff");
        }
    }
    multi_tokens_ = tokens;
}

void PrefillSession::encode_item(std::uint32_t item, Tensor& output, Tensor& peer_output) {
    const std::span<const std::uint16_t> patches = payloads_[item]->span();
    if (tensor_parallel_) {
        encode_on_ranks(item, patches, output, peer_output);
    } else {
        timers_.emplace_back(*ranks_[0].device);
        timers_.back().start();
        encode_(item, patches, output, ranks_[0]);
        timers_.back().record_stop();
        dump_encoded_item(items_[item], patches, output, *ranks_[0].device);
    }
    encoded_payloads_pending_release_.push_back(item);
}

void PrefillSession::move_rows(std::size_t from, std::size_t to, std::size_t tokens) {
    const int rank_count = tensor_parallel_ ? 2 : 1;
    const ScopedCurrentDevice restore;
    for (int rank = 0; rank < rank_count; ++rank) {
        const Rank& binding = ranks_[static_cast<std::size_t>(rank)];
        ScopedCurrentDevice::select(binding.device->device);
        const Tensor source = bind_handoff(binding.workspace, *binding.plan, tokens, from);
        const Tensor target = bind_handoff(binding.workspace, *binding.plan, tokens, to);
        if (from - to >= tokens) {
            CUDA_CHECK(::ninfer::memcpy_device_async(target.data, source.data, source.bytes(),
                                                     binding.device->stream));
            continue;
        }
        // Overlapping ranges: through the start of the general prefix, which no forward or
        // encode uses between two chunks (both run later on the same stream).
        if (source.bytes() > binding.plan->general_capacity_bytes) {
            throw std::logic_error("Vision handoff move exceeds the general workspace");
        }
        void* scratch = binding.workspace.data;
        CUDA_CHECK(::ninfer::memcpy_device_async(scratch, source.data, source.bytes(),
                                                 binding.device->stream));
        CUDA_CHECK(::ninfer::memcpy_device_async(target.data, scratch, source.bytes(),
                                                 binding.device->stream));
    }
}

Chunk PrefillSession::prepare_multi(std::uint32_t begin, std::uint32_t end) {
    while (next_use_ < uses_.size() && uses_[next_use_].end <= begin) { ++next_use_; }
    // The items whose spans start before the chunk's end, while their tokens fit the handoff.
    std::vector<std::size_t> spans;
    std::size_t tokens = 0;
    for (std::size_t i = next_use_; i < uses_.size() && uses_[i].begin < end; ++i) {
        const std::size_t count = positions_[i].size();
        if (tokens + count > multi_tokens_) {
            if (spans.empty()) { throw std::logic_error("Vision item exceeds the handoff"); }
            end = std::min(end, uses_[i].begin);
            break;
        }
        spans.push_back(i);
        tokens += count;
    }
    if (end <= begin) { throw std::logic_error("Vision chunk cap made no forward progress"); }
    if (spans.empty()) {
        return Chunk{static_cast<std::int32_t>(end - begin), std::nullopt, {}, {}, {}};
    }
    // Place them side by side from the handoff's start. Items the previous chunk placed may be
    // there already: the one it ended in, and any its caller cut away after this session placed
    // them (a lend cap, a rewrite frontier). They are a prefix of these spans in prompt order,
    // each moves down (never up) before the next item moves or encodes, so no copy or encode
    // overwrites an item still to move; their payloads are gone, so they move, not re-encode.
    std::vector<Placed> placed;
    chunk_positions_.clear();
    std::size_t offset = 0;
    for (const std::size_t i : spans) {
        const std::size_t count = positions_[i].size();
        const auto found = std::find_if(placed_.begin(), placed_.end(),
                                        [&](const Placed& p) { return p.use == i; });
        if (found != placed_.end()) {
            if (found->offset != offset) {
                if (found->offset < offset) {
                    throw std::logic_error("Vision handoff placement moves an item forward");
                }
                move_rows(found->offset, offset, count);
            }
        } else {
            Tensor output      = bind_handoff(ranks_[0].workspace, *ranks_[0].plan, count, offset);
            Tensor peer_output = tensor_parallel_
                                     ? bind_handoff(ranks_[1].workspace, *ranks_[1].plan, count, offset)
                                     : Tensor{};
            encode_item(uses_[i].item, output, peer_output);
        }
        placed.push_back(Placed{i, offset, count});
        chunk_positions_.insert(chunk_positions_.end(), positions_[i].begin(), positions_[i].end());
        offset += count;
    }
    placed_ = std::move(placed);
    const std::size_t token_bytes = static_cast<std::size_t>(ranks_[0].plan->output_hidden) * 2U;
    active_item_          = uses_[spans.back()].item;
    active_handoff_bytes_ = offset * token_bytes;
    handoff_peak_bytes_   = std::max(handoff_peak_bytes_, active_handoff_bytes_);
    Tensor all  = bind_handoff(ranks_[0].workspace, *ranks_[0].plan, offset, 0);
    Tensor peer = tensor_parallel_ ? bind_handoff(ranks_[1].workspace, *ranks_[1].plan, offset, 0)
                                   : Tensor{};
    return Chunk{static_cast<std::int32_t>(end - begin), uses_[spans.front()].item,
                 chunk_positions_, all, peer};
}

Chunk PrefillSession::prepare_chunk(std::uint32_t begin, std::uint32_t nominal_length) {
    if (nominal_length == 0 || begin >= prompt_tokens_) {
        throw std::invalid_argument("Vision chunk range is empty or outside the prompt");
    }
    const std::uint64_t nominal_end64 =
        static_cast<std::uint64_t>(begin) + static_cast<std::uint64_t>(nominal_length);
    std::uint32_t end =
        static_cast<std::uint32_t>(std::min<std::uint64_t>(nominal_end64, prompt_tokens_));
    if (multi_tokens_ != 0) { return prepare_multi(begin, end); }

    while (next_use_ < uses_.size() && uses_[next_use_].end <= begin) { ++next_use_; }
    const UseSpan* active = nullptr;
    if (next_use_ < uses_.size() && uses_[next_use_].begin < end) {
        active = &uses_[next_use_];
        if (next_use_ + 1U < uses_.size()) { end = std::min(end, uses_[next_use_ + 1U].begin); }
    }
    if (end <= begin) { throw std::logic_error("Vision chunk cap made no forward progress"); }
    if (active == nullptr) {
        return Chunk{static_cast<std::int32_t>(end - begin), std::nullopt, {}, {}, {}};
    }
    const std::vector<std::int32_t>& positions = positions_[next_use_];
    Tensor output                              = bind_rank_output(0, positions.size());
    Tensor peer_output = tensor_parallel_ ? bind_rank_output(1, positions.size()) : Tensor{};

    if (!active_item_ || *active_item_ != active->item) {
        const std::span<const std::uint16_t> patches = payloads_[active->item]->span();
        if (tensor_parallel_) {
            encode_on_ranks(active->item, patches, output, peer_output);
        } else {
            timers_.emplace_back(*ranks_[0].device);
            timers_.back().start();
            encode_(active->item, patches, output, ranks_[0]);
            timers_.back().record_stop();
            dump_encoded_item(items_[active->item], patches, output, *ranks_[0].device);
        }
        active_item_          = active->item;
        active_handoff_bytes_ = output.bytes();
        handoff_peak_bytes_   = std::max(handoff_peak_bytes_, active_handoff_bytes_);
        encoded_payloads_pending_release_.push_back(active->item);
    }
    return Chunk{static_cast<std::int32_t>(end - begin), active->item, positions, output,
                 peer_output};
}

bool PrefillSession::use_begins_at(std::uint32_t position) const noexcept {
    return std::any_of(uses_.begin(), uses_.end(),
                       [&](const UseSpan& use) { return use.begin == position; });
}

void PrefillSession::release_encoded_payloads() noexcept {
    for (const std::uint32_t item : encoded_payloads_pending_release_) {
        if (item >= payloads_.size()) { std::terminate(); }
        payloads_[item].reset();
    }
    encoded_payloads_pending_release_.clear();
}

void PrefillSession::retire_handoff() noexcept {
    active_item_.reset();
    placed_.clear();
    active_handoff_bytes_ = 0;
}

double PrefillSession::elapsed_seconds() const {
    double milliseconds = 0.0;
    for (const CudaEventTimer& timer : timers_) { milliseconds += timer.elapsed_ms(); }
    return milliseconds / 1000.0;
}

} // namespace ninfer::models::vision
