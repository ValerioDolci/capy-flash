#pragma once

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"
#include "core/transfer_work.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer {
class CudaCompletionEvent;
}

namespace ninfer::models::context {

struct DFlashLocalStateSpec {
    std::uint32_t layers   = 0;
    std::uint32_t capacity = 0;
    std::int32_t kv_heads  = 0;
    std::int32_t head_dim  = 0;
};

// Qwen4Exp PLE convolution history: per PLE layer one BF16 column of `rows` = (kernel-1) *
// dilation * channels words per slot (the `states` operand of ops::ple_dilated_conv).
struct PleStateSpec {
    std::uint32_t layers = 0;
    std::int32_t rows    = 0;
};

// Raw index records of the sequence's last `positions` positions, which its open block still needs
// (ops::QsaRecordRings): per QSA layer one BF16 [words, positions] ring per slot.
struct IndexRingStateSpec {
    std::uint32_t layers   = 0;
    std::int32_t words     = 0;
    std::int32_t positions = 0;
};

// The continuation state of one sequence: the recurrent and convolution state of its
// linear-attention layers (GDN or GDP) and the carried hidden, BF16 [hidden] of the last executed
// column; optionally a drafter's local K/V rings, the PLE convolution history and the index record
// rings.
struct StateImageSpec {
    LinearAttentionStatePoolSpec linear;
    std::int32_t hidden = 0;
    std::optional<DFlashLocalStateSpec> dflash_local;
    std::optional<PleStateSpec> ple;
    std::optional<IndexRingStateSpec> index_rings;
};

struct StateImageHostLayout {
    StateImageSpec spec;
    LayoutRegion linear_conv;
    std::size_t linear_conv_layer_bytes = 0;
    LayoutRegion linear_recurrent;
    std::size_t linear_recurrent_layer_bytes = 0;
    LayoutRegion continuation_hidden;
    std::optional<LayoutRegion> dflash_local_k;
    std::optional<LayoutRegion> dflash_local_v;
    std::size_t dflash_local_layer_bytes = 0;
    std::optional<LayoutRegion> ple;
    std::size_t ple_layer_bytes = 0;
    std::optional<LayoutRegion> index_rings; // every layer's ring, as on the device
    // At tp 2 a Host image holds rank 1's own image (its layout, its half of the linear-attention
    // heads) at peer_offset, after rank 0's; image_bytes covers both. Zero without a mirror.
    std::size_t peer_offset = 0;
    std::size_t peer_bytes  = 0;
    std::size_t image_bytes = 0;
};

struct StateImageDeviceLayout {
    LinearAttentionStatePoolLayout linear;
    TensorRegion continuation_hidden;
    std::optional<CyclicKVCacheLayout> dflash_local;
    // BF16 [rows, slots, layers]: layer l is the contiguous [rows, slots] states operand.
    std::optional<TensorRegion> ple;
    // BF16 [words, positions, layers, slots]: a slot's rings are contiguous (one copy).
    std::optional<TensorRegion> index_rings;
    StateImageHostLayout host;
};

[[nodiscard]] TransferWork state_image_transfer_work(const StateImageHostLayout& layout);
[[nodiscard]] TransferWork dflash_local_transfer_work(const StateImageHostLayout& layout);

[[nodiscard]] StateImageDeviceLayout plan_state_image_device_pool(LayoutBuilder& builder,
                                                                  const StateImageSpec& spec);

struct HostStateImageView {
    std::byte* data                    = nullptr;
    const StateImageHostLayout* layout = nullptr;
};

struct HostStateImageConstView {
    const std::byte* data              = nullptr;
    const StateImageHostLayout* layout = nullptr;
};

struct HostStateSlotHandle {
    std::uint32_t index      = 0;
    std::uint32_t generation = 0;
};

/** Fixed-capacity pinned storage for complete physical StateImage payloads; owns no cache policy.
 */
class HostStatePool {
public:
    HostStatePool(StateImageHostLayout layout, std::uint32_t capacity);

    HostStatePool(const HostStatePool&)            = delete;
    HostStatePool& operator=(const HostStatePool&) = delete;
    HostStatePool(HostStatePool&&)                 = delete;
    HostStatePool& operator=(HostStatePool&&)      = delete;

    [[nodiscard]] std::optional<HostStateSlotHandle> allocate() noexcept;
    [[nodiscard]] bool release(HostStateSlotHandle handle) noexcept;

    [[nodiscard]] HostStateImageView writable_view(HostStateSlotHandle handle);
    [[nodiscard]] HostStateImageConstView view(HostStateSlotHandle handle) const;

    [[nodiscard]] std::uint32_t capacity() const noexcept;

    [[nodiscard]] std::uint32_t occupied() const noexcept { return occupied_; }

    [[nodiscard]] const StateImageHostLayout& layout() const noexcept { return layout_; }

private:
    struct Slot {
        std::uint32_t generation = 1;
        bool occupied            = false;
    };

    [[nodiscard]] bool valid(HostStateSlotHandle handle) const noexcept;
    [[nodiscard]] std::byte* slot_data(std::uint32_t index) const noexcept;

    StateImageHostLayout layout_;
    std::optional<PinnedHostBuffer> backing_;
    std::vector<Slot> slots_;
    std::vector<std::uint32_t> free_slots_;
    std::uint32_t free_count_ = 0;
    std::uint32_t occupied_   = 0;
};

struct StateImageDeviceSlotView {
    LinearAttentionStateSlotView linear;
    Tensor continuation_hidden;
    std::optional<CyclicKVCacheSlotView> dflash_local;
};

/**
 * Caller-backed fixed storage for the continuation state of a sequence.
 *
 * Every absolute slot contains one StateImage (StateImageSpec). The pool owns neither slot roles
 * nor logical checkpoint identity.
 */
class StateImageDevicePool {
public:
    StateImageDevicePool(DeviceSpan backing, const StateImageDeviceLayout& layout);

    StateImageDevicePool(const StateImageDevicePool&)            = delete;
    StateImageDevicePool& operator=(const StateImageDevicePool&) = delete;
    StateImageDevicePool(StateImageDevicePool&&)                 = delete;
    StateImageDevicePool& operator=(StateImageDevicePool&&)      = delete;

    [[nodiscard]] std::int32_t slot_count() const noexcept { return linear_.slot_count(); }

    [[nodiscard]] StateImageDeviceSlotView slot_view(std::int32_t slot) const;
    [[nodiscard]] Tensor continuation_hidden_slot(std::int32_t slot) const;

    [[nodiscard]] LinearAttentionStatePool& linear() noexcept { return linear_; }

    [[nodiscard]] const LinearAttentionStatePool& linear() const noexcept { return linear_; }

    [[nodiscard]] Tensor& continuation_hidden_store() noexcept { return continuation_hidden_; }

    [[nodiscard]] const Tensor& continuation_hidden_store() const noexcept {
        return continuation_hidden_;
    }

    [[nodiscard]] CyclicKVCache* dflash_local() noexcept;
    [[nodiscard]] const CyclicKVCache* dflash_local() const noexcept;

    // PLE convolution states of PLE layer `layer`, BF16 [rows, slots]; requires a PLE spec.
    [[nodiscard]] Tensor ple_states(std::uint32_t layer) const;

    [[nodiscard]] std::uint32_t ple_layers() const noexcept {
        return ple_ ? static_cast<std::uint32_t>(ple_->ne[2]) : 0U;
    }

    // Index record rings of every slot, BF16 [words, positions, layers, slots]; empty without an
    // index ring spec.
    [[nodiscard]] Tensor index_rings() const noexcept {
        return index_rings_ ? *index_rings_ : Tensor{};
    }

    [[nodiscard]] const StateImageHostLayout& host_layout() const noexcept { return host_layout_; }

    // Tensor-parallel rank 1's replica of this pool. Every zero_slot/zero_all/copy_slot issued
    // here is repeated at the same slot indices on `mirror` on `stream` with `device` current, so
    // rank 1's continuation state follows rank 0's slot lifecycle. DFlash local state is mirrored
    // when the mirror has it (the split DFlash2 drafter: rank 1's rings of its own KV heads) and is
    // rank-0-only otherwise; Host transfers are rejected while a mirror is attached.
    // `stream` replays slot mutations; `transfer_stream` carries rank 1's Host copies, each
    // ordered after everything already issued on `stream` through `transfer_order`.
    void attach_mirror(StateImageDevicePool& mirror, int device, cudaStream_t stream,
                       cudaStream_t transfer_stream, CudaCompletionEvent* transfer_order);

    void zero_slot(std::int32_t slot, cudaStream_t stream = nullptr);
    void zero_all(cudaStream_t stream = nullptr);
    // The whole image; with `index_rings` false the destination keeps its own rings.
    void copy_slot(std::int32_t source, std::int32_t destination, cudaStream_t stream = nullptr,
                   bool index_rings = true);
    void copy_dflash_local(std::int32_t source, std::int32_t destination,
                           cudaStream_t stream = nullptr);
    void copy_index_rings(std::int32_t source, std::int32_t destination,
                          cudaStream_t stream = nullptr);
    void copy_to_host(std::int32_t source, HostStateImageView destination,
                      cudaStream_t stream = nullptr) const;
    void copy_from_host(HostStateImageConstView source, std::int32_t destination,
                        cudaStream_t stream = nullptr);

private:
    void validate_host_layout(const StateImageHostLayout* layout, const std::byte* data) const;
    void zero_slot_local(std::int32_t slot, cudaStream_t stream);
    void zero_all_local(cudaStream_t stream);
    void copy_slot_local(std::int32_t source, std::int32_t destination, cudaStream_t stream,
                         bool index_rings);
    void copy_index_rings_local(std::int32_t source, std::int32_t destination, cudaStream_t stream);
    [[nodiscard]] Tensor index_rings_slot(std::int32_t slot) const;
    void copy_to_host_local(std::int32_t source, std::byte* destination, cudaStream_t stream) const;
    void copy_from_host_local(const std::byte* source, std::int32_t destination,
                              cudaStream_t stream);

    LinearAttentionStatePool linear_;
    Tensor continuation_hidden_;
    std::optional<CyclicKVCache> dflash_local_;
    std::optional<Tensor> ple_;
    std::optional<Tensor> index_rings_;
    StateImageHostLayout host_layout_;
    StateImageDevicePool* mirror_               = nullptr;
    int mirror_device_                          = -1;
    cudaStream_t mirror_stream_                 = nullptr;
    cudaStream_t mirror_transfer_stream_        = nullptr;
    CudaCompletionEvent* mirror_transfer_order_ = nullptr;
};

} // namespace ninfer::models::context
