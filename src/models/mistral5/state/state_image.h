#pragma once

#include "core/arena.h"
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

namespace ninfer::models::mistral5 {

// The continuation state of one sequence: the GDP recurrent and convolution state of every GDP
// layer (state/decoder_state.h gdp_state_spec) and the carried hidden, x_final BF16 [hidden] of
// the last executed column (the output head's input and the MTP layer's h).
struct StateImageSpec {
    LinearAttentionStatePoolSpec linear;
    std::int32_t hidden = 0;
};

struct StateImageHostLayout {
    StateImageSpec spec;
    LayoutRegion linear_conv;
    std::size_t linear_conv_layer_bytes = 0;
    LayoutRegion linear_recurrent;
    std::size_t linear_recurrent_layer_bytes = 0;
    LayoutRegion continuation_hidden;
    // At tp 2 a Host image holds rank 1's own image (its layout, its half of the GDP heads) at
    // peer_offset, after rank 0's; image_bytes covers both. Zero without a mirror.
    std::size_t peer_offset = 0;
    std::size_t peer_bytes  = 0;
    std::size_t image_bytes = 0;
};

struct StateImageDeviceLayout {
    LinearAttentionStatePoolLayout linear;
    TensorRegion continuation_hidden;
    StateImageHostLayout host;
};

[[nodiscard]] TransferWork state_image_transfer_work(const StateImageHostLayout& layout);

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
};

/**
 * Caller-backed fixed storage for Mistral 5 continuation state.
 *
 * Every absolute slot contains the GDP state and the carried hidden. The pool owns neither slot
 * roles nor logical checkpoint identity.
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

    [[nodiscard]] const StateImageHostLayout& host_layout() const noexcept { return host_layout_; }

    // Tensor-parallel rank 1's replica of this pool. Every zero_slot/zero_all/copy_slot issued
    // here is repeated at the same slot indices on `mirror` on `stream` with `device` current, so
    // rank 1's GDP/hidden continuation state follows rank 0's slot lifecycle.
    // `stream` replays slot mutations; `transfer_stream` carries rank 1's Host copies, each
    // ordered after everything already issued on `stream` through `transfer_order`.
    void attach_mirror(StateImageDevicePool& mirror, int device, cudaStream_t stream,
                       cudaStream_t transfer_stream, CudaCompletionEvent* transfer_order);

    void zero_slot(std::int32_t slot, cudaStream_t stream = nullptr);
    void zero_all(cudaStream_t stream = nullptr);
    void copy_slot(std::int32_t source, std::int32_t destination, cudaStream_t stream = nullptr);
    void copy_to_host(std::int32_t source, HostStateImageView destination,
                      cudaStream_t stream = nullptr) const;
    void copy_from_host(HostStateImageConstView source, std::int32_t destination,
                        cudaStream_t stream = nullptr);

private:
    void validate_host_layout(const StateImageHostLayout* layout, const std::byte* data) const;
    void zero_slot_local(std::int32_t slot, cudaStream_t stream);
    void zero_all_local(cudaStream_t stream);
    void copy_slot_local(std::int32_t source, std::int32_t destination, cudaStream_t stream);
    void copy_to_host_local(std::int32_t source, std::byte* destination, cudaStream_t stream) const;
    void copy_from_host_local(const std::byte* source, std::int32_t destination,
                              cudaStream_t stream);

    LinearAttentionStatePool linear_;
    Tensor continuation_hidden_;
    StateImageHostLayout host_layout_;
    StateImageDevicePool* mirror_               = nullptr;
    int mirror_device_                          = -1;
    cudaStream_t mirror_stream_                 = nullptr;
    cudaStream_t mirror_transfer_stream_        = nullptr;
    CudaCompletionEvent* mirror_transfer_order_ = nullptr;
};

} // namespace ninfer::models::mistral5
