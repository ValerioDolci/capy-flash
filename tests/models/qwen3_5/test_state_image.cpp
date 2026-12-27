#include "core/device.h"
#include "models/context/storage/state_image.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace context = ninfer::models::context;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

bool cuda_unavailable(cudaError_t error) {
    return error == cudaErrorNoDevice || error == cudaErrorInsufficientDriver;
}

struct PlannedPool {
    context::StateImageDeviceLayout layout;
    std::size_t bytes = 0;
};

// QSA record rings of 3 layers at an indexer dimension of 128: 32 records of 136 BF16 words.
constexpr context::IndexRingStateSpec kIndexRings{.layers = 3, .words = 136, .positions = 32};
constexpr std::size_t kIndexRingBytes = 3U * 136U * 32U * 2U;

PlannedPool plan_pool(bool dflash, std::int32_t slots = 4, bool dflash2 = false, bool ple = false,
                      bool rings = false) {
    context::StateImageSpec spec{
        .linear =
            {
                .layers         = 2,
                .conv_channels  = 5,
                .conv_width     = 3,
                .value_heads    = 2,
                .value_head_dim = 4,
                .key_head_dim   = 3,
                .slot_count     = slots,
                .conv_dtype     = ninfer::DType::BF16,
            },
        .hidden = 7,
    };
    if (dflash) {
        spec.dflash_local = dflash2
                                ? context::DFlashLocalStateSpec{.layers   = 5,
                                                                .capacity = 2048,
                                                                .kv_heads = 8,
                                                                .head_dim = 128}
                                : context::DFlashLocalStateSpec{
                                      .layers = 2, .capacity = 17, .kv_heads = 2, .head_dim = 4};
    }
    // Qwen4Exp PLE convolution history: (kernel-1)*dilation = 9 columns of 5 channels.
    if (ple) { spec.ple = context::PleStateSpec{.layers = 1, .rows = 45}; }
    if (rings) { spec.index_rings = kIndexRings; }
    ninfer::LayoutBuilder builder;
    context::StateImageDeviceLayout layout = context::plan_state_image_device_pool(builder, spec);
    return {.layout = std::move(layout), .bytes = builder.finish(256)};
}

void set_bytes(const ninfer::Tensor& tensor, unsigned char value) {
    CUDA_CHECK(cudaMemset(tensor.data, value, tensor.bytes()));
}

void expect_bytes(const ninfer::Tensor& tensor, unsigned char expected, std::string_view label) {
    std::vector<unsigned char> host(tensor.bytes());
    CUDA_CHECK(cudaMemcpy(host.data(), tensor.data, host.size(), cudaMemcpyDeviceToHost));
    for (const unsigned char value : host) {
        if (value != expected) {
            ++failures;
            std::cerr << "FAIL: " << label << " differs\n";
            return;
        }
    }
}

// Layer `layer`'s index record ring in `slot`.
ninfer::Tensor ring_of(const context::StateImageDevicePool& pool, std::int32_t layer,
                       std::int32_t slot) {
    return pool.index_rings().slice(3, slot, 1).slice(2, layer, 1);
}

std::int32_t ring_layers(const context::StateImageDevicePool& pool) {
    const ninfer::Tensor rings = pool.index_rings();
    return rings.data == nullptr ? 0 : rings.ne[2];
}

void fill_slot(context::StateImageDevicePool& pool, std::int32_t slot, unsigned char base) {
    for (std::uint32_t layer = 0; layer < pool.linear().layer_count(); ++layer) {
        set_bytes(pool.linear().conv_slot(layer, slot), static_cast<unsigned char>(base + layer));
        set_bytes(pool.linear().recurrent_slot(layer, slot),
                  static_cast<unsigned char>(base + 0x10 + layer));
    }
    set_bytes(pool.continuation_hidden_slot(slot), static_cast<unsigned char>(base + 0x20));
    for (std::uint32_t layer = 0; layer < pool.ple_layers(); ++layer) {
        set_bytes(pool.ple_states(layer).slice(1, slot, 1),
                  static_cast<unsigned char>(base + 0x50 + layer));
    }
    for (std::int32_t layer = 0; layer < ring_layers(pool); ++layer) {
        set_bytes(ring_of(pool, layer, slot), static_cast<unsigned char>(base + 0x60 + layer));
    }
    if (ninfer::CyclicKVCache* local = pool.dflash_local(); local != nullptr) {
        for (std::uint32_t layer = 0; layer < local->layer_count(); ++layer) {
            const auto view = local->layer_view(layer);
            set_bytes(view.k.slice(3, slot, 1), static_cast<unsigned char>(base + 0x30 + layer));
            set_bytes(view.v.slice(3, slot, 1), static_cast<unsigned char>(base + 0x40 + layer));
        }
    }
    // The fills run on the default stream, which the pool's copies on the context's non-blocking
    // streams do not wait for.
    CUDA_CHECK(cudaDeviceSynchronize());
}

void expect_slot_without_rings(context::StateImageDevicePool& pool, std::int32_t slot,
                               unsigned char base, std::string_view label) {
    for (std::uint32_t layer = 0; layer < pool.linear().layer_count(); ++layer) {
        expect_bytes(pool.linear().conv_slot(layer, slot), static_cast<unsigned char>(base + layer),
                     label);
        expect_bytes(pool.linear().recurrent_slot(layer, slot),
                     static_cast<unsigned char>(base + 0x10 + layer), label);
    }
    expect_bytes(pool.continuation_hidden_slot(slot), static_cast<unsigned char>(base + 0x20),
                 label);
    for (std::uint32_t layer = 0; layer < pool.ple_layers(); ++layer) {
        expect_bytes(pool.ple_states(layer).slice(1, slot, 1),
                     static_cast<unsigned char>(base + 0x50 + layer), label);
    }
    if (ninfer::CyclicKVCache* local = pool.dflash_local(); local != nullptr) {
        for (std::uint32_t layer = 0; layer < local->layer_count(); ++layer) {
            const auto view = local->layer_view(layer);
            expect_bytes(view.k.slice(3, slot, 1), static_cast<unsigned char>(base + 0x30 + layer),
                         label);
            expect_bytes(view.v.slice(3, slot, 1), static_cast<unsigned char>(base + 0x40 + layer),
                         label);
        }
    }
}

void expect_rings(context::StateImageDevicePool& pool, std::int32_t slot, unsigned char base,
                  std::string_view label) {
    for (std::int32_t layer = 0; layer < ring_layers(pool); ++layer) {
        expect_bytes(ring_of(pool, layer, slot), static_cast<unsigned char>(base + 0x60 + layer),
                     label);
    }
}

void expect_slot(context::StateImageDevicePool& pool, std::int32_t slot, unsigned char base,
                 std::string_view label) {
    expect_slot_without_rings(pool, slot, base, label);
    expect_rings(pool, slot, base, label);
}

void expect_zero_slot(context::StateImageDevicePool& pool, std::int32_t slot,
                      std::string_view label) {
    for (std::uint32_t layer = 0; layer < pool.linear().layer_count(); ++layer) {
        expect_bytes(pool.linear().conv_slot(layer, slot), 0, label);
        expect_bytes(pool.linear().recurrent_slot(layer, slot), 0, label);
    }
    expect_bytes(pool.continuation_hidden_slot(slot), 0, label);
    for (std::uint32_t layer = 0; layer < pool.ple_layers(); ++layer) {
        expect_bytes(pool.ple_states(layer).slice(1, slot, 1), 0, label);
    }
    for (std::int32_t layer = 0; layer < ring_layers(pool); ++layer) {
        expect_bytes(ring_of(pool, layer, slot), 0, label);
    }
    if (ninfer::CyclicKVCache* local = pool.dflash_local(); local != nullptr) {
        for (std::uint32_t layer = 0; layer < local->layer_count(); ++layer) {
            const auto view = local->layer_view(layer);
            expect_bytes(view.k.slice(3, slot, 1), 0, label);
            expect_bytes(view.v.slice(3, slot, 1), 0, label);
        }
    }
}

void test_host_roundtrip(bool dflash, ninfer::DeviceContext& device, bool dflash2 = false,
                         bool ple = false, bool rings = false) {
    PlannedPool planned = plan_pool(dflash, 2, dflash2, ple, rings);
    if (dflash2) {
        expect(context::dflash_local_transfer_work(planned.layout.host).payload_bytes ==
                   40ULL * 1024 * 1024,
               "DFlash2 local snapshot must transfer exactly 40 MiB");
    }
    ninfer::DeviceArena arena(planned.bytes);
    context::StateImageDevicePool pool({arena.base(), arena.capacity()}, planned.layout);
    fill_slot(pool, 0, dflash ? 0x19 : 0x25);
    pool.zero_slot(1, device.stream);

    context::HostStatePool host(planned.layout.host, 1);
    const auto handle = host.allocate();
    expect(handle.has_value(), "HostStatePool allocates its fixed slot");
    expect(!host.allocate().has_value(), "HostStatePool reports capacity exhaustion");
    expect(host.occupied() == 1, "HostStatePool occupied count after allocation");

    pool.copy_to_host(0, host.writable_view(*handle), device.stream);
    device.synchronize();
    pool.copy_from_host(host.view(*handle), 1, device.stream);
    device.synchronize();
    expect_slot(pool, 1, dflash ? 0x19 : 0x25,
                dflash ? "DFlash Host roundtrip" : "common Host roundtrip");

    const context::HostStateSlotHandle stale = *handle;
    expect(host.release(stale), "HostStatePool releases a live handle");
    expect(host.occupied() == 0, "HostStatePool occupied count after release");
    bool stale_view_rejected = false;
    try {
        (void)host.view(stale);
    } catch (const std::invalid_argument&) { stale_view_rejected = true; }
    expect(stale_view_rejected, "HostStatePool rejects a stale view");
    const auto reused = host.allocate();
    expect(reused && reused->index == stale.index && reused->generation != stale.generation,
           "HostStatePool reuse advances generation");
    expect(!host.release(stale), "HostStatePool rejects stale release");
    expect(host.release(*reused), "HostStatePool releases the reused slot");
}

// tp 2: rank 1's pool mirrors rank 0's slots; a Host image holds rank 0's image, then rank 1's
// (here without the drafter rings, as when the DFlash2 drafter is whole on rank 0). The index
// record rings are on both: each rank publishes its own copy of the block keys.
void test_mirrored_host_roundtrip(ninfer::DeviceContext& device, bool dflash, bool ple,
                                  bool rings = false) {
    PlannedPool origin_plan = plan_pool(dflash, 2, false, ple, rings);
    PlannedPool mirror_plan = plan_pool(false, 2, false, ple, rings);
    ninfer::DeviceArena origin_arena(origin_plan.bytes);
    ninfer::DeviceArena mirror_arena(mirror_plan.bytes);
    context::StateImageDevicePool origin({origin_arena.base(), origin_arena.capacity()},
                                         origin_plan.layout);
    context::StateImageDevicePool mirror({mirror_arena.base(), mirror_arena.capacity()},
                                         mirror_plan.layout);
    ninfer::CudaCompletionEvent order(device);
    origin.attach_mirror(mirror, device.device, device.stream, device.transfer_stream, &order);
    const context::StateImageHostLayout& paired = origin.host_layout();
    expect(paired.peer_offset == origin_plan.layout.host.image_bytes &&
               paired.peer_bytes == mirror_plan.layout.host.image_bytes &&
               paired.image_bytes == paired.peer_offset + paired.peer_bytes,
           "mirrored StateImage Host image holds rank 0's image, then rank 1's");

    fill_slot(origin, 0, 0x21);
    fill_slot(mirror, 0, 0x71);
    origin.zero_slot(1, device.stream);
    CUDA_CHECK(cudaDeviceSynchronize());
    expect_zero_slot(mirror, 1, "mirrored zero_slot replayed on rank 1");

    context::HostStatePool single(origin_plan.layout.host, 1);
    bool single_rejected = false;
    try {
        origin.copy_to_host(0, single.writable_view(*single.allocate()), device.transfer_stream);
    } catch (const std::invalid_argument&) { single_rejected = true; }
    expect(single_rejected, "mirrored StateImage rejects a one-rank Host image");

    context::HostStatePool host(paired, 1);
    const auto handle = host.allocate();
    origin.copy_to_host(0, host.writable_view(*handle), device.transfer_stream);
    CUDA_CHECK(cudaDeviceSynchronize());
    origin.copy_from_host(host.view(*handle), 1, device.transfer_stream);
    CUDA_CHECK(cudaDeviceSynchronize());
    expect_slot(origin, 1, 0x21, "mirrored Host roundtrip, rank 0");
    expect_slot(mirror, 1, 0x71, "mirrored Host roundtrip, rank 1");

    if (rings) {
        origin.zero_slot(1, device.stream);
        origin.copy_index_rings(0, 1, device.stream);
        CUDA_CHECK(cudaDeviceSynchronize());
        expect_rings(origin, 1, 0x21, "mirrored index ring copy, rank 0");
        expect_rings(mirror, 1, 0x71, "mirrored index ring copy, rank 1");

        // A rank without the rings, or with rings of another size, is another model's pool.
        PlannedPool bare_plan = plan_pool(false, 2, false, ple);
        ninfer::DeviceArena bare_arena(bare_plan.bytes);
        context::StateImageDevicePool bare({bare_arena.base(), bare_arena.capacity()},
                                           bare_plan.layout);
        ninfer::DeviceArena lone_arena(origin_plan.bytes);
        context::StateImageDevicePool lone({lone_arena.base(), lone_arena.capacity()},
                                           origin_plan.layout);
        bool bare_rejected = false;
        try {
            lone.attach_mirror(bare, device.device, device.stream, device.transfer_stream, &order);
        } catch (const std::invalid_argument&) { bare_rejected = true; }
        expect(bare_rejected, "StateImage mirror without the index rings is rejected");
    }
}

// The rings follow the whole image in every copy, and copy_index_rings moves them alone.
void test_index_rings(ninfer::DeviceContext& device) {
    PlannedPool planned = plan_pool(false, 4, false, true, true);
    ninfer::DeviceArena arena(planned.bytes);
    context::StateImageDevicePool pool({arena.base(), arena.capacity()}, planned.layout);
    const ninfer::Tensor rings = pool.index_rings();
    expect(rings.dtype == ninfer::DType::BF16 && rings.ne[0] == kIndexRings.words &&
               rings.ne[1] == kIndexRings.positions && rings.ne[2] == 3 && rings.ne[3] == 4 &&
               rings.is_contiguous(),
           "StateImage index ring geometry");

    fill_slot(pool, 0, 0x11);
    fill_slot(pool, 1, 0x32);
    pool.copy_slot(0, 2, device.stream);
    pool.copy_index_rings(1, 3, device.stream);
    pool.copy_index_rings(1, 0, device.stream);
    device.synchronize();
    expect_slot(pool, 2, 0x11, "StateImage index ring D2D destination");
    expect_rings(pool, 3, 0x32, "copy_index_rings destination");
    expect_slot_without_rings(pool, 0, 0x11, "copy_index_rings leaves the rest of the image");
    expect_rings(pool, 0, 0x32, "copy_index_rings replaces every ring");
    expect_slot(pool, 1, 0x32, "copy_index_rings source isolation");
    pool.copy_slot(1, 2, device.stream, /*index_rings=*/false);
    device.synchronize();
    expect_slot_without_rings(pool, 2, 0x32, "copy_slot without the rings copies the rest");
    expect_rings(pool, 2, 0x11, "copy_slot without the rings keeps the destination's");
    pool.zero_slot(1, device.stream);
    device.synchronize();
    expect_zero_slot(pool, 1, "StateImage index ring zero");
    expect_rings(pool, 0, 0x32, "StateImage index ring zero isolation");
    pool.zero_all(device.stream);
    device.synchronize();
    for (std::int32_t slot = 0; slot < 4; ++slot) {
        expect_zero_slot(pool, slot, "StateImage index ring zero_all");
    }

    const auto common = context::state_image_transfer_work(plan_pool(false).layout.host);
    const auto ringed =
        context::state_image_transfer_work(plan_pool(false, 4, false, false, true).layout.host);
    expect(ringed.payload_bytes == common.payload_bytes + kIndexRingBytes &&
               ringed.copy_operations == common.copy_operations + 1,
           "StateImage transfer work counts one copy of one image's index rings");

    PlannedPool bare_plan = plan_pool(false, 2);
    ninfer::DeviceArena bare_arena(bare_plan.bytes);
    context::StateImageDevicePool bare({bare_arena.base(), bare_arena.capacity()},
                                       bare_plan.layout);
    expect(bare.index_rings().data == nullptr, "a StateImage without index rings has none");
    bool rejected = false;
    try {
        bare.copy_index_rings(0, 1, device.stream);
    } catch (const std::logic_error&) { rejected = true; }
    expect(rejected, "copy_index_rings needs index rings");
}

} // namespace

int main() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err) || count == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    CUDA_CHECK(count_err);

    ninfer::DeviceContext device(0);
    PlannedPool planned = plan_pool(true);
    ninfer::DeviceArena arena(planned.bytes);
    context::StateImageDevicePool pool({arena.base(), arena.capacity()}, planned.layout);

    expect(pool.slot_count() == 4, "StateImage slot count");
    expect(pool.linear().layer_count() == 2, "StateImage Linear Attention layer count");
    expect(pool.continuation_hidden_slot(0).dtype == ninfer::DType::BF16 &&
               pool.continuation_hidden_slot(0).ne[0] == 7,
           "StateImage continuation hidden geometry");
    expect(pool.dflash_local() != nullptr && pool.dflash_local()->layer_count() == 2 &&
               pool.dflash_local()->lane_capacity() == 4,
           "StateImage DFlash local geometry");
    const context::StateImageDeviceSlotView complete = pool.slot_view(0);
    expect(complete.linear.layers == 2 && complete.continuation_hidden.ne[0] == 7 &&
               complete.dflash_local && complete.dflash_local->layers == 2,
           "StateImage slot view exposes every fixed component");

    fill_slot(pool, 0, 0x11);
    fill_slot(pool, 1, 0x52);
    pool.copy_slot(0, 2, device.stream);
    device.synchronize();
    expect_slot(pool, 0, 0x11, "StateImage D2D source isolation");
    expect_slot(pool, 2, 0x11, "StateImage D2D complete destination");

    pool.zero_slot(1, device.stream);
    device.synchronize();
    expect_zero_slot(pool, 1, "StateImage zero complete destination");
    expect_slot(pool, 0, 0x11, "StateImage zero source isolation");

    test_host_roundtrip(false, device);
    test_host_roundtrip(true, device);
    test_host_roundtrip(true, device, true);

    // Qwen4Exp: the PLE convolution history is StateImage state (copy, zero, Host round trip).
    {
        PlannedPool ple_planned = plan_pool(false, 4, false, true);
        ninfer::DeviceArena ple_arena(ple_planned.bytes);
        context::StateImageDevicePool ple_pool({ple_arena.base(), ple_arena.capacity()},
                                               ple_planned.layout);
        expect(ple_pool.ple_layers() == 1 && ple_pool.ple_states(0).ne[0] == 45 &&
                   ple_pool.ple_states(0).ne[1] == 4 && ple_pool.ple_states(0).is_contiguous(),
               "StateImage PLE geometry");
        const auto common = plan_pool(false, 4);
        expect(context::state_image_transfer_work(ple_planned.layout.host).payload_bytes ==
                   context::state_image_transfer_work(common.layout.host).payload_bytes + 45U * 2U,
               "StateImage transfer work counts the PLE history of one image");
        fill_slot(ple_pool, 0, 0x13);
        fill_slot(ple_pool, 1, 0x61);
        ple_pool.copy_slot(0, 3, device.stream);
        ple_pool.zero_slot(1, device.stream);
        device.synchronize();
        expect_slot(ple_pool, 3, 0x13, "StateImage PLE D2D destination");
        expect_zero_slot(ple_pool, 1, "StateImage PLE zero");
        expect_slot(ple_pool, 0, 0x13, "StateImage PLE source isolation");
        test_host_roundtrip(false, device, false, true);
    }
    test_mirrored_host_roundtrip(device, false, false);
    test_mirrored_host_roundtrip(device, true, false);
    test_mirrored_host_roundtrip(device, false, true);

    // Qwen4Exp: the QSA record rings are StateImage state too.
    test_index_rings(device);
    test_host_roundtrip(false, device, false, true, true);
    test_host_roundtrip(true, device, false, false, true);
    test_mirrored_host_roundtrip(device, false, true, true);

    return failures == 0 ? 0 : 1;
}
