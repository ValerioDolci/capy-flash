#include "core/layout.h"
#include "models/context/storage/state_image.h"

#include <cstdint>
#include <iostream>
#include <string_view>

namespace {

namespace context = ninfer::models::context;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

context::StateImageDeviceLayout plan(bool dflash, bool index_rings = false) {
    context::StateImageSpec spec{
        .linear =
            {
                .layers         = 2,
                .conv_channels  = 5,
                .conv_width     = 3,
                .value_heads    = 2,
                .value_head_dim = 4,
                .key_head_dim   = 3,
                .slot_count     = 2,
                .conv_dtype     = ninfer::DType::BF16,
            },
        .hidden = 7,
    };
    if (dflash) {
        spec.dflash_local = context::DFlashLocalStateSpec{
            .layers = 2, .capacity = 17, .kv_heads = 2, .head_dim = 4};
    }
    if (index_rings) {
        spec.index_rings = context::IndexRingStateSpec{.layers = 3, .words = 136, .positions = 32};
    }
    ninfer::LayoutBuilder builder;
    return context::plan_state_image_device_pool(builder, spec);
}

} // namespace

int main() {
    const context::StateImageDeviceLayout common = plan(false);
    const auto common_work                       = context::state_image_transfer_work(common.host);
    expect(common_work.payload_bytes == common.host.linear_conv.bytes +
                                            common.host.linear_recurrent.bytes +
                                            common.host.continuation_hidden.bytes,
           "common StateImage work payload includes layout padding");
    expect(common_work.copy_operations == 2 * common.host.spec.linear.layers + 1,
           "common StateImage work does not match physical CUDA copies");

    const context::StateImageDeviceLayout dflash = plan(true);
    const auto full_work                         = context::state_image_transfer_work(dflash.host);
    const auto local_work                        = context::dflash_local_transfer_work(dflash.host);
    const std::uint64_t local_bytes =
        2ULL * dflash.host.dflash_local_layer_bytes * dflash.host.spec.dflash_local->layers;
    expect(local_work.payload_bytes == local_bytes &&
               local_work.copy_operations == 2 * dflash.host.spec.dflash_local->layers,
           "DFlash-local work does not match physical K/V layer copies");
    expect(full_work.payload_bytes == common_work.payload_bytes + local_work.payload_bytes &&
               full_work.copy_operations ==
                   common_work.copy_operations + local_work.copy_operations,
           "full DFlash StateImage work is not common plus local state");

    // The QSA record rings of every layer are one copy of 32 records of 272 bytes per layer.
    const context::StateImageDeviceLayout ringed = plan(true, true);
    const auto ringed_work                       = context::state_image_transfer_work(ringed.host);
    expect(ringed_work.payload_bytes == full_work.payload_bytes + 3ULL * 32ULL * 272ULL &&
               ringed_work.copy_operations == full_work.copy_operations + 1,
           "StateImage work does not match the index ring copy");
    expect(ringed.index_rings && ringed.index_rings->shape[3] == 2 &&
               ringed.index_rings->region.bytes == 2ULL * 3ULL * 32ULL * 272ULL,
           "the device pool holds one set of index rings per slot");

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
