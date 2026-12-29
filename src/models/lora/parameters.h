#pragma once

#include "core/arena.h"
#include "ninfer/ops/weight_input.h"

#include <cstddef>
#include <vector>

namespace ninfer::models::lora {

struct Lora;

// A LoRA adapter of one Linear operand (lora.h): y += b (a x), a [R, K] and b [N, R] BF16.
// Absent (a.weight.n == 0) without an adapter for it.
struct LoraParameters {
    ops::SingleProjectionWeight a, b;

    [[nodiscard]] bool present() const noexcept { return a.weight.n != 0; }
};

// Uploads rank `rank`'s part of `lora` into `storage`, on the device that holds `weights`, a tensor
// of the rank's model with `layer_count` layers. Returns the operands of each layer (LoraLayer).
[[nodiscard]] std::vector<std::vector<LoraParameters>>
upload_lora(const Lora& lora, std::size_t rank, std::size_t layer_count, const void* weights,
            DeviceBuffer& storage);

} // namespace ninfer::models::lora
