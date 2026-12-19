#pragma once

#include "models/glimmer/config.h"
#include "models/glimmer/draft/config.h"
#include "models/glimmer/load/bindings.h"
#include "models/glimmer/weights.h"

namespace ninfer::models::glimmer::loading {

// The dflash2 component's parameters (weights.h) for the drafter config `config` of the Text
// component `text`: NVFP4 projections, BF16 norms, convolutions, selector projection and codebooks.
[[nodiscard]] DFlash2Weights bind_dflash2(Bindings& bindings, const draft::DFlash2Config& config,
                                          const TextConfig& text);

} // namespace ninfer::models::glimmer::loading
