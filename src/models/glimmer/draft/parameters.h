#pragma once

// Native operands of the DFlash2 drafter on one rank (drafters/dflash2_operands.h; weights.h names
// the logical parameters, dflash2/, load/sharding.h their shards at tp 2). The drafter also reads
// the Text component's token embedding and output head (execution::TextParameters of the same
// rank).

#include "models/drafters/dflash2_operands.h"
#include "models/glimmer/draft/config.h"
#include "models/glimmer/model.h"

namespace ninfer::models::glimmer::draft {

// Of a Model that carries the DFlash2 drafter (ModelWeights::dflash2). `config` is the rank's
// geometry (shard_dflash2_config).
struct DFlash2Parameters : drafters::DFlash2Operands {
    DFlash2Parameters(const Model& source, int device, const DFlash2Config& config);
    DFlash2Parameters(const DFlash2Parameters&)            = delete;
    DFlash2Parameters& operator=(const DFlash2Parameters&) = delete;
};

// The drafter geometry a rank computes with at tensor-parallel width `tp` (1 or 2).
[[nodiscard]] inline DFlash2Config shard_dflash2_config(const DFlash2Config& config, int tp) {
    return drafters::shard_drafter(config, tp);
}

} // namespace ninfer::models::glimmer::draft
