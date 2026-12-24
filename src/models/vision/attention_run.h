#pragma once

#include <cstdint>

namespace ninfer::models::vision {

// Columns [first, first + count) of an image tower's rows in consecutive segments of `length`:
// each column attends its own segment (encoder_block.h).
struct AttentionRun {
    std::int32_t first  = 0;
    std::int32_t count  = 0;
    std::int32_t length = 0;
};

} // namespace ninfer::models::vision
