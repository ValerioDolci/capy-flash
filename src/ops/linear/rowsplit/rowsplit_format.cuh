#pragma once

// The row-split K-quants (Q4, Q5, Q6) as parameters of the kernels they share. All three store
// groups of 64 weights as a plane of low nibbles, a plane of high bits (none for Q4) and one FP16
// scale per group.

#include "ops/linear/q4/q4_rowsplit_storage.cuh"
#include "ops/linear/q5/q5_rowsplit_storage.cuh"
#include "ops/linear/q6/q6_rowsplit_storage.cuh"

namespace ninfer::ops::detail {

struct Q4RowSplit : Q4RowSplitStorage {
    using MmaDecode                         = Q4MmaDecodeAtom;
    using SimtDecode                        = Q4SimtDecodeAtom;
    static constexpr int kHighBytesPerGroup = 0;
    static constexpr bool kPartialGroups    = false;
};

struct Q5RowSplit : Q5RowSplitStorage {
    using MmaDecode                      = Q5MmaDecodeAtom;
    using SimtDecode                     = Q5SimtDecodeAtom;
    using SimtHighBits                   = std::uint8_t;
    using ScalarDecode                   = Q5ScalarDecodeAtom; // of the partial groups
    static constexpr bool kPartialGroups = true; // K may end inside a group or a scale pair
};

struct Q6RowSplit : Q6RowSplitStorage {
    using MmaDecode                      = Q6MmaDecodeAtom;
    using SimtDecode                     = Q6SimtDecodeAtom;
    using SimtHighBits                   = std::uint16_t;
    static constexpr bool kPartialGroups = false;
};

} // namespace ninfer::ops::detail
