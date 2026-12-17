#pragma once
#include "ops/linear/q8/q8_shapes.h"
#include "ops/linear/q8/q8_instance_launch.cuh"

// Families of Q8 linear() shapes that share one selection: each family's schedules and token
// cutoffs were measured on the shape it names, and every shape of the family instantiates the
// selection at its own Q8LinearGeometry in its shape file. The inheriting shapes have not been
// re-measured.
namespace ninfer::ops::detail {

// The MTP attention output, measured on [5120,6144]. Its two-device input-column half [5120,3072]
// inherits it, and so does the half [5120,2048] of the DFlash2 drafter attention output (a rank's
// 16 of its 32 query heads; the parent [5120,4096] runs inside linear_dynamic_grouped_conv_add, not
// as a linear shape). 3072 = 6 * 512 and 2048 = 4 * 512, so every sliced-K instance keeps whole K
// slices.
template <class Geometry>
Q8Launch select_q8_attn_out(std::int32_t tokens) {
    using Access = Q8ScaleAccess;
    using Stage  = Q8ActivationStage;
    using C4     = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, Access::Direct, Cache::ca, Cache::cg,
                                           Stage::RuntimeActive>;
    using C8     = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::RuntimeActive>;
    using C16    = Q8A16SlicedKMmaSchedule<16, 8, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::PaddedZero>;
    using C24    = Q8A16SlicedKMmaSchedule<24, 8, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::PaddedZero>;
    using C32    = Q8A16SlicedKMmaSchedule<32, 8, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::RuntimeActive>;
    using C40    = Q8A16SlicedKMmaSchedule<40, 4, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::PaddedZero>;
    using C48    = Q8A16SlicedKMmaSchedule<48, 4, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::PaddedZero>;
    using C56    = Q8A16SlicedKMmaSchedule<56, 4, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::PaddedZero>;
    using C64    = Q8A16SlicedKMmaSchedule<64, 4, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::PaddedZero>;
    if (tokens <= 4) return launch_q8_a16_sliced<Geometry, 4, C4>;
    if (tokens <= 8) return launch_q8_a16_sliced<Geometry, 8, C8>;
    if (tokens <= 16) return launch_q8_a16_sliced<Geometry, 16, C16>;
    if (tokens <= 24) return launch_q8_a16_sliced<Geometry, 24, C24>;
    if (tokens <= 32) return launch_q8_a16_sliced<Geometry, 32, C32>;
    if (tokens <= 40) return launch_q8_a16_sliced<Geometry, 40, C40>;
    if (tokens <= 48) return launch_q8_a16_sliced<Geometry, 48, C48>;
    if (tokens <= 56) return launch_q8_a16_sliced<Geometry, 56, C56>;
    if (tokens <= 64) return launch_q8_a16_sliced<Geometry, 64, C64>;
    if (tokens <= 128) return launch_q8_a16_mma_r32_t128;
    return launch_q8_a16_mma_r64_t128;
}

// The MTP down projection, measured on [5120,17408]; its two-device input-column half [5120,8704]
// inherits it. 8704 = 17 * 512 is not a multiple of 1024, but the widest slice here is 8 K-warps
// (512), so every sliced-K instance keeps whole K slices.
template <class Geometry>
Q8Launch select_q8_down(std::int32_t tokens) {
    using Access = Q8ScaleAccess;
    using Stage  = Q8ActivationStage;
    using C4     = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, Access::Direct, Cache::ca, Cache::cg,
                                           Stage::RuntimeActive>;
    using C8     = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::RuntimeActive>;
    using C16    = Q8A16SlicedKMmaSchedule<16, 8, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::ActiveOnly>;
    using C24    = Q8A16SlicedKMmaSchedule<24, 8, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::RuntimeActive>;
    using C32    = Q8A16SlicedKMmaSchedule<32, 8, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::RuntimeActive>;
    using C40    = Q8A16SlicedKMmaSchedule<40, 4, 1, 3, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::RuntimeActive>;
    using C48    = Q8A16SlicedKMmaSchedule<48, 4, 1, 3, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::ActiveOnly>;
    using C56    = Q8A16SlicedKMmaSchedule<56, 4, 1, 3, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::ActiveOnly>;
    using C64    = Q8A16SlicedKMmaSchedule<64, 4, 1, 3, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::ActiveOnly>;
    if (tokens <= 4) return launch_q8_a16_sliced<Geometry, 4, C4>;
    if (tokens <= 8) return launch_q8_a16_sliced<Geometry, 8, C8>;
    if (tokens <= 16) return launch_q8_a16_sliced<Geometry, 16, C16>;
    if (tokens <= 24) return launch_q8_a16_sliced<Geometry, 24, C24>;
    if (tokens <= 32) return launch_q8_a16_sliced<Geometry, 32, C32>;
    if (tokens <= 40) return launch_q8_a16_sliced<Geometry, 40, C40>;
    if (tokens <= 48) return launch_q8_a16_sliced<Geometry, 48, C48>;
    if (tokens <= 56) return launch_q8_a16_sliced<Geometry, 56, C56>;
    if (tokens <= 64) return launch_q8_a16_sliced<Geometry, 64, C64>;
    if (tokens <= 128) return launch_q8_a16_mma_r32_t128;
    return launch_q8_a16_mma_r64_t128;
}

// The MTP fc, measured on [5120,10240]; its two-device input-column half [5120,5120] inherits it.
// 5120 = 10 * 512, so every sliced-K instance keeps whole K slices.
template <class Geometry>
Q8Launch select_q8_fc(std::int32_t tokens) {
    using Access = Q8ScaleAccess;
    using Stage  = Q8ActivationStage;
    using C4     = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, Access::Direct, Cache::ca, Cache::cg,
                                           Stage::RuntimeActive>;
    using C8     = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::RuntimeActive>;
    using C16    = Q8A16SlicedKMmaSchedule<16, 8, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::RuntimeActive>;
    using C24    = Q8A16SlicedKMmaSchedule<24, 8, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::RuntimeActive>;
    using C32    = Q8A16SlicedKMmaSchedule<32, 4, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::RuntimeActive>;
    using C40    = Q8A16SlicedKMmaSchedule<40, 4, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::RuntimeActive>;
    using C48    = Q8A16SlicedKMmaSchedule<48, 4, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::RuntimeActive>;
    if (tokens <= 4) return launch_q8_a16_sliced<Geometry, 4, C4>;
    if (tokens <= 8) return launch_q8_a16_sliced<Geometry, 8, C8>;
    if (tokens <= 16) return launch_q8_a16_sliced<Geometry, 16, C16>;
    if (tokens <= 24) return launch_q8_a16_sliced<Geometry, 24, C24>;
    if (tokens <= 32) return launch_q8_a16_sliced<Geometry, 32, C32>;
    if (tokens <= 40) return launch_q8_a16_sliced<Geometry, 40, C40>;
    if (tokens <= 48) return launch_q8_a16_sliced<Geometry, 48, C48>;
    return launch_q8_a16_mma_r64_t128;
}

// The MTP packed attention input, measured on [14336,5120]; its two-device output-row half
// [7168,5120] inherits it.
template <class Geometry>
Q8Launch select_q8_attn_qkgv(std::int32_t tokens) {
    using Access = Q8ScaleAccess;
    using Stage  = Q8ActivationStage;
    using C4     = Q8A16SlicedKMmaSchedule<8, 8, 1, 3, Access::Direct, Cache::ca, Cache::cg,
                                           Stage::RuntimeActive>;
    using C8     = Q8A16SlicedKMmaSchedule<8, 4, 1, 3, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::ActiveOnly>;
    // Bound registers to allow six resident 128-thread CTAs per SM.
    using C16 = Q8A16SlicedKMmaSchedule<16, 4, 1, 6, Access::Shared, Cache::ca, Cache::cg,
                                        Stage::RuntimeActive>;
    using C24 = Q8A16SlicedKMmaSchedule<24, 8, 1, 3, Access::Shared, Cache::ca, Cache::cg,
                                        Stage::RuntimeActive>;
    using C32 = Q8A16SlicedKMmaSchedule<32, 4, 1, 3, Access::Shared, Cache::ca, Cache::cg,
                                        Stage::RuntimeActive>;
    using C40 = Q8A16SlicedKMmaSchedule<40, 4, 1, 3, Access::Shared, Cache::ca, Cache::cg,
                                        Stage::RuntimeActive>;
    using C48 = Q8A16SlicedKMmaSchedule<48, 4, 1, 3, Access::Shared, Cache::ca, Cache::cg,
                                        Stage::RuntimeActive>;
    using C56 = Q8A16SlicedKMmaSchedule<56, 4, 1, 3, Access::Shared, Cache::ca, Cache::cg,
                                        Stage::RuntimeActive>;
    if (tokens <= 4) return launch_q8_a16_sliced<Geometry, 4, C4>;
    if (tokens <= 8) return launch_q8_a16_sliced<Geometry, 8, C8>;
    if (tokens <= 16) return launch_q8_a16_sliced<Geometry, 16, C16>;
    if (tokens <= 24) return launch_q8_a16_sliced<Geometry, 24, C24>;
    if (tokens <= 32) return launch_q8_a16_sliced<Geometry, 32, C32>;
    if (tokens <= 40) return launch_q8_a16_sliced<Geometry, 40, C40>;
    if (tokens <= 48) return launch_q8_a16_sliced<Geometry, 48, C48>;
    if (tokens <= 56) return launch_q8_a16_sliced<Geometry, 56, C56>;
    if (tokens <= 64) return launch_q8_a16_mma_r32_t64;
    return launch_q8_a16_mma_r64_t128;
}

// The MTP gate|up, measured on [34816,5120]; its two-device output-row half [17408,5120] inherits
// it.
template <class Geometry>
Q8Launch select_q8_gate_up(std::int32_t tokens) {
    using Access = Q8ScaleAccess;
    using Stage  = Q8ActivationStage;
    using C4     = Q8A16SlicedKMmaSchedule<8, 4, 1, 2, Access::Direct, Cache::ca, Cache::cg,
                                           Stage::PaddedZero>;
    using C8     = Q8A16SlicedKMmaSchedule<8, 4, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::ActiveOnly>;
    using C16    = Q8A16SlicedKMmaSchedule<16, 4, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::ActiveOnly>;
    using C24    = Q8A16SlicedKMmaSchedule<24, 8, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::ActiveOnly>;
    using C32    = Q8A16SlicedKMmaSchedule<32, 4, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::RuntimeActive>;
    using C40    = Q8A16SlicedKMmaSchedule<40, 4, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::RuntimeActive>;
    using C56    = Q8A16SlicedKMmaSchedule<56, 4, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::ActiveOnly>;
    if (tokens <= 4) return launch_q8_a16_sliced<Geometry, 4, C4>;
    if (tokens <= 8) return launch_q8_a16_sliced<Geometry, 8, C8>;
    if (tokens <= 16) return launch_q8_a16_sliced<Geometry, 16, C16>;
    if (tokens <= 24) return launch_q8_a16_sliced<Geometry, 24, C24>;
    if (tokens <= 32) return launch_q8_a16_sliced<Geometry, 32, C32>;
    if (tokens <= 40) return launch_q8_a16_sliced<Geometry, 40, C40>;
    if (tokens <= 48) return launch_q8_a16_mma_r64x16_t48_k128_a1;
    if (tokens <= 56) return launch_q8_a16_sliced<Geometry, 56, C56>;
    if (tokens <= 64) return launch_q8_a16_mma_r128_t64;
    return launch_q8_a16_mma_r64_t128;
}

// The vocabulary head, measured on [248320,5120]; its two-device output-row half [124160,5120] (a
// Q8 output head split by vocabulary rows at tp 2; 124160 = 128 * 970) inherits it.
template <class Geometry>
Q8Launch select_q8_vocab_head(std::int32_t tokens) {
    using Access = Q8ScaleAccess;
    using Stage  = Q8ActivationStage;
    using C8     = Q8A16SlicedKMmaSchedule<8, 8, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::ActiveOnly>;
    using C16    = Q8A16SlicedKMmaSchedule<16, 8, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::ActiveOnly>;
    using C24    = Q8A16SlicedKMmaSchedule<24, 8, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::ActiveOnly>;
    using C32    = Q8A16SlicedKMmaSchedule<32, 8, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::ActiveOnly>;
    using C40    = Q8A16SlicedKMmaSchedule<40, 4, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                           Stage::ActiveOnly>;
    if (tokens <= 8) return launch_q8_a16_sliced<Geometry, 8, C8>;
    if (tokens <= 16) return launch_q8_a16_sliced<Geometry, 16, C16>;
    if (tokens <= 24) return launch_q8_a16_sliced<Geometry, 24, C24>;
    if (tokens <= 32) return launch_q8_a16_sliced<Geometry, 32, C32>;
    if (tokens <= 33) return launch_q8_a16_sliced<Geometry, 40, C40>;
    if (tokens <= 48) return launch_q8_a16_mma_r64x16_t48_k128_a1;
    if (tokens <= 64) return launch_q8_a16_mma_r64x32_t64_k128_a1;
    if (tokens <= 96) return launch_q8_a16_mma_r64_t96;
    return launch_q8_a16_mma_r64_t128;
}
} // namespace ninfer::ops::detail
