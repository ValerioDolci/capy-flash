#pragma once

// ninfer::ops::detail - private launch prototype for rope. Included by the wrapper
// and defined by the CUDA launcher.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void rope_launch(const Tensor& positions, int rotary_dim, float theta, Tensor& q, Tensor& k,
                 cudaStream_t stream);

void rope_single_launch(const Tensor& positions, int rotary_dim, float theta, Tensor& x,
                        cudaStream_t stream);

// The axial 2-D RoPEs of the image towers, over the adjacent feature pairs of a head: the first
// half of the pairs turns with one axis of the patch grid (0 the row, 1 the column), the second
// half with the other. A Grid holds the parameters of one kernel (kernel/rope_grid.cuh):
//   kHeadDim      a power of two; every feature turns
//   kThreads      of the CTA, a multiple of kHeadDim / 2
//   kFirstAxis    the axis of the first half of the pairs
//   kFrequencies  kHeadDim / 4: one table for both halves; kHeadDim / 2: one value per pair, the
//                 halves taking the even and the odd entries of one series
// Table entry j is theta^(-index(j) / kFrequencies).
struct RopeAxialGrid {
    static constexpr int kHeadDim     = 64;
    static constexpr int kThreads     = 128;
    static constexpr int kFirstAxis   = 1;
    static constexpr int kFrequencies = 16;

    static constexpr int index(int j) { return j; }
};

struct RopePixtralGrid {
    static constexpr int kHeadDim     = 128;
    static constexpr int kThreads     = 256;
    static constexpr int kFirstAxis   = 0;
    static constexpr int kFrequencies = 64;

    static constexpr int index(int j) { return j < 32 ? 2 * j : 2 * (j - 32) + 1; }
};

template <typename Grid>
void rope_grid_launch(const Tensor& positions, float theta, Tensor& q, Tensor& k,
                      cudaStream_t stream);

// The YaRN table of rope_install_text_yarn: inverse frequency of each rotary pair and the
// factor on cos and sin.
struct TextRopeYarn {
    float inv_freq[32];
    float attention_scale;
};

// The installed YaRN table when Text RoPE of this rotary_dim and theta takes it, else null.
// Throws when it is installed for this geometry but not on the current device.
const TextRopeYarn* text_rope_yarn(int rotary_dim, float theta);

} // namespace ninfer::ops::detail
