#pragma once

#include "ninfer/ops/attention_geometry.h"

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// Four times the Qwen3.8 native window, matching the largest --rope-yarn-factor. Splits
// are clamped to SmallTMaximumSplits so this cannot widen a launch; per-split page
// spans grow instead, which is why the decode kernels read block_table directly.
inline constexpr std::uint32_t kCausalAttentionMaximumVisibleKeys = 1048576;

struct CausalAttentionExecutionEnvelope {
    std::uint32_t min_visible_keys = 0;
    std::uint32_t max_visible_keys = 0;
};

/**
 * Shared numerical contract.
 *
 * Every entry computes stable scaled dot-product Softmax Attention. Query head h reads KV head
 * floor(h / (Hq/Hkv)). Public BF16 inputs and persistent cache rows are interpreted after their
 * storage boundary. In the BFloat16 cache profile, K is stored as BF16 and V as
 * FP16_RNE(BF16 input). For a declared visible key set J, the independent mathematical oracle is
 *
 *   score[j]       = scale * dot(FP64(q[:,h,i]), FP64(k[:,kvh,j]))
 *   probability[j] = exp(score[j] - max(score)) / sum_x exp(score[x] - max(score))
 *   ideal[:,h,i]   = sum_j probability[j] * FP64(v[:,kvh,j]).
 *
 * Dot products, stable Softmax, and the value reduction are evaluated naively in FP64. The BF16
 * Op output is promoted to FP64 for comparison; storage rounding belongs to the Op criterion and
 * is not reproduced by the oracle.
 *
 * Quantized cache rows use the exact persistent representation defined by kv_cache_append.
 * INT8 and FP8 K rows represent R*K; NVFP4 and K8V4 additionally store R*V, where R=H256/16
 * is the fixed orthonormal Hadamard transform. The oracle evaluates R*q from the public BF16 q
 * in FP64, uses exact decoded persistent K/V values, and applies R^T to the complete value
 * reduction when V is rotated. This is the same logical formula in the cache's stored basis.
 * It does not quantize or round q, probabilities, partial sums or decoded vectors to copy a
 * kernel's private arithmetic. Newly appended rows cross their specified persistent codec
 * boundary before attention observes them.
 *
 * Kernels may select native BF16/FP16/INT8/FP8 operands, internal reductions, staging precision
 * and decomposition. These are qualified implementation profiles, not extra public tensor
 * boundaries. Every cache route is checked directly against the independent mathematical oracle
 * with its named numerical criterion; route-to-route parity is supplementary evidence only.
 * Those criteria apply to the registered geometries, tested extents, conformance matrix, and
 * target-representative activation range; they are not universal error bounds for arbitrary
 * adversarial BF16 tensors.
 */

/**
 * Packed block-diagonal dense, non-causal attention over equal-length segments.
 *
 * The registered profiles are Hq=Hkv=16 with D=72, scale=1/sqrt(72), D=64, scale=1/8, D=96,
 * scale=1/sqrt(96) (Muse Glimmer's image tower), and D=128, scale=1/sqrt(128) (Mistral 5's Pixtral
 * tower).
 * q/k/v are BF16 [D,16,T] with contiguous feature and head dimensions; their token stride may be
 * padded. out is contiguous BF16 [D,16,T]. T is divisible by segment_length and consecutive ranges
 * [s*segment_length,(s+1)*segment_length) are independent segments: each query attends every key
 * of its segment and no score crosses a segment boundary. q/k/v/out are mutually non-overlapping,
 * inputs are unchanged, out is completely overwritten, and the Op has no persistent state side
 * effect or transient workspace.
 *
 * All profiles share one implementation profile: FP32 scores of the BF16 inputs, exponentials
 * relative to a running row maximum in FP32, rounded to BF16 for the product with V while the
 * denominator sums them unrounded, FP32 accumulation of that product, and one BF16 rounding of
 * the normalized output. The suite's criterion covers this profile against the oracle above.
 */
void packed_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              AttentionHeadGeometry geometry, float scale,
                              std::int32_t segment_length, Tensor& out, cudaStream_t stream);

/**
 * Append K/V for B independent rows and compute causal grouped-query attention.
 *
 * The registered profiles are [D,Hq,Hkv]=[256,24,4] (group 6) and its tp 2 half [256,12,2], with
 * scale=1/sqrt(256). q/out are contiguous BF16 [D,Hq,W,B], k/v are contiguous BF16
 * [D,Hkv,W,B], positions are contiguous device I32 [W,B], kv_table_rows is contiguous device I32
 * [B], and the cache is BF16, INT8-G64, row-scaled FP8-E4M3FN, NVFP4-G16, or K8V4. valid_columns is
 * either contiguous device I32 [B] or an empty Tensor meaning every row has W live columns. This
 * dense/masked topology is chosen by the caller and never inferred by copying device metadata to
 * the host. B=1 accepts every positive W in the current prompt/decode domain; B=2..8 accepts
 * W=1..16. [256,12,2] takes BF16, INT8-G64 and NVFP4-G16 caches only.
 *
 * Let Vb be W for dense input or valid_columns[b] otherwise. For live column j<Vb with absolute
 * position p=positions[j,b], query head h attends cache rows [0,p] through table row
 * kv_table_rows[b]. The current k/v row is appended before it is observed, so the formula is the
 * shared oracle above over J=[0,p]. Each masked row has a live prefix [0,Vb); its live positions
 * are sequential and address populated histories. A nonempty row repeats its last live position
 * through the inert tail; an empty row uses zero positions. Other tail values are safe dummies.
 * Tail columns do not mutate cache and produce exact BF16 zero.
 *
 * Attention consumes the paged cache directly. Caller-owned transient storage is bounded by the
 * capacity query below; implementations that need no partial state return zero capacity.
 *
 * The caller guarantees that the maximum p+1 over live rows lies within envelope. The envelope is
 * a host launch/workspace resource promise over that batch maximum, not a mask and not persistent
 * state. A masked physical width may exceed max_visible_keys when its live prefix is shorter.
 * With fixed tensor views, geometry and cache storage, calls with W<=16 remain CUDA Graph
 * update-compatible across valid envelopes. Live row lengths determine the KV work partition within
 * each capture. Inputs, output, every cache plane/table, and live workspace suballocations are
 * pairwise non-overlapping. The Op overwrites every addressed cache row but owns no cache
 * allocation, frontier, request identity, or commit authority.
 */
void causal_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& kv_table_rows, AttentionHeadGeometry geometry,
                              float scale, PagedKVBatchLayerView cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, cudaStream_t stream);

/**
 * Read-only single-sequence causal attention over an already populated cache.
 *
 * q/out are contiguous BF16 [256,24|12,T], positions is contiguous sequential device I32 [T],
 * and cache geometry, visible rows, scale, numerical oracle, envelope, alias, and workspace rules
 * are the same as causal_softmax_attention. The Op accepts no new K/V and leaves every cache byte
 * unchanged; out is completely overwritten.
 */
void causal_softmax_attention_cached(const Tensor& q, const Tensor& positions,
                                     AttentionHeadGeometry geometry, float scale,
                                     const PagedKVLayerView& cache,
                                     CausalAttentionExecutionEnvelope envelope,
                                     WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

/**
 * Return transient capacity for every W in the inclusive interval at one exact batch size. The
 * head geometry, cache dtype, and execution envelope are fixed implementation-profile inputs.
 * Invalid profiles or intervals throw. The returned capacity may be zero.
 */
[[nodiscard]] std::size_t causal_softmax_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, KvCacheStorage cache_storage,
    CausalAttentionExecutionEnvelope envelope, std::int32_t batch_size, std::int32_t min_tokens,
    std::int32_t max_tokens);

} // namespace ninfer::ops
