#pragma once

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::ops {

/**
 * DeepSeek Sparse Attention (DSA) of Mistral 5: a lightning indexer scores every visible cached
 * token with FP8 query and key codes, keeps the top_k highest, and a single-KV-head attention
 * (MQA, NoPE) runs softmax attention over exactly that selection.
 *
 * The three Ops below are the persistent append, the selection and the selected-key attention.
 * The projections (wq, wk, wv, wo, indexer wq_b, indexer wk, weights_proj), the indexer query
 * LayerNorm and the output projection belong to the caller.
 *
 * FP8 group codec. A group of values x (FP32) is encoded as
 *
 *   a       = max_i |x[i]|
 *   s       = bits_to_f32((f32_to_bits(FP32(a / 448)) + 0x7FFFFF) & 0x7F800000)
 *             (the power of two at or above a / 448; s = 0 when a = 0)
 *   inv     = s == 0 ? 0 : 1 / s
 *   code[i] = E4M3FN_RNE(clamp(x[i] * inv, -448, 448))
 *   decode  = FP32(E4M3FN(code[i])) * s.
 *
 * Attention K and V rows of the Fp8E4M3G128 profile are two groups of 128 (features [0,128) and
 * [128,256)); an indexer key or an indexer query head is one group of 128.
 */
inline constexpr std::int32_t kDsaHeadDim = 256, kDsaIndexHeads = 4, kDsaIndexDim = 128,
                              kDsaMaxTopK = 2048;

/** Attention K/V representation of one layer: FP8 groups of 128 (text) or BF16 (MTP layer). */
enum class DsaKvProfile : std::uint8_t { Fp8E4M3G128, BFloat16 };

/**
 * Paged planes of one DSA layer, page-major [X, 64, 1, pages] (64 tokens per page). Cache
 * position p of table row r lives in page block_tables[p / 64, r], slot p % 64.
 *
 *   k_codes, v_codes        Fp8E4M3G128: U8 [256,64,1,N] codec codes | BFloat16: BF16 [256,64,1,N]
 *   k_scales, v_scales      Fp8E4M3G128: FP32 [2,64,1,N] group scales | BFloat16: empty
 *   index_codes             U8 [128,64,1,N] E4M3FN codes of the indexer key
 *   index_scales            FP32 [1,64,1,N] indexer key scale (a power of two or zero)
 *   block_tables            I32 [table_stride, rows]
 *
 * Every plane of a view has the same page count N and shares the block tables. The planes are
 * opaque Op state: only dsa_append writes them; dsa_select reads the indexer planes and
 * dsa_attention the K/V planes. A plane may be device memory or pinned device-mapped host memory.
 */
struct DsaKvLayerView {
    Tensor k_codes, v_codes;
    Tensor k_scales, v_scales;
    Tensor index_codes;
    Tensor index_scales;
    Tensor block_tables;
    DsaKvProfile profile = DsaKvProfile::Fp8E4M3G128;
};

/**
 * Plane inventory of one DSA layer for pool planning, in this order: k_codes, k_scales, v_codes,
 * v_scales, index_codes, index_scales (BFloat16: without the two K/V scale planes). Each entry is
 * the per-token leading extent and dtype of the plane in DsaKvLayerView, with one head.
 */
[[nodiscard]] std::vector<KVPlaneGeometry> dsa_kv_planes(DsaKvProfile profile);

/**
 * Append attention K/V and the indexer key for `W` columns of `B` lanes.
 *
 * `k`, `v` are contiguous BF16 [256, W, B] (one KV head; no norm, no RoPE); `index_key` is
 * contiguous BF16 [128, W, B], the raw output of the indexer key projection; `key_norm_weight`
 * and `key_norm_bias` are BF16 [128]. `cache_positions` is I32 [W, B]; `table_rows` I32 [B]
 * selects each lane's block-table row; `valid_columns` (empty or I32 [B]) limits lane b to its
 * first valid_columns[b] columns.
 *
 * Each valid column (w, b) stores, at cache position cache_positions[w, b] of row table_rows[b]:
 *   - K and V: Fp8E4M3G128 encodes FP32(k) and FP32(v) with the group codec (two groups each)
 *     into codes and scales; BFloat16 copies the BF16 words exactly;
 *   - the indexer key: y = BF16_RNE(LayerNorm(FP32(index_key))) over the 128 features, with
 *     LayerNorm(x) = (x - mean) / sqrt(var + 1e-6) * w + b (biased variance) evaluated in FP32,
 *     then the group codec (one group) of FP32(y) into index_codes and index_scales.
 * K/V bytes are exact functions of the inputs. The LayerNorm association is unspecified, so an
 * element of y may differ by one BF16 unit from the BF16 rounding of the exact LayerNorm where the
 * exact value lies within FP32 evaluation error of a BF16 rounding boundary; the codec of y is
 * exact. Every addressed row is overwritten and no unrelated row is written. Inputs and every
 * plane are pairwise non-overlapping. The Op owns no allocation, frontier or commit authority. No
 * device metadata is copied to the host; the call is CUDA Graph capturable.
 */
void dsa_append(const Tensor& k, const Tensor& v, const Tensor& index_key,
                const Tensor& key_norm_weight, const Tensor& key_norm_bias,
                const Tensor& cache_positions, const Tensor& valid_columns,
                const Tensor& table_rows, const DsaKvLayerView& kv, cudaStream_t stream);

/**
 * Transient capacity of dsa_select for every call of at most `width` x `lanes` columns whose
 * visible extents do not exceed `max_visible_keys`, with the given `top_k`.
 */
[[nodiscard]] std::size_t dsa_select_workspace_bytes(std::uint32_t max_visible_keys,
                                                     std::int32_t width, std::int32_t lanes,
                                                     std::int32_t top_k);

/**
 * Select the cache indices each query column attends to.
 *
 * `index_query` is contiguous BF16 [128, 4, W, B], the raw indexer query heads (no RoPE);
 * `head_weights` is contiguous BF16 [4, W, B]. `cache_positions`, `valid_columns` and
 * `table_rows` are as in dsa_append. Column (w, b) sees cache indices s in [0, n) with
 * n = cache_positions[w, b] + 1. For h < 4, (q8_h, qs_h) is the group codec of
 * FP32(index_query[:, h, w, b]); (kc_s, ks_s) are the stored indexer key codes and scale. Then
 *
 *   w'_h     = FP32(head_weights[h, w, b]) * qs_h * 128^-1/2 * 4^-1/2
 *   score[s] = sum_h w'_h * relu(sum_d e4m3(q8_h[d]) * e4m3(kc_s[d])) * ks_s.
 *
 * When n <= top_k, selected = [0, n) in order. Otherwise the top_k highest scores are kept (an
 * exact tie is won by the lower s) and written in ascending s. `selected` is I32 [top_k, W, B];
 * `counts` (I32 [W, B]) receives the number of written indices, min(n, top_k). Columns beyond
 * `valid_columns` produce count zero. Entries past a count are unspecified. 1 <= top_k <= 2048.
 *
 * The oracle evaluates the scores in FP64 from the represented codes and scales; a production
 * selection may differ from it only at near ties of the selection cut, because the scores
 * accumulate in FP32.
 *
 * `max_visible_keys` is a host launch/workspace promise bounding every live n; it fixes the launch
 * extents, so calls with fixed tensor views stay CUDA Graph update-compatible across envelopes.
 * No device metadata is copied to the host. `workspace` holds dsa_select_workspace_bytes.
 */
void dsa_select(const Tensor& index_query, const Tensor& head_weights,
                const Tensor& cache_positions, const Tensor& valid_columns,
                const Tensor& table_rows, const DsaKvLayerView& kv, std::int32_t top_k,
                std::uint32_t max_visible_keys, WorkspaceArena& workspace, Tensor& selected,
                Tensor& counts, cudaStream_t stream);

/**
 * Workspace of dsa_attention for every call of at most `columns` columns with `query_heads` query
 * heads and at most `top_k` selected keys per column.
 */
[[nodiscard]] std::size_t dsa_attention_workspace_bytes(std::int32_t query_heads,
                                                        std::int32_t columns, std::int32_t top_k);

/**
 * Softmax attention of every query head over the selected cache indices of its column (MQA: all
 * heads read the single KV head).
 *
 * `q` is contiguous BF16 [256, Hq, W, B] with Hq in {16, 8} (8: one tensor-parallel rank's half
 * of the heads); `selected` and `counts` come from dsa_select; `table_rows` is as in dsa_append.
 * For column c and head h, with K_s and V_s the decoded stored rows (Fp8E4M3G128: each code times
 * its group scale; BFloat16: the stored values),
 *
 *   out[:, h, c] = sum_s softmax_s((q_h . K_s) * scale) * V_s
 *
 * over exactly the counts[c] indices selected[0 : counts[c], c]. `out` is BF16 with the shape of
 * q; a column with count zero writes exact zeros. `workspace` holds dsa_attention_workspace_bytes
 * for the call.
 *
 * Narrow calls split each column's keys over several CTAs, which changes the rounding of the
 * result. `split_columns` (>= W*B; 0 = W*B) makes the call split as a call of that many columns
 * would, so each column's output is bit-identical to that of the wider call it is a part of.
 * No device metadata is copied to the host; the call is CUDA Graph capturable.
 */
void dsa_attention(const Tensor& q, const Tensor& selected, const Tensor& counts,
                   const Tensor& table_rows, const DsaKvLayerView& kv, float scale,
                   WorkspaceArena& workspace, Tensor& out, cudaStream_t stream,
                   std::int32_t split_columns = 0);

} // namespace ninfer::ops
