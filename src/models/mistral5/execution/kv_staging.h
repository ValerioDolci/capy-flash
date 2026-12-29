#pragma once

// Active KV in RAM (docs/maintainer/active-kv-in-ram.md): dsa_attention over a
// pool whose K/V planes are Host planes, through the pool's device staging region
// (ops::DsaStagingRegion). The attention reads the same bytes in the same selection order as over
// the Host planes, so its output is bit-identical to the one with the K/V in VRAM.
//
//   decode/verify: the selected 4-token blocks of every lane through the layer's block cache; one
//     lane's window wider than kStagingWindowColumns in ranges of that many columns, which share
//     the region's overflow area;
//   prefill (one lane): the visible pages of the layer while the region holds them and the chunk
//     may select as many blocks as there are; otherwise the union of the selections of as many
//     columns as the region surely holds, then their attention, column range by column range.

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/dsa.h"
#include "ninfer/ops/dsa_staging.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::mistral5::execution {

// The widest column range of a prompt chunk that stages the union of its selections.
inline constexpr std::int32_t kStagingUnionColumns = 128;
// The widest window of a lane the overflow area is planned for (DecoderStateSpec::staging_window).
// At 32 columns it would take the VRAM of two expert slots a layer.
inline constexpr std::int32_t kStagingWindowColumns = 8;

// Workspace the staging adds to a dsa_attention call of `columns` columns (decode: W x B) with
// selections of `top_k`, visible extent at most `max_visible`: the rewritten selection and the
// union's bitmaps.
[[nodiscard]] std::size_t staged_dsa_attention_workspace_bytes(bool prefill, std::int32_t columns,
                                                               std::int32_t top_k,
                                                               std::uint32_t max_visible);

// q BF16 [256, Hq, W, B], selected I32 [top_k, W, B] and counts I32 [W, B] from dsa_select over
// `kv`; positions I32 [W, B], valid empty or I32 [B], table_rows I32 [B] as dsa_select's; `layer`
// is the pool layer (its cache in the region). `prefill`: one lane, positions ascending.
void staged_dsa_attention(const Tensor& q, const Tensor& selected, const Tensor& counts,
                          const Tensor& positions, const Tensor& valid, const Tensor& table_rows,
                          const ops::DsaKvLayerView& kv, const ops::DsaStagingRegion& region,
                          std::int32_t layer, bool prefill, std::uint32_t max_visible, float scale,
                          WorkspaceArena& work, Tensor& out, cudaStream_t stream);

} // namespace ninfer::models::mistral5::execution
