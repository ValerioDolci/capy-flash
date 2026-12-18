#pragma once

#include "core/arena.h"
#include "core/gdn_replay_records.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "core/paged_kv_cache.h"
#include "models/mistral5/config.h"
#include "models/mistral5/state/shared_host_arena.h"
#include "ninfer/ops/dsa.h"
#include "ninfer/ops/dsa_staging.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::mistral5 {

// The decoder state of one rank: the paged DSA pools of the attention
// blocks (Main) and of the MTP layer, the GDP recurrent and convolution state and the ReplaySSM
// records of a verification round. Both ranks of tp 2 hold the whole (replicated) KV: K, V and
// indexer keys come from replicated Linears and deterministic Ops, so they write identical bytes.

// Active KV in RAM: the Host planes' RAM grows and shrinks in steps of this many pages (8,192
// tokens; 34.6 MB over the 8 Main layers and 8.4 MB in the MTP layer).
inline constexpr std::uint32_t kActiveKvHostStepPages = 128;

struct DecoderStateSpec {
    std::uint32_t attention_layers          = 0; // Main pool: the attention blocks
    std::uint32_t mtp_layers                = 0; // MTP pool, with enable_mtp
    std::uint32_t capacity                  = 0; // tokens per sequence
    std::int32_t kv_table_rows              = 1;
    std::uint32_t text_physical_page_groups = 0;
    std::uint32_t mtp_physical_page_groups  = 0;
    bool enable_mtp                         = false;
    ops::DsaKvProfile text_profile          = ops::DsaKvProfile::Fp8E4M3G128; // dsa.fp8_kv_cache
    ops::DsaKvProfile mtp_profile           = ops::DsaKvProfile::BFloat16;    // mtp.dsa
    // Active KV in RAM (--kv-ram-active, docs/maintainer/active-kv-in-ram.md):
    // the K/V code and scale planes of both pools live in page-locked Host memory, one copy for
    // both ranks (DsaHostKv), whose RAM follows the pages in use; the indexer planes stay in VRAM
    // (dsa_select reads all of them at every step). Each pool stages the rows its attention reads
    // through a persistent device region (ops::DsaStagingRegion): `staging_cache_blocks` 4-token
    // blocks per layer (0: 4,096), and an overflow area for `staging_window` columns of each of
    // the `kv_table_rows` lanes of top_k blocks each. The Main region is raised so that it holds
    // one layer of `capacity`, at most `staging_region_tokens` (0: the whole capacity): a prompt
    // chunk stages whole pages; beyond it, the union of its selections.
    bool kv_ram_active                  = false;
    std::int32_t staging_window         = 1;
    std::int32_t text_top_k             = 0; // dsa.top_k
    std::int32_t mtp_top_k              = 0; // mtp.dsa.top_k
    std::uint32_t staging_cache_blocks  = 0;
    std::uint32_t staging_region_tokens = 0;
};

// The device staging region of a pool with Host K/V planes (in the main persistent layout).
struct DsaStagingLayout {
    TensorRegion k_codes;
    TensorRegion v_codes;
    std::optional<TensorRegion> k_scales;
    std::optional<TensorRegion> v_scales;
    TensorRegion block_table; // identity I32 [pages, 1]
    TensorRegion table_row;   // I32 [table_rows] = 0
    TensorRegion tags;
    TensorRegion claims;
    TensorRegion counters;
    TensorRegion row_starts;
    TensorRegion stats;
    std::int32_t layers          = 0;
    std::int32_t table_rows      = 1;
    std::int32_t cache_blocks    = 0;
    std::int32_t overflow_blocks = 0;
};

struct DsaKvCacheLayout {
    DeviceKVPagePoolLayout pages;
    KVExecutionTableLayout execution_tables;
    std::uint32_t layers      = 0;
    std::uint32_t max_context = 0;
    ops::DsaKvProfile profile = ops::DsaKvProfile::Fp8E4M3G128;
    // Active KV in RAM: the address range of the Host planes and the device staging region (both
    // absent when off).
    std::size_t host_bytes = 0;
    std::optional<DsaStagingLayout> staging;

    // Device bytes of the planes (Host planes excluded; the staging region is not a plane).
    [[nodiscard]] std::size_t payload_bytes() const noexcept { return pages.payload_bytes(); }
};

// One paged pool: per layer the planes of ops::dsa_kv_planes(profile), in that order, page-major
// [X, 64, 1, pages], with the batched execution tables shared by every plane.
//
// Active KV in RAM: the K/V planes are bound to `host` (an arena of DsaHostKv). Exactly one pool
// of the arena, rank 0's (`grows_host`), hands out the pages: it backs the Host planes' leading
// pages before handing a page out (kActiveKvHostStepPages at a time, DeviceKVPagePool::set_backing)
// and trim_host_backing() releases the RAM above the allocated extent. At tp 2 rank 1's pool
// (a mirror) reads and writes the same bytes: both ranks write identical K/V at the same addresses
// (appends, page copies and fills), each reads only after its own write in its stream order, and a
// rank's later write of other values to the same bytes (a page reused, a copy-on-write) never
// overtakes the peer's earlier one because the forward exchanges between the ranks before its
// first attention block. Every write to the pool's pages or rebinding of a table row invalidates
// the pool's staging region (the page pool's write listener).
class DsaKvCache {
public:
    DsaKvCache(DeviceSpan backing, const DsaKvCacheLayout& layout, SharedHostArena* host = nullptr,
               bool grows_host = false);

    DsaKvCache(const DsaKvCache&)            = delete;
    DsaKvCache& operator=(const DsaKvCache&) = delete;
    DsaKvCache(DsaKvCache&&)                 = delete;
    DsaKvCache& operator=(DsaKvCache&&)      = delete;

    [[nodiscard]] std::uint32_t max_context() const noexcept { return max_context_; }

    [[nodiscard]] std::uint32_t layers() const noexcept { return layers_; }

    [[nodiscard]] ops::DsaKvProfile profile() const noexcept { return profile_; }

    [[nodiscard]] DeviceKVPagePool& page_pool() noexcept { return pages_; }

    [[nodiscard]] const DeviceKVPagePool& page_pool() const noexcept { return pages_; }

    [[nodiscard]] KVExecutionTablePool& execution_tables() noexcept { return execution_tables_; }

    [[nodiscard]] const KVExecutionTablePool& execution_tables() const noexcept {
        return execution_tables_;
    }

    // The planes of `layer` with the batched execution tables (I32 [table_stride, rows]).
    [[nodiscard]] ops::DsaKvLayerView layer_view(std::uint32_t layer) const;

    // Active KV in RAM: the device region dsa_attention reads (null when the K/V are in VRAM).
    [[nodiscard]] const ops::DsaStagingRegion* staging() const noexcept {
        return staging_ ? &*staging_ : nullptr;
    }

    // Active KV in RAM, the pool that grows the Host planes: releases the RAM of the pages above
    // the allocated extent (rounded up to kActiveKvHostStepPages) after draining the devices of
    // the arena, between windows; returns the pages released (0 for any other pool).
    std::uint32_t trim_host_backing();

    // Physical RAM of the arena behind the Host planes (0 without one).
    [[nodiscard]] std::size_t host_physical_bytes() const noexcept;

private:
    void map_host_pages(std::uint32_t pages);
    void grow_host_backing(std::uint32_t pages);

    DeviceKVPagePool pages_;
    KVExecutionTablePool execution_tables_;
    std::uint32_t layers_         = 0;
    std::uint32_t max_context_    = 0;
    ops::DsaKvProfile profile_    = ops::DsaKvProfile::Fp8E4M3G128;
    std::size_t planes_per_layer_ = 0;
    SharedHostArena* host_        = nullptr;
    bool grows_host_              = false;
    std::vector<std::size_t> host_page_bytes_; // per arena range: one Host plane's page
    std::vector<std::size_t> host_mapped_;
    std::optional<ops::DsaStagingRegion> staging_;
    int staging_device_ = -1;
};

struct DecoderStateLayout {
    DsaKvCacheLayout text_kv;
    std::optional<DsaKvCacheLayout> mtp_kv;

    [[nodiscard]] std::size_t kv_payload_bytes() const noexcept;
    // Active KV in RAM: the address range of both pools' Host planes (0 when off).
    [[nodiscard]] std::size_t host_kv_bytes() const noexcept;
};

// Active KV in RAM: the Host K/V planes of both pools of a layout, one SharedHostArena per pool
// mapped for every rank's device (tp 2: the ranks share one copy in RAM), nothing backed yet.
// Every rank's DecoderState holds it; rank 0's pools grow and trim it.
class DsaHostKv {
public:
    DsaHostKv(std::span<const int> devices, const DecoderStateLayout& layout);

    [[nodiscard]] SharedHostArena* text() const noexcept { return text_.get(); }

    [[nodiscard]] SharedHostArena* mtp() const noexcept { return mtp_.get(); }

    [[nodiscard]] std::size_t physical_bytes() const noexcept;

private:
    std::unique_ptr<SharedHostArena> text_;
    std::unique_ptr<SharedHostArena> mtp_;
};

// Bytes per token of one pool layer: 660 FP8, 1 156 BF16.
[[nodiscard]] std::size_t dsa_kv_token_bytes(ops::DsaKvProfile profile);

[[nodiscard]] DecoderStateLayout plan_decoder_state(LayoutBuilder& builder,
                                                    const DecoderStateSpec& spec);

// The spec of `config` (the logical Text config: the KV is replicated at tp 2).
[[nodiscard]] DecoderStateSpec decoder_state_spec(const TextConfig& config, std::uint32_t capacity,
                                                  std::int32_t table_rows, bool enable_mtp);

// Active KV in RAM: the bytes the Host planes of a DecoderState of `spec` (spec.kv_ram_active;
// both pools) can grow to (their address range).
[[nodiscard]] std::size_t active_kv_host_plane_bytes(const DecoderStateSpec& spec);

struct DecoderState {
    // Before the pools: it backs their Host planes (active KV in RAM; null when off).
    std::shared_ptr<DsaHostKv> host_kv;
    DsaKvCache text_kv;
    std::optional<DsaKvCache> mtp_kv;

    // `host` backs the Host planes of a layout planned with kv_ram_active (the same object on
    // both ranks); `grows_host`: this rank hands out the pages (rank 0).
    DecoderState(DeviceSpan backing, const DecoderStateLayout& layout,
                 std::shared_ptr<DsaHostKv> host = nullptr, bool grows_host = true);

    [[nodiscard]] DsaKvCache* mtp_cache() noexcept;
    [[nodiscard]] const DsaKvCache* mtp_cache() const noexcept;
};

// The GDP state pool of one rank: `rank_config` is the rank's geometry
// (execution/tp.h at tp 2). Recurrent state FP32 [128, 64, heads] per layer and slot; the
// convolution keeps the last 3 q|k|v input columns (BF16), as the GDN fold expects.
inline constexpr std::int32_t kGdpConvStateWidth = 3;
[[nodiscard]] LinearAttentionStatePoolSpec gdp_state_spec(const TextConfig& rank_config,
                                                          std::int32_t slots);

// The ReplaySSM records of a verification round: 3 records per token and head
// (key BF16 [128, 3H, W, rows], value BF16 [64, 3H, W, rows], gate FP32 [2, 3H, W, rows]) and the
// convolution inputs BF16 [C, W, rows].
[[nodiscard]] GdnReplayRecordSpec gdp_replay_record_spec(const TextConfig& rank_config,
                                                         std::int32_t record_capacity,
                                                         std::int32_t width);

} // namespace ninfer::models::mistral5
