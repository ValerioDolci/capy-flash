#include "models/mistral5/state/decoder_state.h"

#include "core/device.h"
#include "core/device_scope.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::mistral5 {
namespace {

std::int32_t checked(std::uint64_t value, const char* what) {
    if (value == 0 || value > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(std::string(what) + " is outside the Tensor domain");
    }
    return static_cast<std::int32_t>(value);
}

constexpr std::uint32_t kStagingDefaultCacheBlocks = 4096; // 16k tokens per layer
constexpr std::int32_t kStagingBlocksPerPage       = kPagedKVPageSize / 4;

std::int32_t round_up_blocks(std::uint64_t blocks) {
    const std::uint64_t rounded = (blocks + kStagingBlocksPerPage - 1) / kStagingBlocksPerPage *
                                  static_cast<std::uint64_t>(kStagingBlocksPerPage);
    if (rounded == 0 ||
        rounded > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("DSA staging region block count is invalid");
    }
    return static_cast<std::int32_t>(rounded);
}

// The staging region of a pool with Host K/V planes: cache slots of every layer, the overflow
// area, then the identity table and the cache metadata, all in the main persistent layout. With
// `region_tokens` the cache grows until the region holds one layer of that many tokens.
DsaStagingLayout plan_staging(LayoutBuilder& builder, std::uint32_t layers,
                              ops::DsaKvProfile profile, const DecoderStateSpec& spec,
                              std::int32_t top_k, std::uint32_t region_tokens) {
    if (spec.staging_window <= 0 || top_k <= 0 || spec.kv_table_rows <= 0) {
        throw std::invalid_argument(
            "DSA staging region needs the decode window, the selection and the table rows");
    }
    DsaStagingLayout out;
    out.layers     = static_cast<std::int32_t>(layers);
    out.table_rows = spec.kv_table_rows;
    // Every entry of every column of a decode/verify call may overflow.
    out.overflow_blocks = round_up_blocks(static_cast<std::uint64_t>(spec.staging_window) *
                                          static_cast<std::uint64_t>(spec.kv_table_rows) *
                                          static_cast<std::uint64_t>(top_k));
    const std::uint64_t region_blocks = (static_cast<std::uint64_t>(region_tokens) + 3U) / 4U;
    const std::uint64_t needed =
        region_blocks > static_cast<std::uint64_t>(out.overflow_blocks)
            ? (region_blocks - static_cast<std::uint64_t>(out.overflow_blocks) + layers - 1U) /
                  layers
            : 1U;
    out.cache_blocks           = round_up_blocks(std::max<std::uint64_t>(
        needed,
        spec.staging_cache_blocks != 0 ? spec.staging_cache_blocks : kStagingDefaultCacheBlocks));
    const std::uint64_t blocks = static_cast<std::uint64_t>(out.layers) * out.cache_blocks +
                                 static_cast<std::uint64_t>(out.overflow_blocks);
    const std::uint64_t pages64 = blocks / static_cast<std::uint64_t>(kStagingBlocksPerPage);
    if (pages64 > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("DSA staging region page count exceeds int32");
    }
    const auto pages        = static_cast<std::int32_t>(pages64);
    const auto layer_planes = ops::dsa_kv_planes(profile);
    const auto plane        = [&](const KVPlaneGeometry& g, const char* label) {
        return builder.add_tensor(g.dtype, {g.leading_extent, kPagedKVPageSize, 1, pages}, 256,
                                         label);
    };
    if (profile == ops::DsaKvProfile::Fp8E4M3G128) {
        out.k_codes  = plane(layer_planes[0], "DSA staging region K codes");
        out.k_scales = plane(layer_planes[1], "DSA staging region K scales");
        out.v_codes  = plane(layer_planes[2], "DSA staging region V codes");
        out.v_scales = plane(layer_planes[3], "DSA staging region V scales");
    } else {
        out.k_codes = plane(layer_planes[0], "DSA staging region K");
        out.v_codes = plane(layer_planes[1], "DSA staging region V");
    }
    const std::int32_t slots = out.layers * out.cache_blocks;
    out.block_table = builder.add_tensor(DType::I32, {pages, 1}, 256, "DSA staging identity table");
    out.table_row =
        builder.add_tensor(DType::I32, {out.table_rows}, 256, "DSA staging identity rows");
    out.tags     = builder.add_tensor(DType::I64, {slots}, 256, "DSA staging tags");
    out.claims   = builder.add_tensor(DType::I64, {slots}, 256, "DSA staging claims");
    out.counters = builder.add_tensor(DType::I32, {out.layers * ops::kDsaStagingCounterWords}, 256,
                                      "DSA staging counters");
    out.row_starts = builder.add_tensor(DType::I32, {out.layers * out.table_rows}, 256,
                                        "DSA staging row starts");
    out.stats      = builder.add_tensor(DType::I64, {out.layers * ops::kDsaStagingStatCount}, 256,
                                        "DSA staging statistics");
    return out;
}

ops::DsaStagingRegion bind_staging(const DsaStagingLayout& layout, DeviceSpan backing,
                                   ops::DsaKvProfile profile) {
    ops::DsaStagingRegion region;
    region.pages.k_codes      = layout.k_codes.bind(backing);
    region.pages.v_codes      = layout.v_codes.bind(backing);
    region.pages.k_scales     = layout.k_scales ? layout.k_scales->bind(backing) : Tensor();
    region.pages.v_scales     = layout.v_scales ? layout.v_scales->bind(backing) : Tensor();
    region.pages.block_tables = layout.block_table.bind(backing);
    region.pages.profile      = profile;
    region.table_row          = layout.table_row.bind(backing);
    region.tags               = layout.tags.bind(backing);
    region.claims             = layout.claims.bind(backing);
    region.counters           = layout.counters.bind(backing);
    region.row_starts         = layout.row_starts.bind(backing);
    region.stats              = layout.stats.bind(backing);
    region.layers             = layout.layers;
    region.table_rows         = layout.table_rows;
    region.cache_blocks       = layout.cache_blocks;
    region.overflow_blocks    = layout.overflow_blocks;
    return region;
}

// Active KV in RAM (`host_kv`): the K/V code and scale planes go to the Host layout, the indexer
// planes (the last two of every layer) stay; the staging region serves the pool's layers.
DsaKvCacheLayout plan_cache(LayoutBuilder& builder, std::uint32_t layers, std::uint32_t capacity,
                            std::int32_t table_rows, std::uint32_t physical_page_groups,
                            ops::DsaKvProfile profile, const DecoderStateSpec* host_kv = nullptr,
                            std::int32_t top_k = 0, std::uint32_t region_tokens = 0) {
    if (layers == 0 || capacity == 0 || table_rows <= 0) {
        throw std::invalid_argument("DSA KV cache geometry is invalid");
    }
    const std::uint32_t logical_pages = kv_pages_for_tokens(capacity);
    if (physical_page_groups < logical_pages) {
        throw std::invalid_argument("DSA KV physical pages are below logical capacity");
    }
    const bool host   = host_kv != nullptr;
    auto layer_planes = ops::dsa_kv_planes(profile);
    for (std::size_t i = 0; i + 2 < layer_planes.size(); ++i) { layer_planes[i].host = host; }
    KVPageGeometry geometry;
    geometry.planes.reserve(layers * layer_planes.size());
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        geometry.planes.insert(geometry.planes.end(), layer_planes.begin(), layer_planes.end());
    }
    LayoutBuilder host_builder;
    DsaKvCacheLayout out;
    out.pages =
        plan_device_kv_page_pool(builder,
                                 DeviceKVPagePoolSpec{.page_group_count = physical_page_groups,
                                                      .geometry         = std::move(geometry)},
                                 host ? &host_builder : nullptr);
    out.execution_tables = plan_kv_execution_tables(
        builder,
        KVExecutionTableSpec{.logical_page_capacity = logical_pages, .table_rows = table_rows});
    out.layers      = layers;
    out.max_context = capacity;
    out.profile     = profile;
    if (host) {
        out.host_bytes = host_builder.finish(2U << 20, "active KV Host planes");
        out.staging    = plan_staging(builder, layers, profile, *host_kv, top_k,
                                      std::min(region_tokens, capacity));
    }
    return out;
}

std::unique_ptr<SharedHostArena> make_host_arena(std::span<const int> devices,
                                                 const DsaKvCacheLayout& layout) {
    if (layout.host_bytes == 0) { return nullptr; }
    std::vector<ElasticRangeSpec> ranges;
    for (const DeviceKVPlaneLayout& plane : layout.pages.planes) {
        if (!plane.geometry.host) { continue; }
        ranges.push_back(ElasticRangeSpec{.offset = plane.storage.region.offset,
                                          .bytes  = plane.storage.region.bytes,
                                          .mapped = 0});
    }
    try {
        return std::make_unique<SharedHostArena>(devices, layout.host_bytes, ranges);
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string("active KV in RAM: reserving the Host KV planes "
                                             "failed (") +
                                 error.what() + ")");
    }
}

} // namespace

std::size_t dsa_kv_token_bytes(ops::DsaKvProfile profile) {
    std::size_t bytes = 0;
    for (const auto& plane : ops::dsa_kv_planes(profile)) {
        bytes += static_cast<std::size_t>(plane.leading_extent) *
                 static_cast<std::size_t>(plane.head_extent) * dtype_size(plane.dtype);
    }
    return bytes;
}

DsaKvCache::DsaKvCache(DeviceSpan backing, const DsaKvCacheLayout& layout, SharedHostArena* host,
                       bool grows_host)
    : pages_(backing, layout.pages, host != nullptr ? host->span() : DeviceSpan{}),
      execution_tables_(backing, layout.execution_tables, pages_), layers_(layout.layers),
      max_context_(layout.max_context), profile_(layout.profile),
      planes_per_layer_(ops::dsa_kv_planes(layout.profile).size()), host_(host),
      grows_host_(grows_host && host != nullptr) {
    if (pages_.plane_count() != layers_ * planes_per_layer_) {
        throw std::invalid_argument("DSA KV layer plane inventory is inconsistent");
    }
    if ((layout.host_bytes != 0) != (host != nullptr) ||
        (host != nullptr && (host->span().bytes != layout.host_bytes || !layout.staging))) {
        throw std::invalid_argument("DSA KV Host planes need their arena and staging region");
    }
    if (host_ == nullptr) { return; }
    for (std::size_t index = 0; index < pages_.plane_count(); ++index) {
        if (!pages_.geometry().planes[index].host) { continue; }
        const std::size_t range = host_page_bytes_.size();
        const Tensor& plane     = pages_.plane(index);
        if (range >= host_->range_count() ||
            static_cast<const std::byte*>(plane.data) !=
                static_cast<const std::byte*>(host_->span().data) + host_->range(range).offset ||
            host_->range(range).bytes !=
                static_cast<std::size_t>(plane.nb[3]) * pages_.capacity_pages()) {
            throw std::invalid_argument("DSA KV Host arena ranges are not the pool's Host planes");
        }
        host_page_bytes_.push_back(static_cast<std::size_t>(plane.nb[3]));
    }
    if (host_page_bytes_.size() != host_->range_count()) {
        throw std::invalid_argument("DSA KV Host arena ranges are not the pool's Host planes");
    }
    host_mapped_.assign(host_page_bytes_.size(), 0);
    if (grows_host_) {
        const std::uint32_t initial = std::min(kActiveKvHostStepPages, pages_.capacity_pages());
        map_host_pages(initial);
        pages_.set_backing(initial, [this](std::uint32_t pages) { grow_host_backing(pages); });
    }
    staging_ = bind_staging(*layout.staging, backing, profile_);
    CUDA_CHECK(cudaGetDevice(&staging_device_));
    const std::int32_t pages = staging_->total_pages();
    std::vector<std::int32_t> identity(static_cast<std::size_t>(pages));
    for (std::int32_t i = 0; i < pages; ++i) { identity[static_cast<std::size_t>(i)] = i; }
    CUDA_CHECK(cudaMemcpy(staging_->pages.block_tables.data, identity.data(),
                          identity.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(staging_->table_row.data, 0, staging_->table_row.bytes()));
    CUDA_CHECK(cudaMemset(staging_->tags.data, 0xFF, staging_->tags.bytes()));
    CUDA_CHECK(cudaMemset(staging_->claims.data, 0, staging_->claims.bytes()));
    CUDA_CHECK(cudaMemset(staging_->row_starts.data, 0, staging_->row_starts.bytes()));
    CUDA_CHECK(cudaMemset(staging_->stats.data, 0, staging_->stats.bytes()));
    std::vector<std::int32_t> counters(
        static_cast<std::size_t>(staging_->layers) * ops::kDsaStagingCounterWords, 0);
    for (std::int32_t layer = 0; layer < staging_->layers; ++layer) {
        // Epoch 1: zeroed claims never match.
        counters[static_cast<std::size_t>(layer) * ops::kDsaStagingCounterWords] = 1;
    }
    CUDA_CHECK(cudaMemcpy(staging_->counters.data, counters.data(),
                          counters.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
    // Every rewrite of committed page bytes or of a row's binding forgets the cached blocks.
    pages_.set_write_listener([this](cudaStream_t stream) {
        const ScopedCurrentDevice region_device(staging_device_);
        ops::dsa_staging_invalidate(*staging_, stream);
    });
}

void DsaKvCache::map_host_pages(std::uint32_t pages) {
    for (std::size_t r = 0; r < host_mapped_.size(); ++r) {
        host_mapped_[r] = host_page_bytes_[r] * pages;
    }
    try {
        // Newly backed granules are zeroed and complete before this returns; released ones wait
        // for every device of the arena to drain (SharedHostArena::set_mapped).
        host_->set_mapped(host_mapped_, nullptr);
    } catch (const std::exception& error) {
        for (std::size_t r = 0; r < host_mapped_.size(); ++r) {
            host_mapped_[r] = host_->range(r).mapped;
        }
        char what[96];
        std::snprintf(what, sizeof what, "%.1f MiB for %u pages",
                      static_cast<double>(host_->physical_bytes()) / 1048576.0, pages);
        throw std::runtime_error(std::string("active KV in RAM: backing the Host KV planes (") +
                                 what + ") failed: " + error.what() +
                                 "; lower --max-context or free RAM");
    }
}

void DsaKvCache::grow_host_backing(std::uint32_t pages) {
    const std::uint32_t stepped = std::min((pages + kActiveKvHostStepPages - 1U) /
                                               kActiveKvHostStepPages * kActiveKvHostStepPages,
                                           pages_.capacity_pages());
    map_host_pages(stepped);
    pages_.set_backed_pages(stepped);
}

std::uint32_t DsaKvCache::trim_host_backing() {
    if (!grows_host_) { return 0; }
    const std::uint32_t extent = pages_.allocated_extent();
    const std::uint32_t target = std::min((extent + kActiveKvHostStepPages - 1U) /
                                              kActiveKvHostStepPages * kActiveKvHostStepPages,
                                          pages_.capacity_pages());
    const std::uint32_t before = pages_.backed_pages();
    if (target >= before) { return 0; }
    map_host_pages(target);
    pages_.set_backed_pages(target);
    return before - target;
}

std::size_t DsaKvCache::host_physical_bytes() const noexcept {
    return host_ != nullptr ? host_->physical_bytes() : 0;
}

ops::DsaKvLayerView DsaKvCache::layer_view(std::uint32_t layer) const {
    if (layer >= layers_) { throw std::out_of_range("DSA KV layer is outside the pool"); }
    const std::size_t base = static_cast<std::size_t>(layer) * planes_per_layer_;
    const auto plane       = [&](std::size_t i) { return pages_.plane(base + i); };
    ops::DsaKvLayerView view;
    view.profile = profile_;
    if (profile_ == ops::DsaKvProfile::Fp8E4M3G128) {
        // k_codes, k_scales, v_codes, v_scales, index_codes, index_scales (ops::dsa_kv_planes).
        view.k_codes      = plane(0);
        view.k_scales     = plane(1);
        view.v_codes      = plane(2);
        view.v_scales     = plane(3);
        view.index_codes  = plane(4);
        view.index_scales = plane(5);
    } else {
        view.k_codes      = plane(0);
        view.v_codes      = plane(1);
        view.index_codes  = plane(2);
        view.index_scales = plane(3);
    }
    view.block_tables = execution_tables_.matrix();
    return view;
}

std::size_t DecoderStateLayout::kv_payload_bytes() const noexcept {
    return text_kv.payload_bytes() + (mtp_kv ? mtp_kv->payload_bytes() : 0);
}

std::size_t DecoderStateLayout::host_kv_bytes() const noexcept {
    return text_kv.host_bytes + (mtp_kv ? mtp_kv->host_bytes : 0);
}

DecoderStateLayout plan_decoder_state(LayoutBuilder& builder, const DecoderStateSpec& spec) {
    // Active KV in RAM moves both pools' K/V; the Main region holds one layer of the context (up
    // to the region cap), the MTP region its decode cache and overflow only: its prompt columns
    // only append, and its few prefill columns stage the union of their selections.
    const DecoderStateSpec* host = spec.kv_ram_active ? &spec : nullptr;
    DecoderStateLayout layout;
    layout.text_kv =
        plan_cache(builder, spec.attention_layers, spec.capacity, spec.kv_table_rows,
                   spec.text_physical_page_groups, spec.text_profile, host, spec.text_top_k,
                   spec.staging_region_tokens != 0 ? spec.staging_region_tokens : spec.capacity);
    if (spec.enable_mtp) {
        layout.mtp_kv =
            plan_cache(builder, spec.mtp_layers, spec.capacity, spec.kv_table_rows,
                       spec.mtp_physical_page_groups, spec.mtp_profile, host, spec.mtp_top_k, 0);
    }
    return layout;
}

std::size_t active_kv_host_plane_bytes(const DecoderStateSpec& spec) {
    if (!spec.kv_ram_active) {
        throw std::invalid_argument("active KV Host planes need a kv_ram_active spec");
    }
    LayoutBuilder scratch;
    return plan_decoder_state(scratch, spec).host_kv_bytes();
}

DsaHostKv::DsaHostKv(std::span<const int> devices, const DecoderStateLayout& layout)
    : text_(make_host_arena(devices, layout.text_kv)),
      mtp_(layout.mtp_kv ? make_host_arena(devices, *layout.mtp_kv) : nullptr) {
    if (!text_) { throw std::invalid_argument("active KV in RAM: the layout has no Host planes"); }
}

std::size_t DsaHostKv::physical_bytes() const noexcept {
    return (text_ ? text_->physical_bytes() : 0) + (mtp_ ? mtp_->physical_bytes() : 0);
}

DecoderStateSpec decoder_state_spec(const TextConfig& config, std::uint32_t capacity,
                                    std::int32_t table_rows, bool enable_mtp) {
    const std::uint32_t pages =
        kv_pages_for_tokens(capacity) * static_cast<std::uint32_t>(table_rows);
    DecoderStateSpec spec;
    spec.attention_layers          = config.count(Mixer::Attention);
    spec.mtp_layers                = enable_mtp ? config.mtp_layers : 0;
    spec.capacity                  = capacity;
    spec.kv_table_rows             = table_rows;
    spec.text_physical_page_groups = pages;
    spec.mtp_physical_page_groups  = enable_mtp ? pages : 0;
    spec.enable_mtp                = enable_mtp;
    spec.text_profile =
        config.dsa.fp8_kv_cache ? ops::DsaKvProfile::Fp8E4M3G128 : ops::DsaKvProfile::BFloat16;
    spec.mtp_profile =
        config.mtp_dsa.fp8_kv_cache ? ops::DsaKvProfile::Fp8E4M3G128 : ops::DsaKvProfile::BFloat16;
    spec.text_top_k = static_cast<std::int32_t>(config.dsa.top_k);
    spec.mtp_top_k  = static_cast<std::int32_t>(config.mtp_dsa.top_k);
    return spec;
}

DecoderState::DecoderState(DeviceSpan backing, const DecoderStateLayout& layout,
                           std::shared_ptr<DsaHostKv> host, bool grows_host)
    : host_kv(std::move(host)),
      text_kv(backing, layout.text_kv, host_kv ? host_kv->text() : nullptr, grows_host) {
    if (layout.mtp_kv) {
        mtp_kv.emplace(backing, *layout.mtp_kv, host_kv ? host_kv->mtp() : nullptr, grows_host);
    }
}

DsaKvCache* DecoderState::mtp_cache() noexcept { return mtp_kv ? &*mtp_kv : nullptr; }

const DsaKvCache* DecoderState::mtp_cache() const noexcept { return mtp_kv ? &*mtp_kv : nullptr; }

LinearAttentionStatePoolSpec gdp_state_spec(const TextConfig& rank_config, std::int32_t slots) {
    LinearAttentionStatePoolSpec spec;
    spec.layers         = rank_config.count(Mixer::Gdp);
    spec.conv_channels  = checked(rank_config.gdp_conv_channels(), "GDP convolution channels");
    spec.conv_width     = kGdpConvStateWidth;
    spec.value_heads    = checked(rank_config.gdp_heads, "GDP heads");
    spec.value_head_dim = checked(rank_config.gdp_value_dim, "GDP value width");
    spec.key_head_dim   = checked(rank_config.gdp_key_dim, "GDP key width");
    spec.slot_count     = slots;
    spec.conv_dtype     = DType::BF16;
    return spec;
}

GdnReplayRecordSpec gdp_replay_record_spec(const TextConfig& rank_config,
                                           std::int32_t record_capacity, std::int32_t width) {
    GdnReplayRecordSpec spec;
    spec.layers          = checked(rank_config.count(Mixer::Gdp), "GDP layers");
    spec.record_capacity = record_capacity;
    spec.width           = width;
    spec.conv_channels   = checked(rank_config.gdp_conv_channels(), "GDP convolution channels");
    spec.qk_heads =
        checked(std::uint64_t(rank_config.gdp_heads) * rank_config.gdp_householder, "GDP records");
    spec.value_heads = spec.qk_heads;
    spec.key_dim     = checked(rank_config.gdp_key_dim, "GDP key width");
    spec.value_dim   = checked(rank_config.gdp_value_dim, "GDP value width");
    return spec;
}

} // namespace ninfer::models::mistral5
