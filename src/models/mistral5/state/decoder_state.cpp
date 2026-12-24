#include "models/mistral5/state/decoder_state.h"

#include "core/device.h"
#include "core/device_scope.h"

#include <algorithm>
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

// The staging region of a pool with Host K/V planes, in the main persistent layout: it holds at
// least one layer of `region_tokens`. With `index` the K/V planes go there and also hold the whole
// pages of `page_tokens`.
DsaStagingLayout plan_staging(LayoutBuilder& builder, std::uint32_t layers,
                              ops::DsaKvProfile profile, const DecoderStateSpec& spec,
                              std::int32_t top_k, std::uint32_t region_tokens,
                              std::uint32_t page_tokens, LayoutBuilder* index) {
    const auto layer_planes = ops::dsa_kv_planes(profile);
    DsaStagingLayout out;
    const auto add_planes = [&](std::int32_t pages) {
        const auto plane = [&](const KVPlaneGeometry& g, const char* label) {
            return (index != nullptr ? *index : builder)
                .add_tensor(g.dtype, {g.leading_extent, kPagedKVPageSize, 1, pages}, 256, label);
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
    };
    out.state = plan_kv_staging(builder,
                                {.layers        = layers,
                                 .table_rows    = spec.kv_table_rows,
                                 .window        = spec.staging_window,
                                 .column_blocks = top_k, // every entry may name its own block
                                 .cache_blocks  = spec.staging_cache_blocks,
                                 .region_tokens = region_tokens,
                                 .page_tokens   = index != nullptr ? page_tokens : 0U,
                                 .statistics    = ops::kDsaStagingStatCount},
                                add_planes);
    return out;
}

// `planes`: the memory of the K/V planes.
ops::DsaStagingRegion bind_staging(const DsaStagingLayout& layout, DeviceSpan backing,
                                   DeviceSpan planes, ops::DsaKvProfile profile) {
    ops::DsaStagingRegion region{layout.state.bind(backing), {}};
    region.pages.k_codes      = layout.k_codes.bind(planes);
    region.pages.v_codes      = layout.v_codes.bind(planes);
    region.pages.k_scales     = layout.k_scales ? layout.k_scales->bind(planes) : Tensor();
    region.pages.v_scales     = layout.v_scales ? layout.v_scales->bind(planes) : Tensor();
    region.pages.block_tables = layout.state.block_table.bind(backing);
    region.pages.profile      = profile;
    return region;
}

// Active KV in RAM (`host_kv`): the K/V code and scale planes go to the Host layout, the indexer
// planes (the last two of every layer) stay; the staging region serves the pool's layers.
DsaKvCacheLayout plan_cache(LayoutBuilder& builder, std::uint32_t layers, std::uint32_t capacity,
                            std::int32_t table_rows, std::uint32_t physical_page_groups,
                            ops::DsaKvProfile profile, const DecoderStateSpec* host_kv = nullptr,
                            std::int32_t top_k = 0, std::uint32_t region_tokens = 0,
                            LayoutBuilder* index = nullptr) {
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
        plan_device_kv_page_pool(index != nullptr ? *index : builder,
                                 DeviceKVPagePoolSpec{.page_group_count = physical_page_groups,
                                                      .geometry         = std::move(geometry)},
                                 host ? &host_builder : nullptr);
    out.execution_tables = plan_kv_execution_tables(
        builder,
        KVExecutionTableSpec{.logical_page_capacity = logical_pages, .table_rows = table_rows});
    out.layers        = layers;
    out.max_context   = capacity;
    out.profile       = profile;
    out.elastic_index = index != nullptr;
    if (host) {
        out.host_bytes = host_builder.finish(2U << 20, "active KV Host planes");
        out.staging    = plan_staging(builder, layers, profile, *host_kv, top_k,
                                      std::min(region_tokens, capacity),
                                   region_tokens != 0 ? capacity : 0U, index);
    }
    return out;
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

DsaKvCache::DsaKvCache(DeviceSpan backing, const DsaKvCacheLayout& layout, ElasticArena* host,
                       bool grows_host, DeviceSpan index)
    : pages_(layout.elastic_index ? index : backing, layout.pages,
             host != nullptr ? host->span() : DeviceSpan{}),
      execution_tables_(backing, layout.execution_tables, pages_), layers_(layout.layers),
      max_context_(layout.max_context), profile_(layout.profile),
      planes_per_layer_(ops::dsa_kv_planes(layout.profile).size()) {
    if (pages_.plane_count() != layers_ * planes_per_layer_) {
        throw std::invalid_argument("DSA KV layer plane inventory is inconsistent");
    }
    if ((layout.host_bytes != 0) != (host != nullptr) ||
        (host != nullptr && (host->span().bytes != layout.host_bytes || !layout.staging))) {
        throw std::invalid_argument("DSA KV Host planes need their arena and staging region");
    }
    if (host == nullptr) { return; }
    if (grows_host) {
        pages_.set_host_backing(*host, kActiveKvHostStepPages, kActiveKvHostStepPages);
    }
    staging_ =
        bind_staging(*layout.staging, backing, layout.elastic_index ? index : backing, profile_);
    CUDA_CHECK(cudaGetDevice(&staging_device_));
    initialize_kv_staging(*staging_, staging_->pages.block_tables);
    // Every rewrite of committed page bytes or of a row's binding forgets the cached blocks.
    pages_.set_write_listener([this](cudaStream_t stream) {
        const ScopedCurrentDevice region_device(staging_device_);
        ops::dsa_staging_invalidate(*staging_, stream);
    });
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

DecoderStateLayout plan_decoder_state(LayoutBuilder& builder, const DecoderStateSpec& spec,
                                      LayoutBuilder* index) {
    if (index != nullptr && !spec.kv_ram_active) {
        throw std::invalid_argument("an elastic index arena needs the K/V in RAM");
    }
    // Active KV in RAM moves both pools' K/V; the Main region holds one layer of the context (up
    // to the region cap), the MTP region its decode cache and overflow only: its prompt columns
    // only append, and its few prefill columns stage the union of their selections.
    const DecoderStateSpec* host = spec.kv_ram_active ? &spec : nullptr;
    DecoderStateLayout layout;
    layout.text_kv = plan_cache(
        builder, spec.attention_layers, spec.capacity, spec.kv_table_rows,
        spec.text_physical_page_groups, spec.text_profile, host, spec.text_top_k,
        spec.staging_region_tokens != 0 ? spec.staging_region_tokens : spec.capacity, index);
    if (spec.enable_mtp) {
        layout.mtp_kv = plan_cache(builder, spec.mtp_layers, spec.capacity, spec.kv_table_rows,
                                   spec.mtp_physical_page_groups, spec.mtp_profile, host,
                                   spec.mtp_top_k, 0, index);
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
    : text_(make_host_kv_arena(devices, layout.text_kv.pages, layout.text_kv.host_bytes)),
      mtp_(layout.mtp_kv
               ? make_host_kv_arena(devices, layout.mtp_kv->pages, layout.mtp_kv->host_bytes)
               : nullptr) {
    if (!text_) { throw std::invalid_argument("active KV in RAM: the layout has no Host planes"); }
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
                           std::shared_ptr<DsaHostKv> host, bool grows_host, DeviceSpan index)
    : host_kv(std::move(host)),
      text_kv(backing, layout.text_kv, host_kv ? host_kv->text() : nullptr, grows_host, index) {
    if (layout.mtp_kv) {
        mtp_kv.emplace(backing, *layout.mtp_kv, host_kv ? host_kv->mtp() : nullptr, grows_host,
                       index);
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
