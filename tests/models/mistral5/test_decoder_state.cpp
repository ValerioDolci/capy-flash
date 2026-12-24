// Mistral 5 decoder state planning (models/mistral5/state/decoder_state.h), host only.
//
// 1. Bytes per token of the DSA pools: 660 per FP8 layer, 1 156 per BF16 layer;
//    the released geometry's Main pool (8 layers) and MTP pool (1 layer) planned for 4 lanes of
//    8 192 tokens hold at least that many bytes per page, plane by plane in ops::dsa_kv_planes
//    order.
// 2. The GDP state pool and the ReplaySSM records at tp 1 and tp 2.
// 3. Rejections: active KV in RAM, an empty pool.

#include "artifact/fixture.h"
#include "core/layout.h"
#include "models/mistral5/config.h"
#include "models/mistral5/execution/tp.h"
#include "models/mistral5/state/decoder_state.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace ninfer;
using namespace ninfer::models;
using artifact::Json;
using ninfer::test::artifact_fixture::rejects;
using ninfer::test::artifact_fixture::require;

mistral5::TextConfig config() {
    std::ifstream stream(std::string(NINFER_SOURCE_DIR "/tests/models/mistral5/params_real.json"));
    auto text             = Json::parse(stream);
    text["architectures"] = Json::array({"Mistral5ForCausalLM"});
    text["model_type"]    = "mistral5";
    return mistral5::parse_text_config(text);
}

void pools(const mistral5::TextConfig& c) {
    require(mistral5::dsa_kv_token_bytes(ops::DsaKvProfile::Fp8E4M3G128) == 660, "FP8 layer bytes");
    require(mistral5::dsa_kv_token_bytes(ops::DsaKvProfile::BFloat16) == 1156, "BF16 layer bytes");
    const auto spec = mistral5::decoder_state_spec(c, 8192, 4, true);
    require(spec.attention_layers == 8 && spec.mtp_layers == 1 && spec.enable_mtp &&
                spec.text_profile == ops::DsaKvProfile::Fp8E4M3G128 &&
                spec.mtp_profile == ops::DsaKvProfile::BFloat16 &&
                spec.text_physical_page_groups == 4 * 128,
            "spec of the released geometry");
    LayoutBuilder builder;
    const auto layout = mistral5::plan_decoder_state(builder, spec);
    require(layout.text_kv.pages.planes.size() == 8 * 6, "Main pool planes");
    require(layout.mtp_kv && layout.mtp_kv->pages.planes.size() == 4, "MTP pool planes");
    const std::size_t page_tokens = kPagedKVPageSize, pages = 4 * 128;
    require(layout.text_kv.payload_bytes() >= 8 * 660 * page_tokens * pages,
            "Main pool holds 5 280 bytes per token");
    require(layout.mtp_kv->payload_bytes() >= 1156 * page_tokens * pages,
            "MTP pool holds 1 156 bytes per token");
    const auto planes = ops::dsa_kv_planes(ops::DsaKvProfile::Fp8E4M3G128);
    for (std::size_t i = 0; i < layout.text_kv.pages.planes.size(); ++i) {
        require(layout.text_kv.pages.planes[i].geometry == planes[i % planes.size()],
                "plane order per layer");
    }
    const auto without = mistral5::decoder_state_spec(c, 8192, 4, false);
    LayoutBuilder other;
    require(!mistral5::plan_decoder_state(other, without).mtp_kv, "no MTP pool without MTP");
}

void gdp_state(const mistral5::TextConfig& c) {
    for (const int tp : {1, 2}) {
        const auto rank  = mistral5::execution::shard_text_config(c, tp);
        const auto state = mistral5::gdp_state_spec(rank, 3);
        const auto heads = 24 / tp;
        require(state.layers == 32 && state.conv_channels == 16896 / tp && state.conv_width == 3 &&
                    state.value_heads == heads && state.value_head_dim == 64 &&
                    state.key_head_dim == 128 && state.slot_count == 3 &&
                    state.conv_dtype == DType::BF16,
                "GDP state pool");
        const auto records = mistral5::gdp_replay_record_spec(rank, 2, 4);
        require(records.layers == 32 && records.record_capacity == 2 && records.width == 4 &&
                    records.conv_channels == 16896 / tp && records.qk_heads == 3 * heads &&
                    records.value_heads == 3 * heads && records.key_dim == 128 &&
                    records.value_dim == 64,
                "GDP replay records");
    }
}

// Active KV in RAM: K/V codes and scales of both pools in the Host layout (528 and 1 024 bytes
// per token and layer), the indexer planes in VRAM, a staging region per pool.
void host_planes(const mistral5::TextConfig& c) {
    const std::size_t page_tokens = kPagedKVPageSize, pages = 2 * 2048;
    auto spec           = mistral5::decoder_state_spec(c, 131072, 2, true);
    spec.kv_ram_active  = true;
    spec.staging_window = 4;
    LayoutBuilder builder;
    const auto layout = mistral5::plan_decoder_state(builder, spec);
    for (std::size_t i = 0; i < layout.text_kv.pages.planes.size(); ++i) {
        require(layout.text_kv.pages.planes[i].geometry.host == (i % 6 < 4), "Main Host planes");
    }
    for (std::size_t i = 0; i < layout.mtp_kv->pages.planes.size(); ++i) {
        require(layout.mtp_kv->pages.planes[i].geometry.host == (i < 2), "MTP Host planes");
    }
    require(layout.text_kv.host_bytes >= 8 * 528 * page_tokens * pages &&
                layout.text_kv.host_bytes < 8 * 528 * page_tokens * pages + (64U << 20),
            "Main Host planes hold 528 bytes per token and layer");
    require(layout.mtp_kv->host_bytes >= 1024 * page_tokens * pages, "MTP Host planes");
    require(layout.text_kv.payload_bytes() >= 8 * 132 * page_tokens * pages &&
                layout.text_kv.payload_bytes() < 8 * 132 * page_tokens * pages + (1U << 20),
            "only the indexer planes in VRAM");
    require(layout.text_kv.staging && layout.mtp_kv->staging, "a staging region per pool");
    const auto& text = layout.text_kv.staging->state;
    require(text.layers == 8 && text.table_rows == 2 && text.overflow_blocks == 4 * 2 * 2048 &&
                static_cast<std::uint64_t>(text.layers) * text.cache_blocks +
                        text.overflow_blocks >=
                    131072 / 4 &&
                text.cache_blocks % 16 == 0,
            "the Main region holds one layer of the context");
    const auto& mtp = layout.mtp_kv->staging->state;
    require(mtp.layers == 1 && mtp.cache_blocks == 4096 && mtp.overflow_blocks == 4 * 2 * 2048,
            "the MTP region holds its cache and overflow");
    require(mistral5::active_kv_host_plane_bytes(spec) ==
                layout.text_kv.host_bytes + layout.mtp_kv->host_bytes,
            "Host plane bytes");
    // 512k tokens: (131 072 - 8 192 overflow blocks) / 8 layers; capped at 64k: the default.
    auto deep           = mistral5::decoder_state_spec(c, 524288, 1, true);
    deep.kv_ram_active  = true;
    deep.staging_window = 4;
    LayoutBuilder other;
    require(mistral5::plan_decoder_state(other, deep).text_kv.staging->state.cache_blocks == 15360,
            "the region grows with the context");
    deep.staging_region_tokens = 65536;
    require(mistral5::plan_decoder_state(other, deep).text_kv.staging->state.cache_blocks == 4096,
            "the region cap");
    // Elastic indexer keys: the staging planes join them and reach the capacity past the cap.
    LayoutBuilder main, index;
    const auto elastic  = mistral5::plan_decoder_state(main, deep, &index);
    const auto& staging = elastic.text_kv.staging->state;
    require(staging.cache_blocks == 4096 && staging.total_pages() == 524288 / kPagedKVPageSize &&
                staging.fixed_pages() == (8 * 4096 + 4 * 2048) / 16,
            "elastic staging pages reach the capacity");
}

void rejections(const mistral5::TextConfig& c) {
    auto spec           = mistral5::decoder_state_spec(c, 8192, 1, false);
    spec.kv_ram_active  = true;
    spec.staging_window = 0;
    LayoutBuilder builder;
    rejects<std::invalid_argument>([&] { (void)mistral5::plan_decoder_state(builder, spec); },
                                   "active KV in RAM without a decode window");
    spec                  = mistral5::decoder_state_spec(c, 8192, 1, false);
    spec.attention_layers = 0;
    rejects<std::invalid_argument>([&] { (void)mistral5::plan_decoder_state(builder, spec); },
                                   "empty pool");
}

} // namespace

int main() {
    try {
        const auto c = config();
        pools(c);
        gdp_state(c);
        host_planes(c);
        rejections(c);
        std::cout << "OK mistral5 decoder state\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
