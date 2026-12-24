// Pins every host value the Qwen Vision path derives from media, as hashes recorded from the
// current implementation: prepared prompts (tokens, token types, M-RoPE positions, items, patch
// payloads, preparation statistics, prompt identity), token counts, the media cache counters, the
// budget refusals, the Vision control tables, the prefix shortlist digests, the resident prefix
// rule and the disk tier's identity. A move of this code must leave every hash unchanged: the
// patches and tables are what the tower and the prefill consume, and the digests and identities
// are what prefix reuse and the disk cache match (a changed disk identity misses every saved file).
//
// `--print` writes the computed table in the form of kExpected.
#include "models/qwen3_5/config.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/frontend/test_access.h"
#include "models/qwen3_5/frontend_fixture.h"
#include "models/context/storage/prefix_identity.h"
#include "models/context/storage/disk_identity.h"
#include "models/qwen3_5/program/vision_control.h"
#include "models/vision/prefill_plan.h"
#include "models/vision/prompt_media.h"
#include "ninfer/types.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <iterator>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace q       = ninfer::models::qwen3_5;
namespace context = ninfer::models::context;
namespace vision  = ninfer::models::vision;
using namespace qwen3_5_fixture;

// FNV-1a over a typed serialization: every value is written at a fixed width and every sequence
// with its length, so two different value sequences cannot serialize to the same bytes.
class Hash {
public:
    void bytes(const void* data, std::size_t size) {
        const auto* p = static_cast<const std::uint8_t*>(data);
        for (std::size_t i = 0; i < size; ++i) {
            value_ ^= p[i];
            value_ *= 0x100000001b3ULL;
        }
    }

    void u64(std::uint64_t v) { bytes(&v, sizeof(v)); }

    void i64(std::int64_t v) { u64(static_cast<std::uint64_t>(v)); }

    void f64(double v) { u64(std::bit_cast<std::uint64_t>(v)); }

    void f32(float v) { u64(std::bit_cast<std::uint32_t>(v)); }

    void text(std::string_view v) {
        u64(v.size());
        bytes(v.data(), v.size());
    }

    template <class T, class F>
    void each(std::span<const T> values, F&& item) {
        u64(values.size());
        for (const T& v : values) { item(v); }
    }

    [[nodiscard]] std::uint64_t value() const noexcept { return value_; }

private:
    std::uint64_t value_ = 0xcbf29ce484222325ULL;
};

struct Entry {
    std::string_view name;
    std::uint64_t hash;
};

// Recorded from this implementation with --print.
constexpr Entry kExpected[] = {
    {"one_image/tokens", 0x6508df41ae7ea068ULL},
    {"one_image/token_types", 0xa3bc2f876ec2b19fULL},
    {"one_image/positions", 0x3c274f7be9792b5dULL},
    {"one_image/items", 0xc349bf2a4b4ff3e0ULL},
    {"one_image/payloads", 0xd3a9ec0525680004ULL},
    {"one_image/stats", 0x52ae206ae5bc3593ULL},
    {"one_image/prompt_identity", 0xe79fefa21cb26915ULL},
    {"one_image/control", 0xc681708388d1a2c3ULL},
    {"one_image/shortlist_digests", 0x1a717a75e3712f18ULL},
    {"one_image/prefix_rule", 0x4962ba51ae1abedeULL},
    {"one_image/disk_identity", 0xa3a26d4f9a9b95c1ULL},
    {"conversation/tokens", 0xcf9d0596fcd33c68ULL},
    {"conversation/token_types", 0x46af5f474f872580ULL},
    {"conversation/positions", 0x796d46636b5d065bULL},
    {"conversation/items", 0x1b8282aa249be05bULL},
    {"conversation/payloads", 0xa6644d5bbf2029d6ULL},
    {"conversation/stats", 0xc38cc48ea02fadd3ULL},
    {"conversation/prompt_identity", 0xd1df2810fd3edac9ULL},
    {"conversation/control", 0xd599c55521cd91e2ULL},
    {"conversation/shortlist_digests", 0x4541f18667807e78ULL},
    {"conversation/prefix_rule", 0xfb8d2ab6c79cf840ULL},
    {"conversation/disk_identity", 0x482adca44ff1e02dULL},
    {"video/tokens", 0x141bb90240d4687dULL},
    {"video/token_types", 0xb186ca0b607e825dULL},
    {"video/positions", 0xb6a1fd4e542354c8ULL},
    {"video/items", 0x18ac4dc102dd0ecfULL},
    {"video/payloads", 0x7a2e8000bbaba5c8ULL},
    {"video/stats", 0xce462fa8b7fd3a5aULL},
    {"video/prompt_identity", 0x8f2cac4a76d97d95ULL},
    {"video/control", 0x70cdafb224d04e38ULL},
    {"video/shortlist_digests", 0xf481b39d925ea749ULL},
    {"video/prefix_rule", 0x8ca685fcee3a02dcULL},
    {"video/disk_identity", 0x6fea5d61146329e0ULL},
    {"item_ceiling_256/tokens", 0x29e0386c39f17605ULL},
    {"item_ceiling_256/token_types", 0xbb1ce07ac64853ddULL},
    {"item_ceiling_256/positions", 0xe307ed4d55d50218ULL},
    {"item_ceiling_256/items", 0x20baf101925bec00ULL},
    {"item_ceiling_256/payloads", 0x8835a9241f954395ULL},
    {"item_ceiling_256/stats", 0xd824a19d4215dda0ULL},
    {"item_ceiling_256/prompt_identity", 0x3d30ef0478abac95ULL},
    {"item_ceiling_256/control", 0x60c1bb0394127297ULL},
    {"item_ceiling_256/shortlist_digests", 0x7702f1c89ea6131eULL},
    {"item_ceiling_256/prefix_rule", 0x5d2e94894ca96f3cULL},
    {"item_ceiling_256/disk_identity", 0x1df2dd756f9e1385ULL},
    {"media_cache", 0xa5e35a2d2660ed84ULL},
    {"prompt_ceiling_64", 0x4357c95844c43f83ULL},
    {"prompt_ceiling_64_fits", 0xe46b5fa5c05422d9ULL},
    {"reject_oversized", 0x7c309eb3276c64a5ULL},
};

struct Result {
    std::string name;
    std::uint64_t hash;
};

std::vector<Result> results;

void record(const std::string& name, const Hash& hash) { results.push_back({name, hash.value()}); }

// ---- inputs ------------------------------------------------------------------------------------

std::vector<std::uint8_t> pattern_ppm(int width, int height, int a, int b, int c) {
    const std::string header =
        "P6\n" + std::to_string(width) + ' ' + std::to_string(height) + "\n255\n";
    std::vector<std::uint8_t> ppm(header.begin(), header.end());
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            ppm.push_back(static_cast<std::uint8_t>((x * a + y * b) & 0xff));
            ppm.push_back(static_cast<std::uint8_t>((x * b + y * c + 17) & 0xff));
            ppm.push_back(static_cast<std::uint8_t>((x * c ^ y * a) & 0xff));
        }
    }
    return ppm;
}

// Five 4:4:4 frames at 2 frames per second, each a shifted pattern.
std::vector<std::uint8_t> pattern_y4m() {
    constexpr int kWidth = 96, kHeight = 64, kFrames = 5;
    const std::string header = "YUV4MPEG2 W96 H64 F2:1 Ip A1:1 C444\n";
    std::vector<std::uint8_t> out(header.begin(), header.end());
    for (int frame = 0; frame < kFrames; ++frame) {
        const std::string marker = "FRAME\n";
        out.insert(out.end(), marker.begin(), marker.end());
        for (int plane = 0; plane < 3; ++plane) {
            for (int y = 0; y < kHeight; ++y) {
                for (int x = 0; x < kWidth; ++x) {
                    const int luma   = 16 + ((x * 3 + y * 5 + frame * 29) % 220);
                    const int chroma = 64 + ((x * (plane + 1) + y * 7 + frame * 13) % 128);
                    out.push_back(static_cast<std::uint8_t>(plane == 0 ? luma : chroma));
                }
            }
        }
    }
    return out;
}

ninfer::MessagePart
media_part(ninfer::MediaKind kind, std::vector<std::uint8_t> bytes, std::string media_type,
           std::string name,
           ninfer::ImageResizePolicy policy = ninfer::ImageResizePolicy::Downsize) {
    ninfer::MessagePart part;
    part.kind                      = ninfer::MessagePartKind::Media;
    part.media.kind                = kind;
    part.media.bytes               = std::move(bytes);
    part.media.media_type          = std::move(media_type);
    part.media.source_name         = std::move(name);
    part.media.image_resize_policy = policy;
    return part;
}

ninfer::MessagePart
image_part(std::vector<std::uint8_t> bytes, std::string name,
           ninfer::ImageResizePolicy policy = ninfer::ImageResizePolicy::Downsize) {
    return media_part(ninfer::MediaKind::Image, std::move(bytes), "image/x-portable-pixmap",
                      std::move(name), policy);
}

ninfer::MessagePart text_part(std::string text) {
    return ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = std::move(text), .media = {}};
}

ninfer::ChatMessage message(ninfer::ChatRole role, std::vector<ninfer::MessagePart> parts) {
    ninfer::ChatMessage out;
    out.role  = role;
    out.parts = std::move(parts);
    return out;
}

ninfer::PromptInput input(std::vector<ninfer::ChatMessage> messages) {
    ninfer::PromptInput out;
    out.messages = std::move(messages);
    return out;
}

ninfer::PromptInput one_image() {
    return input({message(ninfer::ChatRole::User,
                          {image_part(gradient_ppm(), "gradient.ppm"), text_part("describe")})});
}

// Three distinct pictures over two user turns: a resize up (97x41 is under the minimum area), a
// resize to the 32-pixel grid (300x170), and the 64x64 gradient after an assistant reply. Explicit
// cache markers sit next to the pictures (before and after a part, after a message), so the
// prepared frontiers pass the Vision item rule.
ninfer::PromptInput conversation() {
    ninfer::PromptInput out = input({
        message(ninfer::ChatRole::System, {text_part("You look at pictures.")}),
        message(ninfer::ChatRole::User,
                {text_part("first"), image_part(pattern_ppm(97, 41, 5, 11, 3), "small.ppm"),
                 text_part("second"), image_part(pattern_ppm(300, 170, 7, 2, 13), "wide.ppm")}),
        message(ninfer::ChatRole::Assistant, {text_part("Two patterns.")}),
        message(ninfer::ChatRole::User,
                {image_part(gradient_ppm(), "gradient.ppm"), text_part("and this one?")}),
    });
    const auto part_marker  = [](std::uint32_t message, std::uint32_t parts) {
        return ninfer::PromptCacheMarker{.after_message_count = message,
                                          .location =
                                             ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
                                          .after_message_part_count = parts};
    };
    out.context_cache.markers = {part_marker(2, 1), part_marker(2, 2), part_marker(4, 1),
                                 ninfer::PromptCacheMarker{.after_message_count = 3}};
    return out;
}

ninfer::PromptInput one_video() {
    return input(
        {message(ninfer::ChatRole::User, {media_part(ninfer::MediaKind::Video, pattern_y4m(),
                                                     "video/x-yuv4mpeg", "pattern.y4m"),
                                          text_part("what moves?")})});
}

ninfer::PromptInput downsized_image() {
    return input({message(ninfer::ChatRole::User,
                          {image_part(pattern_ppm(640, 480, 3, 9, 5), "photo.ppm")})});
}

// ---- frontends ---------------------------------------------------------------------------------

Frontend frontend_with(std::uint32_t item_tokens, std::uint32_t prompt_tokens) {
    q::FrontendOptions options;
    options.vision_enabled           = true;
    options.max_context              = std::numeric_limits<std::uint32_t>::max();
    options.media_preprocess_threads = 2;
    options.max_item_vision_tokens   = item_tokens;
    options.max_prompt_vision_tokens = prompt_tokens;
    return make_frontend(resources(), options);
}

Frontend default_frontend() {
    return frontend_with(ninfer::kMaximumMaxVisionTokens, ninfer::kDefaultMaxPromptVisionTokens);
}

q::VisionConfig official_tower() {
    q::VisionConfig config;
    config.depth                   = 27;
    config.hidden_size             = 1152;
    config.intermediate_size       = 4304;
    config.num_heads               = 16;
    config.patch_size              = 16;
    config.temporal_patch_size     = 2;
    config.spatial_merge_size      = 2;
    config.num_position_embeddings = 2304;
    config.position_grid_side      = 48;
    return config;
}

// ---- fingerprints ------------------------------------------------------------------------------

void hash_item(Hash& h, const vision::Item& item) {
    h.u64(static_cast<std::uint64_t>(item.modality));
    h.i64(item.grid.temporal);
    h.i64(item.grid.height);
    h.i64(item.grid.width);
    h.u64(item.patch_begin);
    h.u64(item.patch_count);
    h.bytes(item.content_digest.data(), item.content_digest.size());
    h.each(std::span<const double>(item.timestamps), [&](double t) { h.f64(t); });
    h.each(std::span<const vision::TokenSpan>(item.token_spans),
           [&](const vision::TokenSpan& span) {
               h.u64(span.begin);
               h.u64(span.count);
           });
}

// What a case must exercise, checked before its hashes are compared: a fixture that stops
// producing these (a decoder that reads one frame, a resize that no longer happens) would leave
// the pinned values meaningless.
struct Shape {
    std::size_t items       = 0;
    std::size_t video_spans = 0; // token spans of the video item (0: no video)
    std::size_t markers     = 0; // prepared cache opportunities at least
};

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

void prepared_prompt(const std::string& name, const Frontend& frontend, ninfer::PromptInput in,
                     Shape shape) {
    const std::uint32_t counted      = frontend.count_tokens(in);
    const q::PreparedPrompt prepared = frontend.prepare(std::move(in));
    const q::PreparedPromptData& p   = q::FrontendTestAccess::inspect(prepared);
    expect(p.vision_items.size() == shape.items, name + ": unexpected item count");
    for (const vision::Item& item : p.vision_items) {
        if (item.modality == vision::Modality::Video) {
            expect(item.token_spans.size() == shape.video_spans,
                   name + ": the video has " + std::to_string(item.token_spans.size()) + " spans");
        }
    }
    expect(p.context_cache.opportunities.size() >= shape.markers,
           name + ": the cache markers produced too few opportunities");

    Hash tokens;
    tokens.each(std::span<const ninfer::TokenId>(p.token_ids),
                [&](ninfer::TokenId t) { tokens.i64(t); });
    tokens.u64(counted);
    record(name + "/tokens", tokens);

    Hash types;
    types.each(std::span<const std::uint8_t>(p.token_types), [&](std::uint8_t t) { types.u64(t); });
    record(name + "/token_types", types);

    Hash positions;
    positions.each(std::span<const std::int32_t>(p.positions),
                   [&](std::int32_t v) { positions.i64(v); });
    positions.i64(p.rope_delta);
    record(name + "/positions", positions);

    Hash items;
    items.each(std::span<const vision::Item>(p.vision_items),
               [&](const vision::Item& item) { hash_item(items, item); });
    record(name + "/items", items);

    Hash payloads;
    payloads.u64(p.media_payloads.size());
    for (const auto& payload : p.media_payloads) {
        payloads.u64(payload ? payload->patch_elements : std::numeric_limits<std::uint64_t>::max());
        if (payload) { payloads.bytes(payload->patches.get(), payload->patch_elements * 2); }
    }
    record(name + "/payloads", payloads);

    Hash stats;
    for (const std::uint64_t v :
         {std::uint64_t{p.prepare.media_items}, std::uint64_t{p.prepare.media_bytes},
          p.prepare.raw_patches, p.prepare.vision_tokens, p.prepare.attention_pairs,
          std::uint64_t{p.prepare.patch_bytes}, std::uint64_t{p.prepare.media_cache_hits},
          std::uint64_t{p.prepare.media_cache_misses},
          std::uint64_t{p.prepare.media_singleflight_waits},
          std::uint64_t{p.prepare.built_patch_bytes},
          std::uint64_t{p.prepare.reused_patch_bytes}}) {
        stats.u64(v);
    }
    record(name + "/stats", stats);

    Hash identity;
    identity.u64(p.identity.reusable);
    identity.u64(p.identity.rewrite_checkpoint.has_value());
    if (p.identity.rewrite_checkpoint) {
        identity.u64(static_cast<std::uint64_t>(p.identity.rewrite_checkpoint->kind));
        identity.u64(p.identity.rewrite_checkpoint->frontier);
    }
    identity.each(std::span<const std::uint32_t>(p.identity.rewrite_execution_frontiers),
                  [&](std::uint32_t f) { identity.u64(f); });
    identity.u64(p.starts_in_reasoning);
    identity.u64(static_cast<std::uint64_t>(p.context_cache.retention));
    identity.each(std::span<const q::PreparedCacheOpportunity>(p.context_cache.opportunities),
                  [&](const q::PreparedCacheOpportunity& o) {
                      identity.u64(static_cast<std::uint64_t>(o.kind));
                      identity.u64(static_cast<std::uint64_t>(o.evidence));
                      identity.u64(o.frontier);
                      identity.u64(o.input_order);
                  });
    record(name + "/prompt_identity", identity);

    const q::VisionConfig tower     = official_tower();
    const q::VisionControlPlan plan = q::plan_vision_control(p, tower);
    const q::VisionControl control  = q::build_vision_control(p, plan, 0);
    Hash tables;
    tables.i64(plan.spatial_merge_size);
    tables.i64(plan.position_grid_side);
    tables.each(std::span<const q::VisionItemControlPlan>(plan.items),
                [&](const q::VisionItemControlPlan& item) {
                    tables.u64(item.token_begin);
                    tables.u64(item.token_end);
                    tables.u64(item.merged_count);
                });
    tables.u64(control.prepared_item_begin);
    tables.each(std::span<const q::VisionItemControl>(control.items),
                [&](const q::VisionItemControl& item) {
                    tables.u64(static_cast<std::uint64_t>(item.modality));
                    tables.i64(item.grid.temporal);
                    tables.i64(item.grid.height);
                    tables.i64(item.grid.width);
                    tables.u64(item.patch_begin);
                    tables.u64(item.patch_count);
                    tables.u64(item.merged_count);
                    tables.i64(item.segment_length);
                    tables.i64(item.segment_count);
                    for (const auto* values : {&item.position_ids, &item.scatter_indices,
                                               &item.position_table_indices}) {
                        tables.each(std::span<const std::int32_t>(*values),
                                    [&](std::int32_t v) { tables.i64(v); });
                    }
                    tables.each(std::span<const float>(item.position_table_weights),
                                [&](float v) { tables.f32(v); });
                });
    record(name + "/control", tables);

    context::PrefixShortlistDigests digests;
    digests.assign(p);
    Hash shortlist;
    shortlist.u64(digests.size());
    for (std::size_t frontier = 0; frontier <= digests.size(); ++frontier) {
        for (const std::uint64_t lane : digests.at(frontier)) { shortlist.u64(lane); }
    }
    record(name + "/shortlist_digests", shortlist);

    context::ResidentPrefixIdentity resident;
    resident.assign(p);
    Hash prefix;
    prefix.u64(resident.size());
    prefix.u64(resident.vision_items().empty() &&
               std::all_of(resident.token_types().begin(), resident.token_types().end(),
                           [](std::uint8_t type) { return type == 0; }));
    for (std::size_t count = 0; count <= p.token_ids.size(); ++count) {
        prefix.u64(context::prefix_matches(p, p.token_ids, resident, count));
        prefix.u64(vision::splits_item(p.vision_items, count));
    }
    record(name + "/prefix_rule", prefix);

    std::vector<ninfer::TokenId> disk;
    Hash disk_hash;
    disk_hash.u64(context::disk_identity(p.token_ids, p.token_types, p.vision_items, disk));
    disk_hash.each(std::span<const ninfer::TokenId>(disk),
                   [&](ninfer::TokenId t) { disk_hash.i64(t); });
    record(name + "/disk_identity", disk_hash);
}

void media_cache(const std::string& name) {
    const Frontend frontend = default_frontend();
    Hash h;
    const auto summary = [&] {
        const ninfer::MediaCacheSummary s = frontend.media_cache_summary();
        for (const std::uint64_t v :
             {std::uint64_t{s.capacity_bytes}, std::uint64_t{s.live_capacity_bytes},
              std::uint64_t{s.retained_bytes}, std::uint64_t{s.live_bytes},
              std::uint64_t{s.entries}, std::uint64_t{s.inflight}, s.hits, s.misses,
              s.singleflight_waits, s.evictions, s.oversize_bypasses}) {
            h.u64(v);
        }
    };
    summary();
    (void)frontend.count_tokens(one_image());
    summary();
    for (int turn = 0; turn < 2; ++turn) {
        const q::PreparedPrompt prepared = frontend.prepare(one_image());
        const q::PreparedPromptData& p   = q::FrontendTestAccess::inspect(prepared);
        expect(p.prepare.media_cache_hits == static_cast<std::size_t>(turn),
               name + ": the repeated picture did not hit the media cache");
        h.u64(p.prepare.media_cache_hits);
        h.u64(p.prepare.media_cache_misses);
        h.u64(p.prepare.built_patch_bytes);
        h.u64(p.prepare.reused_patch_bytes);
        summary();
    }
    record(name, h);
}

void refusal(const std::string& name, const Frontend& frontend, ninfer::PromptInput in,
             bool refused) {
    Hash h;
    int refusals = 0;
    for (const bool count : {true, false}) {
        try {
            if (count) {
                (void)frontend.count_tokens(in);
            } else {
                (void)frontend.prepare(std::move(in));
            }
            h.text("accepted");
        } catch (const ninfer::RequestError& error) {
            ++refusals;
            h.u64(static_cast<std::uint64_t>(error.kind()));
            h.text(error.what());
        }
    }
    expect(refusals == (refused ? 2 : 0), name + ": count_tokens or prepare decided otherwise");
    record(name, h);
}

ninfer::PromptInput many_gradients(int count) {
    std::vector<ninfer::MessagePart> parts;
    for (int i = 0; i < count; ++i) {
        // Distinct bytes per item (the comment of the PPM differs), so no item waits on another's.
        std::vector<std::uint8_t> bytes = gradient_ppm();
        const std::string comment       = "# " + std::to_string(i) + "\n";
        bytes.insert(bytes.begin() + 3, comment.begin(), comment.end());
        parts.push_back(image_part(std::move(bytes), "g" + std::to_string(i) + ".ppm"));
    }
    return input({message(ninfer::ChatRole::User, std::move(parts))});
}

} // namespace

int main(int argc, char** argv) {
    const bool print = argc > 1 && std::string_view(argv[1]) == "--print";
    try {
        prepared_prompt("one_image", default_frontend(), one_image(), {.items = 1});
        prepared_prompt("conversation", default_frontend(), conversation(),
                        {.items = 3, .markers = 4});
        prepared_prompt("video", default_frontend(), one_video(), {.items = 1, .video_spans = 3});
        prepared_prompt("item_ceiling_256", frontend_with(256, 1024), downsized_image(),
                        {.items = 1});
        media_cache("media_cache");
        refusal("prompt_ceiling_64", frontend_with(64, 64), many_gradients(17), true);
        refusal("prompt_ceiling_64_fits", frontend_with(64, 64), many_gradients(16), false);
        refusal("reject_oversized", frontend_with(256, 1024),
                input({message(ninfer::ChatRole::User,
                               {image_part(pattern_ppm(640, 480, 3, 9, 5), "photo.ppm",
                                           ninfer::ImageResizePolicy::RejectOversized)})}),
                true);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (print) {
        for (const Result& r : results) {
            std::printf("    {\"%s\", 0x%016llxULL},\n", r.name.c_str(),
                        static_cast<unsigned long long>(r.hash));
        }
        return failures == 0 ? 0 : 1;
    }
    if (std::size(kExpected) != results.size()) {
        std::cerr << "FAIL: " << results.size() << " fingerprints, " << std::size(kExpected)
                  << " recorded\n";
        ++failures;
    }
    for (std::size_t i = 0; i < results.size() && i < std::size(kExpected); ++i) {
        if (results[i].name != kExpected[i].name || results[i].hash != kExpected[i].hash) {
            std::fprintf(stderr, "FAIL: %s 0x%016llx, recorded %s 0x%016llx\n",
                         results[i].name.c_str(), static_cast<unsigned long long>(results[i].hash),
                         std::string(kExpected[i].name).c_str(),
                         static_cast<unsigned long long>(kExpected[i].hash));
            ++failures;
        }
    }
    if (failures == 0) { std::cout << results.size() << " fingerprints match\n"; }
    return failures == 0 ? 0 : 1;
}
