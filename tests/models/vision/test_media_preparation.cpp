// The preparation of a prompt's media (models/vision/media_preparation.h) with a fake family, host
// only. An input's bytes are (grid height, grid width, content): the family's inspect reads the
// grid, its prepare claims the item before it allocates the payload, as a family must.
//
// 1. Budgets: an item over --max-vision-tokens and a prompt over --max-prompt-vision-tokens are
//    refused (BudgetExceeded, the prompt's message names its flag and the context); the item over
//    the prompt's budget never allocates, so a prompt refused while another item holds the only
//    live payload room fails at once, and no live media memory stays; too many inputs and too many
//    encoded bytes are refused before any preparation; require_live_capacity names both flags.
// 2. Cache: the same bytes again are a hit (the family's prepare does not run, the same payload),
//    the same bytes twice in one prompt are prepared once, other bytes of the same grid are a miss;
//    the items' patch rows follow input order.
// 3. Cancellation: a request cancelled before preparation, or by the family while it prepares, is
//    refused as Cancelled with no live media memory left; inspect_media reads grids without
//    preparing and applies the prompt's budget.

#include "models/vision/media_preparation.h"
#include "models/vision/prefill_plan.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models::vision;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

constexpr MediaGeometry kGeometry{.merge = 2, .patch_features = 4};

struct Fake {
    std::atomic<int> prepared{0};
    std::atomic<int> allocated{0};
    std::function<void()> on_prepare;

    MediaFamily family() {
        const auto inspect = [](const MediaInput& input, const media::decode::Policy&) {
            Item item;
            item.grid = {1, (*input.bytes)[0], (*input.bytes)[1]};
            return item;
        };
        return {
            .admit   = [](const MediaInput&, const media::decode::Policy&) {},
            .inspect = inspect,
            .prepare =
                [this, inspect](const MediaInput& input, MediaPreparation& preparation) {
                    ++prepared;
                    if (on_prepare) { on_prepare(); }
                    PreparedMedia out{inspect(input, preparation.policy()), nullptr};
                    preparation.claim(out.item);
                    const auto rows = std::size_t(out.item.grid.height) * out.item.grid.width;
                    auto payload    = preparation.allocate_payload(rows * kGeometry.patch_features);
                    ++allocated;
                    for (std::size_t i = 0; i < payload->patch_elements; ++i) {
                        payload->patches[i] = static_cast<std::uint16_t>((*input.bytes)[2] + i);
                    }
                    out.payload = std::move(payload);
                    return out;
                },
        };
    }
};

MediaLimits limits(std::uint64_t item_tokens, std::uint64_t prompt_tokens) {
    MediaLimits out;
    out.decode.max_bytes = 64;
    out.item_tokens      = item_tokens;
    out.prompt_tokens    = prompt_tokens;
    return out;
}

// One input per entry: {height, width, content}.
struct Inputs {
    explicit Inputs(std::vector<std::vector<std::uint8_t>> values) : bytes(std::move(values)) {
        for (auto& value : bytes) { inputs.push_back({.bytes = &value}); }
    }

    std::vector<std::vector<std::uint8_t>> bytes;
    std::vector<MediaInput> inputs;
};

// Runs `call` and returns the message of the MediaError or RequestError it throws, with its kind.
template <class Error, class Kind, class Call>
std::string refused(Call&& call, Kind kind) {
    try {
        call();
    } catch (const Error& error) {
        if (error.kind() != kind) { throw std::runtime_error("refused for another reason"); }
        return error.what();
    }
    throw std::runtime_error("accepted");
}

// A worker may drop its last reference to a finished preparation just after the request returns.
bool drained(const MediaPreprocessCache& cache) {
    for (int i = 0; i < 200 && cache.stats().live_bytes != 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return cache.stats().live_bytes == 0;
}

bool names(const std::string& message, std::string_view flag) {
    return message.find(flag) != std::string::npos;
}

void budgets() {
    Fake fake;
    const auto family = fake.family();
    const auto bytes  = std::size_t{16} * kGeometry.patch_features * 2; // one 4 x 4 payload
    MediaPreprocessCache cache(0, bytes);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    const PreparationControl control{.deadline = deadline};

    Inputs large({{2, 10, 1}}); // 20 patches, 5 tokens over an item's 4
    auto message = refused<MediaError>(
        [&] {
            (void)prepare_media(large.inputs, kGeometry, limits(4, 16), family, cache, control);
        },
        MediaErrorKind::BudgetExceeded);
    require(names(message, "single media item"), "item budget message");
    require(fake.allocated == 0, "an item over its budget allocated a payload");

    // Two 4-token items over a prompt's 6 tokens, room for one live payload: the second item's
    // claim fails before it allocates, so the prompt fails before its deadline.
    Inputs pair({{4, 4, 2}, {4, 4, 3}});
    const auto started = std::chrono::steady_clock::now();
    message            = refused<MediaError>(
        [&] { (void)prepare_media(pair.inputs, kGeometry, limits(4, 6), family, cache, control); },
        MediaErrorKind::BudgetExceeded);
    require(names(message, "--max-prompt-vision-tokens") && names(message, "--max-context"),
            "prompt budget message names its flags");
    require(fake.allocated == 1, "the item over the prompt budget allocated a payload");
    require(std::chrono::steady_clock::now() - started < std::chrono::seconds(10),
            "the refused prompt waited for live media memory");
    require(drained(cache), "a refused prompt keeps live media memory");
    require(pair.bytes[0].empty() && pair.bytes[1].empty(), "the inputs' bytes are not released");

    Inputs many({{1, 1, 4}, {1, 1, 5}, {1, 1, 6}});
    message = refused<MediaError>([&] { check_media_inputs(many.inputs, limits(4, 2)); },
                                  MediaErrorKind::BudgetExceeded);
    require(names(message, "--max-prompt-vision-tokens") && names(message, "--max-context"),
            "input count message names its flags");
    Inputs heavy({std::vector<std::uint8_t>(40, 1), std::vector<std::uint8_t>(40, 2)});
    message = refused<MediaError>([&] { check_media_inputs(heavy.inputs, limits(4, 16)); },
                                  MediaErrorKind::BudgetExceeded);
    require(names(message, "media bytes"), "encoded bytes message");
    check_media_inputs(many.inputs, limits(4, 3));

    // 16 tokens of 4 patches of 4 BF16 values: 512 bytes.
    require(require_live_capacity(kGeometry, 16, 512) == 512, "live capacity of a full prompt");
    try {
        (void)require_live_capacity(kGeometry, 16, 511);
        throw std::runtime_error("live capacity below a full prompt accepted");
    } catch (const std::invalid_argument& error) {
        require(names(error.what(), "--max-prompt-vision-tokens") &&
                    names(error.what(), "--media-live-mib"),
                "live capacity message names both flags");
    }
    std::printf("budgets: item, prompt (claim before allocation), inputs, bytes, live capacity\n");
}

void cache_reuse() {
    Fake fake;
    const auto family = fake.family();
    MediaPreprocessCache cache(1 << 20, 1 << 20);
    const PreparationControl control;
    Inputs first({{2, 2, 7}});
    const auto a = prepare_media(first.inputs, kGeometry, limits(4, 16), family, cache, control);
    require(fake.prepared == 1 && a.stats.media_cache_misses == 1, "first preparation");
    Inputs again({{2, 2, 7}});
    const auto b = prepare_media(again.inputs, kGeometry, limits(4, 16), family, cache, control);
    require(fake.prepared == 1 && b.stats.media_cache_hits == 1, "the same bytes again");
    require(b.payloads[0] == a.payloads[0] && same_item(b.items[0], a.items[0]),
            "a hit returns the prepared item and payload");

    Inputs twice({{2, 2, 8}, {2, 2, 8}, {2, 2, 9}});
    const auto c = prepare_media(twice.inputs, kGeometry, limits(4, 16), family, cache, control);
    require(fake.prepared == 3, "the same bytes twice in one prompt are prepared once");
    require(c.stats.media_cache_misses == 2 &&
                c.stats.media_cache_hits + c.stats.media_singleflight_waits == 1,
            "one miss per distinct input");
    require(c.items[0].content_digest == c.items[1].content_digest &&
                c.items[0].content_digest != c.items[2].content_digest,
            "the content digest is the bytes'");
    require(c.items[1].patch_begin == 4 && c.items[2].patch_begin == 8 &&
                c.items[2].patch_count == 4,
            "patch rows in input order");
    require(c.payloads[2]->patches[0] == 9, "the third payload is its input's");
    std::printf("cache: hit, single preparation of repeated bytes, miss for other bytes\n");
}

void cancellation() {
    Fake fake;
    const auto family = fake.family();
    MediaPreprocessCache cache(0, 1 << 20);
    Inputs one({{2, 2, 1}});
    const PreparationControl cancelled{.cancellation = CancellationView([] { return true; })};
    (void)refused<RequestError>(
        [&] {
            (void)prepare_media(one.inputs, kGeometry, limits(4, 16), family, cache, cancelled);
        },
        RequestErrorKind::Cancelled);
    require(fake.prepared == 0, "a cancelled request prepared media");

    std::atomic<bool> cancel{false};
    fake.on_prepare = [&] { cancel = true; };
    const PreparationControl control{.cancellation =
                                         CancellationView([&] { return cancel.load(); })};
    Inputs two({{2, 2, 2}, {2, 2, 3}});
    (void)refused<RequestError>(
        [&] { (void)prepare_media(two.inputs, kGeometry, limits(4, 16), family, cache, control); },
        RequestErrorKind::Cancelled);
    require(drained(cache), "a cancelled request keeps live media memory");

    fake.on_prepare  = nullptr;
    const int before = fake.prepared;
    Inputs grids({{2, 4, 1}, {4, 2, 2}});
    const auto items = inspect_media(grids.inputs, kGeometry, limits(4, 16), family, cache, {});
    require(items.size() == 2 && items[1].grid.height == 4 && fake.prepared == before,
            "inspect_media reads the grids without preparing");
    (void)refused<MediaError>(
        [&] { (void)inspect_media(grids.inputs, kGeometry, limits(4, 3), family, cache, {}); },
        MediaErrorKind::BudgetExceeded);
    std::printf("cancellation: before and during preparation; inspection without preparation\n");
}

} // namespace

int main() {
    try {
        budgets();
        cache_reuse();
        cancellation();
        std::printf("OK vision media preparation\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
