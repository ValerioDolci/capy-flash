// The Glimmer Program's context cache on the CPU: the real Program and the common ResourceManager
// over a model of the execution (FakeExecution) that keeps what the device keeps: the global K/V
// in pool pages behind the lane's page table, the local rings, the drafter's context of every lane
// and its pending features. Every value it stores depends on every value visible at that position,
// every call checks that it reads the positions it should, and the token it returns is a function
// of what it read, so a page or an image of another conversation, a stale position or a lost page
// changes an answer or throws.
//
// Every answer is compared with the one from the root. Checked with one lane: conversations that
// alternate, each resuming from its endpoint; the prompt anchor; the same prompt asked again, which
// runs no token of it; fewer state images than checkpoints; eviction when the pool or the images do
// not suffice, of as many conversations as it takes and the least recent first, also when no time
// is left to search; a running answer that outgrows the free pages; the pages a finished request
// keeps; cancellation at every stage and a failure in every call of the execution; one-token
// requests, which go before the conversations; requests without reuse; more conversations than the
// catalog holds; a long random mix.
//
// With several, in a queue driven as the Engine drives it: conversations that resume while others
// write, each in its own lane or in another's, whose endpoint moves to an image; the same
// conversation asked twice at once; running answers that together outgrow the pool; requests that
// leave the running ones their next window; fewer images than requests, down to none; the drafter's
// context of every lane; rounds of drafts over two, three and four requests at once, which verify
// what the columns of a round allow, also beside one whose answer or context ends, and ordinary
// steps for more; cancellations and failures beside other requests; a long random mix on two to
// sixteen lanes. After every step no page or image is lost, and none is left at the end.
//
// With leading blocks that conversations share, on one lane and on several: the block is read once
// and the others start from its end, reading what follows in the chunks they have from the root and
// drafting at once, in any lane, with the drafter's context of the block; rounds of drafts over
// several of them, none of which writes the pages they share; requests with the same block that
// arrive together; long prompts read beside another request, in other calls than alone and with the
// same values; blocks too short, or images too few, which are neither shared nor read apart; a
// new block that takes the place of others the second time it is seen; a block that goes while
// conversations use its pages; an answer that needs every page; the client's marks; cancellations
// and failures; a long random mix on one to sixteen lanes. After every step the pool counts as many
// users of a page as lanes and lists name it, and nobody writes a page with two. Last, the images
// that fit at startup.

#include "models/glimmer/frontend/prepared_prompt.h"
#include "models/glimmer/program/drafter_context.h"
#include "models/glimmer/program/execution.h"
#include "models/glimmer/program/page_pool.h"
#include "models/glimmer/program/program.h"
#include "models/glimmer/program/program_impl.h"
#include "models/glimmer/program/runtime_types.h"
#include "models/glimmer/program/speculative/shape.h"
#include "models/lanes/state_images.h"
#include "models/prompt_end.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "runtime/engine/context_cache/resource_manager.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <deque>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

namespace gl = ninfer::models::glimmer;
namespace rt = ninfer::runtime;
using ninfer::PrefixReusePath;
using ninfer::TokenId;
using Manager = rt::ResourceManager<gl::RuntimeTypes>;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::logic_error(message); }
}

constexpr std::uint32_t kPage        = 64;
constexpr std::uint32_t kWindow      = 40; // local attention window
constexpr std::uint32_t kRing        = kWindow + 15;
constexpr std::uint32_t kDraftWindow = 24;
constexpr std::uint32_t kNowhere     = ~0U;
// Prompt calls of more than kNarrowTokens (PromptCall::route_tokens) compute values of their own.
constexpr std::uint32_t kNarrowTokens = 300;
constexpr std::uint64_t kWideRoute    = 1ULL << 40U;

[[nodiscard]] std::uint64_t mix(std::uint64_t state, std::uint64_t word) {
    state ^= word + 0x9e3779b97f4a7c15ULL + (state << 6U) + (state >> 2U);
    state *= 0xff51afd7ed558ccdULL;
    return state ^ (state >> 33U);
}

struct Cell {
    std::uint32_t position = kNowhere;
    std::uint64_t value    = 0;
};

[[nodiscard]] TokenId token_of(std::uint64_t value) { return TokenId(1000 + value % 5000); }

struct Shape {
    std::uint32_t lanes        = 1;
    std::uint32_t capacity     = 2048;
    std::uint32_t pool_pages   = 32;
    std::uint32_t images       = 4;
    std::uint32_t draft_tokens = 0;
    std::uint32_t lease_window = 128;
    std::uint32_t chunk        = 96;
    std::uint32_t catalog      = 8;
    std::uint32_t shared       = 4; // the catalog's places for shared leading blocks
    std::uint32_t threshold    = 0; // the shortest leading block shared; 0 = none is
    bool context_cache         = true;
    // With one lane, whether ordinary steps feed the drafter, as with --spec auto (with several
    // they always do); and whether the Program chooses between a round and a step, also --spec
    // auto.
    bool steps_feed = true;
    bool chooses    = false;
    // Requests wait while one reads its prompt, as in the Engine; false: they start beside it.
    bool one_prompt = false;
};

struct DeviceFailure : std::runtime_error {
    DeviceFailure() : std::runtime_error("the execution fails here") {}
};

class FakeExecution final : public gl::detail::ProgramExecution {
public:
    explicit FakeExecution(const Shape& shape)
        : shape_(shape), pool_(std::size_t(shape.pool_pages) * kPage), images_(shape.images),
          pages_(shape.pool_pages, shape.lanes), lent_(shape.pool_pages, 0), lanes_(shape.lanes),
          context_(kDraftWindow, shape.lanes, shape.images) {}

    void reset(std::uint32_t lane) override {
        lanes_.at(lane).state = State{};
        context_.reset(lane);
        lanes_[lane].pending.clear();
    }

    void resume(std::uint32_t lane) override {
        require(lanes_.at(lane).state.frontier != 0, "a lane resumes nothing");
    }

    void release(std::uint32_t lane) noexcept override { pages_.release(lane); }

    std::uint32_t pool_free_pages() const noexcept override { return pages_.free_pages(); }

    // The pages that only conversations that do not run, or shared blocks, still use.
    [[nodiscard]] std::uint32_t kept_pages() const {
        std::uint32_t out = 0;
        for (std::uint32_t page = 0; page < shape_.pool_pages; ++page) {
            out += lent_[page] != 0 && mapped(page) == 0 ? 1U : 0U;
        }
        return out;
    }

    // The pages used by several lanes or lists.
    [[nodiscard]] std::uint32_t shared_pages() const {
        std::uint32_t out = 0;
        for (std::uint32_t page = 0; page < shape_.pool_pages; ++page) {
            out += lent_[page] + mapped(page) > 1U ? 1U : 0U;
        }
        return out;
    }

    // Whether the pool counts as many users of every page as there are lanes that map it and lists
    // that name it, and has every other page free.
    [[nodiscard]] bool counts_its_pages() const {
        std::uint32_t used = 0;
        for (std::uint32_t page = 0; page < shape_.pool_pages; ++page) {
            const std::uint32_t users = lent_[page] + mapped(page);
            if (pages_.users(std::int32_t(page)) != users) { return false; }
            used += users != 0 ? 1U : 0U;
        }
        return used + pages_.free_pages() == shape_.pool_pages;
    }

    // The `calls`-th call from now throws after its work, as a failed device call would.
    void fail_after(std::uint64_t calls) { failure_ = calls; }

    bool map_lane(std::uint32_t lane, std::uint32_t positions) override {
        require(positions <= shape_.capacity, "a lane maps positions beyond the capacity");
        if (!pages_.map(lane, pages_of(positions))) { return false; }
        may_fail();
        return true;
    }

    std::vector<std::int32_t> detach_pages(std::uint32_t lane,
                                           std::uint32_t positions) noexcept override {
        return lend(pages_.detach(lane, pages_of(positions)));
    }

    void attach_pages(std::uint32_t lane, std::vector<std::int32_t>&& pages) override {
        take_back(pages);
        pages_.attach(lane, std::move(pages));
        may_fail();
    }

    void free_pages(std::vector<std::int32_t>&& pages) noexcept override {
        take_back(pages);
        pages_.give_up(pages);
        pages.clear();
    }

    std::vector<std::int32_t> share_pages(std::uint32_t lane, std::uint32_t pages) override {
        return lend(pages_.share(lane, pages));
    }

    void attach_shared(std::uint32_t lane, std::span<const std::int32_t> pages) override {
        for (const std::int32_t page : pages) {
            require(lent_[std::size_t(page)] != 0, "a shared page was not kept");
        }
        pages_.attach_shared(lane, pages);
        may_fail();
    }

    bool drafts(std::uint32_t lane, std::uint32_t frontier) const noexcept override {
        return shape_.draft_tokens > 0 && context_.covers(lane, frontier);
    }

    void save_image(std::uint32_t lane, std::uint32_t image) override {
        Image& out = images_.at(image);
        out        = Image{.state = lanes_.at(lane).state, .drafter = {}, .page = {}};
        if (context_.save(lane, image)) {
            catch_up(lane);
            out.drafter = lanes_[lane].drafter;
        }
        ++copies_;
        may_fail();
    }

    void restore_image(std::uint32_t lane, std::uint32_t image) override {
        require(images_.at(image).state.frontier != 0, "an image nobody took is restored");
        lanes_.at(lane).state = images_[image].state;
        if (context_.restore(lane, image)) { lanes_[lane].drafter = images_[image].drafter; }
        lanes_[lane].pending.clear();
        ++copies_;
        may_fail();
    }

    void save_page(std::uint32_t lane, std::uint32_t page, std::uint32_t image) override {
        require(shape_.threshold != 0, "an image without a page takes one");
        std::copy_n(&global(lane, page * kPage), kPage, images_.at(image).page.begin());
        may_fail();
    }

    void restore_page(std::uint32_t lane, std::uint32_t page, std::uint32_t image) override {
        require(shape_.threshold != 0, "an image without a page gives one");
        require(pages_.writable(lane, page, page + 1U), "a copy overwrites a shared page");
        std::copy_n(images_.at(image).page.begin(), kPage, &global(lane, page * kPage));
        may_fail();
    }

    std::optional<TokenId> prefill(std::uint32_t lane, std::span<const TokenId> tokens,
                                   std::uint32_t position,
                                   const ninfer::ResolvedSamplingParameters* select,
                                   const ninfer::models::vision::Chunk* vision,
                                   ninfer::runtime::RowConstraint*, ninfer::models::PromptEnd* end,
                                   std::uint32_t drafted_at, std::uint32_t route_tokens) override {
        require(vision == nullptr, "a text prompt reads an image");
        chunks_.push_back({position, std::uint32_t(tokens.size())});
        const std::uint32_t after = position + std::uint32_t(tokens.size());
        require(after <= drafted_at, "a chunk ends past the position it prepares");
        const std::uint32_t from = std::max(position, context_.reads_from(drafted_at));
        const std::uint64_t last = run(lane, tokens, position, after - std::min(after, from),
                                       route_tokens > kNarrowTokens ? kWideRoute : 0U);
        if (end != nullptr) {
            require(select != nullptr, "a chunk that chooses no token is a prompt's last");
            *end = {.frontier = after, .argmax = token_of(last), .logits = {float(token_of(last))}};
        }
        return select != nullptr ? std::optional<TokenId>(token_of(last)) : std::nullopt;
    }

    TokenId choose(const ninfer::models::PromptEnd& end, const ninfer::ResolvedSamplingParameters&,
                   ninfer::runtime::RowConstraint*) override {
        require(end.logits.size() == 1 && end.logits.front() == float(end.argmax),
                "a prompt's end lost its logits");
        may_fail();
        return end.argmax;
    }

    // The images need a device: ninfer_glimmer_engine_vision_test.
    std::unique_ptr<ninfer::models::vision::PrefillSession>
    start_vision(const std::vector<ninfer::models::vision::Item>&,
                 std::vector<std::shared_ptr<const ninfer::models::vision::Payload>>&, std::size_t,
                 std::vector<ninfer::models::vision::UseSpan>) override {
        throw std::logic_error("a text prompt has images");
    }

    TokenId decode(std::uint32_t lane, std::span<const TokenId> tokens, std::uint32_t position,
                   const ninfer::ResolvedSamplingParameters&, std::span<const TokenId>,
                   ninfer::runtime::RowConstraint*) override {
        uncovered_ += !steps_feed() || covered(lane, position) ? 0U : 1U;
        const bool feeds = tokens.size() > 1 || steps_feed();
        return token_of(run(lane, tokens, position, feeds ? std::uint32_t(tokens.size()) : 0U));
    }

    std::uint32_t draft_tokens() const noexcept override { return shape_.draft_tokens; }

    std::vector<gl::detail::StartupCost> startup_costs() const override {
        std::vector<gl::detail::StartupCost> out;
        for (std::uint32_t rows = 1; shape_.chooses && rows <= gl::speculative::kMaxRows; ++rows) {
            out.push_back({.rows = rows, .position = 64, .step_ms = 0.01, .round_ms = 0.03});
        }
        return out;
    }

    // The drafter's context of a row decides how many drafts are accepted, the forward which
    // tokens.
    std::vector<std::vector<TokenId>>
    speculate(std::span<const gl::detail::RoundRow> rows) override {
        const std::uint32_t drafts =
            gl::speculative::round_drafts(shape_.draft_tokens, rows.size());
        require(drafts > 0, "a round of more rows than there are rounds for");
        require(rows.size() * (drafts + 1U) <= gl::speculative::kMaxWidth,
                "a round of more columns than keep their bits");
        std::vector<std::vector<TokenId>> out;
        std::uint32_t widest = 0;
        for (const gl::detail::RoundRow& row : rows) {
            require(std::count_if(rows.begin(), rows.end(),
                                  [&](const auto& other) { return other.lane == row.lane; }) == 1,
                    "a lane has two rows of a round");
            require(row.extent <= drafts, "a row verifies more drafts than the round has");
            out.push_back(speculate_row(row, drafts));
            widest = std::max(widest, row.extent);
        }
        ++rounds_;
        Together& together = together_.at(rows.size() - 1U);
        ++together.rounds;
        together.widest = std::max(together.widest, widest);
        together.uneven += std::any_of(rows.begin(), rows.end(),
                                       [&](const auto& row) { return row.extent < widest; })
                               ? 1U
                               : 0U;
        together.shared +=
            std::any_of(rows.begin(), rows.end(),
                        [&](const auto& row) { return reads_shared_pages(row.lane); })
                ? 1U
                : 0U;
        may_fail();
        return out;
    }

    void settle(std::uint32_t lane, std::uint32_t committed) override {
        LaneState& own = lanes_.at(lane);
        require(own.licensed >= committed && committed > 0, "a lane keeps more than its round");
        own.state.frontier -= own.licensed - committed;
        context_.cut(lane, own.licensed, committed);
        own.licensed = committed;
        while (!own.pending.empty() && own.pending.back().position >= own.state.frontier) {
            own.pending.pop_back();
        }
        may_fail();
    }

    std::vector<TokenId> decode_rows(std::span<const std::uint32_t> lanes,
                                     std::span<const TokenId> tokens,
                                     std::span<const std::uint32_t> positions,
                                     std::span<const ninfer::ResolvedSamplingParameters* const>,
                                     std::span<const std::span<const TokenId>>,
                                     std::span<ninfer::runtime::RowConstraint* const>) override {
        std::vector<TokenId> out;
        if (lanes.size() <= together_.size()) { ++together_[lanes.size() - 1U].steps; }
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            uncovered_ += covered(lanes[row], positions[row]) ? 0U : 1U;
            require(std::count(lanes.begin(), lanes.end(), lanes[row]) == 1, "a lane has two rows");
            out.push_back(token_of(
                run(lanes[row], tokens.subspan(row, 1), positions[row], steps_feed() ? 1U : 0U)));
        }
        return out;
    }

    std::vector<float> score(std::span<const TokenId>, std::uint32_t) override { return {}; }

    ninfer::MemorySummary memory_summary() const override { return {}; }

    void reset_memory_peaks() noexcept override {}

    gl::TpTransportStatus tp_transport() const override { return {}; }

    std::vector<std::uint8_t> snapshot(std::uint32_t) const override { return {}; }

    // Pages given back that nobody had, tokens run through the forward, images copied, rounds of
    // drafts.
    [[nodiscard]] std::uint32_t wrong_frees() const { return wrong_frees_; }

    [[nodiscard]] std::uint64_t forwarded() const { return forwarded_; }

    [[nodiscard]] std::uint64_t copies() const { return copies_; }

    [[nodiscard]] std::uint64_t rounds() const { return rounds_; }

    // Rounds of one number of rows: how many, the most drafts a row verified, how many had a row
    // that verified fewer than another, and how many a row that reads shared pages; and the
    // ordinary steps of as many rows.
    struct Together {
        std::uint64_t rounds = 0;
        std::uint32_t widest = 0;
        std::uint64_t uneven = 0;
        std::uint64_t shared = 0;
        std::uint64_t steps  = 0;
    };

    [[nodiscard]] const Together& together(std::size_t rows) const {
        return together_.at(rows - 1U);
    }

    // Rows of rounds and of ordinary steps before which the drafter's context was not complete.
    [[nodiscard]] std::uint64_t uncovered() const { return uncovered_; }

    // Every prompt chunk so far: where it starts and its tokens.
    using Chunk = std::pair<std::uint32_t, std::uint32_t>;

    [[nodiscard]] const std::vector<Chunk>& chunks() const { return chunks_; }

private:
    // What a lane holds beside its pages: the rings.
    struct State {
        std::uint32_t frontier = 0;
        std::array<Cell, kRing> ring;
    };

    using Drafter = std::array<Cell, kDraftWindow>;

    struct LaneState {
        State state;
        Drafter drafter;
        std::vector<Cell> pending;  // the drafter's features that are not context yet
        std::uint32_t licensed = 0; // tokens of the last round
    };

    // The drafter's features still pending are consumed before an image is taken. The page is the
    // last one of a leading block that ends inside it.
    struct Image {
        State state;
        Drafter drafter;
        std::array<Cell, kPage> page;
    };

    [[nodiscard]] static std::uint32_t pages_of(std::uint32_t positions) {
        return (positions + kPage - 1U) / kPage;
    }

    // The lanes that map the page.
    [[nodiscard]] std::uint32_t mapped(std::uint32_t page) const {
        std::uint32_t out = 0;
        for (std::uint32_t lane = 0; lane < shape_.lanes; ++lane) {
            const std::span<const std::int32_t> table = pages_.lane(lane);
            out += std::uint32_t(std::count(table.begin(), table.end(), std::int32_t(page)));
        }
        return out;
    }

    // Lists of pages handed out, and taken back.
    [[nodiscard]] std::vector<std::int32_t> lend(std::vector<std::int32_t> pages) noexcept {
        for (const std::int32_t page : pages) { ++lent_[std::size_t(page)]; }
        return pages;
    }

    void take_back(std::span<const std::int32_t> pages) noexcept {
        for (const std::int32_t page : pages) {
            if (lent_[std::size_t(page)] == 0) {
                ++wrong_frees_;
            } else {
                --lent_[std::size_t(page)];
            }
        }
    }

    [[nodiscard]] Cell& global(std::uint32_t lane, std::uint32_t position) {
        const std::span<const std::int32_t> table = pages_.lane(lane);
        require(position / kPage < table.size(), "the lane holds no page for a position");
        return pool_[std::size_t(table[position / kPage]) * kPage + position % kPage];
    }

    void write(std::uint32_t lane, std::uint32_t position, std::uint64_t value) {
        require(position < shape_.capacity, "a call writes beyond the capacity");
        require(pages_.writable(lane, position / kPage, position / kPage + 1U),
                "a call writes a page the lane does not hold alone");
        global(lane, position)                    = {position, value};
        lanes_[lane].state.ring[position % kRing] = {position, value};
    }

    // Runs the tokens; returns the value at the last one. The last `fed` are fed to the drafter.
    // `route` tells the values of a route from the ones of another.
    std::uint64_t run(std::uint32_t lane, std::span<const TokenId> tokens, std::uint32_t position,
                      std::uint32_t fed, std::uint64_t route = 0) {
        State& state = lanes_.at(lane).state;
        require(position == state.frontier, "a call does not start at the lane's frontier");
        std::uint64_t prefix = 1;
        for (std::uint32_t p = 0; p < position; ++p) {
            const Cell& cell = global(lane, p);
            require(cell.position == p, "a global page does not hold its positions");
            prefix = mix(prefix, cell.value);
        }
        if (shape_.draft_tokens == 0) { fed = 0; }
        const std::uint32_t fed_from = position + std::uint32_t(tokens.size()) - fed;
        if (fed > 0) { context_.feed(lane, fed_from, fed); }
        std::uint64_t value = 0;
        for (const TokenId token : tokens) {
            value = mix(prefix, std::uint64_t(token) ^ route);
            for (std::uint32_t p = position - std::min(position, kWindow); p < position; ++p) {
                const Cell& cell = state.ring[p % kRing];
                require(cell.position == p, "a ring does not hold its window");
                value = mix(value, cell.value);
            }
            write(lane, position, value);
            if (position >= fed_from) { lanes_[lane].pending.push_back({position, value}); }
            prefix = mix(prefix, value);
            ++position;
            ++forwarded_;
        }
        state.frontier = position;
        may_fail();
        return value;
    }

    void may_fail() {
        if (failure_ != 0 && --failure_ == 0) { throw DeviceFailure(); }
    }

    void catch_up(std::uint32_t lane) {
        LaneState& own = lanes_.at(lane);
        for (const Cell& cell : own.pending) { own.drafter[cell.position % kDraftWindow] = cell; }
        own.pending.clear();
    }

    [[nodiscard]] bool steps_feed() const { return shape_.steps_feed || shape_.lanes > 1; }

    [[nodiscard]] bool covered(std::uint32_t lane, std::uint32_t position) const {
        return shape_.draft_tokens == 0 || context_.covers(lane, position);
    }

    [[nodiscard]] bool reads_shared_pages(std::uint32_t lane) const {
        const std::span<const std::int32_t> table = pages_.lane(lane);
        return std::any_of(table.begin(), table.end(),
                           [&](std::int32_t page) { return pages_.users(page) > 1U; });
    }

    std::vector<TokenId> speculate_row(const gl::detail::RoundRow& row, std::uint32_t drafts) {
        uncovered_ += covered(row.lane, row.frontier) ? 0U : 1U;
        catch_up(row.lane);
        std::uint64_t context = 7;
        const std::uint32_t from =
            row.extent == 0 ? row.frontier : row.frontier - std::min(row.frontier, kDraftWindow);
        for (std::uint32_t p = from; p < row.frontier; ++p) {
            const Cell& cell = lanes_.at(row.lane).drafter[p % kDraftWindow];
            require(cell.position == p, "the drafter's context misses a position");
            require(cell.value == global(row.lane, p).value,
                    "the drafter's context is another sequence's");
            context = mix(context, cell.value);
        }
        const auto accepted = std::uint32_t(context % (row.extent + 1U));
        std::vector<TokenId> licensed;
        TokenId next = row.anchor;
        for (std::uint32_t i = 0; i <= accepted; ++i) {
            next =
                token_of(run(row.lane, std::span<const TokenId>(&next, 1), row.frontier + i, 1U));
            licensed.push_back(next);
        }
        // The rejected drafts' columns are written too.
        for (std::uint32_t i = accepted + 1U; i <= drafts; ++i) {
            write(row.lane, row.frontier + i, mix(0xbad, row.frontier + i));
        }
        lanes_[row.lane].licensed = accepted + 1U;
        return licensed;
    }

    Shape shape_;
    std::vector<Cell> pool_;
    std::vector<Image> images_;
    gl::detail::PagePool pages_;      // the execution's own
    std::vector<std::uint32_t> lent_; // per page: the lists handed out that name it
    std::vector<LaneState> lanes_;
    gl::detail::DrafterContext context_; // the execution's own
    std::array<Together, gl::speculative::kMaxRows> together_{};
    std::uint32_t wrong_frees_ = 0;
    std::uint64_t failure_     = 0;
    std::uint64_t forwarded_ = 0, copies_ = 0, rounds_ = 0, uncovered_ = 0;
    std::vector<Chunk> chunks_;
};

// The first `count` tokens of the answer to `sequence` from the root, `control` among them after
// `control_at`, computed without a Program: the same function of the tokens as FakeExecution::run.
[[nodiscard]] std::vector<TokenId> root_answer(std::vector<TokenId> sequence, std::size_t count,
                                               std::span<const TokenId> control,
                                               std::uint32_t control_at) {
    std::vector<TokenId> out;
    std::vector<std::uint64_t> values;
    std::uint64_t prefix = 1;
    while (out.size() < count) {
        if (control_at != 0 && out.size() == control_at) {
            out.insert(out.end(), control.begin(), control.end());
            sequence.insert(sequence.end(), control.begin(), control.end());
        }
        for (std::size_t p = values.size(); p < sequence.size(); ++p) {
            std::uint64_t value = mix(prefix, std::uint64_t(sequence[p]));
            for (std::size_t q = p - std::min<std::size_t>(p, kWindow); q < p; ++q) {
                value = mix(value, values[q]);
            }
            values.push_back(value);
            prefix = mix(prefix, value);
        }
        out.push_back(token_of(values.back()));
        sequence.push_back(out.back());
    }
    out.resize(count); // it may end with a control token
    return out;
}

// Where a request is cancelled. The Engine settles a cancelled sequence as a finished one at a
// boundary (Prompt, Answer; after a leading block that is not shared because of it: BeforeCapture,
// Capture) and discards the one whose round it had already started (Round).
enum class Cancel : std::uint8_t {
    Never,
    BeforeReservation,
    BeforeStart,
    Prompt,
    Answer,
    Round,
    BeforeCapture,
    Capture
};

// What the client says about the leading block: nothing, which leaves it to the Engine; nothing
// where only the client's marks count; a mark at its end; a mark after the first message, which
// ends the block when it is the system message.
enum class Marks : std::uint8_t { Automatic, None, Tools, Message };

struct Request {
    std::vector<TokenId> prompt;
    std::uint32_t output              = 16; // the output limit
    std::optional<std::uint32_t> stop = {}; // the answer ends itself after this many tokens
    bool reuse                        = true;
    Cancel cancel                     = Cancel::Never;
    std::uint32_t cancel_after        = 0;     // prompt chunks (Prompt) or tokens (Answer, Round)
    bool hurried                      = false; // no time is left to search for victims
    // Control tokens that join the answer once it has `control_after` tokens (the end of a thinking
    // budget), and that a bounded answer still has room for.
    std::vector<TokenId> control = {};
    std::uint32_t control_after  = 0;
    std::uint32_t leading        = 0; // the end of the prompt's leading block
    Marks marks                  = Marks::Automatic;
};

struct Answer {
    std::vector<TokenId> tokens;
    std::vector<std::uint32_t> rounds; // tokens per decode step
    std::uint32_t reused         = 0;
    PrefixReusePath path         = PrefixReusePath::Root;
    std::uint32_t lease_released = 0; // conversations a running answer took the pages of
    std::uint32_t lane           = 0;
    bool drafted                 = false; // it took some round of drafts
    std::uint64_t drafts         = 0;     // drafts its rounds verified
    bool short_of_pages          = false; // it ended because the pool had none left
    bool waited                  = false; // the pool had none left and it still had room to write
    std::uint32_t control_at     = 0;     // where the control tokens are, when they are
    std::uint32_t offers         = 0;     // times its leading block was offered to the catalog
    bool shared_block            = false; // it is in the catalog since then
    bool complete                = false;
};

// A Program and its ResourceManager, driven as the Engine drives them: a queue in arrival order,
// one boundary after another (step).
class Session {
public:
    explicit Session(const Shape& shape)
        : shape_(shape), manager_(shape.lanes, shape.catalog, shape.shared, shape.context_cache, 2,
                                  rt::generic_context_machine_cost_model()),
          active_(shape.lanes) {
        gl::detail::SequencePlanImpl plan;
        plan.layout.capacity             = shape.capacity;
        plan.layout.max_concurrency      = shape.lanes;
        plan.layout.prefill_chunk        = shape.chunk;
        plan.layout.page_tokens          = kPage;
        plan.layout.context_cache        = shape.context_cache;
        plan.layout.image_slots          = shape.context_cache ? shape.images : 0;
        plan.layout.pool_pages           = shape.pool_pages;
        plan.layout.kv_lease_window      = shape.lease_window;
        plan.layout.draft_tokens         = shape.draft_tokens;
        plan.layout.shared_prefix_tokens = shape.context_cache ? shape.threshold : 0;
        plan.layout.draft_backend = shape.draft_tokens == 0 ? ninfer::SpeculativeBackend::None
                                    : shape.chooses         ? ninfer::SpeculativeBackend::Auto
                                                            : ninfer::SpeculativeBackend::DFlash2;
        plan.main_page_groups     = shape.pool_pages;
        plan.kv_capacity          = shape.pool_pages * kPage;
        auto execution            = std::make_unique<FakeExecution>(shape);
        execution_                = execution.get();
        program_                  = gl::detail::RuntimeContractAccess::make_program(
            std::make_unique<gl::detail::ProgramImpl>(std::move(plan), std::move(execution)));
    }

    // A request joins the queue; its number, for answer().
    std::size_t submit(Request request) {
        requests_.push_back(std::move(request));
        answers_.emplace_back();
        queue_.push_back(requests_.size() - 1U);
        return requests_.size() - 1U;
    }

    // One boundary of the Engine and the unit of work after it: a prompt chunk of one lane, in
    // turn with a decode step of every lane that has a prompt behind it. False: nothing is left.
    bool step() {
        for (std::uint32_t lane = 0; lane < shape_.lanes; ++lane) { cancel_at_boundary(lane); }
        settle_leases();
        while (!lease_short_ && !queue_.empty() && !(shape_.one_prompt && reads_prompt()) &&
               admit()) {}
        for (std::uint32_t lane = 0; lane < shape_.lanes; ++lane) { cancel_at_boundary(lane); }
        std::vector<std::uint32_t> prompts, decodes;
        for (std::uint32_t lane = 0; lane < shape_.lanes; ++lane) {
            if (active_[lane]) { (active_[lane]->decodes ? decodes : prompts).push_back(lane); }
        }
        if (prompts.empty() && decodes.empty()) { return !queue_.empty(); }
        if (control(decodes)) { return true; }
        prompt_turn_ = !prompt_turn_;
        if (!prompts.empty() && (decodes.empty() || prompt_turn_)) {
            prefill(prompts[turns_++ % prompts.size()]);
        } else {
            decode(decodes);
        }
        verify_usage();
        return true;
    }

    // What request `id` has answered so far.
    [[nodiscard]] const Answer& answer(std::size_t id) const { return answers_.at(id); }

    [[nodiscard]] const Request& request(std::size_t id) const { return requests_.at(id); }

    [[nodiscard]] std::uint32_t running() const {
        return std::uint32_t(std::count_if(active_.begin(), active_.end(),
                                           [](const auto& active) { return active.has_value(); }));
    }

    [[nodiscard]] std::size_t waiting() const { return queue_.size(); }

    // Whether some request still reads its prompt.
    [[nodiscard]] bool reads_prompt() const {
        return std::any_of(active_.begin(), active_.end(),
                           [](const auto& active) { return active && !active->decodes; });
    }

    // Whether request `id` waits or runs.
    [[nodiscard]] bool unfinished(std::size_t id) const {
        return std::find(queue_.begin(), queue_.end(), id) != queue_.end() ||
               std::any_of(active_.begin(), active_.end(),
                           [&](const auto& active) { return active && active->id == id; });
    }

    void drain() {
        while (step()) {}
    }

    Answer run(const Request& request) {
        const std::size_t id = submit(request);
        drain();
        return answers_[id];
    }

    // The next calls of the execution fail; what the Engine does when one has.
    void fail_after(std::uint64_t calls) { execution_->fail_after(calls); }

    void recover() {
        execution_->fail_after(0);
        program_->fail_all_cleanup();
        manager_.clear_after_program_cleanup();
        for (auto& active : active_) { active.reset(); }
        queue_.clear();
        lease_short_ = false;
        check_empty("after a failure");
    }

    [[nodiscard]] std::uint32_t used_pages() const {
        return program_->physical_usage().device_main_kv_pages;
    }

    // No conversation left: every page and every image is free.
    void close() {
        program_->fail_all_cleanup();
        check_empty("at the end");
    }

    [[nodiscard]] ninfer::RuntimeStats stats() {
        ninfer::RuntimeStats out;
        manager_.populate_runtime_stats(*program_, out);
        return out;
    }

    [[nodiscard]] const FakeExecution& execution() const { return *execution_; }

private:
    struct Active {
        std::size_t id;
        gl::SequenceHandle sequence;
        std::uint32_t limit   = 0; // tokens it may answer
        std::uint32_t wanted  = 0; // tokens after which it ends
        std::uint32_t planned = 0; // prompt chunks
        std::uint32_t chunks  = 0;
        bool decodes          = false;
        bool cancelled        = false; // while its leading block was offered
    };

    // Admits the request at the head of the queue, or takes a cancelled one off it; false: it
    // waits.
    bool admit() {
        const std::size_t id   = queue_.front();
        const Request& request = requests_[id];
        rt::ResolvedExecutionOptions options;
        options.requested_output_tokens = request.output;
        options.allow_prefix_reuse      = request.reuse;
        gl::PreparedPromptData data;
        data.token_ids                = request.prompt;
        data.layout.leading_frontier  = request.leading;
        data.layout.message_frontiers = {std::nullopt, request.leading};
        data.context_cache.allow_engine_automatic_shared_prefixes =
            request.marks == Marks::Automatic;
        if (request.marks == Marks::Tools || request.marks == Marks::Message) {
            data.context_cache.markers.push_back(
                {.after_message_count = 1,
                 .location            = request.marks == Marks::Tools
                                            ? ninfer::PromptCacheMarkerLocation::ToolBoundary
                                            : ninfer::PromptCacheMarkerLocation::MessageBoundary});
        }
        gl::PreparedPrompt prompt      = gl::PreparedPromptAccess::make(std::move(data));
        const gl::RequestBasePlan base = program_->plan_request(prompt, options);
        rt::PlanningAllowance allowance;
        if (request.hurried) { allowance.limit_ns = 0; }
        auto inspection = manager_.inspect(*program_, prompt, base, ++order_, allowance);
        if (inspection.readiness != rt::Readiness::Ready || !inspection.choice) {
            // An idle Engine admits every request that fits the context.
            require(running() != 0, "the request is not admitted");
            return false;
        }
        Answer& answer            = answers_[id];
        answer.reused             = inspection.choice->summary().reusable_prompt_tokens;
        answer.path               = inspection.choice->summary().prefix_reuse_path;
        answer.lane               = inspection.choice->destination().value;
        const std::uint32_t limit = inspection.choice->summary().effective_output_tokens;
        const auto planned =
            std::uint32_t(inspection.choice->summary().service_work_quanta - (limit - 1U));
        require(!active_.at(answer.lane), "a request is admitted to a lane that runs another");
        queue_.pop_front();
        std::atomic<bool> flag = request.cancel == Cancel::BeforeReservation;
        const rt::CancellationFlagView cancellation{&flag};
        const auto reserved = manager_.reserve_materialization(
            *program_, std::move(*inspection.choice), std::move(prompt), cancellation);
        if (request.cancel == Cancel::BeforeReservation) {
            require(reserved == Manager::MaterializationReserveResult::Aborted,
                    "a cancelled admission is reserved");
            verify_usage();
            return true;
        }
        require(reserved == Manager::MaterializationReserveResult::Reserved,
                "the admission is not reserved");
        flag         = request.cancel == Cancel::BeforeStart;
        auto outcome = manager_.progress_context_transaction(*program_, cancellation);
        auto& opened = std::get<Manager::MaterializationOutcome>(outcome);
        require(opened.activation.has_value() == (request.cancel != Cancel::BeforeStart),
                "the admission is not published, or published when cancelled");
        if (!opened.activation) {
            verify_usage();
            return true;
        }
        // The Program decodes while the sequence is shorter than the context.
        const auto room = std::uint32_t(shape_.capacity - request.prompt.size());
        active_[answer.lane].emplace(Active{
            .id       = id,
            .sequence = opened.activation->sequence(),
            .limit    = limit,
            .wanted   = std::min({limit, std::max(room, 1U), request.stop.value_or(limit)}),
            .planned  = planned,
        });
        manager_.adopt(*program_, std::move(*opened.activation));
        verify_usage();
        return true;
    }

    void finish(std::uint32_t lane, bool cancelled) {
        (void)manager_.finish(*program_, rt::LaneId{lane}, active_[lane]->sequence, cancelled);
        answers_[active_[lane]->id].complete = !cancelled;
        active_[lane].reset();
        verify_usage();
    }

    void cancel_at_boundary(std::uint32_t lane) {
        if (!active_[lane]) { return; }
        const Active& active   = *active_[lane];
        const Request& request = requests_[active.id];
        if (active.cancelled ||
            (request.cancel == Cancel::Prompt && !active.decodes &&
             active.chunks == request.cancel_after) ||
            (request.cancel == Cancel::Answer && active.decodes &&
             answers_[active.id].tokens.size() >= request.cancel_after)) {
            finish(lane, true);
        }
    }

    // The Engine's lease settlement before a unit of work.
    void settle_leases() {
        lease_short_ = false;
        for (std::uint32_t lane = 0; lane < shape_.lanes; ++lane) {
            if (!active_[lane] || !active_[lane]->decodes) { continue; }
            Active& active = *active_[lane];
            Answer& answer = answers_[active.id];
            if (const auto shortfall = program_->device_kv_lease_shortfall(active.sequence)) {
                answer.lease_released += manager_.reclaim_device_kv_for_lease(
                    *program_, shortfall->main_pages, shortfall->backend_pages,
                    shortfall->minimum_main_pages, shortfall->minimum_backend_pages);
                if (program_->resume_device_kv_lease(active.sequence)) { continue; }
                lease_short_ = true;
                check(execution_->kept_pages() == 0,
                      "an answer waits for pages while conversations are kept");
            }
            const auto left =
                program_->device_kv_lease_settlement_tokens(active.sequence, control_left(active));
            const auto most = std::uint32_t(answer.tokens.size()) + left.value_or(~0U >> 1U);
            if (program_->device_kv_lease_shortfall(active.sequence) && !left) {
                answer.waited = true;
            }
            if (most < active.wanted) {
                check(shape_.lanes > 1, "an answer is cut short with one lane");
                check(lease_short_, "an answer is cut short while pages are left");
                active.wanted = active.limit = most;
                answer.short_of_pages        = true;
            }
        }
    }

    // The control tokens the answer still gets.
    [[nodiscard]] std::uint32_t control_left(const Active& active) const {
        return answers_[active.id].control_at != 0
                   ? 0U
                   : std::uint32_t(requests_[active.id].control.size());
    }

    // The Engine's control batch: the tokens join every answer that is due for them.
    bool control(const std::vector<std::uint32_t>& lanes) {
        bool any = false;
        for (const std::uint32_t lane : lanes) {
            const Active& active   = *active_[lane];
            const Request& request = requests_[active.id];
            Answer& answer         = answers_[active.id];
            const auto written     = std::uint32_t(answer.tokens.size());
            if (control_left(active) == 0 || written < std::max(1U, request.control_after) ||
                written + control_left(active) >= active.wanted) {
                continue;
            }
            const std::optional<std::uint32_t> split;
            (void)program_->append_forced_tokens(
                std::span<const gl::SequenceHandle>(&active.sequence, 1), request.control,
                std::uint32_t(request.control.size()),
                std::span<const std::optional<std::uint32_t>>(&split, 1));
            answer.control_at = written;
            answer.tokens.insert(answer.tokens.end(), request.control.begin(),
                                 request.control.end());
            any = true;
        }
        return any;
    }

    void prefill(std::uint32_t lane) {
        Active& active = *active_[lane];
        auto progress  = program_->advance_prefill(active.sequence);
        ++active.chunks;
        if (progress.capture) {
            require(!progress.complete && !progress.pending,
                    "a block is offered at the prompt's end");
            capture(lane, std::move(*progress.capture));
        }
        if (!progress.pending) { return; }
        // Chunks wider than the ones beside other lanes, by which a prompt is planned, are fewer.
        const bool wide = shape_.chunk > gl::detail::kSharedPrefillTokens;
        check(active.chunks == active.planned || (wide && active.chunks < active.planned),
              "a prompt takes " + std::to_string(active.chunks) + " chunks, " +
                  std::to_string(active.planned) + " were planned");
        active.decodes            = true;
        const std::uint32_t row[] = {lane};
        commit(std::move(*progress.pending), row);
    }

    // The Engine's active capture: the leading block just read goes to the catalog, or not.
    void capture(std::uint32_t lane, gl::CaptureOffer&& offer) {
        Active& active         = *active_[lane];
        const Request& request = requests_[active.id];
        Answer& answer         = answers_[active.id];
        ++answer.offers;
        std::atomic<bool> flag = request.cancel == Cancel::BeforeCapture;
        const rt::CancellationFlagView cancellation{&flag};
        const auto blocked  = std::uint32_t(queue_.size()) + running() - 1U;
        const auto reserved = manager_.reserve_active_capture(
            *program_, rt::LaneId{lane}, std::move(offer), blocked, cancellation);
        verify_usage();
        active.cancelled =
            request.cancel == Cancel::BeforeCapture || request.cancel == Cancel::Capture;
        if (reserved == Manager::ActiveCaptureReserveResult::Skipped) { return; }
        require(!flag, "a cancelled capture is reserved");
        flag               = request.cancel == Cancel::Capture;
        const auto outcome = manager_.progress_context_transaction(*program_, cancellation);
        const auto status  = std::get<Manager::ActiveCaptureOutcome>(outcome).status;
        require(status == (flag ? rt::ContextTransactionStatus::Aborted
                                : rt::ContextTransactionStatus::Published),
                "a capture is not published, or published when cancelled");
        answer.shared_block = !flag;
        verify_usage();
    }

    void decode(const std::vector<std::uint32_t>& lanes) {
        std::vector<gl::SequenceHandle> sequences;
        std::vector<rt::RoundBudget> budgets;
        for (const std::uint32_t lane : lanes) {
            const Active& active = *active_[lane];
            sequences.push_back(active.sequence);
            budgets.push_back({active.limit - std::uint32_t(answers_[active.id].tokens.size())});
        }
        commit(program_->decode(sequences, budgets), lanes);
    }

    void commit(gl::PendingBatch&& pending, std::span<const std::uint32_t> lanes) {
        std::vector<rt::CommitDecision> decisions;
        std::vector<rt::LaneId> rows;
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const Active& active   = *active_[lanes[row]];
            const Request& request = requests_[active.id];
            Answer& answer         = answers_[active.id];
            const bool cut =
                request.cancel == Cancel::Round && answer.tokens.size() >= request.cancel_after;
            const auto produced = std::uint32_t(pending.row_counts()[row]);
            const auto accepted =
                cut ? 0U : std::min(produced, active.wanted - std::uint32_t(answer.tokens.size()));
            const auto tokens =
                pending.tokens().subspan(row * std::size_t(pending.row_stride()), accepted);
            answer.tokens.insert(answer.tokens.end(), tokens.begin(), tokens.end());
            if (!cut) { answer.rounds.push_back(accepted); }
            decisions.push_back({.accepted_tokens = accepted,
                                 .terminal        = cut || answer.tokens.size() == active.wanted,
                                 .cancelled       = cut});
            rows.push_back(rt::LaneId{lanes[row]});
        }
        const auto committed = program_->commit(std::move(pending), decisions);
        manager_.apply_commit(rows, committed);
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            Answer& answer = answers_[active_[lanes[row]]->id];
            answer.drafted = committed.rows[row].speculative.rounds != 0;
            answer.drafts  = committed.rows[row].speculative.drafted_tokens;
            if (decisions[row].cancelled) {
                active_[lanes[row]].reset();
            } else if (decisions[row].terminal) {
                finish(lanes[row], false);
            }
        }
        verify_usage();
    }

    void check_empty(const std::string& when) {
        check(program_->device_kv_available_pages().main == shape_.pool_pages &&
                  program_->physical_usage().device_state_slots == 0,
              "pages or images are left " + when);
    }

    void verify_usage() {
        const auto usage = program_->physical_usage();
        check(usage.device_main_kv_pages + program_->device_kv_available_pages().main ==
                  shape_.pool_pages,
              "a page belongs to nobody");
        check(usage.device_state_slots <= shape_.images + shape_.lanes,
              "more images than there are");
        check(execution_->wrong_frees() == 0, "a page was freed twice");
        check(execution_->counts_its_pages(), "the pool miscounts the users of a page");
    }

    Shape shape_;
    Manager manager_;
    std::unique_ptr<gl::Program> program_;
    FakeExecution* execution_ = nullptr;
    std::uint64_t order_      = 0;
    std::vector<Request> requests_;
    std::vector<Answer> answers_;
    std::deque<std::size_t> queue_;
    std::vector<std::optional<Active>> active_;
    bool lease_short_    = false;
    bool prompt_turn_    = false;
    std::uint32_t turns_ = 0;
};

[[nodiscard]] std::vector<TokenId> text(std::uint32_t seed, std::uint32_t tokens) {
    std::mt19937 random(seed);
    std::vector<TokenId> out(tokens);
    for (TokenId& token : out) { token = TokenId(10 + random() % 900); }
    return out;
}

[[nodiscard]] std::vector<TokenId> joined(std::vector<TokenId> head,
                                          const std::vector<TokenId>& tail) {
    head.insert(head.end(), tail.begin(), tail.end());
    return head;
}

// The request's answer from the root, on a Program without a context cache.
[[nodiscard]] Answer cold(Shape shape, const Request& request) {
    shape.context_cache = false;
    shape.lanes         = 1;
    shape.pool_pages    = (shape.capacity + kPage - 1U) / kPage;
    Session session(shape);
    return session.run(request);
}

// The answer of `request` in `session`, compared with the one from the root (as far as it goes
// when it is cancelled). With one lane the drafter always has the whole context, so its rounds are
// the same too (`rounds`: with several).
Answer same_as_cold(Session& session, const Shape& shape, Request request, const std::string& what,
                    bool rounds = false) {
    Answer answer = session.run(request);
    if (answer.tokens.empty()) { return answer; }
    request.cancel = Cancel::Never;
    if (!answer.complete) { request.stop = std::uint32_t(answer.tokens.size()); }
    const Answer root = cold(shape, request);
    check(answer.tokens == root.tokens, what + ": the answer differs from the one from the root");
    check(!answer.complete || (shape.lanes > 1 && !rounds) || answer.rounds == root.rounds,
          what + ": the drafter's rounds differ");
    return answer;
}

void check_resume(const Answer& answer, PrefixReusePath path, std::size_t reused,
                  const std::string& what) {
    check(answer.path == path && answer.reused == reused,
          what + ": resumed " + std::to_string(answer.reused) + " tokens (path " +
              std::to_string(int(answer.path)) + "), expected " + std::to_string(reused) +
              " (path " + std::to_string(int(path)) + ")");
}

// One conversation: its next prompt is everything so far and a new turn.
struct Conversation {
    std::vector<TokenId> prompt;
    std::vector<TokenId> answer;

    explicit Conversation(std::vector<TokenId> first) : prompt(std::move(first)) {}

    // Every token but the last one of the answer was executed.
    [[nodiscard]] std::size_t endpoint() const { return prompt.size() + answer.size() - 1U; }

    void turn(const std::vector<TokenId>& more) { prompt = joined(joined(prompt, answer), more); }
};

void alternating(const Shape& base) {
    Shape shape  = base;
    shape.images = 3;
    Session session(shape);
    std::vector<Conversation> talks{Conversation(text(1, 420)), Conversation(text(2, 510))};
    for (std::uint32_t round = 0; round < 4; ++round) {
        for (std::size_t t = 0; t < talks.size(); ++t) {
            Conversation& talk = talks[t];
            const std::string what =
                "alternating, turn " + std::to_string(round) + " of " + std::to_string(t);
            const std::size_t resumed = round == 0 ? 0 : talk.endpoint();
            if (round > 0) { talk.turn(text(10 * round + std::uint32_t(t), 33)); }
            const Answer answer =
                same_as_cold(session, shape, {.prompt = talk.prompt, .output = 21}, what);
            check_resume(answer,
                         round == 0 ? PrefixReusePath::Root : PrefixReusePath::PrivateEndpoint,
                         resumed, what);
            talk.answer = answer.tokens;
        }
    }
    check(session.stats().pressure_private_owners_evicted == 0 &&
              session.stats().pressure_private_owners_degraded == 0,
          "alternating: a conversation lost something");
    session.close();
}

// The same conversation again and again: its endpoint stays in the lane and nothing but the prompt
// anchor of each request is copied.
void continued(const Shape& shape) {
    Session session(shape);
    Conversation talk(text(3, 300));
    talk.answer = same_as_cold(session, shape, {.prompt = talk.prompt}, "continued").tokens;
    for (std::uint32_t round = 1; round < 4; ++round) {
        const std::size_t resumed  = talk.endpoint();
        const std::uint64_t copies = session.execution().copies();
        talk.turn(text(30 + round, 20));
        const Answer answer =
            same_as_cold(session, shape, {.prompt = talk.prompt}, "continued, next turn");
        check_resume(answer, PrefixReusePath::PrivateEndpoint, resumed, "continued, next turn");
        check(session.execution().copies() == copies + 1U,
              "continued: a resume in the lane copies images");
        talk.answer = answer.tokens;
    }
    session.close();
}

// A turn that drops the last answer resumes from the state after its prompt, also after another
// conversation has run.
void anchor(const Shape& shape) {
    for (const bool other : {false, true}) {
        Session session(shape);
        const std::vector<TokenId> first = text(4, 333);
        (void)same_as_cold(session, shape, {.prompt = first, .output = 40}, "anchor, first");
        if (other) { (void)session.run({.prompt = text(5, 200)}); }
        const Answer answer =
            same_as_cold(session, shape, {.prompt = joined(first, text(6, 50))}, "anchor, second");
        check_resume(answer, PrefixReusePath::PrivateLongAnchor, first.size(), "anchor, second");
        session.close();
    }
}

// The same prompt asked again starts at its end and runs only its answer: right after the first
// time, after another conversation, after an answer of one token, whose endpoint is the prompt's
// end, and once it was cancelled before its first token; then the next turn goes on from the last
// answer.
void repeated(const Shape& base) {
    Shape shape  = base;
    shape.images = 3;
    for (const std::uint32_t first : {40U, 1U}) {
        for (const bool other : {false, true}) {
            const std::string what = "repeated, first answer of " + std::to_string(first) +
                                     (other ? ", another between" : "");
            Session session(shape);
            Conversation talk(text(300, 333));
            (void)same_as_cold(session, shape, {.prompt = talk.prompt, .output = first}, what);
            for (std::uint32_t round = 0; round < 3; ++round) {
                if (other) { (void)session.run({.prompt = text(301 + round, 200)}); }
                const std::uint64_t before = session.execution().forwarded();
                const Answer answer =
                    same_as_cold(session, shape, {.prompt = talk.prompt, .output = 30}, what);
                check_resume(answer,
                             first == 1 && round == 0 ? PrefixReusePath::PrivateEndpoint
                                                      : PrefixReusePath::PrivateLongAnchor,
                             talk.prompt.size() - 1U, what);
                check(session.execution().forwarded() == before + 29U,
                      what + ": tokens of the prompt ran again");
                talk.answer = answer.tokens;
            }
            if (other) { (void)session.run({.prompt = text(310, 200)}); }
            const Answer cut = session.run({.prompt = talk.prompt, .cancel = Cancel::Prompt});
            check(cut.tokens.empty() && !cut.complete, what + ": not cancelled as asked");
            const Answer again = same_as_cold(session, shape, {.prompt = talk.prompt}, what);
            check_resume(again, PrefixReusePath::PrivateEndpoint, talk.prompt.size() - 1U,
                         what + ", after a cancellation");
            talk.answer               = again.tokens;
            const std::size_t resumed = talk.endpoint();
            talk.turn(text(311, 20));
            const Answer next = same_as_cold(session, shape, {.prompt = talk.prompt}, what);
            check_resume(next, PrefixReusePath::PrivateEndpoint, resumed, what + ", next turn");
            session.close();
        }
    }
}

// Without an image only the endpoint is kept: the same prompt starts at its end after an answer of
// one token, and from the root after a longer one. A prompt of one token always does.
void repeated_without_images(const Shape& base) {
    Shape shape  = base;
    shape.images = 0;
    Session session(shape);
    const std::vector<TokenId> prompt = text(320, 150), one = text(321, 1);
    (void)session.run({.prompt = prompt, .output = 1});
    check_resume(same_as_cold(session, shape, {.prompt = prompt}, "repeated without images"),
                 PrefixReusePath::PrivateEndpoint, prompt.size() - 1U, "repeated without images");
    check_resume(same_as_cold(session, shape, {.prompt = prompt}, "repeated without images"),
                 PrefixReusePath::Root, 0, "repeated without images, after a longer answer");
    for (std::uint32_t round = 0; round < 2; ++round) {
        check_resume(same_as_cold(session, shape, {.prompt = one, .output = 1}, "one-token prompt"),
                     PrefixReusePath::Root, 0, "one-token prompt");
    }
    session.close();
}

// Two images hold one checkpoint of each of two conversations: they alternate from their prompt
// anchors, and the endpoint is what goes, not a conversation.
void two_images(const Shape& base) {
    Shape shape  = base;
    shape.images = 2;
    Session session(shape);
    std::vector<Conversation> talks{Conversation(text(7, 400)), Conversation(text(8, 450))};
    for (std::uint32_t round = 0; round < 3; ++round) {
        for (std::size_t t = 0; t < talks.size(); ++t) {
            Conversation& talk        = talks[t];
            const std::size_t resumed = talk.prompt.size();
            if (round > 0) { talk.turn(text(70 + 10 * round + std::uint32_t(t), 30)); }
            const Answer answer =
                same_as_cold(session, shape, {.prompt = talk.prompt}, "two images");
            check_resume(answer,
                         round == 0 ? PrefixReusePath::Root : PrefixReusePath::PrivateLongAnchor,
                         round == 0 ? 0 : resumed, "two images");
            talk.answer = answer.tokens;
        }
    }
    check(session.stats().pressure_private_owners_evicted == 0, "two images: an eviction");
    session.close();
}

// One image: another conversation takes the place of the kept one, a request that keeps nothing
// leaves it its prompt anchor.
void one_image(const Shape& base) {
    Shape shape                      = base;
    shape.images                     = 1;
    const std::vector<TokenId> first = text(9, 300), second = text(10, 280);
    {
        Session session(shape);
        (void)session.run({.prompt = first});
        (void)same_as_cold(session, shape, {.prompt = second}, "one image, second");
        check(session.stats().pressure_private_owners_evicted == 1, "one image: no eviction");
        const Answer again =
            same_as_cold(session, shape, {.prompt = joined(first, text(11, 9))}, "one image");
        check_resume(again, PrefixReusePath::Root, 0, "one image, evicted");
        session.close();
    }
    {
        Session session(shape);
        (void)session.run({.prompt = first});
        (void)same_as_cold(session, shape, {.prompt = second, .reuse = false}, "not kept");
        const Answer again =
            same_as_cold(session, shape, {.prompt = joined(first, text(11, 9))}, "one image");
        check_resume(again, PrefixReusePath::PrivateLongAnchor, first.size(),
                     "one image, beside a request that keeps nothing");
        session.close();
    }
}

// The pool holds the running request and one kept conversation: the third request takes the pages
// of the least recent one only, and is kept in its place.
void eviction(const Shape& shape) {
    Session session(shape);
    std::vector<Conversation> talks{Conversation(text(12, 700)), Conversation(text(13, 700)),
                                    Conversation(text(14, 900))};
    for (Conversation& talk : talks) {
        talk.answer = same_as_cold(session, shape, {.prompt = talk.prompt}, "eviction").tokens;
    }
    check(session.stats().pressure_private_owners_evicted == 1, "eviction: not exactly one");
    for (const std::size_t t : {2U, 1U, 0U}) {
        const std::string what    = "eviction, conversation " + std::to_string(t);
        const std::size_t resumed = talks[t].endpoint();
        talks[t].turn(text(15 + std::uint32_t(t), 12));
        const Answer answer = same_as_cold(session, shape, {.prompt = talks[t].prompt}, what);
        check_resume(answer, t == 0 ? PrefixReusePath::Root : PrefixReusePath::PrivateEndpoint,
                     t == 0 ? 0 : resumed, what);
    }
    session.close();
}

// A request that needs the pages of several conversations takes exactly as many, from the root and
// from its own conversation, with and without time to search for the best ones.
void several_victims(const Shape& base) {
    Shape shape  = base;
    shape.images = 8;
    for (const bool hurried : {false, true}) {
        for (const std::uint32_t victims : {2U, 3U}) {
            const std::string what =
                "several victims, " + std::to_string(victims) + (hurried ? " in a hurry" : "");
            Session session(shape);
            std::vector<Conversation> talks;
            for (std::uint32_t t = 0; t < 3; ++t) {
                talks.emplace_back(text(60 + t, 500));
                talks.back().answer = session.run({.prompt = talks.back().prompt}).tokens;
            }
            const Request request{.prompt  = text(64, victims == 2 ? 900 : 1500),
                                  .hurried = hurried};
            (void)same_as_cold(session, shape, request, what);
            const std::uint64_t evicted = session.stats().pressure_private_owners_evicted;
            check(hurried ? evicted >= victims : evicted == victims,
                  what + ": evicted " + std::to_string(evicted));
            session.close();
        }
        Session session(shape);
        std::vector<Conversation> talks;
        for (std::uint32_t t = 0; t < 3; ++t) {
            talks.emplace_back(text(65 + t, 500));
            talks.back().answer = session.run({.prompt = talks.back().prompt}).tokens;
        }
        const std::size_t resumed = talks[0].endpoint();
        talks[0].turn(text(68, 1300));
        const Request request{.prompt = talks[0].prompt, .hurried = hurried};
        const Answer answer = same_as_cold(session, shape, request, "several victims, grown");
        if (!hurried) {
            check_resume(answer, PrefixReusePath::PrivateEndpoint, resumed,
                         "several victims, grown");
            check(session.stats().pressure_private_owners_evicted == 2,
                  "several victims, grown: evicted " +
                      std::to_string(session.stats().pressure_private_owners_evicted));
        }
        session.close();
    }
}

// A long prompt with a one-token answer serves the request that continues it, and goes before the
// conversations although it is the most recent and the dearest to run again.
void one_off(const Shape& base) {
    Shape shape                        = base;
    shape.images                       = 8;
    shape.pool_pages                   = 40;
    const std::vector<TokenId> warm_up = text(90, 800);
    {
        Session session(shape);
        (void)session.run({.prompt = warm_up, .output = 1});
        const Answer next = same_as_cold(session, shape, {.prompt = joined(warm_up, text(91, 20))},
                                         "one-off, continued");
        check_resume(next, PrefixReusePath::PrivateEndpoint, warm_up.size(), "one-off, continued");
        session.close();
    }
    Session session(shape);
    std::vector<Conversation> talks{Conversation(text(92, 640)), Conversation(text(93, 640)),
                                    Conversation(text(94, 640))};
    for (std::size_t t = 0; t < talks.size(); ++t) {
        if (t == 2) { (void)session.run({.prompt = warm_up, .output = 1}); }
        talks[t].answer = session.run({.prompt = talks[t].prompt}).tokens;
    }
    check(session.stats().pressure_private_owners_evicted == 1, "one-off: not exactly one");
    for (Conversation& talk : talks) {
        const std::size_t resumed = talk.endpoint();
        talk.turn(text(96, 5));
        const Answer answer = same_as_cold(session, shape, {.prompt = talk.prompt}, "one-off");
        check_resume(answer, PrefixReusePath::PrivateEndpoint, resumed, "one-off, a conversation");
    }
    session.close();
}

// A finished request keeps the pages of the tokens it ran and no more, whatever its limit was.
void kept_pages(const Shape& base) {
    for (const std::uint32_t window : {0U, 128U}) {
        Shape shape        = base;
        shape.lease_window = window;
        Session session(shape);
        const Conversation talk(text(95, 200));
        (void)session.run({.prompt = talk.prompt, .output = shape.capacity, .stop = 60});
        check(session.used_pages() == (200U + 59U + kPage - 1U) / kPage,
              "a finished request holds " + std::to_string(session.used_pages()) + " pages");
        session.close();
    }
}

// A prompt that fills the context evicts everything; a conversation grows to the context's end.
void whole_context(const Shape& shape) {
    Session session(shape);
    (void)session.run({.prompt = text(17, 300)});
    (void)session.run({.prompt = text(18, 300)});
    Conversation talk(text(19, shape.capacity - 200));
    talk.answer =
        same_as_cold(session, shape, {.prompt = talk.prompt, .output = 30}, "whole context").tokens;
    const std::size_t resumed = talk.endpoint();
    talk.turn(text(20, 40));
    const Answer last = same_as_cold(
        session, shape, {.prompt = talk.prompt, .output = shape.capacity}, "to the context's end");
    check_resume(last, PrefixReusePath::PrivateEndpoint, resumed, "to the context's end");
    check(talk.prompt.size() + last.tokens.size() == shape.capacity,
          "the context's end: " + std::to_string(last.tokens.size()) + " tokens");
    session.close();
}

// A long output limit alone takes no conversation's pages; the answer that really gets long takes
// them one conversation at a time, the least recent first, and goes on.
void lease(const Shape& base) {
    Shape shape  = base;
    shape.images = 8;
    Session session(shape);
    std::vector<Conversation> talks{Conversation(text(21, 500)), Conversation(text(22, 500))};
    for (Conversation& talk : talks) { talk.answer = session.run({.prompt = talk.prompt}).tokens; }
    const Answer brief = same_as_cold(
        session, shape, {.prompt = text(23, 100), .output = shape.capacity, .stop = 10},
        "lease, a short answer");
    check(brief.lease_released == 0 && session.stats().pressure_private_owners_evicted == 0,
          "lease: an output limit alone evicts");
    const Answer answer = same_as_cold(
        session, shape, {.prompt = text(24, 100), .output = shape.capacity, .stop = 1100},
        "lease, a long answer");
    check(answer.lease_released >= 1 && answer.lease_released <= 2,
          "lease: released " + std::to_string(answer.lease_released));
    const std::size_t resumed = talks[1].endpoint();
    talks[1].turn(text(25, 12));
    const Answer kept = same_as_cold(session, shape, {.prompt = talks[1].prompt}, "lease, kept");
    check_resume(kept, PrefixReusePath::PrivateEndpoint, resumed, "lease, the recent one");
    session.close();
}

// --kv-lease-window 0: the whole output is reserved at admission.
void whole_output(const Shape& base) {
    Shape shape        = base;
    shape.lease_window = 0;
    Session session(shape);
    (void)session.run({.prompt = text(26, 500)});
    const Answer answer = same_as_cold(
        session, shape, {.prompt = text(27, 100), .output = 1700, .stop = 1500}, "whole output");
    check(answer.lease_released == 0 && session.stats().pressure_private_owners_evicted == 1,
          "whole output: not reserved at admission");
    session.close();
}

// A request that resumed a conversation is cancelled at every stage: until it starts the
// conversation keeps everything, later it is what the request has run, or gone if its round had
// started; the other conversation keeps everything and no page or image is lost.
void cancelled(const Shape& base) {
    Shape shape  = base;
    shape.images = 6;

    struct Case {
        Cancel cancel;
        std::uint32_t after;
    };

    for (const auto& [cancel, after] :
         {Case{Cancel::BeforeReservation, 0}, Case{Cancel::BeforeStart, 0}, Case{Cancel::Prompt, 0},
          Case{Cancel::Prompt, 2}, Case{Cancel::Answer, 1}, Case{Cancel::Answer, 9},
          Case{Cancel::Round, 0}, Case{Cancel::Round, 9}}) {
        const std::string what =
            "cancelled " + std::to_string(int(cancel)) + "/" + std::to_string(after);
        for (const bool resumed : {false, true}) {
            Session session(shape);
            Conversation other(text(28, 400)), talk(text(29, 300));
            other.answer = session.run({.prompt = other.prompt}).tokens;
            if (resumed) {
                talk.answer = session.run({.prompt = talk.prompt}).tokens;
                (void)session.run({.prompt = text(27, 90)});
            }
            const std::size_t before = resumed ? talk.endpoint() : 0;
            if (resumed) { talk.turn(text(30, 350)); }
            const Answer cut = same_as_cold(
                session, shape, {.prompt = talk.prompt, .cancel = cancel, .cancel_after = after},
                what);
            check(cut.reused == before && !cut.complete, what + ": not cancelled as asked");
            // What is left of the conversation.
            std::size_t left = before;
            if (cancel == Cancel::Prompt) {
                left = std::min(before + std::size_t(after) * shape.chunk, talk.prompt.size());
            } else if (cancel == Cancel::Answer) {
                left = talk.prompt.size() + cut.tokens.size() - 1U;
            } else if (cancel == Cancel::Round) {
                left = 0;
            }
            const Request again{.prompt = joined(joined(talk.prompt, cut.tokens), text(31, 40))};
            const Answer whole = same_as_cold(session, shape, again, what + ", again");
            check_resume(whole,
                         left == 0 ? PrefixReusePath::Root : PrefixReusePath::PrivateEndpoint, left,
                         what + ", again");
            const std::size_t kept = other.endpoint();
            other.turn(text(32, 12));
            const Answer rest =
                same_as_cold(session, shape, {.prompt = other.prompt}, what + ", the other");
            check_resume(rest, PrefixReusePath::PrivateEndpoint, kept, what + ", the other");
            session.close();
        }
    }
}

// Every call of the execution fails once, during a resume that saves the other conversation, takes
// pages from a third one and answers: after the Engine's cleanup nothing is left, and the Program
// serves on.
void failures_everywhere(const Shape& base) {
    Shape shape          = base;
    shape.pool_pages     = 32;
    shape.images         = 3;
    bool finished        = false;
    std::uint32_t failed = 0;
    for (std::uint64_t call = 1; !finished; ++call) {
        Session session(shape);
        Conversation talk(text(80, 600));
        talk.answer = session.run({.prompt = talk.prompt}).tokens;
        (void)session.run({.prompt = text(81, 500)});
        (void)session.run({.prompt = text(82, 300)});
        talk.turn(text(83, 500));
        session.fail_after(call);
        try {
            (void)session.run({.prompt = talk.prompt, .output = 24});
            finished = true;
        } catch (const DeviceFailure&) { ++failed; }
        session.recover();
        const Answer answer =
            same_as_cold(session, shape, {.prompt = talk.prompt}, "after a failure");
        check_resume(answer, PrefixReusePath::Root, 0, "after a failure");
        session.close();
    }
    check(failed >= 10, "failures: only " + std::to_string(failed) + " calls failed");
}

// An answer of one token ends at the prompt: the anchor is the endpoint.
void one_token(const Shape& base) {
    Shape shape  = base;
    shape.images = 3;
    Session session(shape);
    std::vector<Conversation> talks{Conversation(text(32, 256)), Conversation(text(33, 257))};
    for (std::uint32_t round = 0; round < 3; ++round) {
        for (std::size_t t = 0; t < talks.size(); ++t) {
            Conversation& talk        = talks[t];
            const std::size_t resumed = round == 0 ? 0 : talk.endpoint();
            if (round > 0) { talk.turn(text(330 + 10 * round + std::uint32_t(t), 64)); }
            const Answer answer =
                same_as_cold(session, shape, {.prompt = talk.prompt, .output = 1}, "one token");
            check_resume(answer,
                         round == 0 ? PrefixReusePath::Root : PrefixReusePath::PrivateEndpoint,
                         resumed, "one token");
            talk.answer = answer.tokens;
        }
    }
    session.close();
}

// More conversations than the catalog has places: the least recent one makes room.
void many(const Shape& base) {
    Shape shape   = base;
    shape.images  = 32;
    shape.catalog = 4;
    Session session(shape);
    std::vector<Conversation> talks;
    for (std::uint32_t t = 0; t < 6; ++t) {
        talks.emplace_back(text(40 + t, 100 + t));
        talks.back().answer =
            same_as_cold(session, shape, {.prompt = talks.back().prompt}, "many").tokens;
    }
    for (std::uint32_t t = 6; t-- > 0;) {
        const std::size_t resumed = talks[t].endpoint();
        talks[t].turn(text(50 + t, 5));
        const Answer answer =
            same_as_cold(session, shape, {.prompt = talks[t].prompt}, "many, again");
        if (t >= 3) {
            check_resume(answer, PrefixReusePath::PrivateEndpoint, resumed,
                         "many, conversation " + std::to_string(t));
        }
    }
    session.close();
}

// The answer of request `id` so far is the one from the root.
void check_answer(const Session& session, std::size_t id, const std::string& what) {
    const Answer& answer = session.answer(id);
    if (answer.tokens.empty()) { return; }
    check(answer.tokens == root_answer(session.request(id).prompt, answer.tokens.size(),
                                       session.request(id).control, answer.control_at),
          what + ": the answer differs from the one from the root");
}

// Three conversations at once, each one's turns submitted while the others write: every turn
// resumes from its endpoint, whichever lane it gets and whatever the others do.
void several_at_once(const Shape& base) {
    Shape shape      = base;
    shape.lanes      = 3;
    shape.pool_pages = 96;
    shape.images     = 8;
    Session session(shape);
    std::vector<Conversation> talks{Conversation(text(101, 420)), Conversation(text(102, 510)),
                                    Conversation(text(103, 90))};
    std::vector<std::size_t> last(3), turns(3, 0);
    const auto submit = [&](std::size_t t) {
        // Answers of different lengths: a turn starts while the others are in the middle of theirs.
        last[t] = session.submit({.prompt = talks[t].prompt, .output = std::uint32_t(20 + 31 * t)});
    };
    for (std::size_t t = 0; t < talks.size(); ++t) { submit(t); }
    std::uint32_t together = 0;
    std::vector<std::size_t> expected(3, 0);
    while (session.step()) {
        for (std::size_t t = 0; t < talks.size(); ++t) {
            const Answer& answer = session.answer(last[t]);
            if (!answer.complete || turns[t] == 6) { continue; }
            const std::string what =
                "several at once, turn " + std::to_string(turns[t]) + " of " + std::to_string(t);
            check_answer(session, last[t], what);
            check_resume(answer,
                         turns[t] == 0 ? PrefixReusePath::Root : PrefixReusePath::PrivateEndpoint,
                         expected[t], what);
            if (++turns[t] == 6) { continue; }
            talks[t].answer = answer.tokens;
            expected[t]     = talks[t].endpoint();
            talks[t].turn(text(110 + 10 * std::uint32_t(turns[t]) + std::uint32_t(t), 33));
            together += session.running();
            submit(t);
        }
    }
    check(turns == std::vector<std::size_t>(3, 6), "several at once: turns are missing");
    check(together > 15, "several at once: the turns did not overlap");
    session.close();
}

// With as many lanes as conversations each one stays in its lane, the drafter's context too: a turn
// copies nothing but its prompt anchor.
void own_lane(const Shape& base) {
    Shape shape      = base;
    shape.lanes      = 3;
    shape.pool_pages = 64;
    shape.images     = 8;
    Session session(shape);
    std::vector<Conversation> talks{Conversation(text(120, 300)), Conversation(text(121, 280)),
                                    Conversation(text(122, 260))};
    std::vector<std::uint32_t> lanes;
    for (std::uint32_t round = 0; round < 4; ++round) {
        for (std::size_t t = 0; t < talks.size(); ++t) {
            Conversation& talk         = talks[t];
            const std::size_t resumed  = round == 0 ? 0 : talk.endpoint();
            const std::uint64_t copies = session.execution().copies();
            if (round > 0) { talk.turn(text(123 + 10 * round + std::uint32_t(t), 15)); }
            const Answer answer = same_as_cold(
                session, shape, {.prompt = talk.prompt, .output = 30}, "own lane", true);
            check_resume(answer,
                         round == 0 ? PrefixReusePath::Root : PrefixReusePath::PrivateEndpoint,
                         resumed, "own lane");
            if (round == 0) {
                lanes.push_back(answer.lane);
            } else {
                check(answer.lane == lanes[t], "own lane: a conversation changes lane");
            }
            check(session.execution().copies() <= copies + 1U, "own lane: images are copied");
            check(answer.drafted == (shape.draft_tokens > 0), "own lane: no drafts");
            talk.answer = answer.tokens;
        }
    }
    session.close();
}

// More conversations than lanes: the one that runs next takes the lane of the least recent one,
// whose endpoint moves to an image.
void more_than_lanes(const Shape& base) {
    Shape shape      = base;
    shape.lanes      = 2;
    shape.pool_pages = 96;
    shape.images     = 10;
    Session session(shape);
    std::vector<Conversation> talks;
    for (std::uint32_t t = 0; t < 5; ++t) { talks.emplace_back(text(130 + t, 200 + 10 * t)); }
    for (std::uint32_t round = 0; round < 3; ++round) {
        for (std::size_t t = 0; t < talks.size(); ++t) {
            Conversation& talk        = talks[t];
            const std::size_t resumed = round == 0 ? 0 : talk.endpoint();
            if (round > 0) { talk.turn(text(140 + 10 * round + std::uint32_t(t), 15)); }
            const Answer answer = same_as_cold(
                session, shape, {.prompt = talk.prompt, .output = 30}, "more talks", true);
            check_resume(answer,
                         round == 0 ? PrefixReusePath::Root : PrefixReusePath::PrivateEndpoint,
                         resumed, "more talks than lanes");
            talk.answer = answer.tokens;
        }
    }
    check(session.stats().pressure_private_owners_evicted == 0, "more talks: an eviction");
    session.close();
}

// Two requests continue the same conversation at the same moment: one resumes it, the other finds
// what is left and reads its prompt; both answer as from the root, and both can be continued.
void same_conversation_twice(const Shape& base) {
    Shape shape      = base;
    shape.lanes      = 3;
    shape.pool_pages = 96;
    shape.images     = 8;
    for (const bool busy : {false, true}) {
        Session session(shape);
        Conversation talk(text(150, 400));
        talk.answer = session.run({.prompt = talk.prompt}).tokens;
        if (busy) { (void)session.submit({.prompt = text(151, 100), .output = 200}); }
        const std::size_t resumed = talk.endpoint();
        Conversation left = talk, right = talk;
        left.turn(text(152, 40));
        right.turn(text(153, 50));
        const std::size_t first  = session.submit({.prompt = left.prompt, .output = 50});
        const std::size_t second = session.submit({.prompt = right.prompt, .output = 40});
        session.drain();
        check_resume(session.answer(first), PrefixReusePath::PrivateEndpoint, resumed,
                     "the same conversation twice, first");
        check_resume(session.answer(second), PrefixReusePath::Root, 0,
                     "the same conversation twice, second");
        check(session.answer(first).lane != session.answer(second).lane, "two requests, one lane");
        for (const auto& [id, copy] : {std::pair(first, &left), std::pair(second, &right)}) {
            check_answer(session, id, "the same conversation twice");
            copy->answer            = session.answer(id).tokens;
            const std::size_t whole = copy->endpoint();
            copy->turn(text(154, 20));
            const Answer next =
                same_as_cold(session, shape, {.prompt = copy->prompt}, "one of the two, continued");
            check_resume(next, PrefixReusePath::PrivateEndpoint, whole,
                         "one of the two, continued");
        }
        session.close();
    }
}

// Running answers that together outgrow the pool: kept conversations go first, the least recent
// before the others; then an answer that finds no page goes on as far as the ones it holds, and
// ends there unless some come back; the queue waits for it and is served, and everything written is
// right.
void pool_runs_out(const Shape& base) {
    Shape shape      = base;
    shape.lanes      = 3;
    shape.pool_pages = 32;
    shape.images     = 8;
    {
        // Two answers that fit once the kept conversation is gone.
        Session session(shape);
        (void)session.run({.prompt = text(160, 600)});
        const std::size_t a =
            session.submit({.prompt = text(161, 200), .output = shape.capacity, .stop = 700});
        const std::size_t b =
            session.submit({.prompt = text(162, 200), .output = shape.capacity, .stop = 600});
        session.drain();
        check(session.answer(a).lease_released + session.answer(b).lease_released == 1,
              "the pool runs out: the kept conversation is not released once");
        for (const std::size_t id : {a, b}) {
            check(session.answer(id).complete && !session.answer(id).short_of_pages,
                  "the pool runs out: an answer ends although a conversation was kept");
            check_answer(session, id, "the pool runs out, two answers");
        }
        session.close();
    }
    std::uint32_t waited = 0;
    for (std::uint32_t written = 380; written < 500; written += 4) {
        // The other answer ends sooner or later before the pool does: an answer that is short of
        // pages takes the ones that come back in time.
        Session session(shape);
        const std::size_t grows =
            session.submit({.prompt = text(155, 200), .output = shape.capacity, .stop = 900});
        const std::size_t ends =
            session.submit({.prompt = text(156, 900), .output = shape.capacity, .stop = written});
        session.drain();
        for (const std::size_t id : {grows, ends}) {
            check_answer(session, id, "the pool runs out, pages come back");
        }
        waited += session.answer(grows).waited && !session.answer(grows).short_of_pages ? 1U : 0U;
        session.close();
    }
    check(waited > 0, "the pool runs out: no answer goes on with the pages that come back");
    Session session(shape);
    (void)session.run({.prompt = text(163, 500)});
    std::vector<std::size_t> ids;
    for (std::uint32_t i = 0; i < 5; ++i) {
        ids.push_back(session.submit(
            {.prompt = text(164 + i, 150 + 20 * i), .output = shape.capacity, .stop = 1500}));
    }
    session.drain();
    std::uint32_t cut = 0;
    std::size_t least = shape.capacity;
    for (const std::size_t id : ids) {
        check(session.answer(id).complete, "the pool runs out: a request is not answered");
        check_answer(session, id, "the pool runs out");
        cut += session.answer(id).short_of_pages ? 1U : 0U;
        least = std::min(least, session.answer(id).tokens.size());
    }
    // 5 x 1 700 positions do not fit in 2 048, but every request got its first window at least.
    check(cut >= 1, "the pool runs out: no answer is cut");
    check(least + shape.draft_tokens >= shape.lease_window,
          "the pool runs out: an answer of " + std::to_string(least) + " tokens");
    session.close();
}

// A request that would take the pages a running answer needs next waits for it instead.
void admission_leaves_a_window(const Shape& base) {
    Shape shape        = base;
    shape.lanes        = 2;
    shape.pool_pages   = 32;
    shape.images       = 4;
    shape.lease_window = 192;
    Session session(shape);
    // 1 100 positions in all; at admission 900 + 192 of the 2 048.
    const std::size_t writer =
        session.submit({.prompt = text(170, 900), .output = 400, .stop = 390});
    while (session.answer(writer).tokens.empty()) { session.step(); }
    // It fits in the free pages, not beside the writer's next window.
    const std::size_t next = session.submit({.prompt = text(171, 700), .output = 16});
    session.step();
    check(session.waiting() == 1, "a request takes the pages of the running answer");
    session.drain();
    for (const std::size_t id : {writer, next}) {
        check(session.answer(id).complete && !session.answer(id).short_of_pages,
              "an answer beside a waiting request is cut");
        check_answer(session, id, "beside a waiting request");
    }
    session.close();
}

// Fewer images than running requests, down to none: every request is admitted at once, the
// conversations keep what still fits.
void few_images(const Shape& base) {
    for (const std::uint32_t images : {0U, 1U, 2U}) {
        const std::string what = std::to_string(images) + " images";
        Shape shape            = base;
        shape.lanes            = 3;
        shape.pool_pages       = 96;
        shape.images           = images;
        Session session(shape);
        std::vector<Conversation> talks{Conversation(text(180, 300)), Conversation(text(181, 310)),
                                        Conversation(text(182, 320))};
        for (std::uint32_t round = 0; round < 3; ++round) {
            std::vector<std::size_t> ids, resumed;
            for (std::size_t t = 0; t < talks.size(); ++t) {
                resumed.push_back(round == 0 ? 0 : talks[t].endpoint());
                if (round > 0) { talks[t].turn(text(183 + 10 * round + std::uint32_t(t), 20)); }
                // The first conversation ends first.
                ids.push_back(session.submit(
                    {.prompt = talks[t].prompt, .output = 40U + 40U * std::uint32_t(t)}));
            }
            (void)session.step();
            check(session.running() == 3, what + ": a request waits for an image");
            session.drain();
            for (std::size_t t = 0; t < talks.size(); ++t) {
                check_answer(session, ids[t], what);
                // Three lanes hold three endpoints without an image.
                check_resume(session.answer(ids[t]),
                             round == 0 ? PrefixReusePath::Root : PrefixReusePath::PrivateEndpoint,
                             resumed[t], what);
                talks[t].answer = session.answer(ids[t]).tokens;
            }
        }
        check(session.stats().pressure_private_owners_evicted == 0, what + ": an eviction");
        // A fourth conversation takes the lane of the first: the others keep their endpoints.
        (void)same_as_cold(session, shape, {.prompt = text(189, 200)}, what + ", one more");
        for (const std::size_t t : {2U, 1U}) {
            const std::size_t endpoint = talks[t].endpoint();
            talks[t].turn(text(188, 10));
            const Answer answer = same_as_cold(session, shape, {.prompt = talks[t].prompt}, what);
            check_resume(answer, PrefixReusePath::PrivateEndpoint, endpoint, what + ", one more");
        }
        session.close();
    }
}

// The images are short but a kept conversation's endpoint is still in its lane: it gives up the
// image of its prompt anchor, not itself.
void reduced_to_the_endpoint(const Shape& base) {
    Shape shape      = base;
    shape.lanes      = 2;
    shape.images     = 1;
    shape.pool_pages = 64;
    Session session(shape);
    Conversation talk(text(190, 400));
    talk.answer = session.run({.prompt = talk.prompt}).tokens;
    (void)same_as_cold(session, shape, {.prompt = text(191, 300)}, "reduced, the other");
    check(session.stats().pressure_private_owners_evicted == 0 &&
              session.stats().pressure_private_owners_degraded == 1,
          "reduced: the conversation does not lose its anchor alone");
    const std::size_t resumed = talk.endpoint();
    talk.turn(text(192, 30));
    const Answer answer = same_as_cold(session, shape, {.prompt = talk.prompt}, "reduced");
    check_resume(answer, PrefixReusePath::PrivateEndpoint, resumed, "reduced");
    session.close();
}

// Every lane has a drafter's context of its own: a conversation drafts from its first token on when
// it goes on in its lane or from an image, one after the other and together (FakeExecution checks
// every position a round reads).
void drafter_context(const Shape& base) {
    if (base.draft_tokens == 0) { return; }
    Shape shape      = base;
    shape.lanes      = 2;
    shape.pool_pages = 96;
    for (const std::uint32_t images : {8U, 0U}) {
        for (const std::size_t count : {2U, 3U}) {
            // Without images only the conversations that stay in their lanes resume.
            if (images == 0 && count > shape.lanes) { continue; }
            shape.images           = images;
            const std::string what = "drafter, " + std::to_string(images) + " images, " +
                                     std::to_string(count) + " talks";
            Session session(shape);
            std::vector<Conversation> talks;
            for (std::uint32_t t = 0; t < count; ++t) {
                talks.emplace_back(text(200 + t, 300 + t));
            }
            for (std::uint32_t round = 0; round < 3; ++round) {
                for (std::size_t t = 0; t < count; ++t) {
                    Conversation& talk = talks[t];
                    // Shorter than the drafter's window.
                    if (round > 0) { talk.turn(text(210 + 10 * round + std::uint32_t(t), 5)); }
                    const Answer answer = same_as_cold(
                        session, shape, {.prompt = talk.prompt, .output = 12}, what, true);
                    check(answer.reused > 0 || round == 0, what + ": nothing resumed");
                    check(answer.drafted, what + ": no drafts in turn " + std::to_string(round));
                    talk.answer = answer.tokens;
                }
            }
            std::vector<std::size_t> ids;
            for (Conversation& talk : talks) {
                talk.turn(text(240, 30));
                ids.push_back(session.submit({.prompt = talk.prompt, .output = 60}));
            }
            session.drain();
            for (const std::size_t id : ids) {
                check_answer(session, id, what + ", together");
                check(session.answer(id).drafted, what + ": no drafts together");
            }
            check(session.execution().together(2).rounds > 0, what + ": no round of both");
            session.close();
        }
    }
}

// What the drafter holds of every lane, step by step (DrafterContext).
void drafter_rules() {
    constexpr std::uint32_t window = 8;
    gl::detail::DrafterContext context(window, 2, 2);
    check(!context.covers(0, 0) && !context.covers(2, 0), "drafter rules: a context nobody fed");
    context.reset(0);
    context.feed(0, 0, 20);
    check(context.covers(0, 20) && !context.covers(0, 19) && !context.covers(0, 21),
          "drafter rules: a round away from the end of what was fed");
    // Another one beside it has its own; an image of a lane nobody fed has none.
    check(!context.covers(1, 20) && !context.save(1, 1) && context.save(0, 0),
          "drafter rules: whose context an image has");
    context.reset(1);
    context.feed(1, 0, 5);
    check(context.covers(1, 5) && context.covers(0, 20) && context.end(1) == 5 &&
              context.end(0) == 20,
          "drafter rules: a lane's context is another's");
    // From an image without a context: from what it feeds, once that is a whole window.
    check(!context.restore(1, 1) && !context.covers(1, 5) && context.end(1) == 0,
          "drafter rules: a context from an image without one");
    context.feed(1, 20, window - 1U);
    check(!context.covers(1, 27), "drafter rules: a round before a whole window was fed");
    context.feed(1, 27, 1);
    check(context.covers(1, 28), "drafter rules: no round after a whole window was fed");
    // A round feeds what it licenses, and keeps less when the answer ends within it.
    context.feed(1, 28, 4);
    context.cut(1, 4, 1);
    check(context.covers(1, 29) && context.end(1) == 29, "drafter rules: a round cut short");
    // Positions that were not fed: a whole window again.
    context.feed(1, 31, window - 1U);
    check(!context.covers(1, 38), "drafter rules: a round over positions that were not fed");
    context.feed(1, 38, 1);
    check(context.covers(1, 39), "drafter rules: no round a window after the gap");
    check(context.restore(1, 0) && context.covers(1, 20) && context.covers(0, 20),
          "drafter rules: the image's context is not resumed");
}

// Requests that write together take their rounds together: every number of them that a round has
// rows for drafts, each as many tokens as the round's columns allow; more take ordinary steps,
// until enough of them have ended.
void rounds_together(const Shape& base) {
    if (base.draft_tokens == 0) { return; }
    Shape shape      = base;
    shape.lanes      = 6;
    shape.pool_pages = 96;
    shape.images     = 8;
    for (std::uint32_t count = 2; count <= shape.lanes; ++count) {
        const std::string what = std::to_string(count) + " requests together";
        Session session(shape);
        std::vector<std::size_t> ids;
        for (std::uint32_t t = 0; t < count; ++t) {
            ids.push_back(session.submit({.prompt = text(260 + t, 90), .output = 200}));
        }
        // Up to the first token of every one, then while they all write.
        while (std::any_of(ids.begin(), ids.end(),
                           [&](std::size_t id) { return session.answer(id).tokens.empty(); })) {
            (void)session.step();
        }
        const auto before = [&] {
            std::vector<FakeExecution::Together> out;
            for (std::size_t rows = 1; rows <= gl::speculative::kMaxRows; ++rows) {
                out.push_back(session.execution().together(rows));
            }
            return out;
        }();
        std::vector<std::size_t> written;
        for (const std::size_t id : ids) { written.push_back(session.answer(id).rounds.size()); }
        for (int step = 0; step < 6; ++step) { (void)session.step(); }
        for (std::size_t rows = 1; rows <= gl::speculative::kMaxRows; ++rows) {
            const auto& now = session.execution().together(rows);
            check(now.rounds - before[rows - 1U].rounds == (rows == count ? 6U : 0U),
                  what + ": " + std::to_string(now.rounds - before[rows - 1U].rounds) +
                      " rounds of " + std::to_string(rows));
            if (rows == count) {
                const std::uint32_t expected = rows == 2 ? 7 : rows == 3 ? 4 : 3;
                check(now.widest == expected, what + ": " + std::to_string(now.widest) + " drafts");
            }
        }
        for (std::size_t t = 0; t < ids.size(); ++t) {
            const std::vector<std::uint32_t>& rounds = session.answer(ids[t]).rounds;
            check(rounds.size() == written[t] + 6U, what + ": a request waits for the others");
            check(count <= 4 || std::all_of(rounds.end() - 6, rounds.end(),
                                            [](std::uint32_t tokens) { return tokens == 1; }),
                  what + ": more than one token of an ordinary step");
        }
        session.drain();
        for (const std::size_t id : ids) {
            check_answer(session, id, what);
            check(session.answer(id).complete && session.answer(id).drafted, what + ": no drafts");
        }
        session.close();
    }
}

// Requests whose answers end at different places, one of them at the end of the context: a row that
// has no drafts left to verify does not stop the others', and the one that a round does not fit
// steps beside it.
void uneven_rounds(const Shape& base) {
    if (base.draft_tokens == 0) { return; }
    Shape shape      = base;
    shape.lanes      = 4;
    shape.capacity   = 400;
    shape.pool_pages = 40;
    shape.images     = 4;
    for (const bool chooses : {false, true}) {
        shape.chooses = chooses;
        for (std::uint32_t seed = 0; seed < 8; ++seed) {
            const std::string what =
                "uneven rounds " + std::to_string(seed) + (chooses ? ", chosen" : "");
            Session session(shape);
            std::vector<std::size_t> ids;
            // The last one reaches the end of the context while the others write.
            const std::array<std::uint32_t, 4> outputs{31 + seed, 45 + 3 * seed, 90, 200};
            for (std::uint32_t t = 0; t < 4; ++t) {
                ids.push_back(
                    session.submit({.prompt = text(280 + 10 * seed + t, t == 3 ? 360 : 40),
                                    .output = outputs[t]}));
            }
            session.drain();
            for (std::size_t t = 0; t < ids.size(); ++t) {
                check_answer(session, ids[t], what);
                check(session.answer(ids[t]).complete, what + ": not answered");
            }
            // Where the Program chooses by the time steps take, any round that fits may be the
            // last.
            if (chooses) {
                session.close();
                continue;
            }
            check(session.answer(ids[3]).rounds.back() == 1,
                  what + ": no step where a round does not fit");
            check(session.answer(ids[3]).drafted && session.execution().together(3).rounds > 0 &&
                      session.execution().together(4).uneven > 0,
                  what + ": rows do not end apart");
            session.close();
        }
    }
}

// Who uses the pages of the pool, step by step (PagePool): a page is free again when nobody does,
// and a lane writes only what it holds alone.
void page_pool_rules() {
    gl::detail::PagePool pool(6, 3);
    const auto holds = [&](std::uint32_t lane, const std::vector<std::int32_t>& pages) {
        const std::span<const std::int32_t> held = pool.lane(lane);
        return std::equal(held.begin(), held.end(), pages.begin(), pages.end());
    };
    check(pool.map(0, 4) && holds(0, {0, 1, 2, 3}) && pool.free_pages() == 2 && !pool.map(1, 3) &&
              holds(1, {}) && pool.writable(0, 0, 4) && !pool.writable(0, 3, 5),
          "page pool rules: a lane's pages");
    std::vector<std::int32_t> list = pool.share(0, 2);
    check(list == std::vector<std::int32_t>{0, 1} && pool.users(0) == 2 &&
              !pool.writable(0, 0, 1) && !pool.writable(0, 1, 3) && pool.writable(0, 2, 4),
          "page pool rules: a shared page is written");
    pool.attach_shared(1, list);
    check(pool.map(1, 3) && holds(1, {0, 1, 4}) && pool.users(1) == 3 && pool.writable(1, 2, 3) &&
              !pool.writable(1, 1, 2) && pool.free_pages() == 1,
          "page pool rules: a lane beside another on the same pages");
    pool.release(0);
    check(pool.free_pages() == 3 && pool.users(0) == 2 && holds(1, {0, 1, 4}),
          "page pool rules: the first user leaves");
    pool.give_up(list);
    check(pool.free_pages() == 3 && pool.writable(1, 0, 3), "page pool rules: the last user");
    list = pool.detach(1, 1);
    check(list == std::vector<std::int32_t>{0} && holds(1, {}) && pool.free_pages() == 5 &&
              pool.users(0) == 1,
          "page pool rules: pages kept by a list");
    pool.attach(2, std::move(list));
    pool.release(2);
    check(pool.free_pages() == 6 && pool.map(2, 6) && holds(2, {0, 1, 2, 3, 4, 5}),
          "page pool rules: a page is lost");
    for (const bool shared : {false, true}) {
        bool refused = false;
        try {
            const std::vector<std::int32_t> pages{0};
            shared ? pool.attach_shared(2, pages) : pool.attach(2, {0});
        } catch (const std::logic_error&) { refused = true; }
        check(refused, "page pool rules: a lane that holds pages takes others");
    }
}

// Requests cancelled at every stage while others write: the others go on, and no page or image is
// lost (Session::verify_usage after every step).
void cancelled_beside_others(const Shape& base) {
    Shape shape      = base;
    shape.lanes      = 3;
    shape.pool_pages = 64;
    shape.images     = 5;
    for (const Cancel cancel : {Cancel::BeforeReservation, Cancel::BeforeStart, Cancel::Prompt,
                                Cancel::Answer, Cancel::Round}) {
        const std::string what = "cancelled beside others, " + std::to_string(int(cancel));
        Session session(shape);
        Conversation talk(text(210, 300)), other(text(211, 400));
        talk.answer              = session.run({.prompt = talk.prompt}).tokens;
        other.answer             = session.run({.prompt = other.prompt}).tokens;
        const std::size_t writer = session.submit({.prompt = text(212, 100), .output = 150});
        for (int i = 0; i < 20; ++i) { (void)session.step(); }
        talk.turn(text(213, 250));
        const std::size_t kept = other.endpoint();
        other.turn(text(214, 20));
        const std::size_t gone = session.submit(
            {.prompt = talk.prompt, .output = 40, .cancel = cancel, .cancel_after = 2});
        const std::size_t after = session.submit({.prompt = other.prompt, .output = 60});
        session.drain();
        check(!session.answer(gone).complete, what + ": not cancelled");
        for (const std::size_t id : {writer, gone, after}) { check_answer(session, id, what); }
        check(session.answer(writer).complete && session.answer(after).complete,
              what + ": another request is not answered");
        check_resume(session.answer(after), PrefixReusePath::PrivateEndpoint, kept, what);
        session.close();
    }
}

// Every call of the execution fails once while one request writes, another resumes from an image
// into a lane whose endpoint moves to one, and a third waits: after the Engine's cleanup nothing is
// left, and the Program serves on.
void failures_beside_others(const Shape& base) {
    Shape shape          = base;
    shape.lanes          = 2;
    shape.pool_pages     = 40;
    shape.images         = 4;
    bool finished        = false;
    std::uint32_t failed = 0;
    for (std::uint64_t call = 1; !finished; ++call) {
        Session session(shape);
        Conversation talk(text(220, 600));
        talk.answer = session.run({.prompt = talk.prompt}).tokens;
        (void)session.run({.prompt = text(221, 300)});
        (void)session.run({.prompt = text(222, 200)});
        talk.turn(text(223, 200));
        session.fail_after(call);
        try {
            (void)session.submit({.prompt = text(224, 250), .output = 40});
            (void)session.submit({.prompt = talk.prompt, .output = 24});
            (void)session.submit({.prompt = text(225, 150), .output = 24});
            session.drain();
            finished = true;
        } catch (const DeviceFailure&) { ++failed; }
        session.recover();
        const Answer answer =
            same_as_cold(session, shape, {.prompt = talk.prompt}, "after a failure beside others");
        check_resume(answer, PrefixReusePath::Root, 0, "after a failure beside others");
        session.close();
    }
    check(failed >= 30, "failures beside others: only " + std::to_string(failed) + " calls failed");
}

// The shape of the tests of shared leading blocks: blocks of 100 tokens and more are shared.
[[nodiscard]] Shape sharing(const Shape& base, std::uint32_t lanes, std::uint32_t images) {
    Shape shape      = base;
    shape.threshold  = 100;
    shape.lanes      = lanes;
    shape.images     = images;
    shape.pool_pages = 96;
    shape.one_prompt = true;
    return shape;
}

// A prompt that starts with a leading block.
[[nodiscard]] Request asks(const std::vector<TokenId>& block, const std::vector<TokenId>& question,
                           std::uint32_t output = 24) {
    return {.prompt  = joined(block, question),
            .output  = output,
            .leading = std::uint32_t(block.size())};
}

// Conversations with the same leading block and different questions: the first one reads it, the
// others start from its end, whether it ends inside a page or not; what they read after it is what
// they would read from the root, chunk by chunk; its full pages are there once; each conversation
// goes on from its own endpoint.
void shared_block(const Shape& base) {
    for (const std::uint32_t lanes : {1U, 3U}) {
        for (const std::uint32_t end : {448U, 450U, 511U}) {
            const Shape shape = sharing(base, lanes, 16);
            const std::string what =
                "a block of " + std::to_string(end) + " on " + std::to_string(lanes) + " lanes";
            Session session(shape);
            const std::vector<TokenId> block = text(300, end);
            std::vector<Conversation> talks;
            for (std::uint32_t t = 0; t < 4; ++t) {
                // The last question is shorter than the drafter's window, which reaches back into
                // the block.
                Request request         = asks(block, text(301 + t, t == 3 ? 9 : 130 + 40 * t));
                const std::size_t begin = session.execution().chunks().size();
                const Answer answer =
                    same_as_cold(session, shape, request, what, shape.draft_tokens > 0);
                check_resume(answer,
                             t == 0 ? PrefixReusePath::Root : PrefixReusePath::SharedStablePrefix,
                             t == 0 ? 0 : end, what);
                check(answer.offers == (t == 0 ? 1U : 0U) && answer.shared_block == (t == 0),
                      what + ": offered " + std::to_string(answer.offers) + " times");
                std::vector<FakeExecution::Chunk> resumed(session.execution().chunks().begin() +
                                                              std::ptrdiff_t(begin),
                                                          session.execution().chunks().end());
                // The same request from the root in the same session.
                request.reuse            = false;
                const std::size_t middle = session.execution().chunks().size();
                const Answer root        = session.run(request);
                std::vector<FakeExecution::Chunk> whole(session.execution().chunks().begin() +
                                                            std::ptrdiff_t(middle),
                                                        session.execution().chunks().end());
                check(root.path == PrefixReusePath::Root && root.offers == 0 &&
                          root.tokens == answer.tokens,
                      what + ": the request that keeps nothing");
                check(std::any_of(whole.begin(), whole.end(),
                                  [&](const auto& chunk) { return chunk.first == end; }),
                      what + ": no chunk ends with the block");
                if (t > 0) {
                    std::erase_if(whole, [&](const auto& chunk) { return chunk.first < end; });
                }
                check(resumed == whole, what + ": other chunks than from the root");
                talks.emplace_back(request.prompt);
                talks.back().answer = answer.tokens;
            }
            std::uint32_t pages = end / kPage;
            for (const Conversation& talk : talks) {
                pages += std::uint32_t((talk.endpoint() + kPage - 1U) / kPage) - end / kPage;
            }
            check(session.used_pages() == pages &&
                      session.execution().shared_pages() == end / kPage,
                  what + ": " + std::to_string(session.used_pages()) + " pages, expected " +
                      std::to_string(pages));
            for (Conversation& talk : talks) {
                const std::size_t resumed = talk.endpoint();
                talk.turn(text(310, 20));
                const Answer answer =
                    same_as_cold(session, shape, {.prompt = talk.prompt, .leading = end},
                                 what + ", next turn", shape.draft_tokens > 0);
                check_resume(answer, PrefixReusePath::PrivateEndpoint, resumed,
                             what + ", next turn");
                check(answer.offers == 0, what + ": offered again");
            }
            check(session.stats().pressure_private_owners_evicted == 0 &&
                      session.stats().pressure_shared_owners_evicted == 0,
                  what + ": an eviction");
            session.close();
        }
    }
}

// Requests that start from a block draft at once, whichever lane they get and whoever wrote while
// the block was read: its image has the drafter's context of the lane that read it. The answers are
// shorter than the drafter's window, so what they feed themselves does not reach.
void drafts_from_a_block(const Shape& base) {
    if (base.draft_tokens == 0) { return; }
    for (const std::uint32_t end : {200U, 256U}) {
        const Shape shape      = sharing(base, 4, 12);
        const std::string what = "drafts from a block of " + std::to_string(end);
        Session session(shape);
        const std::vector<TokenId> block = text(470, end);
        // The block is read, in another lane than the first, while two requests write.
        const std::size_t writer = session.submit({.prompt = text(471, 150), .output = 300});
        const std::size_t other  = session.submit({.prompt = text(472, 150), .output = 90});
        while (session.answer(other).tokens.empty()) { (void)session.step(); }
        const std::size_t reader = session.submit(asks(block, text(473, 3), 12));
        while (session.unfinished(reader)) { (void)session.step(); }
        check(session.unfinished(writer) && session.unfinished(other) &&
                  session.answer(reader).lane == 2 && session.answer(reader).shared_block,
              what + ": the block is not read beside others");
        std::array<bool, 4> lanes{};
        for (std::uint32_t t = 0; t < 4; ++t) {
            // First beside the requests that still write, then four together.
            if (t == 1) { session.drain(); }
            std::vector<std::size_t> ids;
            for (std::uint32_t i = 0; i < (t == 0 ? 2U : 4U); ++i) {
                ids.push_back(session.submit(asks(block, text(474 + 10 * t + i, 1 + i), 12)));
            }
            while (std::any_of(ids.begin(), ids.end(),
                               [&](std::size_t id) { return session.unfinished(id); })) {
                (void)session.step();
            }
            for (const std::size_t id : ids) {
                const Answer& answer = session.answer(id);
                check_answer(session, id, what);
                check_resume(answer, PrefixReusePath::SharedStablePrefix, end, what);
                check(answer.drafts > 0,
                      what + ": no drafts in lane " + std::to_string(answer.lane));
                lanes[answer.lane] = true;
            }
        }
        check(std::all_of(lanes.begin(), lanes.end(), [](bool used) { return used; }),
              what + ": a lane without a request");
        check(session.execution().uncovered() == 0, what + ": rows without the drafter's context");
        session.drain();
        for (const std::size_t id : {writer, other, reader}) { check_answer(session, id, what); }
        session.close();
    }
}

// Rounds of two, three and four rows whose requests all read the pages of one block and write
// right after its end, inside a page or at the start of one: every column of every row goes to
// pages of the row's own, the accepted ones and the rest, and the block stays as it was.
void rounds_from_a_block(const Shape& base) {
    if (base.draft_tokens == 0) { return; }
    for (const bool chooses : {false, true}) {
        for (std::uint32_t rows = 2; rows <= gl::speculative::kMaxRows; ++rows) {
            for (const std::uint32_t end : {447U, 448U, 505U}) {
                Shape shape            = sharing(base, 4, 12);
                shape.chooses          = chooses;
                const std::string what = std::to_string(rows) + " rows from a block of " +
                                         std::to_string(end) + (chooses ? ", chosen" : "");
                Session session(shape);
                const std::vector<TokenId> block = text(520, end);
                (void)session.run(asks(block, text(521, 5), 8));
                std::vector<std::size_t> ids;
                for (std::uint32_t t = 0; t < rows; ++t) {
                    ids.push_back(session.submit(asks(block, text(522 + t, 1 + t), 90)));
                }
                session.drain();
                for (const std::size_t id : ids) {
                    check_answer(session, id, what);
                    check_resume(session.answer(id), PrefixReusePath::SharedStablePrefix, end,
                                 what);
                }
                const FakeExecution::Together& together = session.execution().together(rows);
                check(chooses || (together.rounds > 5 && together.shared == together.rounds),
                      what + ": " + std::to_string(together.shared) + " of " +
                          std::to_string(together.rounds) + " rounds over shared pages");
                check(session.execution().uncovered() == 0,
                      what + ": rows without the drafter's context");
                check(session.execution().shared_pages() == end / kPage, what + ": the pages");
                const Answer next =
                    same_as_cold(session, shape, asks(block, text(530, 40)), what + ", then");
                check_resume(next, PrefixReusePath::SharedStablePrefix, end, what + ", then");
                session.close();
            }
        }
    }
}

// Requests with the same block that arrive together. As in the Engine, the others wait while the
// first one reads its prompt, and then start from the block; admitted beside it they read the
// block again and find it in the catalog. Either way it is there once, and all of them use it.
void same_block_together(const Shape& base) {
    for (const bool one_prompt : {true, false}) {
        const std::string what = one_prompt ? "together, in turn" : "together, at once";
        Shape shape            = sharing(base, 3, 8);
        shape.one_prompt       = one_prompt;
        Session session(shape);
        const std::vector<TokenId> block = text(320, 500);
        std::vector<std::size_t> ids;
        for (std::uint32_t t = 0; t < 3; ++t) {
            ids.push_back(session.submit(asks(block, text(321 + t, 90), 120)));
        }
        std::uint32_t most = 0;
        while (session.step()) { most = std::max(most, session.running()); }
        check(most == 3, what + ": the requests do not run together");
        std::uint32_t published = 0;
        for (const std::size_t id : ids) {
            const Answer& answer = session.answer(id);
            check_answer(session, id, what);
            const bool reads = !one_prompt || id == ids.front();
            check_resume(answer,
                         reads ? PrefixReusePath::Root : PrefixReusePath::SharedStablePrefix,
                         reads ? 0 : block.size(), what);
            check(answer.offers == (reads ? 1U : 0U), what + ": offers");
            published += answer.shared_block ? 1U : 0U;
        }
        check(published == 1, what + ": in the catalog " + std::to_string(published) + " times");
        const Answer next = same_as_cold(session, shape, asks(block, text(325, 30)), what, true);
        check_resume(next, PrefixReusePath::SharedStablePrefix, block.size(), what + ", later");
        session.close();
    }
}

// A prompt read beside another request gives the answer it gives alone: its calls are others, and
// each takes the route of the lone prompt's call that reads those tokens. From the root, from a
// shared block and from its own conversation's endpoint; the other request runs all along, ends
// after some of the prompt's calls or arrives after the first.
void read_beside_another(const Shape& base) {
    enum class From : std::uint8_t { Root, Block, Endpoint };

    struct Other {
        std::uint32_t after;  // prompt calls before it arrives
        std::uint32_t output; // 0: there is none
    };

    Shape shape                      = sharing(base, 2, 8);
    shape.one_prompt                 = false;
    shape.chunk                      = 4096;
    shape.capacity                   = 8192;
    shape.pool_pages                 = 4 * shape.capacity / kPage;
    const std::vector<TokenId> block = text(400, 500);
    for (const std::uint32_t tokens : {100U, 2148U, 4196U, 6153U, 6244U}) {
        std::vector<TokenId> alone;
        for (const From from : {From::Root, From::Block, From::Endpoint}) {
            std::vector<FakeExecution::Chunk> lone;
            bool cut = false;
            for (const Other& other : {Other{0, 0}, Other{0, 400}, Other{0, 2}, Other{0, 3},
                                       Other{1, 400}, Other{1, 2}}) {
                const std::string what = std::to_string(tokens) + " tokens from " +
                                         std::to_string(int(from)) + " beside " +
                                         std::to_string(other.output) + " after " +
                                         std::to_string(other.after);
                Session session(shape);
                Request asked        = asks(block, text(401, tokens), 12);
                const Request before = asks(block, text(402, 60));
                if (from != From::Root) {
                    const Answer first = session.run(before);
                    if (from == From::Endpoint) {
                        asked.prompt =
                            joined(joined(before.prompt, first.tokens), text(401, tokens));
                    }
                }
                const std::size_t begin = session.execution().chunks().size();
                const Request beside{.prompt = text(403, 50), .output = other.output};
                if (other.output != 0 && other.after == 0) {
                    session.submit(beside);
                    do { session.step(); } while (session.reads_prompt());
                }
                const std::size_t id = session.submit(asked);
                if (other.after != 0) {
                    for (std::uint32_t call = 0; call < other.after; ++call) { session.step(); }
                    session.submit(beside);
                }
                session.drain();
                const Answer& answer = session.answer(id);
                std::vector<FakeExecution::Chunk> calls(session.execution().chunks().begin() +
                                                            std::ptrdiff_t(begin),
                                                        session.execution().chunks().end());
                std::erase(calls, FakeExecution::Chunk(0, 50));
                if (other.output == 0) {
                    lone = calls;
                    if (from != From::Block) { alone = answer.tokens; }
                }
                cut = cut || calls != lone;
                check(answer.complete && answer.tokens == alone, what + ": another answer");
                session.close();
            }
            check(cut == (tokens > gl::detail::kSharedPrefillTokens),
                  std::to_string(tokens) + " tokens: the other request does not cut the calls");
        }
    }
}

// What is not shared and not read apart: a block below the threshold, one that is the whole
// prompt, a prompt without one, and any block when the images do not leave one to every lane. The
// prompt is read in the chunks it has without a block, and a sole conversation has its anchor.
void not_shared(const Shape& base) {
    struct Case {
        const char* what;
        std::uint32_t lanes, images, end, tokens;
        bool shares;
    };

    for (const Case& c :
         {Case{"a short block", 1, 8, 99, 400, false},
          Case{"the shortest block", 1, 8, 100, 400, true},
          Case{"the whole prompt", 1, 8, 400, 400, false}, Case{"no block", 1, 8, 0, 400, false},
          Case{"no image", 1, 0, 300, 400, false}, Case{"one image", 1, 1, 300, 400, false},
          Case{"two images", 1, 2, 300, 400, true}, Case{"three lanes", 3, 3, 300, 400, false},
          Case{"three lanes and one image more", 3, 4, 300, 400, true}}) {
        const Shape shape = sharing(base, c.lanes, c.images);
        Session session(shape);
        const std::vector<TokenId> prompt = text(330, c.tokens);
        const Answer first =
            same_as_cold(session, shape, {.prompt = prompt, .leading = c.end}, c.what, true);
        check(first.offers == (c.shares ? 1U : 0U) && first.shared_block == c.shares,
              std::string(c.what) + ": offered " + std::to_string(first.offers) + " times");
        const std::uint32_t apart = c.shares ? c.end : 0;
        std::vector<FakeExecution::Chunk> expected;
        for (std::uint32_t p = 0; p < c.tokens;) {
            const std::uint32_t to = p < apart ? apart : c.tokens;
            expected.push_back({p, std::min(shape.chunk, to - p)});
            p += expected.back().second;
        }
        check(session.execution().chunks() == expected, std::string(c.what) + ": the chunks");
        // The turn that drops the answer.
        const std::vector<TokenId> next = joined(prompt, text(331, 40));
        const Answer again =
            same_as_cold(session, shape, {.prompt = next, .leading = c.end}, c.what, true);
        check_resume(again,
                     c.images == 0 ? PrefixReusePath::Root : PrefixReusePath::PrivateLongAnchor,
                     c.images == 0 ? 0 : prompt.size(), c.what);
        session.close();
    }
}

// As many lanes as leave one image to the block: all of them run from it, each keeps its anchor,
// and another block takes the place of the first only when no request runs from that.
void every_lane_its_image(const Shape& base) {
    const Shape shape = sharing(base, 3, 4);
    Session session(shape);
    const std::vector<TokenId> block = text(340, 200), other = text(341, 700);
    std::vector<std::size_t> ids;
    std::vector<std::vector<TokenId>> prompts;
    for (std::uint32_t t = 0; t < 3; ++t) {
        prompts.push_back(joined(block, text(342 + t, 50)));
        ids.push_back(session.submit(
            {.prompt = prompts.back(), .output = 60, .leading = std::uint32_t(block.size())}));
    }
    session.drain();
    for (std::uint32_t t = 0; t < 3; ++t) {
        check_answer(session, ids[t], "every lane its image");
        const Answer again = same_as_cold(
            session, shape,
            {.prompt = joined(prompts[t], text(345, 9)), .leading = std::uint32_t(block.size())},
            "every lane its image, again");
        check_resume(again, PrefixReusePath::PrivateLongAnchor, prompts[t].size(),
                     "every lane its image, again");
    }
    // While a request runs from the block, the other one has no place, however often it comes.
    const std::size_t writer = session.submit(asks(block, text(346, 20), 700));
    while (session.answer(writer).tokens.empty()) { (void)session.step(); }
    check_resume(session.answer(writer), PrefixReusePath::SharedStablePrefix, block.size(),
                 "a request from the block");
    for (std::uint32_t t = 0; t < 3; ++t) {
        const std::size_t id = session.submit(asks(other, text(347 + t, 20), 10));
        while (session.unfinished(id)) { (void)session.step(); }
        check(session.answer(id).offers == 1 && !session.answer(id).shared_block,
              "another block takes the place of one in use");
        check_answer(session, id, "beside a block in use");
    }
    check(session.unfinished(writer), "the request from the block ends too soon");
    session.drain();
    check_answer(session, writer, "a request from the block");
    check(same_as_cold(session, shape, asks(other, text(350, 20)), "the other block", true)
              .shared_block,
          "a longer block does not take the place of an idle one");
    check_resume(same_as_cold(session, shape, asks(other, text(351, 20)), "the other block", true),
                 PrefixReusePath::SharedStablePrefix, other.size(), "the other block");
    session.close();
}

// With no image and no place free, the first conversation of a new block leaves what is kept
// alone, and does not even stop to offer it where no place is left; the second one shows that the
// block comes back, and takes what is worth least.
void block_under_pressure(const Shape& base) {
    for (const bool places : {false, true}) {
        const std::string what = places ? "no place for a block" : "no image for a block";
        Shape shape            = sharing(base, 1, places ? 12 : 4);
        shape.shared           = places ? 1 : 4;
        Session session(shape);
        if (places) {
            (void)session.run(asks(text(360, 150), text(361, 30)));
        } else {
            for (std::uint32_t t = 0; t < 4; ++t) {
                (void)session.run({.prompt = text(362 + t, 150)});
            }
        }
        const std::vector<TokenId> block = text(366, 700);
        for (std::uint32_t t = 0; t < 4; ++t) {
            const Answer answer =
                same_as_cold(session, shape, asks(block, text(367 + t, 40)), what, true);
            const bool offered = t == 1 || (t == 0 && !places);
            check(answer.shared_block == (t == 1) && answer.offers == (offered ? 1U : 0U),
                  what + ": conversation " + std::to_string(t));
            check_resume(answer,
                         t < 2 ? PrefixReusePath::Root : PrefixReusePath::SharedStablePrefix,
                         t < 2 ? 0 : block.size(), what);
        }
        session.close();
    }
}

// The block goes while conversations still use its pages: they stay whole, and the pages come back
// with the last one of them.
void block_evicted(const Shape& base) {
    Shape shape = sharing(base, 1, 4);
    Session session(shape);
    const std::vector<TokenId> block = text(380, 130);
    std::vector<Conversation> talks;
    for (std::uint32_t t = 0; t < 2; ++t) {
        const Request request = asks(block, text(381 + t, 900));
        talks.emplace_back(request.prompt);
        talks.back().answer = session.run(request).tokens;
    }
    check(session.execution().shared_pages() == 2, "a block evicted: its pages are not shared");
    // Longer conversations, whose images are worth more than the block's.
    std::uint32_t others = 0;
    while (session.stats().pressure_shared_owners_evicted == 0 && others < 6) {
        (void)same_as_cold(session, shape, {.prompt = text(383 + others, 700)}, "a block evicted");
        ++others;
    }
    check(session.stats().pressure_shared_owners_evicted == 1, "a block evicted: it stays");
    std::uint32_t resumed = 0;
    for (Conversation& talk : talks) {
        talk.turn(text(390, 12));
        const Answer answer = same_as_cold(
            session, shape, {.prompt = talk.prompt, .leading = std::uint32_t(block.size())},
            "a block evicted, its conversation");
        resumed += answer.path == PrefixReusePath::Root ? 0U : 1U;
    }
    check(resumed > 0, "a block evicted: with every conversation that used it");
    session.close();
}

// Another block took the place of the one that two conversations started from: its pages, which
// only they use now, count once for a request that needs every page of the pool, also those of a
// third one that has no more pages than the block.
void pages_without_a_block(const Shape& base) {
    Shape shape      = sharing(base, 1, 16);
    shape.shared     = 1;
    shape.pool_pages = 32;
    Session session(shape);
    const std::vector<TokenId> first = text(391, 200), second = text(392, 520);
    std::vector<Conversation> talks;
    for (std::uint32_t t = 0; t < 2; ++t) {
        const Request request = asks(first, text(393 + t, 30));
        talks.emplace_back(request.prompt);
        talks.back().answer = session.run(request).tokens;
    }
    std::uint32_t shared = 0;
    for (std::uint32_t t = 0; t < 2; ++t) {
        shared += session.run(asks(second, text(395 + t, 30))).shared_block ? 1U : 0U;
    }
    check(shared == 1 && session.stats().pressure_private_owners_evicted == 0,
          "pages without a block: the other block does not take its place alone");
    for (Conversation& talk : talks) {
        const std::size_t resumed = talk.endpoint();
        talk.turn(text(397, 10));
        const Answer answer = same_as_cold(session, shape, {.prompt = talk.prompt, .leading = 200},
                                           "pages without a block", true);
        check_resume(answer, PrefixReusePath::PrivateEndpoint, resumed, "pages without a block");
    }
    (void)session.run({.prompt = text(399, 60)});
    (void)same_as_cold(session, shape, {.prompt = text(398, shape.capacity - 100), .output = 90},
                       "pages without a block, the whole pool", true);
    session.close();
}

// An answer that needs every page of the pool gets them from the conversations and the block they
// share, on the lane that runs from the block too.
void lease_from_a_block(const Shape& base) {
    Shape shape      = sharing(base, 1, 8);
    shape.pool_pages = 32;
    for (const bool from_block : {false, true}) {
        const std::string what = from_block ? "the whole pool, from the block" : "the whole pool";
        Session session(shape);
        const std::vector<TokenId> block = text(400, 600);
        for (std::uint32_t t = 0; t < 3; ++t) { (void)session.run(asks(block, text(401 + t, 60))); }
        Request request =
            from_block ? asks(block, text(405, 10)) : Request{.prompt = text(406, 50)};
        request.output      = shape.capacity;
        const Answer answer = same_as_cold(session, shape, request, what);
        check(answer.path ==
                  (from_block ? PrefixReusePath::SharedStablePrefix : PrefixReusePath::Root),
              what + ": the path");
        check(request.prompt.size() + answer.tokens.size() == shape.capacity,
              what + ": " + std::to_string(answer.tokens.size()) + " tokens");
        session.close();
    }
}

// A block that starts another one: a prompt reads up to its own block's end, not the shorter one's,
// and starts from its own alone.
void nested_blocks(const Shape& base) {
    const Shape shape = sharing(base, 1, 8);
    Session session(shape);
    const std::vector<TokenId> longer  = text(436, 500);
    const std::vector<TokenId> shorter = {longer.begin(), longer.begin() + 300};
    for (std::uint32_t t = 0; t < 2; ++t) {
        for (const auto* block : {&shorter, &longer}) {
            const Answer answer = same_as_cold(session, shape, asks(*block, text(437 + t, 40)),
                                               "a block inside another");
            check_resume(answer,
                         t == 0 ? PrefixReusePath::Root : PrefixReusePath::SharedStablePrefix,
                         t == 0 ? 0 : block->size(), "a block inside another");
            check(answer.shared_block == (t == 0), "a block inside another: shared");
        }
    }
    session.close();
}

// Requests that start from a block when nothing is free: one whose prompt fills the context takes
// every page but the block's, and with a full catalog the least recent conversation makes room.
void from_a_block_under_pressure(const Shape& base) {
    const std::vector<TokenId> block = text(440, 600);
    {
        Shape shape      = sharing(base, 1, 8);
        shape.pool_pages = 32;
        Session session(shape);
        for (std::uint32_t t = 0; t < 3; ++t) { (void)session.run(asks(block, text(441 + t, 60))); }
        const Answer answer = same_as_cold(
            session, shape, asks(block, text(444, shape.capacity - 620)), "a full prompt", true);
        check_resume(answer, PrefixReusePath::SharedStablePrefix, block.size(), "a full prompt");
        session.close();
    }
    Shape shape   = sharing(base, 1, 16);
    shape.catalog = 2;
    Session session(shape);
    for (std::uint32_t t = 0; t < 5; ++t) {
        const Answer answer =
            same_as_cold(session, shape, asks(block, text(445 + t, 60)), "a full catalog", true);
        check(answer.reused == (t == 0 ? 0U : block.size()),
              "a full catalog: resumed " + std::to_string(answer.reused));
    }
    session.close();
}

// Shared pages an answer needs. A conversation that ends with its block has none of its own: the
// pages come back when both go. While a running request reads them they do not come back at all,
// and the block stays.
void lease_over_shared_pages(const Shape& base) {
    const std::vector<TokenId> block = text(450, 448);
    {
        Shape shape      = sharing(base, 1, 8);
        shape.pool_pages = 32;
        Session session(shape);
        Request ends      = asks(block, text(451, 200));
        ends.cancel       = Cancel::Prompt;
        ends.cancel_after = 5;
        (void)session.run(ends);
        check(session.used_pages() == 7 && session.execution().shared_pages() == 7,
              "shared pages alone: " + std::to_string(session.used_pages()));
        const Answer answer = same_as_cold(
            session, shape, {.prompt = text(452, 50), .output = shape.capacity}, "shared pages");
        check(answer.lease_released == 2, "shared pages: the block and its conversation stay");
        session.close();
    }
    Shape shape      = sharing(base, 2, 8);
    shape.pool_pages = 32;
    Session session(shape);
    Conversation talk(joined(block, text(453, 30)));
    talk.answer = session.run({.prompt = talk.prompt, .leading = 448}).tokens;
    talk.turn(text(454, 20));
    const std::size_t reads =
        session.submit({.prompt = talk.prompt, .output = 900, .leading = 448});
    const std::size_t grows = session.submit({.prompt = text(455, 300), .output = 1600});
    bool stayed             = true;
    while (session.step()) {
        const bool kept = session.stats().pressure_shared_owners_evicted == 0;
        stayed          = stayed && (kept || !session.unfinished(reads));
    }
    check(stayed, "shared pages in use: the block goes");
    check(session.answer(reads).path == PrefixReusePath::PrivateEndpoint &&
              session.answer(reads).short_of_pages + session.answer(grows).short_of_pages > 0,
          "shared pages in use: the pool does not run out");
    for (const std::size_t id : {reads, grows}) { check_answer(session, id, "pages in use"); }
    // Once that request has ended the block may go as well, for the answer that still grows.
    const bool kept   = session.stats().pressure_shared_owners_evicted == 0;
    const Answer next = same_as_cold(session, shape, asks(block, text(456, 30)), "pages in use");
    check_resume(next, kept ? PrefixReusePath::SharedStablePrefix : PrefixReusePath::Root,
                 kept ? block.size() : 0, "pages in use");
    session.close();
}

// A conversation that starts with a kept block costs only what follows it: with one image too few
// it goes before a shorter one that would be read from the root.
void cheap_beside_its_block(const Shape& base) {
    const Shape shape                = sharing(base, 1, 4);
    const std::vector<TokenId> block = text(460, 900);
    Session session(shape);
    Conversation alone(text(461, 500)), with(joined(block, text(462, 60)));
    alone.answer = session.run({.prompt = alone.prompt}).tokens;
    with.answer  = session.run({.prompt = with.prompt, .leading = 900}).tokens;
    (void)session.run({.prompt = text(463, 700)});
    check(session.stats().pressure_private_owners_evicted == 1 &&
              session.stats().pressure_shared_owners_evicted == 0,
          "beside its block: evicted " +
              std::to_string(session.stats().pressure_private_owners_evicted));
    const std::size_t resumed = alone.endpoint();
    alone.turn(text(465, 10));
    with.turn(text(466, 10));
    const Answer kept = same_as_cold(session, shape, {.prompt = alone.prompt}, "beside its block");
    check_resume(kept, PrefixReusePath::PrivateEndpoint, resumed, "beside its block, the shorter");
    const Answer again =
        same_as_cold(session, shape, {.prompt = with.prompt, .leading = 900}, "beside its block");
    check_resume(again, PrefixReusePath::SharedStablePrefix, block.size(), "beside its block");
    session.close();
}

// Who asks for a block to be shared: the Engine by itself, or the client's mark at the block's end
// where only marks count. Without either it is not offered, but one in the catalog is used.
void marked_blocks(const Shape& base) {
    const Shape shape = sharing(base, 1, 8);
    for (const Marks marks : {Marks::Automatic, Marks::None, Marks::Tools, Marks::Message}) {
        const std::string what = "marks " + std::to_string(int(marks));
        Session session(shape);
        const std::vector<TokenId> block = text(410, 300);
        Request request                  = asks(block, text(411, 60));
        request.marks                    = marks;
        const Answer first               = same_as_cold(session, shape, request, what);
        check(first.offers == (marks != Marks::None ? 1U : 0U) &&
                  first.shared_block == (marks != Marks::None),
              what + ": offered " + std::to_string(first.offers) + " times");
        (void)session.run(asks(block, text(412, 60)));
        request.prompt     = joined(block, text(413, 60));
        request.marks      = Marks::None;
        const Answer again = same_as_cold(session, shape, request, what + ", again");
        check_resume(again, PrefixReusePath::SharedStablePrefix, block.size(), what + ", again");
        session.close();
    }
}

// Requests cancelled at every stage, the one that reads the block and one that starts from it: the
// block is in the catalog if it was read and not cancelled there, what the request has run is kept
// as a conversation, and the next one with the block is right.
void cancelled_with_a_block(const Shape& base) {
    const Shape shape = sharing(base, 1, 8);
    for (const bool from_block : {false, true}) {
        for (const auto& [cancel, after] :
             {std::pair(Cancel::BeforeReservation, 0U), std::pair(Cancel::BeforeStart, 0U),
              std::pair(Cancel::Prompt, 0U), std::pair(Cancel::Prompt, 2U),
              std::pair(Cancel::BeforeCapture, 0U), std::pair(Cancel::Capture, 0U),
              std::pair(Cancel::Prompt, 6U), std::pair(Cancel::Answer, 3U),
              std::pair(Cancel::Round, 0U), std::pair(Cancel::Round, 5U)}) {
            const bool at_capture = cancel == Cancel::BeforeCapture || cancel == Cancel::Capture;
            if (from_block && at_capture) { continue; }
            const std::string what = "cancelled with a block " + std::to_string(int(cancel)) + "/" +
                                     std::to_string(after) + (from_block ? ", from it" : "");
            Session session(shape);
            const std::vector<TokenId> block = text(420, 450);
            if (from_block) { (void)session.run(asks(block, text(421, 40))); }
            Request request      = asks(block, text(422, 600));
            request.cancel       = cancel;
            request.cancel_after = after;
            const Answer gone    = same_as_cold(session, shape, request, what);
            check(!gone.complete, what + ": not cancelled");
            const bool reads = cancel != Cancel::BeforeReservation && cancel != Cancel::BeforeStart;
            const bool shares =
                from_block || (reads && !at_capture && !(cancel == Cancel::Prompt && after < 5));
            check(from_block || gone.shared_block == shares, what + ": the block");
            // What it had run goes on.
            const std::uint32_t reused = from_block ? std::uint32_t(block.size()) : 0U;
            std::size_t left           = 0;
            if (cancel == Cancel::Prompt) {
                left = reused;
                for (std::uint32_t i = 0; i < after; ++i) {
                    left += std::min<std::size_t>(
                        shape.chunk,
                        (left < block.size() ? block.size() : request.prompt.size()) - left);
                }
            } else if (at_capture) {
                left = block.size();
            } else if (cancel == Cancel::Answer) {
                left = request.prompt.size() + gone.tokens.size() - 1U;
            }
            Request more{.prompt  = joined(joined(request.prompt, gone.tokens), text(423, 30)),
                         .leading = std::uint32_t(block.size())};
            const Answer whole = same_as_cold(session, shape, more, what + ", continued");
            // The longest of what the request left and the block.
            if (left > (shares ? block.size() : 0U)) {
                check_resume(whole, PrefixReusePath::PrivateEndpoint, left, what + ", continued");
            } else {
                check(whole.reused == std::max<std::size_t>(left, shares ? block.size() : 0U),
                      what + ", continued from " + std::to_string(whole.reused));
            }
            const Answer next =
                same_as_cold(session, shape, asks(block, text(424, 70)), what + ", the next one");
            check(next.reused == block.size() || next.shared_block || whole.offers == 0,
                  what + ": the block is lost");
            session.close();
        }
    }
}

// Every call of the execution fails once while a block is read and shared, and while requests run
// from it: after the Engine's cleanup nothing is left, and the Program serves on.
void failures_with_a_block(const Shape& base) {
    Shape shape          = sharing(base, 2, 5);
    shape.pool_pages     = 40;
    bool finished        = false;
    std::uint32_t failed = 0;
    for (std::uint64_t call = 1; !finished; ++call) {
        Session session(shape);
        const std::vector<TokenId> block = text(430, 450);
        (void)session.run({.prompt = text(431, 300)});
        session.fail_after(call);
        try {
            (void)session.submit(asks(block, text(432, 100), 30));
            (void)session.submit(asks(block, text(433, 200), 20));
            (void)session.submit(asks(block, text(434, 50), 20));
            session.drain();
            finished = true;
        } catch (const DeviceFailure&) { ++failed; }
        session.recover();
        const Answer answer = same_as_cold(session, shape, asks(block, text(435, 80)),
                                           "after a failure with a block", true);
        check_resume(answer, PrefixReusePath::Root, 0, "after a failure with a block");
        check(answer.shared_block, "after a failure: the block is not shared");
        session.close();
    }
    check(failed >= 40, "failures with a block: only " + std::to_string(failed) + " calls failed");
}

struct Totals {
    std::uint64_t resumed = 0, asked = 0;
    std::uint64_t repeated = 0; // prompts that started at their end
    std::uint64_t cut = 0, drafted = 0, answered = 0, controlled = 0;
    std::uint64_t blocks = 0, from_block = 0, blocks_evicted = 0;
    // Rounds and ordinary steps of one to four rows, with --spec dflash2 and with --spec auto.
    std::array<std::array<FakeExecution::Together, gl::speculative::kMaxRows>, 2> together{};

    void add(const Shape& shape, const FakeExecution& execution) {
        for (std::size_t rows = 1; rows <= gl::speculative::kMaxRows; ++rows) {
            const FakeExecution::Together& from = execution.together(rows);
            FakeExecution::Together& to         = together[shape.chooses ? 1 : 0][rows - 1U];
            to.rounds += from.rounds;
            to.shared += from.shared;
            to.steps += from.steps;
        }
    }

    // Whether every number of rows took rounds, over pages that others use as well when `shared`,
    // and where the Program chooses also ordinary steps.
    [[nodiscard]] bool every_round(bool shared) const {
        bool all = true;
        for (const bool chooses : {false, true}) {
            for (std::size_t rows = 2; rows <= gl::speculative::kMaxRows; ++rows) {
                const FakeExecution::Together& own = together[chooses ? 1 : 0][rows - 1U];
                all = all && own.rounds > 50 && (!shared || own.shared > 50) &&
                      (!chooses || own.steps > 50);
            }
        }
        return all;
    }
};

// The leading blocks of a random run: a few, some below the threshold, that conversations start
// with more or less often.
struct Blocks {
    std::vector<std::vector<TokenId>> all;

    template <class Pick>
    Blocks(std::uint32_t seed, std::uint32_t count, Pick&& pick) {
        for (std::uint32_t i = 0; i < count; ++i) {
            all.push_back(text(seed + i, pick(0, 3) == 0 ? 64 * pick(1, 5) : pick(60, 330)));
        }
    }

    // A conversation's first prompt; the end of its block, 0 without one.
    template <class Pick>
    [[nodiscard]] std::pair<std::vector<TokenId>, std::uint32_t>
    start(const std::vector<TokenId>& question, Pick&& pick) const {
        if (all.empty() || pick(0, 5) == 0) { return {question, 0}; }
        const std::vector<TokenId>& block = all[std::min(pick(0, 9), pick(0, 9)) % all.size()];
        return {joined(block, question), std::uint32_t(block.size())};
    }
};

// Conversations in any order on several lanes: turns that come while others write, the same
// conversation asked twice, dropped answers, cancellations, failures, requests that keep nothing,
// pools and images from too small to ample. With `blocks` the conversations start with one of a few
// leading blocks, on one to sixteen lanes, and requests are also cancelled while theirs is shared.
void random_lanes(const Shape& base, std::uint32_t seed, Totals& totals, bool with_blocks = false) {
    std::mt19937 random(seed);
    const auto pick = [&](std::uint32_t from, std::uint32_t to) {
        return from + std::uint32_t(random() % (to - from + 1U));
    };
    Shape shape        = base;
    shape.lanes        = pick(0, 9) == 0 ? 16 : pick(2, 8);
    shape.capacity     = 1000;
    const bool tight   = pick(0, 2) == 0; // long answers that outgrow the pool
    shape.pool_pages   = tight ? pick(16, 40) : pick(31, 90);
    shape.images       = pick(0, 10);
    shape.catalog      = pick(shape.lanes, 3 * shape.lanes);
    shape.lease_window = tight ? pick(1, 2) * 64U : pick(0, 4) * 64U;
    shape.chunk        = pick(20, 200);
    shape.steps_feed   = pick(0, 1) == 0;
    shape.chooses      = pick(0, 2) == 0;
    const std::string what =
        (with_blocks ? "random blocks " : "random lanes ") + std::to_string(seed);
    if (with_blocks) {
        shape.lanes      = seed % 16 + 1;
        shape.images     = pick(0, 2 * shape.lanes + 6);
        shape.catalog    = pick(shape.lanes, 3 * shape.lanes);
        shape.shared     = pick(1, 5);
        shape.threshold  = 100;
        shape.one_prompt = pick(0, 1) == 0;
    }
    const Blocks blocks(seed * 10000U + 9000U, with_blocks ? pick(1, 4) : 0U, pick);
    Session session(shape);

    struct Talk {
        Conversation talk;
        std::optional<std::size_t> asked = {};
        std::uint32_t leading            = 0;
    };

    std::vector<Talk> talks;
    std::vector<std::size_t> ids;
    std::uint32_t texts = seed * 10000U;
    const auto settle   = [&](Talk& item) {
        if (item.asked) { item.talk.answer = session.answer(*item.asked).tokens; }
        item.asked.reset();
    };
    // The next turn of a conversation, a new one or, seldom, a turn asked again before it is
    // answered; none for a conversation whose turn is still open.
    const auto ask = [&] {
        const std::size_t t = pick(0, shape.lanes + 1U);
        const auto fresh    = [&] {
            const std::vector<TokenId> question = text(++texts, pick(1, 400));
            const auto [prompt, leading]        = blocks.start(question, pick);
            return Talk{.talk = Conversation(prompt), .leading = leading};
        };
        if (t >= talks.size()) { talks.push_back(fresh()); }
        Talk& item      = talks[std::min(t, talks.size() - 1U)];
        const bool open = item.asked && session.unfinished(*item.asked);
        if (open && pick(0, 19) != 0) { return; }
        if (!open) {
            settle(item);
            if (!item.talk.answer.empty() && pick(0, 5) != 0) { // otherwise the same prompt again
                const std::vector<TokenId> more = text(++texts, pick(1, 90));
                if (pick(0, 3) == 0) {
                    item.talk.prompt = joined(item.talk.prompt, more); // without the last answer
                } else {
                    item.talk.turn(more);
                }
                item.talk.answer.clear();
            }
            if (item.talk.prompt.size() >= shape.capacity || (with_blocks && pick(0, 3) == 0)) {
                item = fresh();
            }
        }
        Request request{.prompt  = item.talk.prompt,
                        .output  = pick(1, tight || pick(0, 3) == 0 ? 700 : 120),
                        .leading = item.leading};
        if (with_blocks && pick(0, 4) == 0) { request.marks = Marks(pick(0, 3)); }
        if (pick(0, 2) == 0) { request.stop = pick(1, request.output); }
        if (pick(0, 6) == 0) {
            request.cancel       = Cancel(pick(1, with_blocks ? 7 : 5));
            request.cancel_after = pick(0, request.cancel == Cancel::Prompt ? 2 : 40);
        }
        request.reuse   = pick(0, 9) != 0;
        request.hurried = pick(0, 4) == 0;
        if (pick(0, 3) == 0) {
            request.control       = text(++texts, pick(1, 9));
            request.control_after = pick(1, request.output);
        }
        item.asked = session.submit(request);
        ids.push_back(*item.asked);
    };
    while (ids.size() < 80) {
        try {
            if (session.waiting() < 3 && pick(0, 9) == 0) { ask(); }
            if (pick(0, 2000) == 0) { session.fail_after(pick(1, 60)); }
            (void)session.step();
        } catch (const DeviceFailure&) {
            session.recover();
            for (Talk& item : talks) { settle(item); }
        }
    }
    session.fail_after(0);
    session.drain();
    for (const std::size_t id : ids) {
        const Answer& answer = session.answer(id);
        check_answer(session, id, what + ", request " + std::to_string(id));
        totals.resumed += answer.reused;
        totals.asked += session.request(id).prompt.size();
        totals.repeated += answer.reused + 1U == session.request(id).prompt.size() ? 1U : 0U;
        totals.cut += answer.short_of_pages ? 1U : 0U;
        totals.drafted += answer.drafted ? 1U : 0U;
        totals.answered += answer.complete ? 1U : 0U;
        totals.controlled += answer.control_at != 0 ? 1U : 0U;
        totals.blocks += answer.shared_block ? 1U : 0U;
        totals.from_block += answer.path == PrefixReusePath::SharedStablePrefix ? 1U : 0U;
    }
    totals.blocks_evicted += session.stats().pressure_shared_owners_evicted;
    totals.add(shape, session.execution());
    check(session.execution().uncovered() == 0 || (shape.lanes == 1 && !shape.steps_feed),
          what + ": rows without the drafter's context");
    session.close();
}

// Conversations of every length in any order, with short and long answers, dropped answers,
// cancellations, failures and requests that keep nothing.
void random_mix(const Shape& base, std::uint32_t seed, Totals& totals) {
    std::mt19937 random(seed);
    const auto pick = [&](std::uint32_t from, std::uint32_t to) {
        return from + std::uint32_t(random() % (to - from + 1U));
    };
    Shape shape        = base;
    shape.capacity     = 1000;
    shape.pool_pages   = pick(16, 48);
    shape.images       = pick(1, 6);
    shape.catalog      = pick(1, 6);
    shape.lease_window = pick(0, 3) * 64U;
    Session session(shape);
    std::vector<Conversation> talks;
    for (std::uint32_t step = 0; step < 60; ++step) {
        const std::string what =
            "random " + std::to_string(seed) + ", request " + std::to_string(step);
        const std::size_t t = pick(0, 4);
        if (t >= talks.size()) { talks.emplace_back(text(seed * 1000U + step, pick(1, 400))); }
        Conversation& talk = talks[std::min(t, talks.size() - 1U)];
        if (!talk.answer.empty() && pick(0, 5) != 0) { // otherwise the same prompt again
            const std::vector<TokenId> more = text(seed * 1000U + 500U + step, pick(1, 90));
            if (pick(0, 3) == 0) {
                talk.prompt = joined(talk.prompt, more); // without the last answer
            } else {
                talk.turn(more);
            }
        }
        if (talk.prompt.size() >= shape.capacity) {
            talk = Conversation(text(seed * 1000U + 700U + step, pick(1, 400)));
        }
        Request request{.prompt = talk.prompt, .output = pick(1, 300)};
        if (pick(0, 2) == 0) { request.stop = pick(1, request.output); }
        if (pick(0, 5) == 0) {
            request.cancel       = Cancel(pick(1, 5));
            request.cancel_after = pick(0, request.cancel == Cancel::Prompt ? 2 : 40);
        }
        request.reuse   = pick(0, 9) != 0;
        request.hurried = pick(0, 4) == 0;
        if (pick(0, 19) == 0) { session.fail_after(pick(1, 60)); }
        try {
            const Answer answer = same_as_cold(session, shape, request, what);
            session.fail_after(0);
            totals.resumed += answer.reused;
            totals.asked += request.prompt.size();
            totals.repeated += answer.reused + 1U == request.prompt.size() ? 1U : 0U;
            talk.answer = answer.tokens;
        } catch (const DeviceFailure&) {
            session.recover();
            talk.answer.clear();
        }
    }
    session.close();
}

// The startup's memory: images and the drafter's screen never refuse a pool that fits without them,
// leave the room they should, and take it from an automatic pool only above its smallest size. The
// screen takes neither a page of an explicit pool nor an image.
void startup_memory() {
    constexpr std::size_t mib   = std::size_t{1} << 20;
    constexpr std::size_t image = 61 * mib, page = 416 * 1024, screen = 83 * mib;
    rt::SequenceCapacityCurve curve;
    curve.main_page_tokens                     = kPage;
    curve.minimum_main_page_groups             = 4096;
    curve.maximum_main_page_groups             = 3 * 4096;
    curve.minimum_device_reservation_bytes     = 1000 * mib + 4096 * page;
    curve.bytes_per_additional_main_page_group = page;
    const auto resolve = [&](const ninfer::KvCapacityPolicy& policy, std::size_t bytes,
                             std::uint32_t asked, std::size_t screened = 0) {
        const std::array<std::size_t, 2> ranks{bytes + 5 * mib, bytes};
        return ninfer::models::lanes::resolve_context_memory(policy, curve, ranks, image, asked,
                                                             screened);
    };
    const auto fixed    = ninfer::KvCapacityPolicy::explicit_capacity(4096 * kPage);
    const auto all      = ninfer::KvCapacityPolicy::automatic(256 * mib);
    const std::size_t m = curve.minimum_device_reservation_bytes;

    struct Case {
        std::size_t spare;
        std::uint32_t asked, images;
    };

    for (const auto& [spare, asked, images] :
         {Case{0, 8, 0}, Case{image + 63 * mib, 8, 0}, Case{image + 65 * mib, 8, 1},
          Case{image + 65 * mib, 1, 1}, Case{2 * image + 190 * mib, 8, 1},
          Case{2 * image + 192 * mib, 8, 2}, Case{4096 * mib, 8, 8}, Case{4096 * mib, 3, 3}}) {
        const auto memory = resolve(fixed, m + spare, asked);
        check(memory.images == images && memory.pool.main_page_groups == 4096 &&
                  memory.pool.runtime_reservation_bytes == m + images * image &&
                  memory.pool.planned_slack_bytes == spare - images * image,
              "startup: " + std::to_string(memory.images) + " images beside an explicit pool in " +
                  std::to_string(spare / mib) + " MiB");
    }
    for (std::size_t spare = 256 * mib; spare < 5000 * mib; spare += 37 * mib) {
        const auto memory      = resolve(all, m + spare, 8);
        const auto& pool       = memory.pool;
        const std::size_t most = (spare - 256 * mib) / image;
        check(memory.images == std::min<std::size_t>(8, most), "startup: images, automatic pool");
        check(pool.available_after_weights_bytes == m + spare &&
                  pool.runtime_reservation_bytes + pool.planned_slack_bytes == m + spare &&
                  pool.planned_slack_bytes >= 256 * mib &&
                  (pool.planned_slack_bytes < 256 * mib + page || pool.main_page_groups == 12288),
              "startup: an automatic pool does not fill what the images leave");
    }

    // With the screen: the same start, and the screen where it leaves 192 MiB beside the images.
    std::uint32_t taken = 0, left_out = 0;
    for (const std::uint32_t asked : {0U, 3U, 8U}) {
        for (std::size_t spare = 0; spare < 1000 * mib; spare += 7 * mib) {
            const auto alone = resolve(fixed, m + spare, asked);
            const auto with  = resolve(fixed, m + spare, asked, screen);
            const bool fits  = spare >= alone.images * image + screen + 192 * mib;
            check(with.head_screen == fits && !alone.head_screen && with.images == alone.images &&
                      with.pool.main_page_groups == alone.pool.main_page_groups &&
                      with.pool.runtime_reservation_bytes ==
                          alone.pool.runtime_reservation_bytes + (fits ? screen : 0) &&
                      with.pool.runtime_reservation_bytes + with.pool.planned_slack_bytes ==
                          m + spare,
                  "startup: the screen beside an explicit pool and " +
                      std::to_string(alone.images) + " images in " + std::to_string(spare / mib) +
                      " MiB");
            ++(fits ? taken : left_out);
        }
    }
    check(taken > 100 && left_out > 100, "startup: a case of the screen is not covered");
    for (std::size_t spare = 256 * mib; spare < 5000 * mib; spare += 37 * mib) {
        const auto alone = resolve(all, m + spare, 8);
        const auto with  = resolve(all, m + spare, 8, screen);
        const bool fits  = spare >= alone.images * image + screen + 256 * mib;
        check(with.head_screen == fits && with.images == alone.images &&
                  with.pool.main_page_groups >= curve.minimum_main_page_groups &&
                  with.pool.main_page_groups + screen / page + 1 >= alone.pool.main_page_groups &&
                  with.pool.runtime_reservation_bytes + with.pool.planned_slack_bytes ==
                      m + spare &&
                  with.pool.planned_slack_bytes >= 256 * mib,
              "startup: the screen before an automatic pool in " + std::to_string(spare / mib) +
                  " MiB");
    }

    // The layout of a drafter: its reservation holds the screen's bytes once it is taken.
    gl::detail::SequenceLayout layout;
    layout.fixed_bytes       = 1000 * mib;
    layout.head_screen_bytes = screen;
    check(!layout.head_screen && layout.take_head_screen() == screen && layout.head_screen &&
              layout.fixed_bytes == 1000 * mib + screen,
          "startup: a layout does not count its screen");
}

} // namespace

int main() {
    try {
        startup_memory();
        drafter_rules();
        page_pool_rules();
        for (const std::uint32_t draft_tokens : {0U, 7U}) {
            Shape shape;
            shape.draft_tokens = draft_tokens;
            alternating(shape);
            continued(shape);
            anchor(shape);
            repeated(shape);
            repeated_without_images(shape);
            two_images(shape);
            one_image(shape);
            eviction(shape);
            whole_context(shape);
            several_victims(shape);
            one_off(shape);
            kept_pages(shape);
            lease(shape);
            whole_output(shape);
            cancelled(shape);
            failures_everywhere(shape);
            one_token(shape);
            many(shape);
            several_at_once(shape);
            own_lane(shape);
            more_than_lanes(shape);
            same_conversation_twice(shape);
            pool_runs_out(shape);
            admission_leaves_a_window(shape);
            few_images(shape);
            reduced_to_the_endpoint(shape);
            drafter_context(shape);
            rounds_together(shape);
            uneven_rounds(shape);
            cancelled_beside_others(shape);
            failures_beside_others(shape);
            shared_block(shape);
            drafts_from_a_block(shape);
            rounds_from_a_block(shape);
            same_block_together(shape);
            read_beside_another(shape);
            not_shared(shape);
            every_lane_its_image(shape);
            block_under_pressure(shape);
            block_evicted(shape);
            pages_without_a_block(shape);
            lease_from_a_block(shape);
            nested_blocks(shape);
            from_a_block_under_pressure(shape);
            lease_over_shared_pages(shape);
            cheap_beside_its_block(shape);
            marked_blocks(shape);
            cancelled_with_a_block(shape);
            failures_with_a_block(shape);
            Totals totals;
            for (std::uint32_t seed = 1; seed <= 20; ++seed) { random_mix(shape, seed, totals); }
            std::cout << "random: " << totals.resumed << " of " << totals.asked
                      << " prompt tokens resumed, " << totals.repeated << " prompts at their end\n";
            check(totals.resumed * 8U > totals.asked && totals.repeated > 20,
                  "random: too few tokens resumed");
            Totals lanes;
            for (std::uint32_t seed = 1; seed <= 60; ++seed) { random_lanes(shape, seed, lanes); }
            std::cout << "random lanes: " << lanes.resumed << " of " << lanes.asked
                      << " prompt tokens resumed, " << lanes.repeated << " prompts at their end, "
                      << lanes.answered << " requests answered, " << lanes.cut
                      << " short of pages, " << lanes.drafted << " with drafts, "
                      << lanes.controlled << " with control tokens\n";
            check(lanes.resumed * 16U > lanes.asked && lanes.repeated > 40 && lanes.cut > 40 &&
                      lanes.controlled > 100 && (lanes.drafted > 0) == (draft_tokens > 0) &&
                      (draft_tokens == 0 || lanes.every_round(false)),
                  "random lanes: a case is not covered");
            Totals blocks;
            for (std::uint32_t seed = 1; seed <= 96; ++seed) {
                random_lanes(shape, 1000 + seed, blocks, true);
            }
            std::cout << "random blocks: " << blocks.resumed << " of " << blocks.asked
                      << " prompt tokens resumed, " << blocks.repeated << " prompts at their end, "
                      << blocks.blocks << " blocks shared, " << blocks.from_block
                      << " requests from one, " << blocks.blocks_evicted << " evicted, "
                      << blocks.cut << " short of pages\n";
            for (std::size_t rows = 2; draft_tokens > 0 && rows <= 4; ++rows) {
                const auto& always = blocks.together[0][rows - 1U];
                const auto& chosen = blocks.together[1][rows - 1U];
                std::cout << "random blocks, " << rows << " rows: " << always.rounds << " rounds, "
                          << always.shared << " over shared pages; chosen " << chosen.rounds << ", "
                          << chosen.shared << " over shared pages, beside " << chosen.steps
                          << " ordinary steps\n";
            }
            check(blocks.blocks > 200 && blocks.from_block > 1000 && blocks.blocks_evicted > 100 &&
                      blocks.resumed * 10U > blocks.asked && blocks.repeated > 40 &&
                      blocks.cut > 40 && (draft_tokens == 0 || blocks.every_round(true)),
                  "random blocks: a case is not covered");
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " checks failed\n";
        return 1;
    }
    std::cout << "Glimmer context cache: every resumed answer equals the one from the root\n";
    return 0;
}
