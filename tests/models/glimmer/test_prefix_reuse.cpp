// Prefix reuse of the Glimmer Program through the public Engine, at tp 2 on the real artifact.
//
// The Program keeps finished conversations on the device, each catalogued with two resume points:
// its endpoint (every executed token) and the prompt anchor (the state after the prompt). Its
// global pages stay in place; the rings and the drafter's context are in a state image, or in a
// lane for the endpoint of the last conversation that ran there. The criterion is identity: a
// request that resumes must generate exactly what the same request generates from the root
// (allow_prefix_reuse = false). Calls of up to 16 columns give every column the bits of one column,
// so the runs agree when every block of both is at most 16 wide: with --prefill-chunk 16 or less a
// different token is a state error. With wider chunks the resumed run starts a block at the reused
// frontier and the cold one does not; equality is then reported, not required.
//
//   (i)   endpoint: request 2 = request 1's prompt + its generation + a tail
//   (ii)  anchor:   request 3 = request 1's prompt + a different continuation (the client's
//                   re-rendered assistant turn without the reasoning) + a tail
//   (iii) no common prefix: an unrelated request starts from the root
//   (iv)  A, B, A', B': A' and B' resume their own endpoints, restored from an image; A' also
//         generates what it does right after A, with the same drafts accepted round by round
//   (v)   eviction: a third long conversation takes the pages of the oldest one only
//   (vi)  an answer that outgrows the free pages takes an idle conversation's while it runs
//   (x)   conversations with the same system message and different questions: the first one reads
//         the leading block, the others start from its end, each goes on from its own endpoint,
//         and requests with a new block that arrive together read it once. Every prefill stops at
//         the block's end, so these runs have the cold run's blocks at any chunk: always required
//   (xi)  the same prompt again, greedy and sampled, right after the first time, after another
//         conversation and after an answer of one token: it starts at the prompt's end and
//         generates the tokens of the same request from the root, also with chunks of 1024
//
// With --lanes N above 1 the same on an Engine of N lanes, and while the other lanes write:
//
//   (vii)  two conversations resume from their endpoints and one from its prompt anchor; they and
//          the answers of the other lanes generate the cold tokens
//   (viii) the conversations of the other lanes, all asked again at once, resume and generate them
//   (ix)   two requests continue the same conversation at once: one resumes it, both generate them
//   (x)    also from the block while the other lanes write
//
// With --lora FILE the model carries that adapter (tools/convert/glimmer_lora.py).
//
// Usage: ninfer_glimmer_prefix_reuse_test --artifact X.ninfer [--tp 2] [--prefill-chunk N]
// [--draft-tokens K] (K > 0: with the artifact's DFlash2 drafter) [--lanes N] [--part shared] (only
// (x)) [--kv bf16|k8v4] (the storage of the global pages). Without --artifact it skips (77).

#include "ninfer/engine.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;

int failures     = 0;
bool strict_bits = true;

void check(bool condition, const std::string& what) {
    std::printf("%s %s\n", condition ? "ok  " : "FAIL", what.c_str());
    if (!condition) { ++failures; }
}

// Same generated tokens: required at equal block boundaries, reported otherwise.
void same_tokens(const std::vector<TokenId>& a, const std::vector<TokenId>& b,
                 const std::string& what) {
    if (strict_bits) {
        check(a == b, what);
        return;
    }
    std::size_t first = 0;
    while (first < a.size() && first < b.size() && a[first] == b[first]) { ++first; }
    std::printf("info %s: %s (first difference at %zu of %zu/%zu)\n", what.c_str(),
                a == b ? "identical" : "different", first, a.size(), b.size());
}

std::vector<TokenId> chat(const Engine& engine, std::string_view text) {
    PromptInput input;
    input.messages.push_back(
        ChatMessage{.role = ChatRole::User, .parts = {MessagePart{.text = std::string(text)}}});
    const PreparedPrompt prepared = engine.prepare(std::move(input));
    const auto ids                = prepared.token_ids();
    return {ids.begin(), ids.end()};
}

std::vector<TokenId> join(std::vector<TokenId> a, const std::vector<TokenId>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

struct Turn {
    std::vector<TokenId> generated;
    std::uint32_t reused   = 0;
    PrefixReusePath path   = PrefixReusePath::Root;
    double prefill_seconds = 0.0;
    SpeculativeStats drafts;
};

// `output` != 0: exactly that many tokens, past the model's stops.
GenerationHandle start(Engine& engine, PreparedPrompt prompt, bool allow_reuse,
                       std::uint32_t output = 0) {
    RequestOptions options;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.requested_output_tokens = output != 0 ? output : 64;
    options.stop.include_model_defaults       = output == 0;
    options.execution.allow_prefix_reuse      = allow_reuse;
    return engine.submit(std::move(prompt), std::move(options));
}

GenerationHandle start(Engine& engine, const std::vector<TokenId>& prompt, bool allow_reuse,
                       std::uint32_t output = 0) {
    return start(engine, engine.prepare_tokens(prompt), allow_reuse, output);
}

Turn finish(GenerationHandle handle, const char* label) {
    GenerationResult result  = handle.wait();
    const std::size_t prompt = result.prompt.prompt_tokens;
    Turn out{.generated       = std::move(result.generated_token_ids),
             .reused          = result.reused_prompt_tokens,
             .path            = result.prefix_reuse_path,
             .prefill_seconds = result.timings.prefill_seconds,
             .drafts          = std::move(result.speculative)};
    std::printf("%-12s prompt %5zu | reused %5u | prefilled %5zu | path %d | generated %zu | "
                "prefill %.3f s\n",
                label, prompt, out.reused, prompt - out.reused, static_cast<int>(out.path),
                out.generated.size(), out.prefill_seconds);
    return out;
}

Turn run(Engine& engine, const std::vector<TokenId>& prompt, bool allow_reuse, const char* label,
         std::uint32_t output = 0) {
    return finish(start(engine, prompt, allow_reuse, output), label);
}

// `tokens` tokens of plain text, different for every `seed`.
std::vector<TokenId> long_text(const Engine& engine, int seed, std::size_t tokens) {
    std::vector<TokenId> out;
    for (int i = 0; out.size() < tokens; ++i) {
        const std::vector<TokenId> line =
            engine.tokenize_text("Entry " + std::to_string(seed * 1000 + i) + ": item " +
                                 std::to_string((i * 37 + seed * 11) % 97) + " moved to shelf " +
                                 std::to_string((i * 53 + seed) % 89) + ".\n");
        out.insert(out.end(), line.begin(), line.end());
    }
    out.resize(tokens);
    return out;
}

void resumes(const Turn& turn, PrefixReusePath path, std::size_t reused, const std::string& what) {
    check(turn.path == path && turn.reused == reused,
          what + " (" + std::to_string(reused) + " tokens)");
}

// Each on an Engine of its own, where the state images hold every checkpoint: A' has never been
// asked before, so it starts at A's endpoint and not at its own end.
std::vector<TokenId> alternating_tail(const Engine& engine) {
    return engine.tokenize_text("\nThe next entries are:\n");
}

struct Undisturbed {
    Turn a, next;
};

// A' right after A: the endpoint is still in the lane, nothing is copied.
Undisturbed right_after(Engine& engine) {
    Undisturbed out;
    const std::vector<TokenId> a1 = long_text(engine, 1, 700);
    out.a                         = run(engine, a1, true, "a");
    out.next =
        run(engine, join(join(a1, out.a.generated), alternating_tail(engine)), true, "a' after a");
    resumes(out.next, PrefixReusePath::PrivateEndpoint, a1.size() + out.a.generated.size() - 1,
            "(iv) A' resumes in the lane");
    return out;
}

// A, B, A', B'.
void alternating(Engine& engine, const Turn& alone, const Turn& undisturbed) {
    const std::vector<TokenId> a1 = long_text(engine, 1, 700), b1 = long_text(engine, 2, 640);
    const std::vector<TokenId> tail = alternating_tail(engine);
    const std::vector<TokenId> a2   = join(join(a1, alone.generated), tail);
    const std::size_t a_end         = a1.size() + alone.generated.size() - 1;
    const Turn a                    = run(engine, a1, true, "a again");
    same_tokens(a.generated, alone.generated, "(iv) A is reproducible");
    const Turn b                  = run(engine, b1, true, "b");
    const std::vector<TokenId> b2 = join(join(b1, b.generated), tail);
    const Turn a_next             = run(engine, a2, true, "a' after b");
    resumes(a_next, PrefixReusePath::PrivateEndpoint, a_end, "(iv) A' resumes from A after B");
    same_tokens(a_next.generated, undisturbed.generated,
                "(iv) A' generates after B what it does right after A");
    if (strict_bits) {
        check(a_next.drafts.rounds == undisturbed.drafts.rounds &&
                  a_next.drafts.accepted_per_position == undisturbed.drafts.accepted_per_position,
              "(iv) the drafter's context came back with the image (the same drafts accepted)");
    }
    const Turn b_next = run(engine, b2, true, "b' after a'");
    resumes(b_next, PrefixReusePath::PrivateEndpoint, b1.size() + b.generated.size() - 1,
            "(iv) B' resumes from B after A'");
    same_tokens(a_next.generated, run(engine, a2, false, "a' cold").generated,
                "(iv) A' generates the cold tokens");
    same_tokens(b_next.generated, run(engine, b2, false, "b' cold").generated,
                "(iv) B' generates the cold tokens");
}

// On an Engine of its own, with room for two of the three conversations.
void eviction(Engine& engine) {
    const std::vector<TokenId> tail = engine.tokenize_text("\nThe next entries are:\n");
    std::vector<std::vector<TokenId>> prompts;
    std::vector<Turn> turns;
    for (int t = 0; t < 3; ++t) {
        prompts.push_back(long_text(engine, 10 + t, 1700));
        turns.push_back(run(engine, prompts.back(), true, "fill"));
    }
    const auto next = [&](std::size_t t) {
        return join(join(prompts[t], turns[t].generated), tail);
    };
    // Every resume before the first cold run, which needs room of its own and evicts one of them.
    std::vector<Turn> kept(3);
    for (const std::size_t t : {2, 1}) {
        kept[t] = run(engine, next(t), true, "kept'");
        resumes(kept[t], PrefixReusePath::PrivateEndpoint,
                prompts[t].size() + turns[t].generated.size() - 1,
                "(v) conversation " + std::to_string(t) + " is kept");
    }
    resumes(run(engine, next(0), true, "evicted'"), PrefixReusePath::Root, 0,
            "(v) the oldest conversation was evicted");
    for (const std::size_t t : {2, 1}) {
        same_tokens(kept[t].generated, run(engine, next(t), false, "kept' cold").generated,
                    "(v) conversation " + std::to_string(t) + " generates the cold tokens");
    }
}

// On an Engine of its own: the prompt and one lease window fit beside the idle conversation, the
// whole answer does not.
void lease(Engine& engine) {
    const std::vector<TokenId> idle  = long_text(engine, 20, 900),
                               grows = long_text(engine, 21, 2500);
    (void)run(engine, idle, true, "idle");
    const std::uint64_t before = engine.runtime_stats().kv_lease_reclaimed_owners;
    const Turn turn            = run(engine, grows, true, "grows", 900);
    check(turn.generated.size() == 900 &&
              engine.runtime_stats().kv_lease_reclaimed_owners == before + 1,
          "(vi) the answer takes the idle conversation's pages while it runs");
    same_tokens(turn.generated, run(engine, grows, false, "grows cold", 900).generated,
                "(vi) the answer that grew generates the cold tokens");
    const Turn again = run(engine, join(idle, engine.tokenize_text(" more")), true, "idle'");
    resumes(again, PrefixReusePath::Root, 0, "(vi) the idle conversation was evicted");
}

// On an Engine of its own with wide chunks: what the prompt left has the bits of the first time, so
// the tokens are the cold run's whatever the chunks.
void asked_again(Engine& engine) {
    // A listing, then a story: the sampled answers depend on the seed.
    const std::vector<TokenId> prompt =
        join(long_text(engine, 80, 1500),
             engine.tokenize_text("\nThe end of the listing. Now a short story.\n\nOne evening"));
    const std::vector<TokenId> other = long_text(engine, 81, 700),
                               third = long_text(engine, 82, 900);
    const auto sampled               = [&](bool allow_reuse, std::uint64_t seed) {
        RequestOptions options;
        options.execution.sampling.temperature    = 1.0F;
        options.execution.sampling.seed           = seed;
        options.execution.requested_output_tokens = 64;
        options.stop.include_model_defaults       = false;
        options.execution.allow_prefix_reuse      = allow_reuse;
        return finish(engine.submit(engine.prepare_tokens(prompt), std::move(options)), "sampled");
    };
    const auto at_end = [&](const Turn& turn, PrefixReusePath path, const Turn& cold,
                            const std::string& what) {
        resumes(turn, path, prompt.size() - 1U, "(xi) " + what + " starts at the prompt's end");
        check(turn.generated == cold.generated, "(xi) " + what + " generates the cold tokens");
    };
    const Turn cold = run(engine, prompt, false, "cold"), dice = sampled(false, 7),
               dice_two = sampled(false, 8);
    check(dice.generated != dice_two.generated, "(xi) the seeds draw other tokens");
    (void)run(engine, prompt, true, "first");
    at_end(run(engine, prompt, true, "again"), PrefixReusePath::PrivateLongAnchor, cold, "again");
    (void)run(engine, other, true, "other");
    at_end(run(engine, prompt, true, "again"), PrefixReusePath::PrivateLongAnchor, cold,
           "again after another conversation");
    at_end(sampled(true, 7), PrefixReusePath::PrivateLongAnchor, dice, "sampled after greedy");
    at_end(sampled(true, 8), PrefixReusePath::PrivateLongAnchor, dice_two, "another seed");
    at_end(run(engine, prompt, true, "again"), PrefixReusePath::PrivateLongAnchor, cold,
           "greedy after sampled");
    const Turn third_cold = run(engine, third, false, "third cold");
    (void)run(engine, third, true, "one token", 1);
    const Turn after = run(engine, third, true, "after one");
    resumes(after, PrefixReusePath::PrivateEndpoint, third.size() - 1U,
            "(xi) after an answer of one token");
    check(after.generated == third_cold.generated, "(xi) and generates the cold tokens");
}

// Returns once `count` requests are writing.
void wait_for_writers(const Engine& engine, std::uint32_t count) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(2);
    while (engine.runtime_stats().decode_ready_requests < count) {
        if (std::chrono::steady_clock::now() > deadline) {
            throw std::runtime_error("the other requests do not write");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

// On an Engine of `lanes` lanes, with room for every conversation: all lanes but one write.
void beside_others(Engine& engine, std::uint32_t lanes) {
    const std::vector<TokenId> tail  = engine.tokenize_text("\nThe next entries are:\n"),
                               other = engine.tokenize_text("\nA summary of the entries:\n");
    const auto endpoint              = [](const std::vector<TokenId>& prompt, const Turn& turn) {
        return prompt.size() + turn.generated.size() - 1U;
    };
    // Two conversations, which end in lanes that the others take.
    const std::vector<TokenId> a = long_text(engine, 30, 700), b = long_text(engine, 31, 2300);
    const Turn a_first                = run(engine, a, true, "a");
    const Turn b_first                = run(engine, b, true, "b");
    const std::vector<TokenId> next   = join(join(a, a_first.generated), tail),
                               b_next = join(join(b, b_first.generated), tail);
    std::vector<std::vector<TokenId>> prompts;
    std::vector<GenerationHandle> writing;
    for (std::uint32_t i = 0; i + 1U < lanes; ++i) {
        prompts.push_back(long_text(engine, 40 + int(i), 300 + 20 * i));
        writing.push_back(start(engine, prompts.back(), true, 900));
    }
    wait_for_writers(engine, lanes - 1U);
    const std::uint64_t rounds = engine.runtime_stats().decode_rounds;
    const Turn a_second        = run(engine, next, true, "a' beside");
    resumes(a_second, PrefixReusePath::PrivateEndpoint, endpoint(a, a_first),
            "(vii) A' resumes beside the others");
    const Turn b_second = run(engine, b_next, true, "b' beside");
    resumes(b_second, PrefixReusePath::PrivateEndpoint, endpoint(b, b_first),
            "(vii) B' resumes beside the others");
    // B' again without its answer.
    const std::vector<TokenId> b_changed = join(b_next, other);
    const Turn b_third                   = run(engine, b_changed, true, "b'' beside");
    resumes(b_third, PrefixReusePath::PrivateLongAnchor, b_next.size(),
            "(vii) B'' resumes from the prompt of B' beside the others");
    const RuntimeStats stats = engine.runtime_stats();
    check(stats.decode_ready_requests == lanes - 1U && stats.decode_rounds > rounds,
          "(vii) the others were writing all the time");
    std::vector<Turn> written;
    for (GenerationHandle& handle : writing) {
        written.push_back(finish(std::move(handle), "beside"));
    }

    // Every conversation of the other lanes at once.
    std::vector<std::vector<TokenId>> continued;
    std::vector<GenerationHandle> again;
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        continued.push_back(join(join(prompts[i], written[i].generated), tail));
        again.push_back(start(engine, continued[i], true));
    }
    std::vector<Turn> resumed;
    for (std::size_t i = 0; i < again.size(); ++i) {
        resumed.push_back(finish(std::move(again[i]), "together'"));
        resumes(resumed[i], PrefixReusePath::PrivateEndpoint, endpoint(prompts[i], written[i]),
                "(viii) conversation " + std::to_string(i) + " resumes beside the others");
    }

    // The same conversation twice.
    const std::vector<TokenId> a_third = join(join(next, a_second.generated), tail),
                               a_other = join(join(next, a_second.generated), other);
    GenerationHandle left = start(engine, a_third, true), right = start(engine, a_other, true);
    const Turn a_left  = finish(std::move(left), "a'' left"),
               a_right = finish(std::move(right), "a'' right");
    resumes(a_left, PrefixReusePath::PrivateEndpoint, endpoint(next, a_second),
            "(ix) the first of two requests resumes the conversation");
    resumes(a_right, PrefixReusePath::Root, 0, "(ix) the second one starts from the root");

    const auto cold = [&](const std::vector<TokenId>& prompt, const Turn& turn,
                          const std::string& what, std::uint32_t output = 0) {
        same_tokens(turn.generated, run(engine, prompt, false, "cold", output).generated,
                    what + " generates the cold tokens");
    };
    cold(next, a_second, "(vii) A'");
    cold(b_next, b_second, "(vii) B'");
    cold(b_changed, b_third, "(vii) B''");
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        const std::string which = " conversation " + std::to_string(i);
        cold(prompts[i], written[i], "(vii)" + which, 900);
        cold(continued[i], resumed[i], "(viii)" + which);
    }
    cold(a_third, a_left, "(ix) the first of two requests");
    cold(a_other, a_right, "(ix) the second one");
}

// A chat prompt with a system message.
PreparedPrompt asks(const Engine& engine, const std::string& system, const std::string& question) {
    PromptInput input;
    input.messages.push_back(
        ChatMessage{.role = ChatRole::System, .parts = {MessagePart{.text = system}}});
    input.messages.push_back(
        ChatMessage{.role = ChatRole::User, .parts = {MessagePart{.text = question}}});
    return engine.prepare(std::move(input));
}

// Instructions of well above a thousand tokens.
std::string instructions(int seed) {
    std::string out = "You keep the inventory of a warehouse. These are its rules.\n";
    for (int i = 0; i < 80; ++i) {
        out += "Rule " + std::to_string(seed * 1000 + i) + ": item " +
               std::to_string((i * 37 + seed * 11) % 97) + " goes to shelf " +
               std::to_string((i * 53 + seed) % 89) + ".\n";
    }
    return out;
}

// On an Engine of `lanes` lanes, with room for every conversation.
void shared_block(Engine& engine, std::uint32_t lanes) {
    const std::vector<std::string> questions{
        "On which shelf does item 11 go?", "List three items and their shelves.",
        "How many rules are there? Answer briefly.", "Which item is on the highest shelf?",
        "Write the first rule again in your own words."};
    const auto tokens = [&](const std::string& system, const std::string& question) {
        const PreparedPrompt prompt = asks(engine, system, question);
        const auto ids              = prompt.token_ids();
        return std::vector<TokenId>(ids.begin(), ids.end());
    };
    // `alone`: no other request ran beside the turn, so its rounds had as many drafts.
    const auto cold = [&](const std::string& system, const std::string& question, const Turn& turn,
                          const std::string& what, bool alone) {
        const Turn root = finish(start(engine, asks(engine, system, question), false), "cold");
        check(root.path == PrefixReusePath::Root && root.generated == turn.generated,
              what + " generates the cold tokens");
        if (alone) {
            check(root.drafts.rounds == turn.drafts.rounds &&
                      root.drafts.accepted_per_position == turn.drafts.accepted_per_position,
                  what + " accepts the cold run's drafts");
        }
    };
    const auto captured      = [&] { return engine.runtime_stats().active_captures_completed; };
    const std::string system = instructions(1);
    const std::vector<TokenId> first = tokens(system, questions[0]),
                               other = tokens(system, questions[1]);
    const std::size_t common =
        std::size_t(std::mismatch(first.begin(), first.end(), other.begin(), other.end()).first -
                    first.begin());

    std::vector<Turn> turns;
    turns.push_back(finish(start(engine, asks(engine, system, questions[0]), true), "block"));
    resumes(turns[0], PrefixReusePath::Root, 0, "(x) the first conversation reads the block");
    check(captured() == 1, "(x) the block is kept");
    // The others run while the other lanes write.
    std::vector<GenerationHandle> writing;
    for (std::uint32_t i = 0; i + 1U < lanes; ++i) {
        writing.push_back(start(engine, long_text(engine, 60 + int(i), 300 + 20 * i), true, 700));
    }
    if (lanes > 1) { wait_for_writers(engine, lanes - 1U); }
    turns.push_back(finish(start(engine, asks(engine, system, questions[1]), true), "from it"));
    const std::uint32_t end = turns[1].reused;
    check(turns[1].path == PrefixReusePath::SharedStablePrefix && end >= 1024 && end <= common,
          "(x) the second one starts from its end (" + std::to_string(end) + " tokens, " +
              std::to_string(end % 64) + " in the last page)");
    turns.push_back(finish(start(engine, asks(engine, system, questions[2]), true), "from it"));
    resumes(turns[2], PrefixReusePath::SharedStablePrefix, end, "(x) the third one too");
    check(lanes == 1 || engine.runtime_stats().decode_ready_requests == lanes - 1U,
          "(x) the other lanes were writing all the time");
    for (GenerationHandle& handle : writing) { (void)finish(std::move(handle), "beside"); }

    // Each goes on from its own endpoint, over the pages they share.
    const std::vector<TokenId> tail = engine.tokenize_text("\nAnd the next rule is:\n");
    for (std::size_t t = 0; t < 3; ++t) {
        const std::vector<TokenId> prompt = tokens(system, questions[t]),
                                   next   = join(join(prompt, turns[t].generated), tail);
        const Turn turn                   = run(engine, next, true, "next turn");
        resumes(turn, PrefixReusePath::PrivateEndpoint,
                prompt.size() + turns[t].generated.size() - 1U,
                "(x) conversation " + std::to_string(t) + " goes on");
        same_tokens(turn.generated, run(engine, next, false, "cold").generated,
                    "(x) conversation " + std::to_string(t) + " goes on with the cold tokens");
    }

    // A block nobody has read, asked for by several requests at once.
    // On several lanes one more request writes while the block is read.
    const std::string second = instructions(2);
    std::vector<GenerationHandle> together;
    std::optional<GenerationHandle> beside;
    if (lanes > 1) {
        beside.emplace(start(engine, long_text(engine, 70, 300), true, 700));
        wait_for_writers(engine, 1);
    }
    for (std::size_t t = 3; t < 5; ++t) {
        together.push_back(start(engine, asks(engine, second, questions[t]), true));
    }
    std::vector<Turn> arrived;
    for (GenerationHandle& handle : together) {
        arrived.push_back(finish(std::move(handle), "together"));
    }
    resumes(arrived[0], PrefixReusePath::Root, 0, "(x) the first of two reads the new block");
    check(arrived[1].path == PrefixReusePath::SharedStablePrefix && arrived[1].reused >= 1024 &&
              captured() == 2,
          "(x) the second one waits for it and starts from its end");
    if (beside) { (void)finish(std::move(*beside), "beside"); }
    // The block's image has the drafter's context: what starts from it accepts the cold run's
    // drafts, whoever wrote while the block was read.
    const Turn last = finish(start(engine, asks(engine, second, questions[0]), true), "from it");
    resumes(last, PrefixReusePath::SharedStablePrefix, arrived[1].reused,
            "(x) a later one starts from it");

    for (std::size_t t = 0; t < 3; ++t) {
        cold(system, questions[t], turns[t], "(x) conversation " + std::to_string(t), lanes == 1);
    }
    for (std::size_t t = 0; t < 2; ++t) {
        cold(second, questions[3 + t], arrived[t], "(x) request " + std::to_string(t) + " of two",
             lanes == 1);
    }
    cold(second, questions[0], last, "(x) the later one", true);
}

} // namespace

int main(int argc, char** argv) {
    std::string artifact, lora;
    int tp                      = 2;
    std::uint32_t prefill_chunk = 1024;
    std::uint32_t draft_tokens  = 0;
    std::uint32_t lanes         = 1;
    bool only_shared            = false;
    auto kv                     = KvCacheStorage::BFloat16;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string_view option = argv[i];
        if (option == "--artifact") {
            artifact = argv[i + 1];
        } else if (option == "--lora") {
            lora = argv[i + 1];
        } else if (option == "--tp") {
            tp = std::atoi(argv[i + 1]);
        } else if (option == "--prefill-chunk") {
            prefill_chunk = static_cast<std::uint32_t>(std::atoi(argv[i + 1]));
        } else if (option == "--draft-tokens") {
            draft_tokens = static_cast<std::uint32_t>(std::atoi(argv[i + 1]));
        } else if (option == "--lanes") {
            lanes = static_cast<std::uint32_t>(std::atoi(argv[i + 1]));
        } else if (option == "--part") {
            only_shared = std::string_view(argv[i + 1]) == "shared";
        } else if (option == "--kv") {
            if (std::string_view(argv[i + 1]) == "k8v4") { kv = KvCacheStorage::Fp8KeyNvfp4Value; }
        }
    }
    if (artifact.empty()) {
        std::printf("skip: no --artifact\n");
        return 77;
    }
    EngineOptions options;
    options.artifact_path   = artifact;
    options.lora.path       = lora;
    options.tp              = tp;
    options.devices         = tp == 2 ? std::vector<int>{0, 1} : std::vector<int>{0};
    options.max_context     = 4096;
    options.kv_capacity     = KvCapacityPolicy::explicit_capacity(4096);
    options.max_concurrency = lanes;
    options.prefill_chunk   = prefill_chunk;
    options.kv_cache        = kv;
    if (draft_tokens > 0) {
        options.speculative.backend      = SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens = draft_tokens;
    }
    options.kv_lease_window_tokens           = 256;
    options.context_cache.device_state_slots = 8;
    strict_bits                              = prefill_chunk <= 16;
    const auto done                          = [] {
        std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
        return failures == 0 ? 0 : 1;
    };
    // One Engine at a time: each starts with an empty cache.
    {
        EngineOptions roomy                    = options;
        roomy.max_context                      = 8192;
        roomy.kv_capacity                      = KvCapacityPolicy::explicit_capacity(8192 * lanes);
        roomy.context_cache.device_state_slots = 12 + 2 * lanes;
        Engine engine(roomy);
        shared_block(engine, lanes);
    }
    if (only_shared) { return done(); }
    {
        EngineOptions wide = options;
        wide.prefill_chunk = 1024;
        Engine engine(wide);
        asked_again(engine);
    }
    Undisturbed undisturbed;
    {
        Engine engine(options);
        undisturbed = right_after(engine);
    }
    {
        Engine engine(options);
        alternating(engine, undisturbed.a, undisturbed.next);
    }
    for (const auto part : {eviction, lease}) {
        Engine engine(options);
        part(engine);
    }
    if (lanes > 1) {
        EngineOptions roomy = options;
        roomy.kv_capacity   = KvCapacityPolicy::explicit_capacity(4096 * lanes);
        // Two for every conversation it runs.
        roomy.context_cache.device_state_slots = 2 * (lanes + 3U);
        Engine engine(roomy);
        beside_others(engine, lanes);
    }
    Engine engine(options);

    const std::vector<TokenId> p1 = chat(engine, "Explain in two sentences why the sky is blue.");
    const std::vector<TokenId> tail =
        engine.tokenize_text(" Now say the same thing for a five year old.");
    const std::vector<TokenId> diverge = engine.tokenize_text("Rayleigh scattering of sunlight.");
    const std::vector<TokenId> p4 = chat(engine, "List three prime numbers larger than fifty.");

    const Turn r1 = run(engine, p1, true, "r1 root");
    check(r1.path == PrefixReusePath::Root && r1.reused == 0, "r1 starts from the root");

    // (i) endpoint
    const std::vector<TokenId> r2_prompt = join(join(p1, r1.generated), tail);
    const Turn r2                        = run(engine, r2_prompt, true, "r2 resumed");
    const auto expect2 = static_cast<std::uint32_t>(p1.size() + r1.generated.size() - 1);
    check(r2.path == PrefixReusePath::PrivateEndpoint && r2.reused == expect2,
          "r2 resumes at r1's endpoint (" + std::to_string(expect2) + " tokens)");
    const Turn r2_cold = run(engine, r2_prompt, false, "r2 cold");
    check(r2_cold.path == PrefixReusePath::Root, "r2 cold starts from the root");
    same_tokens(r2.generated, r2_cold.generated, "(i) endpoint resume generates the cold tokens");

    // (ii) prompt anchor
    const Turn r1b = run(engine, p1, true, "r1 again");
    same_tokens(r1b.generated, r1.generated, "root generation is reproducible");
    const std::vector<TokenId> r3_prompt = join(join(p1, diverge), tail);
    const Turn r3                        = run(engine, r3_prompt, true, "r3 resumed");
    check(r3.path == PrefixReusePath::PrivateLongAnchor &&
              r3.reused == static_cast<std::uint32_t>(p1.size()),
          "r3 resumes at r1's prompt anchor (" + std::to_string(p1.size()) + " tokens)");

    // (iii) no common prefix
    const Turn r4 = run(engine, p4, true, "r4 root");
    check(r4.path == PrefixReusePath::Root && r4.reused == 0, "(iii) unrelated prompt: root");
    const Turn r4_cold = run(engine, p4, false, "r4 cold");
    same_tokens(r4.generated, r4_cold.generated,
                "(iii) an unrelated prompt generates the cold tokens");

    const Turn r3_cold = run(engine, r3_prompt, false, "r3 cold");
    same_tokens(r3.generated, r3_cold.generated, "(ii) anchor resume generates the cold tokens");

    return done();
}
