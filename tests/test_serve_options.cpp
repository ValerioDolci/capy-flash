#include "models/inkling2/chat_format.h"
#include "models/mistral5/chat_format.h"
#include "models/qwen3_5/chat_format.h"
#include "models/qwen3_5/program/tp2/tp_ar_payload.h"
#include "serve/generation_service.h"
#include "serve/request_json.h"
#include "serve/serve_options.h"
#include "serve/serve_profiles.h"
#include "serve/translate.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer::serve;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

// The code of the ApiException that resolving the request throws, empty if none.
std::string resolution_error(const GenerationRequest& request, const ServeOptions& server,
                             const ninfer::ReasoningEffortMap& efforts) {
    try {
        (void)resolve_prompt_semantics(request, server, efforts);
    } catch (const ApiException& error) { return error.error().code; }
    return {};
}

ServeOptions parse(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return parse_serve_options(static_cast<int>(argv.size()), argv.data());
}

} // namespace

int main() {
    int failures = 0;

    {
        // Every flag the parser accepts (an `arg == "--flag"` branch of serve_options.cpp) has an
        // entry in the help's option list (a line "  --flag ..." or "  --a <X>, --b").
        std::ifstream source(NINFER_SOURCE_DIR "/src/serve/serve_options.cpp");
        const std::string code((std::istreambuf_iterator<char>(source)),
                               std::istreambuf_iterator<char>());
        const std::string branch = "arg == \"--";
        std::set<std::string> parsed;
        for (std::size_t at = 0; (at = code.find(branch, at)) != std::string::npos;) {
            at += branch.size() - 2; // the flag's "--"
            parsed.insert(code.substr(at, code.find('"', at) - at));
        }
        std::set<std::string> listed;
        std::istringstream help(serve_usage_text("ninfer-serve"));
        for (std::string line; std::getline(help, line);) {
            if (!line.starts_with("  --")) { continue; }
            std::istringstream words(line);
            for (std::string word; words >> word;) {
                if (word.starts_with("--")) { listed.insert(word.substr(0, word.find(','))); }
            }
        }
        failures += check(parsed.size() >= 90, "the parser's flags were not found in its source");
        for (const std::string& flag : parsed) {
            if (!listed.contains(flag)) {
                std::cerr << "serve help has no entry for " << flag << '\n';
                ++failures;
            }
        }
    }

    // Unload and load: off unless given.
    {
        const ServeOptions off = parse({"ninfer-serve", "model.ninfer"});
        failures +=
            check(!off.unload_endpoints && off.idle_unload_seconds == 0 && !off.load_min_free_mib &&
                      !off.load_min_free_auto && !off.unload_release_host,
                  "unload and load are not off by default");
        const ServeOptions on =
            parse({"ninfer-serve", "model.ninfer", "--unload-endpoints", "--idle-unload-seconds",
                   "600", "--load-min-free-mib", "12000", "--unload-release-host"});
        failures += check(on.unload_endpoints && on.idle_unload_seconds == 600 &&
                              on.load_min_free_mib == 12000 && !on.load_min_free_auto &&
                              on.unload_release_host,
                          "unload and load options were not parsed");
        const ServeOptions automatic = parse({"ninfer-serve", "model.ninfer", "--load-min-free-mib",
                                              "auto", "--load-wait-seconds", "120"});
        failures += check(automatic.load_min_free_auto && !automatic.load_min_free_mib &&
                              automatic.load_wait_seconds == 120,
                          "--load-min-free-mib auto / --load-wait-seconds were not parsed");
        bool wait_alone_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--load-wait-seconds", "30"});
        } catch (const std::invalid_argument&) { wait_alone_rejected = true; }
        failures += check(wait_alone_rejected,
                          "--load-wait-seconds without --load-min-free-mib was accepted");
        for (const char* value : {"-1", "lots", ""}) {
            bool rejected = false;
            try {
                (void)parse({"ninfer-serve", "model.ninfer", "--load-min-free-mib", value});
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "an invalid --load-min-free-mib was accepted");
        }
    }

    failures += check(parse({"ninfer-serve", "model.ninfer", "--host-pinned-max-gib", "0.5"})
                              .host_pinned_max_bytes == (1ULL << 29),
                      "fractional pinned limit was not converted to bytes");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--host-pinned-max-gib", "0x1p-30"})
                              .host_pinned_max_bytes == 1,
                      "one-byte pinned limit was rejected");
    for (const char* value :
         {"0", "-1", "1e-12", "1garbage", "1 ", "nan", "inf", "17179869184", "1e100"}) {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--host-pinned-max-gib", value});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "invalid pinned limit was accepted");
    }

    const ServeOptions defaults = parse({"ninfer-serve", "model.ninfer"});
    failures += check(defaults.allow_prefix_reuse, "prefix reuse is not enabled by default");
    failures +=
        check(!defaults.preserve_thinking, "thinking history is unexpectedly preserved by default");
    failures += check(!defaults.enable_vision, "Vision is not disabled by default");
    failures += check(defaults.request_log_jsonl.empty(),
                      "request JSONL logging is not disabled by default");
    failures += check(defaults.context_cost_presets.empty(),
                      "external context-cost presets are unexpectedly configured by default");
    failures += check(!defaults.metrics, "Prometheus metrics must be opt-in");
    failures +=
        check(parse({"ninfer-serve", "model.ninfer", "--metrics", "--log-stats-interval-ms", "0"})
                  .metrics,
              "disabling throughput logs must not disable --metrics");
    failures += check(defaults.log_stats_interval_ms == 5000,
                      "periodic throughput interval default mismatch");
    failures += check(defaults.media_cache_bytes == ninfer::kDefaultMediaCacheBytes &&
                          defaults.media_live_bytes == ninfer::kDefaultMediaLiveBytes &&
                          defaults.media_preprocess_threads == 0,
                      "media preparation resource defaults mismatch");
    failures += check(defaults.max_request_json_depth == 1000 &&
                          parse({"ninfer-serve", "model.ninfer", "--max-request-json-depth", "64"})
                                  .max_request_json_depth == 64,
                      "request JSON depth default or flag mismatch");
    failures +=
        check(parse({"ninfer-serve", "model.ninfer", "--rope-original-max-position", "131072"})
                      .rope_original_max_position == 131072,
              "--rope-original-max-position was not kept");
    for (const char* value : {"0", "-1", "4294967297", "262144x"}) {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--rope-original-max-position", value});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--rope-original-max-position accepted a bad value");
    }
    for (const char* value : {"0", "5001"}) {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--max-request-json-depth", value});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "invalid request JSON depth was accepted");
    }
    // Structured output limits: prudent defaults, every flag reaches the options.
    failures += check(defaults.constraint_limits == ninfer::OutputConstraintLimits{} &&
                          defaults.constraint_limits.max_bytes == 256U * 1024U &&
                          defaults.constraint_limits.max_depth == 256 &&
                          defaults.constraint_limits.compile_timeout_ms == 5000 &&
                          defaults.constraint_limits.round_budget_ms == 20,
                      "structured output limit defaults mismatch");
    const ServeOptions limited = parse({"ninfer-serve",
                                        "model.ninfer",
                                        "--constraint-max-kib",
                                        "64",
                                        "--constraint-max-depth",
                                        "32",
                                        "--constraint-max-items",
                                        "100",
                                        "--constraint-compile-timeout-ms",
                                        "0",
                                        "--constraint-compile-concurrency",
                                        "1",
                                        "--constraint-cache-mib",
                                        "16",
                                        "--constraint-round-budget-ms",
                                        "5",
                                        "--constraint-request-budget-ms",
                                        "300",
                                        "--constraint-round-allowance-ms",
                                        "1",
                                        "--constraint-matcher-mib",
                                        "32",
                                        "--constraint-compile-wait-ms",
                                        "700",
                                        "--constraint-json-strict",
                                        "off"});
    failures += check(limited.constraint_limits ==
                          ninfer::OutputConstraintLimits{.max_bytes           = 64U * 1024U,
                                                         .max_depth           = 32,
                                                         .max_items           = 100,
                                                         .compile_timeout_ms  = 0,
                                                         .compile_concurrency = 1,
                                                         .compile_wait_ms     = 700,
                                                         .cache_bytes         = 16U * 1024U * 1024U,
                                                         .round_budget_ms     = 5,
                                                         .request_budget_ms   = 300,
                                                         .round_allowance_ms  = 1,
                                                         .matcher_bytes       = 32U * 1024U * 1024U,
                                                         .json_strict         = false},
                      "structured output limit flags were not parsed");
    for (const std::vector<std::string>& bad :
         {std::vector<std::string>{"--constraint-max-depth", "0"},
          std::vector<std::string>{"--constraint-max-depth", "1001"},
          std::vector<std::string>{"--constraint-max-items", "0"},
          std::vector<std::string>{"--constraint-max-kib", "0"},
          std::vector<std::string>{"--constraint-cache-mib", "0"}}) {
        bool rejected = false;
        try {
            std::vector<std::string> arguments{"ninfer-serve", "model.ninfer"};
            arguments.insert(arguments.end(), bad.begin(), bad.end());
            (void)parse(std::move(arguments));
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "invalid structured output limit was accepted");
    }
    failures += check(defaults.kv_capacity.mode == ninfer::KvCapacityMode::Explicit &&
                          defaults.kv_capacity.explicit_tokens == defaults.max_context,
                      "default KV capacity does not follow max context");
    failures += check(defaults.context_cache.host_state_slots == ninfer::kDefaultHostStateSlots &&
                          defaults.context_cache.host_kv_capacity_bytes ==
                              ninfer::kDefaultHostKvCapacityBytes,
                      "Host context-cache defaults mismatch");
    failures += check(defaults.speculative.backend == ninfer::SpeculativeBackend::None,
                      "speculative decoding is not disabled by default");
    failures += check(defaults.response_store_max_records == kDefaultResponseStoreRecords &&
                          defaults.response_store_max_bytes == kDefaultResponseStoreBytes,
                      "Responses store defaults mismatch");
    failures += check(!defaults.model_id_override.has_value(),
                      "model id override is unexpectedly configured by default");
    failures += check(!defaults.default_thinking_budget,
                      "thinking budget is unexpectedly limited by default");
    failures += check(defaults.answer_reserve == 8000, "the answer reserve is not 8000 by default");
    failures += check(
        !defaults.sampling_overrides.temperature && !defaults.sampling_overrides.top_p &&
            !defaults.sampling_overrides.top_k && !defaults.sampling_overrides.presence_penalty &&
            !defaults.sampling_overrides.frequency_penalty,
        "server defaults unexpectedly override registered model sampling");
    failures += check(resolve_public_model_id(defaults, "artifact-model") == "artifact-model",
                      "artifact model id was not selected by default");

    const ServeOptions fp8 = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "fp8"});
    failures += check(fp8.kv_cache == ninfer::KvCacheStorage::Fp8E4M3Row256,
                      "--kv-dtype fp8 did not select row-scaled E4M3 KV");
    const ServeOptions nvfp4 = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "nvfp4"});
    failures += check(nvfp4.kv_cache == ninfer::KvCacheStorage::Nvfp4Group16,
                      "--kv-dtype nvfp4 did not select group-16 NVFP4 KV");
    const ServeOptions k8v4 = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "k8v4"});
    failures += check(k8v4.kv_cache == ninfer::KvCacheStorage::Fp8KeyNvfp4Value,
                      "--kv-dtype k8v4 did not select asymmetric K8V4 KV");
    const std::string kv_help = serve_usage_text("ninfer-serve");
    failures += check(kv_help.find("nvfp4") != std::string::npos &&
                          kv_help.find("k8v4") != std::string::npos,
                      "serve help omits a production KV storage mode");

    const ServeOptions model_alias =
        parse({"ninfer-serve", "model.ninfer", "--model-id", "deployment-alias"});
    failures +=
        check(model_alias.model_id_override == "deployment-alias" &&
                  resolve_public_model_id(model_alias, "artifact-model") == "deployment-alias",
              "explicit model id did not override the artifact identity");

    const ServeOptions context_cost =
        parse({"ninfer-serve", "model.ninfer", "--context-cost-presets", "local-costs.json"});
    failures += check(context_cost.context_cost_presets == "local-costs.json",
                      "--context-cost-presets did not preserve its path");

    const ServeOptions thinking_budget =
        parse({"ninfer-serve", "model.ninfer", "--default-thinking-budget", "37"});
    failures += check(thinking_budget.default_thinking_budget == 37,
                      "--default-thinking-budget did not preserve its positive value");
    bool zero_thinking_budget_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--default-thinking-budget", "0"});
    } catch (const std::invalid_argument&) { zero_thinking_budget_rejected = true; }
    failures += check(zero_thinking_budget_rejected, "zero --default-thinking-budget was accepted");

    failures += check(
        parse({"ninfer-serve", "model.ninfer", "--answer-reserve", "2000"}).answer_reserve == 2000,
        "--answer-reserve did not preserve its value");
    failures +=
        check(parse({"ninfer-serve", "model.ninfer", "--no-answer-reserve"}).answer_reserve == 0,
              "--no-answer-reserve did not turn the reserve off");
    for (const char* value : {"0", "127", "4294967296"}) {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--answer-reserve", value});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures +=
            check(rejected, (std::string("--answer-reserve ") + value + " was accepted").c_str());
    }
    // The rule (ninfer::answer_reserve_budget): the reserve, at most half the limit; none when
    // that half is under the minimum.
    failures += check(ninfer::answer_reserve_budget(32000, 8000) == 24000U &&
                          ninfer::answer_reserve_budget(16000, 8000) == 8000U &&
                          ninfer::answer_reserve_budget(4096, 8000) == 2048U &&
                          ninfer::answer_reserve_budget(1000, 8000) == 500U &&
                          ninfer::answer_reserve_budget(256, 8000) == 128U &&
                          !ninfer::answer_reserve_budget(255, 8000) &&
                          !ninfer::answer_reserve_budget(0, 8000) &&
                          ninfer::answer_reserve_budget(200000, 128) == 199872U &&
                          ninfer::answer_reserve_budget(4294967295U, 8000) == 4294959295U,
                      "answer_reserve_budget does not keep min(reserve, limit / 2) for the answer");

    bool empty_model_id_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--model-id", ""});
    } catch (const std::invalid_argument&) { empty_model_id_rejected = true; }
    failures += check(empty_model_id_rejected, "empty --model-id was accepted");

    const ServeOptions spec_off =
        parse({"ninfer-serve", "model.ninfer", "--profile", "27b-16gb", "--spec", "off"});
    failures += check(spec_off.speculative.backend == ninfer::SpeculativeBackend::None &&
                          spec_off.speculative.draft_tokens == 0 &&
                          spec_off.speculative.proposal_head == ninfer::ProposalHead::Full,
                      "--profile 27b-16gb --spec off kept the profile's speculation");
    const ServeOptions spec_none =
        parse({"ninfer-serve", "model.ninfer", "--profile", "flash-next", "--spec", "none"});
    failures += check(spec_none.speculative.backend == ninfer::SpeculativeBackend::None &&
                          spec_none.speculative.draft_tokens == 0,
                      "--spec none is not a synonym of --spec off");
    bool draft_after_off_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--spec", "off", "--draft-tokens", "3"});
    } catch (const std::invalid_argument&) { draft_after_off_rejected = true; }
    failures += check(draft_after_off_rejected, "--draft-tokens after --spec off was accepted");

    for (const auto k : {1U, 2U, 7U, 15U}) {
        const auto options = parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2",
                                    "--draft-tokens", std::to_string(k), "--lm-head-draft"});
        failures += check(options.speculative.backend == ninfer::SpeculativeBackend::DFlash2 &&
                              options.speculative.draft_tokens == k &&
                              options.speculative.proposal_head == ninfer::ProposalHead::Optimized,
                          "serve options did not preserve DFlash2 configuration");
    }

    const ServeOptions dflash_vision = parse(
        {"ninfer-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens", "15", "--vision"});
    failures +=
        check(dflash_vision.enable_vision &&
                  dflash_vision.speculative.backend == ninfer::SpeculativeBackend::DFlash2 &&
                  dflash_vision.speculative.draft_tokens == 15,
              "serve options did not preserve combined DFlash2 and Vision features");

    bool implicit_backend_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--draft-tokens", "3"});
    } catch (const std::invalid_argument&) { implicit_backend_rejected = true; }
    failures += check(implicit_backend_rejected, "--draft-tokens selected a backend implicitly");

    // --prompt-lookup: off unless given, MTP only.
    const ServeOptions lookup_off =
        parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3"});
    const ServeOptions lookup_on = parse({"ninfer-serve", "model.ninfer", "--spec", "mtp",
                                          "--draft-tokens", "3", "--prompt-lookup"});
    failures +=
        check(!lookup_off.speculative.prompt_lookup && lookup_on.speculative.prompt_lookup &&
                  lookup_on.speculative.draft_tokens == 3,
              "--prompt-lookup was not parsed");
    for (const std::vector<std::string>& args :
         {std::vector<std::string>{"ninfer-serve", "model.ninfer", "--prompt-lookup"},
          std::vector<std::string>{"ninfer-serve", "model.ninfer", "--spec", "dflash2",
                                   "--draft-tokens", "4", "--lm-head-draft", "--prompt-lookup"}}) {
        bool rejected = false;
        try {
            (void)parse(args);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--prompt-lookup without --spec mtp was accepted");
    }

    // --adaptive-draft: MTP 1..7, DFlash2 and auto 1..15, never below --draft-tokens, no other
    // backend.
    const ServeOptions adaptive_dflash =
        parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens", "7",
               "--lm-head-draft", "--adaptive-draft", "15"});
    failures += check(adaptive_dflash.speculative.adaptive_drafts == 15 &&
                          adaptive_dflash.speculative.draft_tokens == 7,
                      "--adaptive-draft with --spec dflash2 was not parsed");
    const ServeOptions adaptive_auto = parse({"ninfer-serve", "model.ninfer", "--spec", "auto",
                                              "--draft-tokens", "7", "--adaptive-draft", "15"});
    failures += check(adaptive_auto.speculative.backend == ninfer::SpeculativeBackend::Auto &&
                          adaptive_auto.speculative.adaptive_drafts == 15 &&
                          adaptive_auto.speculative.draft_tokens == 7,
                      "--adaptive-draft with --spec auto was not parsed");
    for (const std::vector<std::string>& args :
         {std::vector<std::string>{"ninfer-serve", "model.ninfer", "--adaptive-draft", "4"},
          std::vector<std::string>{"ninfer-serve", "model.ninfer", "--spec", "dflash2",
                                   "--draft-tokens", "7", "--adaptive-draft", "16"},
          std::vector<std::string>{"ninfer-serve", "model.ninfer", "--spec", "dflash2",
                                   "--draft-tokens", "7", "--adaptive-draft", "5"},
          std::vector<std::string>{"ninfer-serve", "model.ninfer", "--spec", "auto",
                                   "--draft-tokens", "7", "--adaptive-draft", "16"},
          std::vector<std::string>{"ninfer-serve", "model.ninfer", "--spec", "auto",
                                   "--draft-tokens", "7", "--adaptive-draft", "3"},
          std::vector<std::string>{"ninfer-serve", "model.ninfer", "--spec", "mtp",
                                   "--draft-tokens", "3", "--adaptive-draft", "8"}}) {
        bool rejected = false;
        try {
            (void)parse(args);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "an out-of-domain --adaptive-draft was accepted");
    }

    // --round-columns: MTP only, 1..64.
    const ServeOptions round_columns = parse({"ninfer-serve", "model.ninfer", "--spec", "mtp",
                                              "--draft-tokens", "3", "--round-columns", "8"});
    failures += check(round_columns.speculative.round_columns == 8,
                      "--round-columns with --spec mtp was not parsed");
    for (const std::vector<std::string>& args :
         {std::vector<std::string>{"ninfer-serve", "model.ninfer", "--round-columns", "8"},
          std::vector<std::string>{"ninfer-serve", "model.ninfer", "--spec", "dflash2",
                                   "--draft-tokens", "7", "--round-columns", "8"},
          std::vector<std::string>{"ninfer-serve", "model.ninfer", "--spec", "mtp",
                                   "--draft-tokens", "3", "--round-columns", "65"}}) {
        bool rejected = false;
        try {
            (void)parse(args);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "an out-of-domain --round-columns was accepted");
    }

    const ServeOptions configured = parse({"ninfer-serve",
                                           "model.ninfer",
                                           "--no-prefix-reuse",
                                           "--vision",
                                           "--max-concurrency",
                                           "4",
                                           "--max-pending-requests",
                                           "12",
                                           "--pending-timeout-ms",
                                           "2500",
                                           "--max-context",
                                           "4096",
                                           "--kv-capacity",
                                           "8192",
                                           "--log-stats-interval-ms",
                                           "0",
                                           "--preserve-thinking",
                                           "--media-cache-mib",
                                           "256",
                                           "--media-live-mib",
                                           "512",
                                           "--media-preprocess-threads",
                                           "6"});
    failures += check(!configured.allow_prefix_reuse,
                      "--no-prefix-reuse did not disable server prefix reuse");
    failures += check(configured.context_cache.host_state_slots == 0 &&
                          configured.context_cache.host_kv_capacity_bytes == 0,
                      "root-only server mode retained default Host capacities");
    failures += check(configured.enable_vision, "--vision did not enable Vision");
    failures += check(configured.preserve_thinking == true,
                      "--preserve-thinking did not reach serving options");
    failures +=
        check(configured.max_concurrency == 4, "--max-concurrency did not reach serving options");
    failures += check(configured.max_context == 4096 &&
                          configured.kv_capacity.mode == ninfer::KvCapacityMode::Explicit &&
                          configured.kv_capacity.explicit_tokens == 8192,
                      "context and KV capacity options were not kept distinct");
    failures += check(configured.max_pending_requests == 12,
                      "--max-pending-requests did not reach serving options");
    failures += check(configured.pending_timeout_ms == 2500,
                      "--pending-timeout-ms did not reach serving options");
    failures += check(configured.log_stats_interval_ms == 0,
                      "--log-stats-interval-ms did not disable periodic reporting");
    failures += check(configured.media_cache_bytes == (256ULL << 20) &&
                          configured.media_live_bytes == (512ULL << 20) &&
                          configured.media_preprocess_threads == 6,
                      "media preparation limits did not reach serving options");

    const ServeOptions logging = parse({"ninfer-serve", "model.ninfer", "--log-level", "debug"});
    failures += check(logging.log_level == ninfer::product::LogLevel::Debug,
                      "log level did not reach serving options");

    const ServeOptions context_cache =
        parse({"ninfer-serve", "model.ninfer", "--device-state-slots", "3", "--host-state-slots",
               "5", "--host-kv-mib", "64", "--max-private-continuations", "9",
               "--max-shared-prefixes", "4", "--max-long-anchors-per-continuation", "2"});
    failures += check(context_cache.context_cache.enabled &&
                          context_cache.context_cache.device_state_slots == 3 &&
                          context_cache.context_cache.host_state_slots == 5 &&
                          context_cache.context_cache.host_kv_capacity_bytes == (64ULL << 20) &&
                          context_cache.context_cache.max_private_continuations == 9 &&
                          context_cache.context_cache.max_shared_prefixes == 4 &&
                          context_cache.context_cache.max_long_anchors_per_continuation == 2,
                      "context-cache capacities did not reach serving options");
    bool disabled_cache_capacity_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--no-prefix-reuse", "--host-kv-mib", "64"});
    } catch (const std::invalid_argument&) { disabled_cache_capacity_rejected = true; }
    failures += check(disabled_cache_capacity_rejected,
                      "root-only server mode accepted context-cache capacity options");

    const ServeOptions auto_headroom = parse(
        {"ninfer-serve", "model.ninfer", "--kv-capacity", "auto", "--vram-headroom-mib", "2048"});
    failures += check(auto_headroom.kv_capacity.mode == ninfer::KvCapacityMode::Automatic &&
                          auto_headroom.kv_capacity.automatic_headroom_bytes == (2048ULL << 20),
                      "automatic KV capacity must accept --vram-headroom-mib");
    bool headroom_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--vram-headroom-mib", "2048"});
    } catch (const std::invalid_argument&) { headroom_rejected = true; }
    failures +=
        check(headroom_rejected, "--vram-headroom-mib without --kv-capacity auto was accepted");
    const ServeOptions response_store =
        parse({"ninfer-serve", "model.ninfer", "--response-store-max-records", "42",
               "--response-store-max-mib", "8"});
    failures += check(response_store.response_store_max_records == 42 &&
                          response_store.response_store_max_bytes == (8ULL << 20),
                      "Responses store limits did not reach serving options");

    const ServeOptions sampling =
        parse({"ninfer-serve", "model.ninfer", "--temperature", "0", "--top-p", "0.9", "--top-k",
               "20", "--min-p", "0.1", "--presence-penalty", "1.25", "--frequency-penalty", "-0.5",
               "--seed", "0"});
    failures += check(sampling.sampling_overrides.temperature == 0.0F &&
                          sampling.sampling_overrides.top_p == 0.9F &&
                          sampling.sampling_overrides.top_k == 20 &&
                          sampling.sampling_overrides.min_p == 0.1F &&
                          sampling.sampling_overrides.presence_penalty == 1.25F &&
                          sampling.sampling_overrides.frequency_penalty == -0.5F &&
                          sampling.sampling_overrides.seed == 0,
                      "server sampling flags did not preserve explicit values and zeros");
    // --top-k is bounded by the loaded model's cap, checked at start through its sampling
    // contract (validate_server_sampling): over 20 a Qwen model refuses, Muse Glimmer takes 64.
    const ServeOptions wide_top_k = parse({"ninfer-serve", "model.ninfer", "--top-k", "64"});
    failures += check(wide_top_k.sampling_overrides.top_k == 64, "--top-k 64 was not parsed");
    bool oversized_top_k_rejected = false;
    try {
        validate_server_sampling(ninfer::ModelSamplingDefaults{}, wide_top_k.sampling_overrides);
    } catch (const std::invalid_argument& error) {
        oversized_top_k_rejected =
            std::string(error.what()) == "server sampling options: top_k must be in [0,20]";
    }
    failures += check(oversized_top_k_rejected,
                      "server start accepted --top-k beyond the model's top-20 cap");
    ninfer::ModelSamplingDefaults wide_model;
    wide_model.top_k_cap = 64;
    bool wide_accepted   = true;
    try {
        validate_server_sampling(wide_model, wide_top_k.sampling_overrides);
    } catch (const std::invalid_argument&) { wide_accepted = false; }
    failures += check(wide_accepted, "server start refused --top-k 64 under a 64-candidate cap");

    // --mask-scripts: off by default, every group by name, the non-latin preset, refusals.
    {
        using ninfer::MaskedScript;
        failures += check(parse({"ninfer-serve", "model.ninfer"}).masked_scripts.empty(),
                          "scripts are masked by default");
        failures += check(parse({"ninfer-serve", "model.ninfer", "--mask-scripts", "none"})
                              .masked_scripts.empty(),
                          "--mask-scripts none masked a script");
        failures +=
            check(parse({"ninfer-serve", "model.ninfer", "--mask-scripts", "cjk"}).masked_scripts ==
                      std::vector{MaskedScript::Cjk},
                  "--mask-scripts cjk did not mask exactly the CJK group");
        const std::vector all{MaskedScript::Cjk,    MaskedScript::Cyrillic, MaskedScript::Armenian,
                              MaskedScript::Hebrew, MaskedScript::Arabic,   MaskedScript::Indic,
                              MaskedScript::ThaiLao};
        failures += check(
            parse({"ninfer-serve", "model.ninfer", "--mask-scripts", "non-latin"}).masked_scripts ==
                all,
            "--mask-scripts non-latin is not every group");
        failures +=
            check(parse({"ninfer-serve", "model.ninfer", "--mask-scripts",
                         "thai-lao,cjk,cyrillic,armenian,hebrew,arabic,indic"})
                          .masked_scripts ==
                      std::vector{MaskedScript::ThaiLao, MaskedScript::Cjk, MaskedScript::Cyrillic,
                                  MaskedScript::Armenian, MaskedScript::Hebrew,
                                  MaskedScript::Arabic, MaskedScript::Indic},
                  "--mask-scripts did not keep a list of groups");
        failures +=
            check(to_engine_options(
                      parse({"ninfer-serve", "model.ninfer", "--mask-scripts", "cjk,arabic"}))
                          .masked_scripts == std::vector{MaskedScript::Cjk, MaskedScript::Arabic},
                  "--mask-scripts did not reach the Engine options");
        for (const char* bad : {"", "greek", "latin", "cjk,", ",cjk", "cjk,cjk", "CJK",
                                "cjk, arabic", "none,cjk", "non-latin,cjk"}) {
            bool rejected = false;
            try {
                (void)parse({"ninfer-serve", "model.ninfer", "--mask-scripts", bad});
            } catch (const std::invalid_argument&) { rejected = true; }
            if (!rejected) {
                std::cerr << "--mask-scripts accepted '" << bad << "'\n";
                ++failures;
            }
        }
    }

    GenerationRequest request;
    request.max_tokens   = 1;
    const auto semantics = resolve_prompt_semantics(
        request, defaults, ninfer::models::qwen3_5::kQwen3_5ReasoningEfforts);
    failures += check(!semantics.reasoning_effort && !semantics.enable_thinking &&
                          !semantics.reasoning_effort,
                      "omitted reasoning effort did not resolve to the template default");
    failures +=
        check(to_request_options(request, defaults, semantics, true).execution.allow_prefix_reuse,
              "resolved read-write cache policy did not reach Engine options");
    failures +=
        check(!to_request_options(request, defaults, semantics, false).execution.allow_prefix_reuse,
              "resolved disabled cache policy inherited external enablement");
    const ninfer::RequestOptions inherited_sampling =
        to_request_options(request, sampling, semantics, sampling.allow_prefix_reuse);
    failures += check(inherited_sampling.execution.sampling.temperature == 0.0F &&
                          inherited_sampling.execution.sampling.top_p == 0.9F &&
                          inherited_sampling.execution.sampling.seed == 0,
                      "server sampling overrides did not reach Engine options");
    request.sampling.temperature = 1.1;
    failures += check(to_request_options(request, sampling, semantics, sampling.allow_prefix_reuse)
                              .execution.sampling.temperature == 1.1F,
                      "request sampling override did not win over the server override");
    failures += check(
        to_request_options(request, thinking_budget, semantics, thinking_budget.allow_prefix_reuse)
                .execution.thinking.budget == 37,
        "thinking-enabled request did not inherit the server budget");
    request.enable_thinking = false;
    const auto non_thinking = resolve_prompt_semantics(
        request, thinking_budget, ninfer::models::qwen3_5::kQwen3_5ReasoningEfforts);
    failures += check(!non_thinking.reasoning_effort,
                      "disabled thinking retained an effective reasoning effort");
    failures += check(!to_request_options(request, thinking_budget, non_thinking,
                                          thinking_budget.allow_prefix_reuse)
                           .execution.thinking.budget,
                      "non-thinking request inherited the server thinking budget");
    request.enable_thinking.reset();
    request.reasoning_effort   = RequestedReasoningEffort::Low;
    const auto explicit_effort = resolve_prompt_semantics(
        request, defaults, ninfer::models::qwen3_5::kQwen3_5ReasoningEfforts);
    failures += check(explicit_effort.reasoning_effort == ninfer::ReasoningEffort::Low &&
                          explicit_effort.enable_thinking == true,
                      "explicit reasoning effort did not remain the effective effort");
    auto resolves_to = [&](RequestedReasoningEffort requested, ninfer::ReasoningEffort resolved) {
        request.reasoning_effort = requested;
        const auto folded        = resolve_prompt_semantics(
            request, defaults, ninfer::models::qwen3_5::kQwen3_5ReasoningEfforts);
        return folded.reasoning_effort == resolved && folded.enable_thinking == true;
    };
    failures +=
        check(resolves_to(RequestedReasoningEffort::High, ninfer::ReasoningEffort::XHigh) &&
                  resolves_to(RequestedReasoningEffort::Max, ninfer::ReasoningEffort::XHigh) &&
                  resolves_to(RequestedReasoningEffort::Adaptive, ninfer::ReasoningEffort::XHigh),
              "high, max and adaptive did not fold onto the template's xhigh tier");
    failures += check(resolves_to(RequestedReasoningEffort::Minimal, ninfer::ReasoningEffort::Low),
                      "minimal did not fold onto the template's low tier");
    failures +=
        check(resolves_to(RequestedReasoningEffort::XHigh, ninfer::ReasoningEffort::XHigh) &&
                  resolves_to(RequestedReasoningEffort::Medium, ninfer::ReasoningEffort::Medium),
              "template-native efforts did not pass through unchanged");
    request.reasoning_effort.reset();
    request.chat_template_kwargs_json = R"({"reasoning_effort":"high"})";
    failures += check(resolve_prompt_semantics(request, defaults,
                                               ninfer::models::qwen3_5::kQwen3_5ReasoningEfforts)
                              .reasoning_effort == ninfer::ReasoningEffort::XHigh,
                      "nested reasoning_effort alias did not fold onto the template's xhigh tier");
    request.chat_template_kwargs_json.clear();

    // Qwen takes names only; Inkling 2 gets every name as is and a number in [0, 0.99].
    constexpr const auto& qwen    = ninfer::models::qwen3_5::kQwen3_5ReasoningEfforts;
    constexpr const auto& qwen4   = ninfer::models::qwen3_5::kQwen4ReasoningEfforts;
    constexpr const auto& inkling = ninfer::models::inkling2::kReasoningEfforts;
    // Qwen4: the template's low, high, xhigh and off; the other names fold upward, off is none.
    bool qwen4_folds = true;
    for (const auto [requested, resolved] :
         {std::pair{RequestedReasoningEffort::None, ninfer::ReasoningEffort::None},
          std::pair{RequestedReasoningEffort::Off, ninfer::ReasoningEffort::None},
          std::pair{RequestedReasoningEffort::Minimal, ninfer::ReasoningEffort::Low},
          std::pair{RequestedReasoningEffort::Low, ninfer::ReasoningEffort::Low},
          std::pair{RequestedReasoningEffort::Medium, ninfer::ReasoningEffort::High},
          std::pair{RequestedReasoningEffort::High, ninfer::ReasoningEffort::High},
          std::pair{RequestedReasoningEffort::Adaptive, ninfer::ReasoningEffort::High},
          std::pair{RequestedReasoningEffort::XHigh, ninfer::ReasoningEffort::XHigh},
          std::pair{RequestedReasoningEffort::Max, ninfer::ReasoningEffort::XHigh}}) {
        request.reasoning_effort = requested;
        const auto folded        = resolve_prompt_semantics(request, defaults, qwen4);
        const bool thinking      = requested != RequestedReasoningEffort::None &&
                              requested != RequestedReasoningEffort::Off;
        qwen4_folds = qwen4_folds && folded.reasoning_effort == resolved &&
                      folded.enable_thinking == thinking;
    }
    failures += check(qwen4_folds, "Qwen4 did not fold the efforts onto its template's tiers");
    // Mistral 5: the template's low, high and max; adaptive leaves it to the template's default.
    bool mistral_folds = true;
    for (const auto [requested, resolved] :
         {std::pair{RequestedReasoningEffort::None, std::optional(ninfer::ReasoningEffort::Low)},
          std::pair{RequestedReasoningEffort::Minimal, std::optional(ninfer::ReasoningEffort::Low)},
          std::pair{RequestedReasoningEffort::Low, std::optional(ninfer::ReasoningEffort::Low)},
          std::pair{RequestedReasoningEffort::Medium, std::optional(ninfer::ReasoningEffort::High)},
          std::pair{RequestedReasoningEffort::High, std::optional(ninfer::ReasoningEffort::High)},
          std::pair{RequestedReasoningEffort::XHigh, std::optional(ninfer::ReasoningEffort::Max)},
          std::pair{RequestedReasoningEffort::Max, std::optional(ninfer::ReasoningEffort::Max)},
          std::pair{RequestedReasoningEffort::Adaptive,
                    std::optional<ninfer::ReasoningEffort>()}}) {
        request.reasoning_effort = requested;
        mistral_folds =
            mistral_folds &&
            resolve_prompt_semantics(request, defaults, ninfer::models::mistral5::kReasoningEfforts)
                    .reasoning_effort == resolved;
    }
    failures +=
        check(mistral_folds, "Mistral 5 did not fold the efforts onto its template's tiers");
    request.reasoning_effort.reset();
    request.chat_template_kwargs_json = R"({"reasoning_effort":"off"})";
    bool off_is_none                  = true;
    for (const auto* efforts : {&qwen, &qwen4, &inkling}) {
        const auto off = resolve_prompt_semantics(request, defaults, *efforts);
        off_is_none    = off_is_none && off.reasoning_effort == ninfer::ReasoningEffort::None &&
                      off.enable_thinking == false;
    }
    failures += check(off_is_none, "off is not none for every family");
    request.chat_template_kwargs_json.clear();
    request.reasoning_effort = RequestedReasoningEffort::Off;
    request.enable_thinking  = true;
    failures += check(resolution_error(request, defaults, qwen4) == "conflicting_template_option",
                      "Qwen4 accepted off with thinking enabled");
    request.enable_thinking.reset();
    request.reasoning_effort.reset();
    request.reasoning_effort.reset();
    request.reasoning_effort_level = 0.5;
    failures += check(resolution_error(request, defaults, qwen) == "invalid_template_option",
                      "Qwen accepted a numeric reasoning effort");
    request.reasoning_effort_level.reset();
    request.chat_template_kwargs_json = R"({"reasoning_effort":0.5})";
    failures += check(resolution_error(request, defaults, qwen) == "invalid_template_option",
                      "Qwen accepted a numeric reasoning effort in chat_template_kwargs");
    request.chat_template_kwargs_json.clear();
    auto inkling_effort = [&](RequestedReasoningEffort requested) {
        request.reasoning_effort = requested;
        return resolve_prompt_semantics(request, defaults, inkling);
    };
    bool names_pass = true;
    for (const auto [requested, resolved] :
         {std::pair{RequestedReasoningEffort::None, ninfer::ReasoningEffort::None},
          std::pair{RequestedReasoningEffort::Minimal, ninfer::ReasoningEffort::Minimal},
          std::pair{RequestedReasoningEffort::Low, ninfer::ReasoningEffort::Low},
          std::pair{RequestedReasoningEffort::Medium, ninfer::ReasoningEffort::Medium},
          std::pair{RequestedReasoningEffort::High, ninfer::ReasoningEffort::High},
          std::pair{RequestedReasoningEffort::XHigh, ninfer::ReasoningEffort::XHigh},
          std::pair{RequestedReasoningEffort::Max, ninfer::ReasoningEffort::Max}}) {
        const auto semantics = inkling_effort(requested);
        names_pass           = names_pass && semantics.reasoning_effort == resolved &&
                     semantics.enable_thinking == (requested != RequestedReasoningEffort::None) &&
                     !semantics.reasoning_effort_level;
    }
    failures += check(names_pass, "Inkling 2 did not get the effort name as is");
    const auto adaptive = inkling_effort(RequestedReasoningEffort::Adaptive);
    failures += check(!adaptive.reasoning_effort && adaptive.enable_thinking == true,
                      "Inkling 2 adaptive is not thinking at the template's default effort");
    request.reasoning_effort.reset();
    request.chat_template_kwargs_json = R"({"reasoning_effort":"high"})";
    failures += check(resolve_prompt_semantics(request, defaults, inkling).reasoning_effort ==
                          ninfer::ReasoningEffort::High,
                      "Inkling 2 high in chat_template_kwargs did not stay high");
    request.chat_template_kwargs_json.clear();
    request.reasoning_effort_level = 0.7;
    const auto level               = resolve_prompt_semantics(request, defaults, inkling);
    failures +=
        check(level.reasoning_effort_level == 0.7 && !level.reasoning_effort &&
                  level.enable_thinking == true &&
                  RequestJson::parse(level.chat_template_kwargs_json).at("reasoning_effort") == 0.7,
              "Inkling 2 numeric effort did not reach the template");
    request.reasoning_effort_level = 0.0;
    failures += check(resolve_prompt_semantics(request, defaults, inkling).enable_thinking == false,
                      "Inkling 2 effort 0 is not thinking off");
    bool out_of_range = true;
    for (const double rejected : {-0.01, 1.0, 0.991}) {
        request.reasoning_effort_level = rejected;
        out_of_range                   = out_of_range &&
                       resolution_error(request, defaults, inkling) == "invalid_template_option";
    }
    failures += check(out_of_range, "Inkling 2 accepted a numeric effort outside [0, 0.99]");
    request.reasoning_effort_level    = 0.7;
    request.chat_template_kwargs_json = R"({"reasoning_effort":"medium"})";
    failures += check(resolution_error(request, defaults, inkling) == "conflicting_template_option",
                      "a numeric effort and an effort name together were accepted");
    request.chat_template_kwargs_json = R"({"reasoning_effort":0.7})";
    failures +=
        check(resolve_prompt_semantics(request, defaults, inkling).reasoning_effort_level == 0.7,
              "the same numeric effort twice was rejected");
    request.chat_template_kwargs_json = R"({"reasoning_effort":0.2})";
    failures += check(resolution_error(request, defaults, inkling) == "conflicting_template_option",
                      "two different numeric efforts were accepted");
    request.chat_template_kwargs_json = R"({"reasoning_effort":true})";
    request.reasoning_effort_level.reset();
    failures += check(resolution_error(request, defaults, inkling) == "invalid_template_option",
                      "a boolean reasoning_effort was accepted");
    request.chat_template_kwargs_json.clear();
    request.enable_thinking        = false;
    request.reasoning_effort_level = 0.5;
    failures += check(resolution_error(request, defaults, inkling) == "conflicting_template_option",
                      "thinking off with a nonzero numeric effort was accepted");
    request.enable_thinking.reset();
    request.reasoning_effort_level.reset();

    // --default-reasoning-effort: a name or a number, for a thinking request that names none.
    const ServeOptions default_high =
        parse({"ninfer-serve", "model.ninfer", "--default-reasoning-effort", "high"});
    const ServeOptions default_level =
        parse({"ninfer-serve", "model.ninfer", "--default-reasoning-effort", "0.7"});
    failures += check(default_high.default_reasoning_effort == RequestedReasoningEffort::High &&
                          !default_high.default_reasoning_effort_level &&
                          default_level.default_reasoning_effort_level == 0.7 &&
                          !default_level.default_reasoning_effort,
                      "--default-reasoning-effort did not keep its name or number");
    bool default_rejected = true;
    for (const char* value :
         {"none", "off", "adaptive", "0", "0.0", "ultra", "1.0", "-0.1", "0.7x", ""}) {
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--default-reasoning-effort", value});
            default_rejected = false;
        } catch (const std::invalid_argument&) {}
    }
    failures += check(default_rejected, "--default-reasoning-effort accepted an invalid value");
    const auto qwen_default = resolve_prompt_semantics(request, default_high, qwen);
    failures += check(qwen_default.reasoning_effort == ninfer::ReasoningEffort::XHigh &&
                          !qwen_default.enable_thinking,
                      "Qwen did not fold the server's effort, or the default turned thinking on");
    request.reasoning_effort = RequestedReasoningEffort::Low;
    failures += check(resolve_prompt_semantics(request, default_high, qwen).reasoning_effort ==
                          ninfer::ReasoningEffort::Low,
                      "the server's effort won over the request's");
    request.reasoning_effort.reset();
    request.enable_thinking = false;
    failures += check(!resolve_prompt_semantics(request, default_high, qwen).reasoning_effort,
                      "the server's effort applied to a request with thinking off");
    request.enable_thinking.reset();
    ServeOptions no_thinking_high    = default_high;
    no_thinking_high.enable_thinking = false;
    failures += check(!resolve_prompt_semantics(request, no_thinking_high, qwen).reasoning_effort,
                      "the server's effort applied with --no-thinking");
    failures += check(resolve_prompt_semantics(request, default_high, inkling).reasoning_effort ==
                          ninfer::ReasoningEffort::High,
                      "Inkling 2 did not get the server's effort name as is");
    const auto inkling_level = resolve_prompt_semantics(request, default_level, inkling);
    failures += check(
        inkling_level.reasoning_effort_level == 0.7 && !inkling_level.reasoning_effort &&
            !inkling_level.enable_thinking &&
            RequestJson::parse(inkling_level.chat_template_kwargs_json).at("reasoning_effort") ==
                0.7,
        "Inkling 2 did not get the server's numeric effort");
    // The template reads the number from this text (test_frontend.cpp renders the same kwargs).
    failures += check(inkling_level.chat_template_kwargs_json.find(R"("reasoning_effort":0.7)") !=
                          std::string::npos,
                      "the server's numeric effort is not written as 0.7");
    request.reasoning_effort = RequestedReasoningEffort::Adaptive;
    failures += check(
        resolve_prompt_semantics(request, default_level, inkling).reasoning_effort_level == 0.7,
        "Inkling 2 adaptive did not take the server's effort");
    request.reasoning_effort = RequestedReasoningEffort::Medium;
    failures +=
        check(resolve_prompt_semantics(request, default_level, inkling).reasoning_effort ==
                      ninfer::ReasoningEffort::Medium &&
                  !resolve_prompt_semantics(request, default_level, inkling).reasoning_effort_level,
              "the server's numeric effort won over the request's name");
    request.reasoning_effort.reset();
    failures += check(serve_usage_text("ninfer-serve").find("--default-reasoning-effort") !=
                          std::string::npos,
                      "--default-reasoning-effort is missing from the usage text");

    failures += check(
        parse_requested_reasoning_effort("adaptive") == RequestedReasoningEffort::Adaptive &&
            requested_reasoning_effort_name(RequestedReasoningEffort::Adaptive) == "adaptive" &&
            parse_requested_reasoning_effort("off") == RequestedReasoningEffort::Off &&
            requested_reasoning_effort_name(RequestedReasoningEffort::Off) == "off" &&
            !parse_requested_reasoning_effort("ultra"),
        "adaptive or off is not a wire effort value, or an unknown effort was accepted");
    failures += check(resolve_prompt_semantics(request, configured,
                                               ninfer::models::qwen3_5::kQwen3_5ReasoningEfforts)
                              .preserve_thinking == true,
                      "server preserve-thinking default was not resolved");
    request.preserve_thinking = false;
    failures += check(resolve_prompt_semantics(request, configured,
                                               ninfer::models::qwen3_5::kQwen3_5ReasoningEfforts)
                              .preserve_thinking == false,
                      "request preserve-thinking override did not win");

    failures +=
        check(serve_usage_text("ninfer-serve").find("--no-prefix-reuse") != std::string::npos,
              "serve help omits --no-prefix-reuse");
    failures += check(!defaults.turn_anchors.has_value(),
                      "turn anchors are not left to the model by default");
    failures +=
        check(resolve_turn_anchors(std::nullopt, 0U, 1) == 0 &&
                  resolve_turn_anchors(std::nullopt, 1U, 1) == 1 &&
                  resolve_turn_anchors(std::nullopt, 1U, 2) == 0 &&
                  resolve_turn_anchors(std::nullopt, 0U, 2) == 0 &&
                  resolve_turn_anchors(1U, 1U, 2) == 1 && resolve_turn_anchors(2U, 0U, 1) == 2 &&
                  resolve_turn_anchors(0U, 1U, 1) == 0,
              "turn anchors: the model default at tp 1, 0 at tp 2, the flag over both");
    failures +=
        check(parse({"ninfer-serve", "model.ninfer", "--turn-anchors", "0"}).turn_anchors == 0 &&
                  parse({"ninfer-serve", "model.ninfer", "--turn-anchors", "3"}).turn_anchors == 3,
              "--turn-anchors did not reach serving options");
    failures += check(serve_usage_text("ninfer-serve").find("--turn-anchors") != std::string::npos,
                      "serve help omits --turn-anchors");
    {
        // Each anchor option's default sits under its own name.
        const std::string usage   = serve_usage_text("ninfer-serve");
        const std::size_t limit   = usage.find("  --max-long-anchors-per-continuation <N>\n");
        const std::size_t anchors = usage.find("  --turn-anchors <N>\n");
        const std::size_t next    = usage.find("  --no-endpoint-reuse\n");
        failures += check(limit < anchors && anchors < next &&
                              usage.find("    default: 2\n", limit) < anchors &&
                              usage.find("    default: 0 at tp 2", anchors) < next,
                          "serve help does not give each anchor option its own default");
    }
    {
        const auto off = parse({"ninfer-serve", "model.ninfer", "--no-endpoint-reuse"});
        failures +=
            check(defaults.context_cache.resume_session_endpoints &&
                      !off.context_cache.resume_session_endpoints && off.context_cache.enabled,
                  "--no-endpoint-reuse: endpoints resumed by default, not with the "
                  "flag, cache kept on");
    }
    failures +=
        check(serve_usage_text("ninfer-serve").find("--no-endpoint-reuse") != std::string::npos,
              "serve help omits --no-endpoint-reuse");
    // Qwen4Exp product options.
    failures += check(!defaults.elastic_kv.enabled && !defaults.miss_split.has_value(),
                      "elastic KV or miss split on by default");
    {
        const auto e = parse({"ninfer-serve", "model.ninfer", "--elastic", "--kv-grow", "4096",
                              "--kv-budget-gib", "2.5", "--miss-split", "auto"});
        failures += check(
            e.elastic_kv.enabled && e.elastic_kv.grow_tokens == 4096 &&
                e.elastic_kv.kv_budget_bytes == static_cast<std::size_t>(2.5 * 1073741824.0) &&
                e.miss_split == ninfer::MissSplitMode::Auto,
            "--elastic/--kv-grow/--kv-budget-gib/--miss-split did not reach serving options");
        failures +=
            check(parse({"ninfer-serve", "model.ninfer", "--miss-split", "off"}).miss_split ==
                      ninfer::MissSplitMode::Off,
                  "--miss-split off did not reach serving options");
        {
            const auto c = parse({"ninfer-serve", "model.ninfer", "--miss-split", "calibrate"});
            failures += check(c.miss_split == ninfer::MissSplitMode::Auto &&
                                  c.miss_split_calibrate && !e.miss_split_calibrate,
                              "--miss-split calibrate did not reach serving options");
        }
        int rejected = 0;
        for (const auto& bad : {std::vector<std::string>{"--miss-split", "0.3"},
                                std::vector<std::string>{"--kv-grow", "0"},
                                std::vector<std::string>{"--kv-budget-gib", "0"},
                                std::vector<std::string>{"--kv-budget-gib", "x"}}) {
            std::vector<std::string> args{"ninfer-serve", "model.ninfer"};
            args.insert(args.end(), bad.begin(), bad.end());
            try {
                (void)parse(args);
            } catch (const std::invalid_argument&) { ++rejected; }
        }
        failures += check(rejected == 4, "invalid Qwen4Exp product options were accepted");
        failures +=
            check(!e.kv_ram_active &&
                      parse({"ninfer-serve", "model.ninfer", "--kv-ram-active"}).kv_ram_active,
                  "--kv-ram-active did not reach serving options");
        failures += check(
            serve_usage_text("ninfer-serve").find("--elastic") != std::string::npos &&
                serve_usage_text("ninfer-serve").find("--miss-split") != std::string::npos &&
                serve_usage_text("ninfer-serve").find("--stream-min-tokens") != std::string::npos &&
                serve_usage_text("ninfer-serve").find("--kv-ram-active") != std::string::npos,
            "serve help omits the Qwen4Exp product options");
    }
    // Hardware knobs (each also set by its NINFER_* variable when the flag is absent).
    {
        failures += check(defaults.expert_cpus.empty() && !defaults.expert_exclusive_layers &&
                              defaults.expert_host_layers == 0 && !defaults.gguf_hybrid_cost &&
                              !defaults.expert_half_life && defaults.kv_ram_region_tokens == 0 &&
                              defaults.kv_ram_cache_blocks == 0,
                          "a hardware knob is set by default");
        const auto h = parse({"ninfer-serve", "model.ninfer", "--expert-cpus", "0-3,8",
                              "--expert-exclusive-layers", "20", "--expert-host-layers", "5",
                              "--gguf-hybrid-cost", "30,2.5,80", "--kv-ram-region-tokens", "131072",
                              "--kv-ram-cache-blocks", "8192"});
        failures += check(h.expert_cpus == std::vector<int>{0, 1, 2, 3, 8},
                          "--expert-cpus did not reach serving options");
        failures += check(h.expert_exclusive_layers == 20U,
                          "--expert-exclusive-layers did not reach serving options");
        failures +=
            check(h.expert_host_layers == 5U, "--expert-host-layers did not reach serving options");
        failures += check(h.gguf_hybrid_cost && (*h.gguf_hybrid_cost)[0] == 30.0 &&
                              (*h.gguf_hybrid_cost)[1] == 2.5 && (*h.gguf_hybrid_cost)[2] == 80.0,
                          "--gguf-hybrid-cost did not reach serving options");
        failures += check(h.kv_ram_region_tokens == 131072U && h.kv_ram_cache_blocks == 8192U,
                          "--kv-ram-region-tokens/--kv-ram-cache-blocks did not reach serving "
                          "options");
        failures += check(parse({"ninfer-serve", "model.ninfer", "--expert-exclusive-layers", "0"})
                                  .expert_exclusive_layers == 0U,
                          "--expert-exclusive-layers 0 is not an explicit off");
        failures += check(
            parse({"ninfer-serve", "model.ninfer", "--expert-half-life", "256"}).expert_half_life ==
                256.0F,
            "--expert-half-life did not reach serving options");
        int rejected = 0;
        for (const auto& bad : {std::vector<std::string>{"--expert-cpus", "1-"},
                                std::vector<std::string>{"--expert-cpus", "x"},
                                std::vector<std::string>{"--expert-exclusive-layers", "-1"},
                                std::vector<std::string>{"--expert-host-layers", "-1"},
                                std::vector<std::string>{"--gguf-hybrid-cost", "35,3.6"},
                                std::vector<std::string>{"--gguf-hybrid-cost", "35,3.6,0"},
                                std::vector<std::string>{"--gguf-hybrid-cost", "35,3.6,100,"},
                                std::vector<std::string>{"--kv-ram-region-tokens", "0"},
                                std::vector<std::string>{"--kv-ram-cache-blocks", "0"},
                                std::vector<std::string>{"--expert-half-life", "0"},
                                std::vector<std::string>{"--expert-half-life", "-128"},
                                std::vector<std::string>{"--expert-half-life", "inf"},
                                std::vector<std::string>{"--expert-half-life", "x"}}) {
            std::vector<std::string> args{"ninfer-serve", "model.ninfer"};
            args.insert(args.end(), bad.begin(), bad.end());
            try {
                (void)parse(args);
            } catch (const std::invalid_argument&) { ++rejected; }
        }
        failures += check(rejected == 13, "an invalid hardware knob was accepted");
    }
    // Lossy prefill switches: off unless asked (each also set by its NINFER_* variable).
    {
        failures +=
            check(defaults.lossy_prefill.q8_a8 == 0 && !defaults.lossy_prefill.attn_pv_f16acc &&
                      !defaults.lossy_prefill.tp_ar_payload_int8.has_value(),
                  "a lossy prefill switch is on by default");
        const auto l = parse({"ninfer-serve", "model.ninfer", "--q8-a8", "128", "--attn-pv-f16acc",
                              "--tp-ar-payload", "int8"});
        failures += check(l.lossy_prefill.q8_a8 == 128 && l.lossy_prefill.attn_pv_f16acc &&
                              l.lossy_prefill.tp_ar_payload_int8.has_value() &&
                              *l.lossy_prefill.tp_ar_payload_int8,
                          "the lossy prefill switches did not reach serving options");
        const auto fp16 = parse({"ninfer-serve", "model.ninfer", "--tp-ar-payload", "fp16"});
        failures += check(
            parse({"ninfer-serve", "model.ninfer", "--q8-a8", "32"}).lossy_prefill.q8_a8 == 32 &&
                fp16.lossy_prefill.tp_ar_payload_int8.has_value() &&
                !*fp16.lossy_prefill.tp_ar_payload_int8,
            "--q8-a8 32 / --tp-ar-payload fp16 misread");
        // The option reaches the Engine options with its tri-state preserved.
        {
            const auto default_sent = to_engine_options(defaults).lossy_prefill.tp_ar_payload_int8;
            const auto fp16_sent    = to_engine_options(fp16).lossy_prefill.tp_ar_payload_int8;
            const auto int8_sent    = to_engine_options(parse({"ninfer-serve", "model.ninfer",
                                                               "--tp-ar-payload", "int8"}))
                                       .lossy_prefill.tp_ar_payload_int8;
            failures += check(!default_sent.has_value() && fp16_sent.has_value() && !*fp16_sent &&
                                  int8_sent.has_value() && *int8_sent,
                              "to_engine_options lost the tp-ar-payload tri-state");
        }
        // An explicit fp16 wins over the environment without consulting it.
        ::setenv("NINFER_TP_AR_PAYLOAD", "int8", 1);
        const auto explicit_fp16_with_env =
            parse({"ninfer-serve", "model.ninfer", "--tp-ar-payload", "fp16"});
        failures += check(explicit_fp16_with_env.lossy_prefill.tp_ar_payload_int8.has_value() &&
                              !*explicit_fp16_with_env.lossy_prefill.tp_ar_payload_int8,
                          "--tp-ar-payload fp16 did not beat NINFER_TP_AR_PAYLOAD=int8");
        ::unsetenv("NINFER_TP_AR_PAYLOAD");
        // Strict resolver: explicit choices skip the reader; unset consults it exactly once.
        {
            using ninfer::models::qwen3_5::detail::resolve_tp_ar_payload;
            const auto fp16_sent = to_engine_options(fp16).lossy_prefill.tp_ar_payload_int8;
            const auto int8_sent = to_engine_options(parse({"ninfer-serve", "model.ninfer",
                                                            "--tp-ar-payload", "int8"}))
                                       .lossy_prefill.tp_ar_payload_int8;
            int reads              = 0;
            const auto int8_reader = [&reads] {
                ++reads;
                return static_cast<const char*>("int8");
            };
            failures += check(!resolve_tp_ar_payload(true, fp16_sent, int8_reader) && reads == 0,
                              "explicit fp16 consulted NINFER_TP_AR_PAYLOAD");
            failures += check(resolve_tp_ar_payload(true, int8_sent, int8_reader) && reads == 0,
                              "explicit int8 consulted NINFER_TP_AR_PAYLOAD");
            failures += check(!resolve_tp_ar_payload(true, std::nullopt,
                                                     [&] {
                                                         ++reads;
                                                         return static_cast<const char*>(nullptr);
                                                     }) &&
                                  reads == 1,
                              "absent NINFER_TP_AR_PAYLOAD did not resolve FP16 with one read");
            reads = 0;
            failures += check(resolve_tp_ar_payload(true, std::nullopt, int8_reader) && reads == 1,
                              "NINFER_TP_AR_PAYLOAD=int8 did not resolve INT8 with one read");
            bool exact_error = false;
            reads            = 0;
            try {
                (void)resolve_tp_ar_payload(true, std::nullopt, [&] {
                    ++reads;
                    return "";
                });
            } catch (const std::invalid_argument& error) {
                exact_error =
                    std::string(error.what()) == "NINFER_TP_AR_PAYLOAD must be fp16 or int8";
            }
            failures += check(exact_error && reads == 1,
                              "a consulted empty NINFER_TP_AR_PAYLOAD was not rejected");
            reads = 0;
            failures +=
                check(!resolve_tp_ar_payload(false, std::nullopt, int8_reader) && reads == 0,
                      "a non-Qwen4 payload resolution consulted NINFER_TP_AR_PAYLOAD");
        }
        int rejected = 0;
        for (const auto& bad :
             {std::vector<std::string>{"--q8-a8", "1"}, std::vector<std::string>{"--q8-a8", "0"},
              std::vector<std::string>{"--tp-ar-payload", "bf16"},
              std::vector<std::string>{"--tp-ar-payload", "FP16"},
              std::vector<std::string>{"--tp-ar-payload"}}) {
            std::vector<std::string> args{"ninfer-serve", "model.ninfer"};
            args.insert(args.end(), bad.begin(), bad.end());
            try {
                (void)parse(args);
            } catch (const std::invalid_argument&) { ++rejected; }
        }
        failures += check(rejected == 5, "an invalid lossy prefill switch was accepted");
        bool message_kept = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--tp-ar-payload", "bf16"});
        } catch (const std::invalid_argument& error) {
            message_kept = std::string(error.what()) == "--tp-ar-payload must be fp16 or int8";
        }
        failures += check(message_kept, "--tp-ar-payload invalid value changed its error message");
        const std::string help = serve_usage_text("ninfer-serve");
        failures += check(help.find("--q8-a8") != std::string::npos &&
                              help.find("--attn-pv-f16acc") != std::string::npos &&
                              help.find("--tp-ar-payload") != std::string::npos,
                          "serve help omits a lossy prefill switch");
    }
    // Prompt streaming threshold.
    failures += check(!defaults.stream_min_tokens.has_value(),
                      "--stream-min-tokens set by default (the engine default applies)");
    failures += check(
        parse({"ninfer-serve", "model.ninfer", "--stream-min-tokens", "256"}).stream_min_tokens ==
                256U &&
            parse({"ninfer-serve", "model.ninfer", "--stream-min-tokens", "0"}).stream_min_tokens ==
                0U,
        "--stream-min-tokens did not reach serving options");
    {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--stream-min-tokens", "-1"});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--stream-min-tokens -1 was accepted");
    }
    failures += check(serve_usage_text("ninfer-serve").find("--host-kv-mib") != std::string::npos,
                      "serve help omits context-cache capacities");
    {
        const std::string help  = serve_usage_text("ninfer-serve");
        const std::size_t slots = help.find("--device-state-slots");
        failures += check(slots != std::string::npos &&
                              help.find("default: max-concurrency", slots) != std::string::npos,
                          "serve help omits context-cache defaults");
    }
    failures +=
        check(serve_usage_text("ninfer-serve").find("--preserve-thinking") != std::string::npos,
              "serve help omits --preserve-thinking");
    failures += check(serve_usage_text("ninfer-serve").find("--default-thinking-budget") !=
                          std::string::npos,
                      "serve help omits --default-thinking-budget");
    failures += check(serve_usage_text("ninfer-serve").find("--vision") != std::string::npos,
                      "serve help omits --vision");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--log-stats-interval-ms") != std::string::npos,
              "serve help omits --log-stats-interval-ms");
    failures += check(serve_usage_text("ninfer-serve").find("--log-level") != std::string::npos,
                      "serve help omits the log-level control");
    failures += check(serve_usage_text("ninfer-serve").find("--media-preprocess-threads") !=
                          std::string::npos,
                      "serve help omits media preparation controls");
    failures += check(serve_usage_text("ninfer-serve").find("--kv-capacity") != std::string::npos,
                      "serve help omits --kv-capacity");
    failures += check(serve_usage_text("ninfer-serve").find("--response-store-max-mib") !=
                          std::string::npos,
                      "serve help omits Responses store limits");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--context-cost-presets") != std::string::npos,
              "serve help omits external context-cost presets");
    failures += check(serve_usage_text("ninfer-serve").find("metadata.name") != std::string::npos,
                      "serve help omits the artifact-derived model id default");

    const ServeOptions inherited =
        parse({"ninfer-serve", "model.ninfer", "--max-context", "16384"});
    failures += check(inherited.kv_capacity.mode == ninfer::KvCapacityMode::Explicit &&
                          inherited.kv_capacity.explicit_tokens == 16384,
                      "omitted --kv-capacity did not follow --max-context");

    const ServeOptions automatic = parse({"ninfer-serve", "model.ninfer", "--kv-capacity", "auto"});
    failures += check(automatic.kv_capacity.mode == ninfer::KvCapacityMode::Automatic &&
                          automatic.kv_capacity.explicit_tokens == 0 &&
                          automatic.kv_capacity.automatic_headroom_bytes ==
                              ninfer::kDefaultKvCapacityHeadroomBytes,
                      "--kv-capacity auto did not select automatic sizing");

    const ServeOptions logged = parse({"ninfer-serve", "model.ninfer", "--request-log-jsonl",
                                       "requests.jsonl", "--api-key", "do-not-log"});
    failures += check(logged.request_log_jsonl == "requests.jsonl",
                      "--request-log-jsonl did not preserve its path");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--request-log-jsonl") != std::string::npos,
              "serve help omits --request-log-jsonl");
    bool secret_present    = false;
    bool redaction_present = false;
    for (const std::string& argument : logged.startup_argv) {
        secret_present    = secret_present || argument == "do-not-log";
        redaction_present = redaction_present || argument == "<redacted>";
    }
    failures += check(!secret_present, "startup argv retained the API key");
    failures += check(redaction_present, "startup argv omitted the API-key redaction marker");

    failures += check(!defaults.log_speculation_detail && !logged.log_speculation_detail,
                      "speculation detail is not off by default");
    const ServeOptions detail = parse({"ninfer-serve", "model.ninfer", "--request-log-jsonl",
                                       "requests.jsonl", "--log-speculation-detail"});
    failures += check(detail.log_speculation_detail &&
                          detail.speculation_detail_max_steps == kDefaultSpeculationDetailMaxSteps,
                      "--log-speculation-detail did not enable the detail with the default cap");
    const ServeOptions capped =
        parse({"ninfer-serve", "model.ninfer", "--request-log-jsonl", "requests.jsonl",
               "--log-speculation-detail", "--log-speculation-detail-max-steps", "100"});
    failures += check(capped.speculation_detail_max_steps == 100,
                      "--log-speculation-detail-max-steps did not set the per-request cap");
    const auto rejected = [&](std::vector<std::string> arguments) {
        try {
            (void)parse(std::move(arguments));
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--log-speculation-detail"}),
                      "--log-speculation-detail without the JSONL log was accepted");
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--request-log-jsonl", "r.jsonl",
                                "--log-speculation-detail-max-steps", "100"}),
                      "a speculation-detail cap without the detail was accepted");
    failures +=
        check(rejected({"ninfer-serve", "model.ninfer", "--request-log-jsonl", "r.jsonl",
                        "--log-speculation-detail", "--log-speculation-detail-max-steps", "0"}),
              "a zero speculation-detail cap was accepted");
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--request-log-jsonl", "r.jsonl",
                                "--log-speculation-detail", "--log-speculation-detail-max-steps",
                                std::to_string(kMaximumSpeculationDetailMaxSteps + 1ULL)}),
                      "a speculation-detail cap above the maximum was accepted");
    failures += check(serve_usage_text("ninfer-serve").find("--log-speculation-detail-max-steps") !=
                          std::string::npos,
                      "serve help omits --log-speculation-detail-max-steps");

    const ServeOptions split =
        parse({"ninfer-serve", "model.ninfer", "--tp", "2", "--devices", "0,1"});
    failures += check(split.tp == 2 && split.devices == std::vector<int>{0, 1} &&
                          split.device == 0 && split.context_cache.host_state_slots == 0 &&
                          split.context_cache.host_kv_capacity_bytes == 0,
                      "--tp 2 did not select both ranks with the Host tiers off");
    failures += check(defaults.tp == 1 && defaults.devices == std::vector<int>{0},
                      "serve default is not one rank on device 0");
    const auto rejects = [](std::vector<std::string> arguments) {
        try {
            (void)parse(std::move(arguments));
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    failures += check(rejects({"ninfer-serve", "model.ninfer", "--tp", "2"}),
                      "--tp 2 was accepted without --devices");
    failures += check(
        defaults.decode_share == 0.0F &&
            parse({"ninfer-serve", "model.ninfer", "--decode-share", "0.5"}).decode_share == 0.5F &&
            rejects({"ninfer-serve", "model.ninfer", "--decode-share", "-1"}) &&
            rejects({"ninfer-serve", "model.ninfer", "--decode-share", "x"}),
        "--decode-share did not reach serving options or was not checked");
    const ServeOptions split_host =
        parse({"ninfer-serve", "model.ninfer", "--tp", "2", "--devices", "0,1",
               "--host-state-slots", "4", "--host-kv-mib", "1024"});
    failures += check(split_host.context_cache.host_state_slots == 4 &&
                          split_host.context_cache.host_kv_capacity_bytes == (1024ULL << 20),
                      "--tp 2 did not keep explicit Host tier capacities");
    const ServeOptions profile_27b = parse({"ninfer-serve", "model.ninfer", "--profile", "27b"});
    failures += check(profile_27b.context_cache.host_state_slots == 8 &&
                          profile_27b.context_cache.host_kv_capacity_bytes == (8192ULL << 20),
                      "--profile 27b did not turn the Host tier on");
    // --profile 27b: MTP unless the artifact carries a DFlash2 drafter ("model.ninfer" does not
    // exist, so it has none); with one, DFlash2 with 7 drafts and the optimized proposal head.
    failures += check(profile_27b.speculative.backend == ninfer::SpeculativeBackend::Mtp &&
                          profile_27b.speculative.draft_tokens == 3,
                      "--profile 27b without a DFlash2 drafter does not decode with MTP");
    {
        std::vector<std::string> args{"ninfer-serve", "model.ninfer"};
        for (const std::string_view flag : ninfer::serve::serve_profile_flags("27b", true)) {
            args.emplace_back(flag);
        }
        const ServeOptions dflash2 = parse(args);
        failures +=
            check(dflash2.speculative.backend == ninfer::SpeculativeBackend::DFlash2 &&
                      dflash2.speculative.draft_tokens == 7 &&
                      dflash2.speculative.proposal_head == ninfer::ProposalHead::Optimized &&
                      dflash2.context_cache.host_state_slots == 8 && dflash2.prefill_chunk == 2048,
                  "--profile 27b with a DFlash2 drafter is not DFlash2 K=7 with the "
                  "optimized head and the rest of the profile");
        failures += check(parse({"ninfer-serve", "model.ninfer", "--profile", "27b-16gb"})
                              .speculative.prompt_lookup,
                          "--profile 27b-16gb does not turn prompt lookup on");
        failures += check(
            !parse({"ninfer-serve", "model.ninfer", "--profile", "27b-16gb", "--spec", "dflash2",
                    "--draft-tokens", "7"})
                    .speculative.prompt_lookup &&
                parse({"ninfer-serve", "model.ninfer", "--profile", "27b-16gb", "--spec", "mtp"})
                    .speculative.prompt_lookup,
            "--profile 27b-16gb: another --spec does not drop prompt lookup, or "
            "--spec mtp drops it");
        failures += check(ninfer::serve::serve_profile_flags("flash-next", true) ==
                              ninfer::serve::serve_profile_flags("flash-next", false),
                          "a profile without a DFlash2 configuration changed with a drafter");
    }
    failures += check(defaults.kv_lease_window_tokens == 4096 &&
                          parse({"ninfer-serve", "model.ninfer", "--kv-lease-window", "0"})
                                  .kv_lease_window_tokens == 0,
                      "--kv-lease-window is not 4096 by default or does not take 0");
    const ServeOptions profile_flash =
        parse({"ninfer-serve", "model.ninfer", "--profile", "flash-next"});
    failures += check(profile_flash.context_cache.host_state_slots == 8 &&
                          profile_flash.context_cache.host_kv_capacity_bytes == 4096ULL << 20U,
                      "--profile flash-next does not set 4 GiB of Host KV and 8 Host states");
    failures += check(profile_flash.embedding_host,
                      "--profile flash-next does not keep the token embedding in host memory");
    // A queued request waits up to 10 minutes by default (long prompts are prefilled one at a
    // time); every profile keeps that default, and the Engine default is the same.
    const std::uint32_t engine_timeout = ninfer::EngineOptions{}.pending_timeout_ms;
    failures += check(defaults.pending_timeout_ms == 600000 && engine_timeout == 600000 &&
                          profile_flash.pending_timeout_ms == 600000 &&
                          profile_27b.pending_timeout_ms == 600000,
                      "--pending-timeout-ms is not 600000 by default or a profile changes it");
    // Both reasoning guards are on by default for every model and every profile.
    failures += check(defaults.reasoning_close_retry && profile_flash.reasoning_close_retry &&
                          profile_27b.reasoning_close_retry &&
                          !parse({"ninfer-serve", "model.ninfer", "--profile", "flash-next",
                                  "--no-reasoning-close-retry"})
                               .reasoning_close_retry &&
                          parse({"ninfer-serve", "model.ninfer", "--no-reasoning-close-retry",
                                 "--reasoning-close-retry"})
                              .reasoning_close_retry,
                      "--reasoning-close-retry is not on by default, or its switches are not "
                      "parsed");
    failures += check(
        defaults.reasoning_eos_guard && profile_flash.reasoning_eos_guard &&
            profile_27b.reasoning_eos_guard &&
            !parse({"ninfer-serve", "model.ninfer", "--profile", "27b", "--no-reasoning-eos-guard"})
                 .reasoning_eos_guard,
        "--reasoning-eos-guard is not on by default, or --no-reasoning-eos-guard "
        "does not turn it off");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--reasoning-close-retry") != std::string::npos,
              "serve help omits --reasoning-close-retry");
    failures += check(profile_27b.prefill_chunk == 2048,
                      "--profile 27b does not use 2048-token prefill chunks");
    failures += check(
        rejects({"ninfer-serve", "model.ninfer", "--device", "1", "--tp", "2", "--devices", "0,1"}),
        "--device disagreeing with the rank 0 device was accepted");
    failures += check(!rejects({"ninfer-serve", "model.ninfer", "--tp", "2", "--devices", "0,1",
                                "--host-state-slots", "0", "--host-kv-mib", "0"}),
                      "--tp 2 rejected explicit zero Host tiers");
    failures += check(serve_usage_text("ninfer-serve").find("--tp") != std::string::npos,
                      "serve help omits --tp");
    failures += check(split.tp_mailbox && !parse({"ninfer-serve", "model.ninfer", "--tp", "2",
                                                  "--devices", "0,1", "--no-tp-mailbox"})
                                               .tp_mailbox,
                      "--no-tp-mailbox did not disable the captured mailbox transport");
    failures +=
        check(!defaults.embedding_host && !split.embedding_host &&
                  parse({"ninfer-serve", "model.ninfer", "--embedding-host"}).embedding_host &&
                  parse({"ninfer-serve", "model.ninfer", "--tp", "2", "--devices", "0,1",
                         "--embedding-host"})
                      .embedding_host,
              "--embedding-host was not parsed or is on by default");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--embedding-host") != std::string::npos,
              "serve help omits --embedding-host");
    {
        // --loopcd: off by default; adaptive without --loopcd-omega takes the default strength,
        // an explicit one wins in either order; hidden and logits need it.
        using ninfer::LoopContrast;
        const ServeOptions adaptive =
            parse({"ninfer-serve", "model.ninfer", "--loopcd", "adaptive"});
        const ServeOptions before = parse(
            {"ninfer-serve", "model.ninfer", "--loopcd-omega", "0.3", "--loopcd", "adaptive"});
        const ServeOptions hidden = parse({"ninfer-serve", "model.ninfer", "--loopcd", "hidden",
                                           "--loopcd-omega", "0.3", "--loopcd-pass", "2"});
        failures += check(defaults.loop_contrast == ninfer::LoopContrastOptions{},
                          "the loop contrast is on by default");
        failures += check(adaptive.loop_contrast.mode == LoopContrast::Logits &&
                              adaptive.loop_contrast.adaptive &&
                              adaptive.loop_contrast.strength ==
                                  ninfer::kDefaultAdaptiveLoopContrastStrength &&
                              adaptive.loop_contrast.reference_pass == 1,
                          "--loopcd adaptive did not take the default strength");
        failures += check(before.loop_contrast.adaptive && before.loop_contrast.strength == 0.3F,
                          "--loopcd-omega before --loopcd adaptive was not kept");
        failures += check(
            hidden.loop_contrast.mode == LoopContrast::Hidden && !hidden.loop_contrast.adaptive &&
                hidden.loop_contrast.strength == 0.3F && hidden.loop_contrast.reference_pass == 2,
            "--loopcd hidden --loopcd-omega --loopcd-pass were not parsed");
        failures += check(rejects({"ninfer-serve", "model.ninfer", "--loopcd", "hidden"}) &&
                              rejects({"ninfer-serve", "model.ninfer", "--loopcd", "logits"}) &&
                              rejects({"ninfer-serve", "model.ninfer", "--loopcd", "on"}) &&
                              rejects({"ninfer-serve", "model.ninfer", "--loopcd", "adaptive",
                                       "--loopcd-omega", "5"}),
                          "a --loopcd without strength, an unknown mode or a strength above 4 "
                          "was accepted");
    }
    {
        const ServeOptions lora = parse(
            {"ninfer-serve", "model.ninfer", "--lora-scale", "0.5", "--lora", "a.lora.ninfer"});
        failures += check(defaults.lora.path.empty() && defaults.lora.scale == 1.0F,
                          "a LoRA adapter is on by default");
        failures += check(lora.lora.path == "a.lora.ninfer" && lora.lora.scale == 0.5F,
                          "--lora --lora-scale were not parsed");
        failures += check(
            rejects({"ninfer-serve", "model.ninfer", "--lora-scale", "0.5"}) &&
                rejects({"ninfer-serve", "model.ninfer", "--lora", ""}) &&
                rejects({"ninfer-serve", "model.ninfer", "--lora", "a", "--lora-scale", "nan"}) &&
                rejects({"ninfer-serve", "model.ninfer", "--lora", "a", "--lora-scale", "4.1"}),
            "--lora-scale alone, an empty --lora or a scale outside 0..4 was accepted");
    }
    const ServeOptions vision =
        parse({"ninfer-serve", "model.ninfer", "--tp", "2", "--devices", "0,1", "--vision",
               "--vision-device", "1", "--max-vision-tokens", "4096"});
    failures += check(vision.enable_vision && vision.vision_device == 1 &&
                          vision.max_vision_tokens == 4096U && !split.vision_device &&
                          !split.max_vision_tokens,
                      "--vision-device and --max-vision-tokens were not parsed");
    failures += check(rejects({"ninfer-serve", "model.ninfer", "--tp", "2", "--devices", "0,1",
                               "--vision", "--vision-device", "2"}),
                      "--vision-device outside --devices was accepted");
    failures += check(rejects({"ninfer-serve", "model.ninfer", "--vision-device", "0"}),
                      "--vision-device was accepted without --vision");
    failures += check(
        rejects({"ninfer-serve", "model.ninfer", "--vision", "--max-vision-tokens", "63"}) &&
            rejects({"ninfer-serve", "model.ninfer", "--vision", "--max-vision-tokens", "16385"}) &&
            !rejects({"ninfer-serve", "model.ninfer", "--vision", "--max-vision-tokens", "64"}),
        "--max-vision-tokens accepted a value outside [64,16384]");
    const ServeOptions prompt_vision =
        parse({"ninfer-serve", "model.ninfer", "--vision", "--max-vision-tokens", "4096",
               "--max-prompt-vision-tokens", "65536"});
    failures +=
        check(prompt_vision.max_prompt_vision_tokens == 65536U && !vision.max_prompt_vision_tokens,
              "--max-prompt-vision-tokens was not parsed");
    failures +=
        check(rejects({"ninfer-serve", "model.ninfer", "--max-prompt-vision-tokens", "65536"}) &&
                  rejects({"ninfer-serve", "model.ninfer", "--vision", "--max-vision-tokens",
                           "4096", "--max-prompt-vision-tokens", "4095"}) &&
                  !rejects({"ninfer-serve", "model.ninfer", "--vision", "--max-vision-tokens",
                            "4096", "--max-prompt-vision-tokens", "4096"}) &&
                  rejects({"ninfer-serve", "model.ninfer", "--vision", "--max-prompt-vision-tokens",
                           "-1"}),
              "--max-prompt-vision-tokens was accepted without --vision or below one item");
    // Without --max-vision-tokens the item ceiling is the model's default (16384 on Qwen, 4096 on
    // Inkling 2): the Engine checks the prompt ceiling against it once the artifact is known.
    failures += check(!rejects({"ninfer-serve", "model.ninfer", "--vision",
                                "--max-prompt-vision-tokens", "4096"}),
                      "--max-prompt-vision-tokens below the Qwen item default was refused before "
                      "the model was known");

    // --profile: the launcher configuration, overridden by explicit flags in any position.
    const ServeOptions flash = parse({"ninfer-serve", "model.ninfer", "--profile", "flash-next"});
    failures += check(
        flash.tp == 2 && flash.devices == std::vector<int>{0, 1} &&
            flash.kv_cache == ninfer::KvCacheStorage::Int8Group64 && flash.elastic_kv.enabled &&
            flash.max_context == 262144 && flash.kv_capacity.explicit_tokens == 262144 &&
            flash.max_concurrency == 1 &&
            flash.speculative.backend == ninfer::SpeculativeBackend::Mtp && !flash.enable_vision,
        "--profile flash-next does not apply the launcher configuration");
    const ServeOptions shorter = parse({"ninfer-serve", "model.ninfer", "--max-context", "65536",
                                        "--profile", "flash-next", "--port", "9000"});
    failures +=
        check(shorter.max_context == 65536 && shorter.kv_capacity.explicit_tokens == 65536 &&
                  shorter.port == 9000 && shorter.elastic_kv.enabled,
              "an explicit flag does not override its --profile value");
    const ServeOptions dense = parse({"ninfer-serve", "model.ninfer", "--profile", "27b"});
    failures += check(dense.tp == 2 && dense.max_context == 196608 && dense.enable_vision &&
                          dense.vision_device == 0 && dense.max_vision_tokens == 4096u &&
                          !dense.elastic_kv.enabled,
                      "--profile 27b does not apply the launcher configuration");
    const ServeOptions moe35 = parse({"ninfer-serve", "model.ninfer", "--profile", "35b-a3b"});
    failures += check(
        moe35.tp == 2 && moe35.devices == std::vector<int>{0, 1} &&
            moe35.experts == ninfer::RoutedExpertBackend::Resident &&
            moe35.kv_cache == ninfer::KvCacheStorage::Int8Group64 && !moe35.elastic_kv.enabled &&
            moe35.max_context == 262144 && moe35.max_concurrency == 1 && moe35.embedding_host &&
            moe35.speculative.backend == ninfer::SpeculativeBackend::Mtp &&
            moe35.speculative.draft_tokens == 3 && moe35.speculative.round_columns == 8,
        "--profile 35b-a3b does not apply the Qwen4-35B-A3B configuration");
    // --profile muse-glimmer: no drafter without the artifact's DFlash2 component ("model.ninfer"
    // does not exist); with one, --spec auto with 7 or 15 drafts and the full proposal head.
    const ServeOptions glimmer =
        parse({"ninfer-serve", "model.ninfer", "--profile", "muse-glimmer"});
    failures += check(
        glimmer.tp == 2 && glimmer.devices == std::vector<int>{0, 1} &&
            glimmer.kv_cache == ninfer::KvCacheStorage::BFloat16 && glimmer.max_context == 786432 &&
            glimmer.kv_capacity.explicit_tokens == 786432 && glimmer.max_concurrency == 1 &&
            glimmer.embedding_host && glimmer.prefill_chunk == 4096 && !glimmer.enable_vision &&
            glimmer.context_cache.host_state_slots == 0 &&
            glimmer.context_cache.host_kv_capacity_bytes == 0 &&
            glimmer.speculative.backend == ninfer::SpeculativeBackend::None,
        "--profile muse-glimmer does not apply the Muse Glimmer configuration");
    {
        std::vector<std::string> args{"ninfer-serve", "model.ninfer"};
        for (const std::string_view flag :
             ninfer::serve::serve_profile_flags("muse-glimmer", true)) {
            args.emplace_back(flag);
        }
        const ServeOptions drafted = parse(args);
        failures += check(drafted.speculative.backend == ninfer::SpeculativeBackend::Auto &&
                              drafted.speculative.draft_tokens == 7 &&
                              drafted.speculative.adaptive_drafts == 15 &&
                              drafted.speculative.proposal_head == ninfer::ProposalHead::Full &&
                              drafted.max_context == 786432 && drafted.embedding_host,
                          "--profile muse-glimmer with a DFlash2 drafter is not --spec auto with 7 "
                          "or 15 drafts, the full head and the rest of the profile");
    }
    {
        const auto glimmer_spec = [](std::vector<std::string> own) {
            std::vector<std::string> args{"ninfer-serve", "model.ninfer", "--profile",
                                          "muse-glimmer"};
            args.insert(args.end(), own.begin(), own.end());
            return parse(args).speculative;
        };
        const auto fixed = glimmer_spec({"--spec", "dflash2"});
        const auto wide  = glimmer_spec({"--spec", "dflash2", "--draft-tokens", "15"});
        const auto off   = glimmer_spec({"--spec", "off"});
        failures +=
            check(fixed.backend == ninfer::SpeculativeBackend::DFlash2 && fixed.draft_tokens == 7 &&
                      wide.draft_tokens == 15 && off.backend == ninfer::SpeculativeBackend::None &&
                      off.draft_tokens == 0,
                  "--profile muse-glimmer with --spec dflash2 alone does not draft 7 tokens");
    }
    // --prefill-chunk auto (0: the Engine picks the chunk) is the 35B profile's; an explicit
    // number after the profile overrides it, and a number must be a positive multiple of 128.
    failures += check(moe35.prefill_chunk == 0 &&
                          ninfer::serve::to_engine_options(moe35).prefill_chunk == 0,
                      "--profile 35b-a3b does not let the Engine pick the prefill chunk");
    failures += check(
        parse({"ninfer-serve", "model.ninfer", "--profile", "35b-a3b", "--prefill-chunk", "1024"})
                    .prefill_chunk == 1024 &&
            parse({"ninfer-serve", "model.ninfer", "--prefill-chunk", "8192", "--profile",
                   "35b-a3b", "--prefill-chunk", "2048"})
                    .prefill_chunk == 2048,
        "an explicit --prefill-chunk does not override --profile 35b-a3b");
    failures += check(
        parse({"ninfer-serve", "model.ninfer", "--prefill-chunk", "auto"}).prefill_chunk == 0 &&
            defaults.prefill_chunk == 1024 &&
            parse({"ninfer-serve", "model.ninfer", "--prefill-chunk", "256"}).prefill_chunk == 256,
        "--prefill-chunk auto or a multiple of 128 was not parsed, or the default "
        "is not 1024");
    for (const char* chunk : {"0", "100", "1000", "-128", "Auto", "auto1024", ""}) {
        if (!rejects({"ninfer-serve", "model.ninfer", "--prefill-chunk", chunk})) {
            std::cerr << "--prefill-chunk " << chunk << " was accepted\n";
            ++failures;
        }
    }
    failures += check(serve_usage_text("ninfer-serve").find("--prefill-chunk <N|auto>") !=
                          std::string::npos,
                      "serve help does not offer --prefill-chunk auto");
    // The profile's column budget is an MTP option: another --spec drops it, an explicit
    // --round-columns overrides it.
    for (const char* spec : {"off", "auto"}) {
        bool parsed = true;
        try {
            const ServeOptions other =
                parse({"ninfer-serve", "model.ninfer", "--profile", "35b-a3b", "--spec", spec});
            parsed = other.speculative.round_columns == 0;
        } catch (const std::invalid_argument&) { parsed = false; }
        failures += check(parsed, "--profile 35b-a3b with another --spec kept --round-columns");
    }
    failures += check(
        parse({"ninfer-serve", "model.ninfer", "--profile", "35b-a3b", "--spec", "mtp"})
                    .speculative.round_columns == 8 &&
            parse({"ninfer-serve", "model.ninfer", "--profile", "35b-a3b", "--round-columns", "0"})
                    .speculative.round_columns == 0,
        "--profile 35b-a3b: --spec mtp dropped --round-columns, or an explicit "
        "--round-columns did not override it");
    const ServeOptions fn1 =
        parse({"ninfer-serve", "model.ninfer", "--profile", "flash-next-1gpu"});
    failures += check(
        fn1.tp == 1 && fn1.device == 0 && fn1.max_context == 262144 && fn1.elastic_kv.enabled &&
            fn1.embedding_host && fn1.context_cache.host_state_slots == 8 &&
            fn1.context_cache.host_kv_capacity_bytes == (1024ULL << 20),
        "--profile flash-next-1gpu does not apply the one-GPU Flash-Next configuration");
    // flash-next-multi = flash-next with the flags the multi-agent measurement used, nothing else.
    const ServeOptions multi =
        parse({"ninfer-serve", "model.ninfer", "--profile", "flash-next-multi"});
    const ServeOptions by_hand =
        parse({"ninfer-serve", "model.ninfer", "--profile", "flash-next", "--kv-ram-active",
               "--max-concurrency", "3", "--kv-capacity", "786432", "--draft-tokens", "1"});
    failures += check(
        multi.tp == 2 && multi.devices == std::vector<int>{0, 1} &&
            multi.kv_cache == ninfer::KvCacheStorage::Int8Group64 && multi.elastic_kv.enabled &&
            multi.max_context == 262144 && multi.kv_capacity.explicit_tokens == 786432 &&
            multi.max_concurrency == 3 && multi.kv_ram_active &&
            multi.speculative.backend == ninfer::SpeculativeBackend::Mtp &&
            multi.speculative.draft_tokens == 1 && multi.pending_timeout_ms == 600000 &&
            multi.embedding_host && multi.context_cache.host_state_slots == 8 &&
            multi.context_cache.host_kv_capacity_bytes == (4096ULL << 20) && !multi.enable_vision,
        "--profile flash-next-multi does not apply the multi-request Flash-Next configuration");
    failures += check(
        by_hand.tp == multi.tp && by_hand.devices == multi.devices &&
            by_hand.kv_cache == multi.kv_cache &&
            by_hand.elastic_kv.enabled == multi.elastic_kv.enabled &&
            by_hand.max_context == multi.max_context &&
            by_hand.kv_capacity.explicit_tokens == multi.kv_capacity.explicit_tokens &&
            by_hand.max_concurrency == multi.max_concurrency &&
            by_hand.kv_ram_active == multi.kv_ram_active &&
            by_hand.speculative.backend == multi.speculative.backend &&
            by_hand.speculative.draft_tokens == multi.speculative.draft_tokens &&
            by_hand.pending_timeout_ms == multi.pending_timeout_ms &&
            by_hand.embedding_host == multi.embedding_host &&
            by_hand.context_cache.host_state_slots == multi.context_cache.host_state_slots &&
            by_hand.context_cache.host_kv_capacity_bytes ==
                multi.context_cache.host_kv_capacity_bytes,
        "--profile flash-next-multi differs from --profile flash-next with the measured flags");
    const ServeOptions multi_one = parse({"ninfer-serve", "model.ninfer", "--max-concurrency", "1",
                                          "--profile", "flash-next-multi", "--draft-tokens", "3"});
    failures +=
        check(multi_one.max_concurrency == 1 && multi_one.speculative.draft_tokens == 3 &&
                  multi_one.kv_ram_active && multi_one.kv_capacity.explicit_tokens == 786432,
              "an explicit flag does not override its --profile flash-next-multi value");
    // The launcher puts --profile flash-next first; an extra --profile flash-next-multi wins.
    const ServeOptions launcher = parse({"ninfer-serve", "model.ninfer", "--profile", "flash-next",
                                         "--devices", "0,1", "--profile", "flash-next-multi"});
    failures += check(launcher.max_concurrency == 3 && launcher.speculative.draft_tokens == 1 &&
                          launcher.kv_ram_active && launcher.kv_capacity.explicit_tokens == 786432,
                      "--profile flash-next-multi after --profile flash-next does not win");
    const ServeOptions single = parse({"ninfer-serve", "model.ninfer", "--profile", "27b-16gb"});
    failures += check(
        single.tp == 1 && single.device == 0 && single.max_context == 65536 &&
            single.kv_capacity.mode == ninfer::KvCapacityMode::Automatic && single.enable_vision &&
            single.vision_device == 0 && single.context_cache.host_state_slots == 8 &&
            single.context_cache.host_kv_capacity_bytes == (4096ULL << 20) &&
            single.prefill_chunk == 2048 && single.embedding_host && single.reasoning_eos_guard,
        "--profile 27b-16gb does not apply the one-GPU configuration");
    const ServeOptions blind =
        parse({"ninfer-serve", "model.ninfer", "--profile", "27b", "--no-vision"});
    failures += check(!blind.enable_vision && !blind.vision_device && !blind.max_vision_tokens,
                      "--no-vision does not drop the profile's Vision options");
    failures += check(!parse({"ninfer-serve", "model.ninfer", "--profile", "27b",
                              "--max-prompt-vision-tokens", "65536", "--no-vision"})
                           .max_prompt_vision_tokens,
                      "--no-vision does not drop --max-prompt-vision-tokens");
    failures += check(rejects({"ninfer-serve", "model.ninfer", "--profile", "huge"}) &&
                          rejects({"ninfer-serve", "model.ninfer", "--profile"}),
                      "an unknown or missing --profile was accepted");
    failures +=
        check(serve_usage_text("ninfer-serve").find("flash-next: --tp 2") != std::string::npos,
              "the usage text does not list the profiles");

    { // --api-key-file and NINFER_API_KEY
        const std::string key_path = "test_serve_options.api_key";
        const auto write_key       = [&](const char* text) {
            std::ofstream(key_path, std::ios::binary | std::ios::trunc) << text;
        };
        const auto rejected = [&](std::vector<std::string> arguments) {
            try {
                (void)parse(std::move(arguments));
            } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        ::unsetenv("NINFER_API_KEY");
        write_key("file-secret\n");
        const ServeOptions from_file =
            parse({"ninfer-serve", "model.ninfer", "--api-key-file", key_path});
        failures += check(from_file.api_key == "file-secret",
                          "--api-key-file did not read the key without its newline");
        bool file_key_logged = false;
        for (const std::string& argument : from_file.startup_argv) {
            file_key_logged = file_key_logged || argument.find("file-secret") != std::string::npos;
        }
        failures += check(!file_key_logged, "--api-key-file put the key in the startup argv");
        write_key("crlf-secret\r\n");
        failures +=
            check(parse({"ninfer-serve", "model.ninfer", "--api-key-file", key_path}).api_key ==
                      "crlf-secret",
                  "--api-key-file kept a CRLF line ending");
        failures += check(rejected({"ninfer-serve", "model.ninfer", "--api-key", "a",
                                    "--api-key-file", key_path}),
                          "--api-key together with --api-key-file was accepted");
        write_key("\n");
        failures += check(rejected({"ninfer-serve", "model.ninfer", "--api-key-file", key_path}),
                          "an empty --api-key-file was accepted");
        write_key("one\ntwo\n");
        failures += check(rejected({"ninfer-serve", "model.ninfer", "--api-key-file", key_path}),
                          "a two-line --api-key-file was accepted");
        std::remove(key_path.c_str());
        failures += check(rejected({"ninfer-serve", "model.ninfer", "--api-key-file", key_path}),
                          "a missing --api-key-file was accepted");
        failures += check(parse({"ninfer-serve", "model.ninfer"}).api_key.empty(),
                          "an API key was set without a flag or NINFER_API_KEY");
        ::setenv("NINFER_API_KEY", "env-secret", 1);
        failures += check(parse({"ninfer-serve", "model.ninfer"}).api_key == "env-secret",
                          "NINFER_API_KEY was not used");
        failures +=
            check(parse({"ninfer-serve", "model.ninfer", "--api-key", "flag"}).api_key == "flag",
                  "NINFER_API_KEY overrode --api-key");
        write_key("file-secret");
        failures +=
            check(parse({"ninfer-serve", "model.ninfer", "--api-key-file", key_path}).api_key ==
                      "file-secret",
                  "NINFER_API_KEY overrode --api-key-file");
        std::remove(key_path.c_str());
        ::unsetenv("NINFER_API_KEY");
        failures +=
            check(serve_usage_text("ninfer-serve").find("NINFER_API_KEY") != std::string::npos,
                  "serve help omits NINFER_API_KEY");
    }

    // --no-tp-p2p parser, help, and to_engine_options mapping contract.
    {
        const ServeOptions p2p_absent_tp1 = parse({"ninfer-serve", "model.ninfer"});
        failures += check(!p2p_absent_tp1.allow_peer_access.has_value(),
                          "absent --no-tp-p2p at default tp 1 set allow_peer_access");
        const ServeOptions p2p_absent_tp2 =
            parse({"ninfer-serve", "model.ninfer", "--tp", "2", "--devices", "0,1"});
        failures += check(!p2p_absent_tp2.allow_peer_access.has_value(),
                          "absent --no-tp-p2p at tp 2 set allow_peer_access");
        const ServeOptions p2p_tp2_flag_after =
            parse({"ninfer-serve", "model.ninfer", "--tp", "2", "--devices", "0,1", "--no-tp-p2p"});
        failures += check(p2p_tp2_flag_after.allow_peer_access.has_value() &&
                              !*p2p_tp2_flag_after.allow_peer_access,
                          "--no-tp-p2p after --tp 2 did not disable peer access");
        const ServeOptions p2p_tp2_flag_before =
            parse({"ninfer-serve", "model.ninfer", "--no-tp-p2p", "--tp", "2", "--devices", "0,1"});
        failures += check(p2p_tp2_flag_before.allow_peer_access.has_value() &&
                              !*p2p_tp2_flag_before.allow_peer_access,
                          "--no-tp-p2p before --tp 2 did not disable peer access");
        const ServeOptions p2p_tp1_flag_default =
            parse({"ninfer-serve", "model.ninfer", "--no-tp-p2p"});
        failures += check(!p2p_tp1_flag_default.allow_peer_access.has_value(),
                          "--no-tp-p2p at default tp 1 was recorded in allow_peer_access");
        const ServeOptions p2p_tp1_flag =
            parse({"ninfer-serve", "model.ninfer", "--tp", "1", "--no-tp-p2p"});
        failures += check(!p2p_tp1_flag.allow_peer_access.has_value(),
                          "--no-tp-p2p at explicit tp 1 was recorded in allow_peer_access");
        failures += check(rejects({"ninfer-serve", "model.ninfer", "--tp-p2p"}),
                          "unknown --tp-p2p was accepted");
        failures += check(rejects({"ninfer-serve", "model.ninfer", "--tp-p2p", "off"}),
                          "--tp-p2p off was accepted");
        failures += check(rejects({"ninfer-serve", "model.ninfer", "--no-tp-p2p", "on"}),
                          "--no-tp-p2p on was accepted");
        failures += check(serve_usage_text("ninfer-serve").find("--no-tp-p2p") != std::string::npos,
                          "serve help omits --no-tp-p2p");
        const auto mapped_absent_tp1 = to_engine_options(p2p_absent_tp1);
        failures += check(!mapped_absent_tp1.allow_peer_access.has_value(),
                          "to_engine_options set allow_peer_access for an absent flag at tp 1");
        const auto mapped_absent_tp2 = to_engine_options(p2p_absent_tp2);
        failures += check(!mapped_absent_tp2.allow_peer_access.has_value(),
                          "to_engine_options set allow_peer_access for an absent flag at tp 2");
        const auto mapped_tp2_flag_after = to_engine_options(p2p_tp2_flag_after);
        failures += check(mapped_tp2_flag_after.allow_peer_access.has_value() &&
                              !*mapped_tp2_flag_after.allow_peer_access,
                          "to_engine_options did not disable allow_peer_access at tp 2");
        const auto mapped_tp2_flag_before = to_engine_options(p2p_tp2_flag_before);
        failures += check(mapped_tp2_flag_before.allow_peer_access.has_value() &&
                              !*mapped_tp2_flag_before.allow_peer_access,
                          "to_engine_options did not disable allow_peer_access for the reversed "
                          "flag order");
        const auto mapped_tp1_flag_default = to_engine_options(p2p_tp1_flag_default);
        failures += check(!mapped_tp1_flag_default.allow_peer_access.has_value(),
                          "to_engine_options set allow_peer_access at default tp 1");
        const auto mapped_tp1_flag = to_engine_options(p2p_tp1_flag);
        failures += check(!mapped_tp1_flag.allow_peer_access.has_value(),
                          "to_engine_options set allow_peer_access at explicit tp 1");
    }

    if (failures == 0) { std::cout << "ok\n"; }
    {
        // Without --default-max-tokens a request that sets no output limit gets the Engine's
        // max_context (the Engine lowers it to the context left after the prompt).
        const ServeOptions unset = parse({"ninfer-serve", "model.ninfer"});
        failures += check(unset.default_max_tokens == 0 &&
                              resolve_default_max_tokens(unset, 262144) == 262144,
                          "default output limit is not the rest of the context");
        const ServeOptions set =
            parse({"ninfer-serve", "model.ninfer", "--default-max-tokens", "4096"});
        failures += check(resolve_default_max_tokens(set, 262144) == 4096,
                          "--default-max-tokens is not kept");
    }

    return failures == 0 ? 0 : 1;
}
