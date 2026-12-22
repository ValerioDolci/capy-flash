#include "serve/serve_options.h"
#include "artifact/reader.h"
#include "core/byte_size.h"
#include "product/engine_options.h"
#include "product/speculative_options.h"
#include "product/tensor_parallel_options.h"
#include "product/vision_options.h"
#include "ops/host_moe/host_moe_executor.h"
#include "text/script_mask.h"

#include <cmath>
#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {
namespace {

int parse_nonnegative_int(const char* text, const char* label) {
    char* end        = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < 0 ||
        value > static_cast<long>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

float parse_float_in(const char* text, const char* label, float lo, float hi) {
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !(value >= lo) || !(value <= hi)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<float>(value);
}

// The shortest text that reads back as `value` ("0.5").
std::string float_text(float value) {
    std::array<char, 32> text{};
    return {text.data(), std::to_chars(text.data(), text.data() + text.size(), value).ptr};
}

// --api-key-file: the whole file is the key, minus one trailing newline.
std::string read_api_key_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::invalid_argument("--api-key-file: cannot read " + path); }
    std::string key((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (!key.empty() && key.back() == '\n') { key.pop_back(); }
    if (!key.empty() && key.back() == '\r') { key.pop_back(); }
    if (key.empty()) { throw std::invalid_argument("--api-key-file: " + path + " is empty"); }
    if (key.find_first_of("\r\n") != std::string::npos) {
        throw std::invalid_argument("--api-key-file: " + path + " must hold the key on one line");
    }
    return key;
}

using product::parse_u64;

KvCapacityPolicy parse_kv_capacity(const char* text) {
    if (std::string_view(text) == "auto") { return KvCapacityPolicy::automatic(); }
    const int value = parse_nonnegative_int(text, "kv-capacity");
    if (value == 0) { throw std::invalid_argument("--kv-capacity must be positive"); }
    return KvCapacityPolicy::explicit_capacity(static_cast<std::uint32_t>(value));
}

// `auto` is 0 (EngineOptions::prefill_chunk: the Engine chooses the chunk at startup).
std::uint32_t parse_prefill_chunk(const char* text) {
    if (std::string_view(text) == "auto") { return 0; }
    const int value = parse_nonnegative_int(text, "prefill-chunk");
    if (value == 0 || value % 128 != 0) {
        throw std::invalid_argument("--prefill-chunk must be auto or a positive multiple of 128");
    }
    return static_cast<std::uint32_t>(value);
}

} // namespace

std::uint32_t resolve_turn_anchors(std::optional<std::uint32_t> configured,
                                   std::uint32_t model_default, std::uint32_t tp) {
    if (configured) { return *configured; }
    // At tp 2 an anchor is one more StateImage per turn in the checkpoint pools the turn closures
    // need: with it, a 27B agent replay of three sessions lost every turn closure after the first
    // session (prefix reuse 53-58 % instead of 89 %).
    if (tp > 1) { return 0U; }
    return model_default;
}

namespace {

// Serving profiles: the configurations the release launchers start (two 16 GB boards; 27b-16gb:
// one). They are inserted before the command line's own flags, so an explicit flag overrides its
// profile value; the KV capacity follows --max-context unless the profile sets it.
struct ServeProfile {
    std::string_view name;
    std::vector<std::string_view> flags;
    // With a DFlash2 drafter in the artifact (a `dflash2` component) and no `--spec` on the
    // command line: these replace the profile's `--spec` and `--draft-tokens` values, or are
    // added when it has none.
    std::vector<std::string_view> dflash2 = {};
};

// One flag or value per line; clang-format would pack the shorter lists into columns.
// clang-format off
const std::vector<ServeProfile>& serve_profiles() {
    static const std::vector<ServeProfile> profiles{
        {"flash-next",
         {"--tp",
          "2",
          "--devices",
          "0,1",
          "--kv-dtype",
          "int8",
          "--elastic",
          "--max-context",
          "262144",
          "--max-concurrency",
          "1",
          "--spec",
          "mtp",
          "--draft-tokens",
          "3",
          "--host-kv-mib",
          "4096",
          "--host-state-slots",
          "8",
          "--embedding-host"}},
        // flash-next for several clients at once (agents): three lanes, the generating KV in RAM so
        // the expert slots keep the VRAM, room for three full contexts, one MTP draft token (the
        // wider verify rows cost more than they save with more than one lane).
        {"flash-next-multi",
         {"--tp",
          "2",
          "--devices",
          "0,1",
          "--kv-dtype",
          "int8",
          "--elastic",
          "--max-context",
          "262144",
          "--kv-capacity",
          "786432",
          "--max-concurrency",
          "3",
          "--kv-ram-active",
          "--spec",
          "mtp",
          "--draft-tokens",
          "1",
          "--host-kv-mib",
          "4096",
          "--host-state-slots",
          "8",
          "--embedding-host"}},
        {"27b",
         {"--tp",
          "2",
          "--devices",
          "0,1",
          "--kv-dtype",
          "int8",
          "--max-context",
          "196608",
          "--device-state-slots",
          "4",
          "--max-concurrency",
          "1",
          "--spec",
          "mtp",
          "--draft-tokens",
          "3",
          "--vision",
          "--vision-device",
          "0",
          "--max-vision-tokens",
          "4096",
          "--host-state-slots",
          "8",
          "--host-kv-mib",
          "8192",
          "--prefill-chunk",
          "2048"},
         // DFlash2 decodes the 27B faster than MTP on code, structured output and conversation;
         // at tp 2 it needs the optimized proposal head.
         {"--spec",
          "dflash2",
          "--draft-tokens",
          "7",
          "--lm-head-draft"}},
        // Qwen4-35B-A3B on two 16 GB GPUs: every routed expert resident in VRAM (8.65 GiB per GPU
        // in NVFP4, no CPU path and no host copy once loaded), so no elastic KV (it trades KV
        // against offloaded expert slots). With --max-concurrency raised, a round of three or more
        // requests verifies one draft each (--round-columns 8): three drafts per request cost more
        // than they save there. The prefill chunk is the widest that fits the KV asked for (8192
        // prefills faster than 1024, with the same greedy text, but does not fit every
        // --max-concurrency / --kv-capacity / --vision combination).
        {"35b-a3b",
         {"--tp",
          "2",
          "--devices",
          "0,1",
          "--kv-dtype",
          "int8",
          "--experts",
          "resident",
          "--max-context",
          "262144",
          "--max-concurrency",
          "1",
          "--spec",
          "mtp",
          "--draft-tokens",
          "3",
          "--round-columns",
          "8",
          "--host-kv-mib",
          "4096",
          "--host-state-slots",
          "8",
          "--embedding-host",
          "--prefill-chunk",
          "auto"}},
        // Qwen3.8-Flash-Next on ONE 16 GB GPU (GSQ-RCO 64 GB edition, 57 GiB of RAM): the
        // flash-next configuration at one device with small RAM caches. 8 Host StateImages
        // (+0.66 GiB pinned): at one device only 1 Device StateImage fits, and with 2 Host ones
        // three interleaved agent sessions lose their turn checkpoints (prompt reuse 34 % instead
        // of 83 %).
        {"flash-next-1gpu",
         {"--device",
          "0",
          "--kv-dtype",
          "int8",
          "--elastic",
          "--max-context",
          "262144",
          "--max-concurrency",
          "1",
          "--spec",
          "mtp",
          "--draft-tokens",
          "3",
          "--embedding-host",
          "--host-kv-mib",
          "1024",
          "--host-state-slots",
          "8"}},
        // Qwen3.8-27B with the 3-bit GSQ weights (q3_g128_fp16 artifact) on ONE 16 GB board
        // (docs/serving/capy-flash.md#profiles, profile 16gb-64k: int8 KV, 65 536 tokens, vision; VRAM 13.9
        // GiB). Prompt lookup: text copied from the prompt (code edits, quotes) decodes faster, the rest
        // as fast.
        {"27b-16gb",
         {"--device",
          "0",
          "--kv-dtype",
          "int8",
          "--max-context",
          "65536",
          "--kv-capacity",
          "auto",
          "--vram-headroom-mib",
          "384",
          "--device-state-slots",
          "2",
          "--max-concurrency",
          "1",
          "--spec",
          "mtp",
          "--draft-tokens",
          "3",
          "--lm-head-draft",
          "--prompt-lookup",
          "--embedding-host",
          "--vision",
          "--vision-device",
          "0",
          "--max-vision-tokens",
          "4096",
          "--host-state-slots",
          "8",
          "--host-kv-mib",
          "4096",
          "--prefill-chunk",
          "2048"}},
        // Muse Glimmer 1.5 on two 16 GB GPUs (the family's only placement for the released
        // model): BF16 KV, the one format it keeps; one request at a time, so the device context
        // cache stays on; the token embedding and the drafter's codebooks in pinned host memory,
        // which leaves their VRAM to the KV. With the artifact's DFlash2 drafter, a round of 7
        // drafts or an ordinary step, chosen for every step (the rounds stop paying at long
        // contexts).
        {"muse-glimmer",
         {"--tp",
          "2",
          "--devices",
          "0,1",
          "--kv-dtype",
          "bf16",
          "--max-context",
          "786432",
          "--max-concurrency",
          "1",
          "--embedding-host",
          "--prefill-chunk",
          "2048"},
         {"--spec",
          "auto",
          "--draft-tokens",
          "7"}},
    };
    return profiles;
}

// clang-format on

const ServeProfile& find_profile(std::string_view name) {
    for (const ServeProfile& profile : serve_profiles()) {
        if (profile.name == name) { return profile; }
    }
    throw std::invalid_argument(
        "unknown --profile " + std::string(name) +
        " (known: flash-next, flash-next-multi, flash-next-1gpu, 27b, 27b-16gb, 35b-a3b, "
        "muse-glimmer)");
}

std::string profile_text(std::string_view name) {
    const ServeProfile& profile = find_profile(name);
    std::string text;
    for (const std::string_view flag : profile.flags) {
        if (!text.empty()) { text += ' '; }
        text += flag;
    }
    if (!profile.dflash2.empty()) {
        text += "; with a DFlash2 drafter in the artifact:";
        for (const std::string_view flag : profile.dflash2) {
            text += ' ';
            text += flag;
        }
    }
    return text;
}

bool artifact_has_dflash2(const char* path) {
    if (path == nullptr) { return false; }
    try {
        return artifact::Reader(path).directory().components.count("dflash2") != 0;
    } catch (const std::exception&) {
        return false; // loading the artifact reports its own error
    }
}

// The command line's own `--spec` value (the last one), if it names one.
std::optional<std::string_view> explicit_spec(int argc, char** argv) {
    std::optional<std::string_view> spec;
    for (int i = 2; i < argc; ++i) {
        if (argv[i] == nullptr || std::string_view(argv[i]) != "--spec") { continue; }
        spec = i + 1 < argc && argv[i + 1] != nullptr ? std::string_view(argv[i + 1]) : "";
    }
    return spec;
}

// argv with every `--profile NAME` replaced by the profile's flags, placed right after the
// artifact.
std::vector<std::string> expand_profiles(int argc, char** argv) {
    std::vector<std::string> head, rest;
    for (int i = 0; i < argc; ++i) {
        const std::string arg = argv[i] == nullptr ? "" : argv[i];
        if (i >= 2 && arg == "--profile") {
            if (++i >= argc) { throw std::invalid_argument("--profile needs a value"); }
            const ServeProfile& profile                = find_profile(argv[i]);
            const std::optional<std::string_view> spec = explicit_spec(argc, argv);
            const std::vector<std::string_view> flags  = serve_profile_flags(
                profile.name, !profile.dflash2.empty() && !spec && artifact_has_dflash2(argv[1]));
            for (std::size_t f = 0; f < flags.size(); ++f) {
                // Prompt lookup and the round column budget are MTP options: a command line that
                // picks another backend drops them.
                if (spec && *spec != "mtp") {
                    if (flags[f] == "--prompt-lookup") { continue; }
                    if (flags[f] == "--round-columns") {
                        ++f;
                        continue;
                    }
                }
                head.emplace_back(flags[f]);
            }
            // `--spec dflash2` or `--spec auto` alone on a profile without a drafter of its own:
            // the drafts of its DFlash2 configuration.
            if (spec && (*spec == "dflash2" || *spec == "auto") &&
                std::find(flags.begin(), flags.end(), "--draft-tokens") == flags.end()) {
                const auto drafts =
                    std::find(profile.dflash2.begin(), profile.dflash2.end(), "--draft-tokens");
                if (drafts != profile.dflash2.end()) {
                    head.insert(head.end(), drafts, drafts + 2);
                }
            }
        } else {
            rest.push_back(arg);
        }
    }
    const auto at =
        rest.begin() + std::min<std::ptrdiff_t>(2, static_cast<std::ptrdiff_t>(rest.size()));
    rest.insert(at, head.begin(), head.end());
    return rest;
}

} // namespace

std::vector<std::string_view> serve_profile_flags(std::string_view name, bool dflash2_drafter) {
    const ServeProfile& profile = find_profile(name);
    if (!dflash2_drafter || profile.dflash2.empty()) { return profile.flags; }
    std::vector<std::string_view> flags;
    for (std::size_t i = 0; i < profile.flags.size(); ++i) {
        if (profile.flags[i] == "--spec" || profile.flags[i] == "--draft-tokens") {
            ++i;
            continue;
        }
        flags.push_back(profile.flags[i]);
    }
    flags.insert(flags.end(), profile.dflash2.begin(), profile.dflash2.end());
    return flags;
}

std::string serve_usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " <model.ninfer> [--profile "
           "flash-next|flash-next-multi|flash-next-1gpu|27b|27b-16gb|35b-a3b|muse-glimmer] "
           "[--host H] "
           "[--port N] [--api-key KEY|--api-key-file FILE] "
           "[--model-id ID] [--max-context N] [--kv-capacity N|auto] [--max-concurrency N] "
           "[--max-pending-requests N] [--pending-timeout-ms N] [--decode-share F] "
           "[--prefill-chunk N|auto] [--kv-lease-window N] [--log-stats-interval-ms N] "
           "[--device N] [--tp 1|2 --devices A,B] "
           "[--context-cost-presets FILE] "
           "[--max-request-mib N] [--max-request-json-depth N] [--media-cache-mib N] "
           "[--media-live-mib N] "
           "[--constraint-max-kib N] [--constraint-max-depth N] [--constraint-max-items N] "
           "[--constraint-compile-timeout-ms N] [--constraint-compile-concurrency N] "
           "[--constraint-compile-wait-ms N] "
           "[--constraint-cache-mib N] [--constraint-round-budget-ms N] "
           "[--constraint-request-budget-ms N] [--constraint-round-allowance-ms N] "
           "[--constraint-matcher-mib N] [--constraint-json-strict on|off] "
           "[--media-preprocess-threads N] "
           "[--device-state-slots N] [--host-state-slots N] [--host-kv-mib N] "
           "[--disk-cache-dir DIR --disk-cache-gib N] [--disk-cache-min-free-gib N] "
           "[--disk-cache-idle-ms N] "
           "[--disk-cache-flush-seconds N] "
           "[--max-private-continuations N] [--max-shared-prefixes N] "
           "[--max-long-anchors-per-continuation N] [--turn-anchors N] [--no-endpoint-reuse] "
           "[--elastic] [--kv-grow N] [--kv-budget-gib G] [--kv-ram-active] "
           "[--kv-ram-region-tokens N] [--kv-ram-cache-blocks N] "
           "[--experts offload|resident] [--miss-split auto|calibrate|off] "
           "[--stream-min-tokens N] [--expert-cpu-threads N] [--expert-cpus LIST] "
           "[--expert-exclusive-layers N] [--gguf-hybrid-cost A,B,C] [--expert-half-life N] "
           "[--request-log-jsonl FILE] [--log-speculation-detail] "
           "[--log-speculation-detail-max-steps N] "
           "[--prefill-miss-dump DIR [--prefill-miss-min-tokens N] [--prefill-miss-min-match F]] "
           "[--unload-endpoints] [--idle-unload-seconds N] [--load-min-free-mib N|auto] "
           "[--unload-release-host] [--load-wait-seconds N] "
           "[--response-store-max-records N] [--response-store-max-mib N] "
           "[--kv-dtype bf16|int8|fp8|nvfp4|k8v4] [--spec mtp|dflash2|auto|off --draft-tokens N] "
           "[--loopcd off|hidden|logits|adaptive --loopcd-omega W [--loopcd-pass B]] "
           "[--rope-yarn-factor F] [--rope-original-max-position N] "
           "[--default-max-tokens N] [--default-thinking-budget N] "
           "[--answer-reserve N|--no-answer-reserve] [--default-reasoning-effort E] "
           "[--vision|--no-vision] [--vision-device N] [--max-vision-tokens N] "
           "[--max-prompt-vision-tokens N] [--no-cuda-graph] "
           "[--no-tp-mailbox] [--embedding-host] [--host-pinned-max-gib G] [--no-prefix-reuse] "
           "[--q8-a8 32|128] [--attn-pv-f16acc] [--tp-ar-payload fp16|int8] "
           "[--reasoning-close-retry|--no-reasoning-close-retry] "
           "[--reasoning-eos-guard|--no-reasoning-eos-guard] "
           "[--chat-template FILE] [--lm-head-draft] [--prompt-lookup] [--adaptive-draft N] "
           "[--round-columns N] "
           "[--no-thinking] "
           "[--preserve-thinking] "
           "[--cors] "
           "[--temperature F] [--top-p F] [--top-k N] [--min-p F] [--presence-penalty F] "
           "[--frequency-penalty F] [--seed N] [--greedy] [--mask-scripts LIST] "
           "[--log-level trace|debug|info|warning|error|critical|off]\n"
           "\n"
           "Serves OpenAI Responses/Chat Completions and Anthropic Messages endpoints.\n"
           "\n"
           "General:\n"
           "  --profile "
           "<flash-next|flash-next-multi|flash-next-1gpu|27b|27b-16gb|35b-a3b|muse-glimmer>\n"
           "    Apply the tested configuration of a model before the other flags, which override "
           "it (27b-16gb: one 16 GB GPU, 3-bit GSQ 27B artifact).\n"
           "    flash-next: " +
           profile_text("flash-next") +
           "\n"
           "    flash-next-multi: " +
           profile_text("flash-next-multi") +
           "\n"
           "    27b: " +
           profile_text("27b") +
           "\n"
           "    flash-next-1gpu: " +
           profile_text("flash-next-1gpu") +
           "\n"
           "    27b-16gb: " +
           profile_text("27b-16gb") +
           "\n"
           "    35b-a3b: " +
           profile_text("35b-a3b") +
           "\n"
           "    muse-glimmer: " +
           profile_text("muse-glimmer") +
           "\n"
           "  --model-id <ID>\n"
           "    Override the artifact metadata.name reported by the server.\n"
           "  --log-level <trace|debug|info|warning|error|critical|off>\n"
           "    Verbosity of the stderr log.\n"
           "    default: info\n"
           "  --log-stats-interval-ms <N>\n"
           "    Periodic throughput log interval in milliseconds; 0 disables periodic throughput "
           "logs.\n"
           "    default: 5000\n"
           "\n"
           "Serving:\n"
           "  --host <H>\n"
           "    Address to listen on.\n"
           "    default: 127.0.0.1\n"
           "  --port <N>\n"
           "    Port to listen on.\n"
           "    default: 8080\n"
           "  --api-key <KEY>, --api-key-file <FILE>\n"
           "    API key; --api-key-file reads the key from FILE (one trailing newline stripped).\n"
           "    Without --api-key or --api-key-file the key comes from NINFER_API_KEY when it is "
           "set.\n"
           "  --max-context <N>\n"
           "    Maximum context length in tokens.\n"
           "  --rope-yarn-factor <F>\n"
           "    YaRN RoPE context extension in [1,4], as Hugging Face's rope_type \"yarn\": "
           "raises the --max-context ceiling to the native window x F; 1 leaves RoPE unchanged.\n"
           "    default: 1\n"
           "  --rope-original-max-position <N>\n"
           "    The native window YaRN scales from (Hugging Face "
           "original_max_position_embeddings), used only with --rope-yarn-factor above 1.\n"
           "    default: 262144\n"
           "  --max-concurrency <N>\n"
           "    Maximum number of concurrent requests.\n"
           "  --max-pending-requests <N>\n"
           "    Maximum number of pending requests.\n"
           "  --pending-timeout-ms <N>\n"
           "    Timeout in milliseconds for pending requests.\n"
           "  --cors\n"
           "    Enable CORS.\n"
           "  --request-log-jsonl <FILE>\n"
           "    Append full-precision server/request records.\n"
           "\n"
           "Request limits:\n"
           "  --max-request-mib <N>\n"
           "    Maximum request body size in MiB, enforced before JSON parsing.\n"
           "    default: 384\n"
           "  --max-request-json-depth <N>\n"
           "    Maximum nested objects/arrays in a body or in tool-call arguments, checked before "
           "parsing.\n"
           "    default: " +
           std::to_string(kDefaultMaxRequestJsonDepth) +
           ", max: " + std::to_string(kMaximumMaxRequestJsonDepth) +
           "\n"
           "\n"
           "Structured output limits (docs/serving.md): a compilation runs at most "
           "--constraint-compile-timeout-ms once it holds one of --constraint-compile-concurrency "
           "slots, waited for at most --constraint-compile-wait-ms (then 429); a generating "
           "constrained request may spend --constraint-round-budget-ms of matcher time per decode "
           "round and --constraint-request-budget-ms plus --constraint-round-allowance-ms per "
           "round in total and keep --constraint-matcher-mib of matcher history, or it alone "
           "fails (0 disables a time or memory limit).\n"
           "  --constraint-max-kib <N>\n"
           "    Bound a schema, grammar, regex or choice list size in KiB before compilation.\n"
           "    default: 256\n"
           "  --constraint-max-depth <N>\n"
           "    Bound the depth of a schema before compilation.\n"
           "    default: 256, max: 1000\n"
           "  --constraint-max-items <N>\n"
           "    Bound the item count of a choice list before compilation.\n"
           "    default: 4096\n"
           "  --constraint-compile-timeout-ms <N>\n"
           "    Timeout in milliseconds for one compilation while it holds a concurrency slot.\n"
           "    default: 5000\n"
           "  --constraint-compile-concurrency <N>\n"
           "    Concurrent compilation slots.\n"
           "    default: 2\n"
           "  --constraint-compile-wait-ms <N>\n"
           "    Time in milliseconds to wait for a compilation slot before answering 429.\n"
           "    default: 30000\n"
           "  --constraint-cache-mib <N>\n"
           "    Cache size in MiB for compiled constraints.\n"
           "    default: 64\n"
           "  --constraint-round-budget-ms <N>\n"
           "    Matcher time budget in milliseconds per decode round for a constrained request; 0 "
           "disables.\n"
           "    default: 20\n"
           "  --constraint-request-budget-ms <N>\n"
           "    Total matcher time budget in milliseconds per request; 0 disables.\n"
           "    default: 1000\n"
           "  --constraint-round-allowance-ms <N>\n"
           "    Per-round allowance in milliseconds added to the request budget.\n"
           "    default: 5\n"
           "  --constraint-matcher-mib <N>\n"
           "    Matcher history size in MiB per constrained request; 0 disables.\n"
           "    default: 512\n"
           "  --constraint-json-strict <on|off>\n"
           "    On (default, as XGrammar/vLLM) closes JSON Schema objects without "
           "additionalProperties and arrays without items; off keeps literal JSON Schema.\n"
           "\n"
           "Media:\n"
           "  --media-cache-mib <N>\n"
           "    Retained media reuse cache in MiB; 0 disables retained media reuse.\n"
           "    default: 1024\n"
           "  --media-live-mib <N>\n"
           "    Bound all live BF16 patch payloads in MiB.\n"
           "    default: 2048\n"
           "  --media-preprocess-threads <N>\n"
           "    Media preprocessing workers; 0 is auto, at most 16 workers.\n"
           "    default: 0\n"
           "\n"
           "KV cache:\n"
           "  --kv-dtype <bf16|int8|fp8|nvfp4|k8v4>\n"
           "    KV cache data type.\n"
           "    default: bf16\n"
           "  --kv-capacity <N|auto>\n"
           "    KV capacity in tokens; auto leaves --vram-headroom-mib of sizing headroom.\n"
           "  --vram-headroom-mib <N>\n"
           "    VRAM in MiB that --kv-capacity auto leaves free after sizing the KV pool; requires "
           "auto.\n"
           "    default: " +
           std::to_string(kDefaultKvCapacityHeadroomBytes / (1024ULL * 1024ULL)) +
           "\n"
           "  --max-private-continuations <N>\n"
           "    Private continuation cache entries.\n"
           "    default: 2x concurrency\n"
           "  --max-shared-prefixes <N>\n"
           "    Shared prefix cache entries.\n"
           "    default: max(max-concurrency, 4)\n"
           "  --max-long-anchors-per-continuation <N>\n"
           "    Long anchors per continuation.\n"
           "    default: 2\n"
           "  --turn-anchors <N>\n"
           "    Private long anchors at the last N message boundaries before the final message, "
           "where a request that edits or replaces the final message resumes.\n"
           "    default: 0 at tp 2, on the Qwen4 models and on Inkling 2, 1 otherwise\n"
           "  --no-endpoint-reuse\n"
           "    Never resume from the end of the previous reply (a decode state): resume from the "
           "last prefill checkpoint and prefill the reply again, so a follow-up turn gives the "
           "same tokens whether or not the reply was still cached. Costs time to first token.\n"
           "  --kv-lease-window <N>\n"
           "    A request reserves its prompt plus N output tokens of Device KV and grows as its "
           "answer grows; 0 reserves the whole max_tokens at admission.\n"
           "    default: 4096\n"
           "  --device-state-slots <N>\n"
           "    Extra checkpoint capacity beyond active lanes.\n"
           "    default: max-concurrency\n"
           "  --host-state-slots <N>\n"
           "    Host state slots.\n"
           "    default: 8\n"
           "  --host-kv-mib <N>\n"
           "    Host KV tier size in MiB.\n"
           "    default: 8192\n"
           "\n"
           "Qwen4Exp:\n"
           "  --elastic\n"
           "    Enable on-demand KV backing; lends unused KV to the expert slot cache.\n"
           "  --kv-grow <N>\n"
           "    KV grow step in tokens for --elastic.\n"
           "    default: 8192\n"
           "  --kv-budget-gib <N>\n"
           "    Cap the KV of every request together, in GiB.\n"
           "  --kv-ram-active\n"
           "    Use pinned host RAM for the text attention KV, taken 8192 tokens at a time as "
           "conversations grow (at most --kv-capacity tokens), and copies only the indexer's "
           "selected blocks to the GPU (results unchanged).\n"
           "  --kv-ram-region-tokens <N>\n"
           "    With --kv-ram-active: tokens per layer of the VRAM staging region of a prefill; "
           "longer contexts stage the union of each chunk's selections (results unchanged; "
           "NINFER_KVRAM_REGION_TOKENS also sets it).\n"
           "    default: 262144\n"
           "  --kv-ram-cache-blocks <N>\n"
           "    With --kv-ram-active: 4-token blocks of the VRAM block cache per text attention "
           "layer, raised to hold one layer of --max-context; more keeps more of the indexer's "
           "past selections on the GPU for more VRAM (results unchanged; "
           "NINFER_KVRAM_CACHE_BLOCKS also sets it).\n"
           "    default: 4096\n"
           "  --experts <offload|resident>\n"
           "    Where the routed experts run: offload keeps the hot experts in a VRAM cache and "
           "computes the others on the CPU (Qwen3.8-Flash-Next); resident copies every expert to "
           "the GPUs at startup (each GPU its half at two GPUs), for MoE models whose experts fit "
           "them (Qwen4-35B-A3B).\n"
           "    default: offload\n"
           "  --miss-split <auto|calibrate|off>\n"
           "    Auto lets the GPU read part of each window's missing experts (best at one GPU); "
           "calibrate does the same with costs measured on this machine (GPU copy rate at startup, "
           "CPU time per expert over the first decode calls, logged); off keeps them all on the "
           "CPU.\n"
           "    default: off\n"
           "  --stream-min-tokens <N>\n"
           "    Prompt chunks of at least N tokens stream the non-resident experts to the GPU over "
           "PCIe; shorter ones compute them on the CPU; 0 never streams.\n"
           "    default: " +
           std::to_string(RoutedExpertOptions{}.stream_min_tokens) +
           "\n"
           "  --expert-cpu-threads <N>\n"
           "    CPU threads of the missing experts; default auto from the machine, logged at "
           "startup: max(6, cores/2, 2 per L3 domain), one per physical core with ggml block "
           "expert banks and with MXFP4 relu2 banks (Mistral 5).\n"
           "  --expert-cpus <LIST>\n"
           "    CPUs of the missing experts as taskset writes them (0-7,16): one thread per listed "
           "CPU, pinned in that order, SMT siblings allowed; replaces the automatic list and "
           "--expert-cpu-threads (same results; NINFER_HOST_MOE_CPUS also sets it).\n"
           "  --expert-exclusive-layers <N>\n"
           "    ggml block expert banks (64 GB edition): the first N layers keep the experts the "
           "GPUs hold at startup in VRAM only, without a page-locked RAM copy (less RAM; "
           "NINFER_QWEN4_EXCLUSIVE_LAYERS also sets it).\n"
           "    default: 0 (off)\n"
           "  --gguf-hybrid-cost <A,B,C>\n"
           "    ggml block expert banks on one GPU: cost model in microseconds of the prompt "
           "chunks' CPU share (A per expert, B per routed token of an expert on the CPU, C per "
           "expert copied over PCIe); slower RAM or a faster link want a smaller CPU share "
           "(NINFER_GGUF_HYBRID_COST also sets it).\n"
           "    default: 35,3.6,100\n"
           "  --expert-half-life <N>\n"
           "    Expert cache: half-life in routed tokens of the routing frequency that admits and "
           "evicts experts; shorter follows a change of topic sooner. Changes which experts the "
           "GPUs hold, so the tokens.\n"
           "    default: " +
           std::to_string(static_cast<int>(RoutedExpertOptions{}.half_life_tokens)) +
           "\n"
           "  --host-pinned-max-gib <N>\n"
           "    Keep at most N GiB of the host-mapped weights (Flash-Next expert banks) "
           "page-locked; the banks of the least used layers beyond it stay in pageable memory "
           "(CPU reads them in place, GPU copies go through a pinned staging ring, no prefill "
           "streaming on them).\n"
           "    Without it the whole page-locked allocation is tried first and the fallback "
           "starts only if the driver refuses it (Windows WDDM / WSL2 allow about half the RAM). "
           "Same results, slower where pageable; the Host KV planes of --kv-ram-active count in "
           "N (NINFER_HOST_PINNED_MAX_GIB also sets it).\n"
           "\n"
           "TP and devices:\n"
           "  --device <N>\n"
           "    CUDA device to run on.\n"
           "  --tp <1|2>, --devices <A,B>\n"
           "    Split the dense model across two GPUs (rank 0 on A) for ordinary, --spec mtp or "
           "--spec dflash2 --lm-head-draft decoding, with or without --vision, with bf16, int8 "
           "or nvfp4 KV.\n"
           "    Defaults device-state to max(2x concurrency, 8), private to max(2x concurrency, "
           "8) and the host tiers to 0 unless set (--profile 27b: 8 slots, 8192 MiB).\n"
           "  --no-tp-mailbox\n"
           "    Keep the captured --tp 2 all-reduces on cross-device copies.\n"
           "  --embedding-host\n"
           "    Use a single copy of the token embedding table in pinned host memory that every "
           "GPU reads in place over PCIe, instead of one copy per GPU: frees the table's VRAM "
           "(1.18 GiB per GPU on Qwen3.8-27B) for the KV pool, identical results. Inkling 2's "
           "DFlash2 selector codebooks go there too.\n"
           "  --context-cost-presets <FILE>\n"
           "    File with context cost presets.\n"
           "\n"
           "Speculative decoding:\n"
           "  --spec <mtp|dflash2|auto|off>\n"
           "    Speculative decoding mode. auto (Inkling 2, an artifact with the mtp and\n"
           "    dflash2 drafters): the drafter that proposes, or none, is chosen every round;\n"
           "    (Muse Glimmer, its dflash2 drafter): a round or an ordinary step, every step.\n"
           "  --draft-tokens <N>\n"
           "    Draft tokens per speculative step: 1..5 with mtp, 1..15 with dflash2,\n"
           "    1..7 with auto.\n"
           "  --lm-head-draft\n"
           "    Propose with the artifact's optimized proposal head.\n"
           "  --prompt-lookup\n"
           "    With --spec mtp: verify windows copied from an earlier repeat of the text\n"
           "    (prompt lookup) when they pay; changes rounding, not the method.\n"
           "  --adaptive-draft <N>\n"
           "    With --spec mtp: the MTP drafts N (1..7) tokens and a one-request round\n"
           "    verifies the window its drafts' probabilities and the measured round\n"
           "    costs favour; changes rounding, not the method.\n"
           "    With --spec dflash2: a one-request round drafts and verifies up to N\n"
           "    (1..15) tokens, as many as its recent acceptance and the measured round\n"
           "    costs favour; several requests keep --draft-tokens.\n"
           "  --round-columns <N>\n"
           "    With --spec mtp: a round of several requests verifies at most N columns\n"
           "    (1..64) when --draft-tokens + 1 each would be more, each request's window\n"
           "    the widest that fits and never below one draft; changes rounding, not the\n"
           "    method. default: 0 (off)\n"
           "\n"
           "Loop contrast (Inkling 2):\n"
           "  --loopcd <off|hidden|logits|adaptive>\n"
           "    Contrastive decoding against the state after an earlier pass of the looped\n"
           "    core: hidden extrapolates the coda's input away from it (no extra cost);\n"
           "    logits runs a second coda and head on it and pushes the logits away from\n"
           "    theirs (adaptive: by 1 - (p1 - p2) of each step's top two probabilities).\n"
           "    default: off\n"
           "  --loopcd-omega <W>\n"
           "    Strength (the largest with adaptive); 0 turns the contrast off. hidden and\n"
           "    logits need it.\n"
           "    default with adaptive: " +
           float_text(kDefaultAdaptiveLoopContrastStrength) +
           "\n"
           "  --loopcd-pass <B>\n"
           "    Reference pass, before the last (default 1).\n"
           "\n"
           "Prefill and response store:\n"
           "  --prefill-chunk <N|auto>\n"
           "    Prefill chunk size in tokens, a multiple of 128. auto: the widest of 8192, 4096, "
           "2048 and 1024 whose plan fits the KV capacity asked for (wider chunks prefill faster "
           "and take more VRAM; with --kv-capacity auto they leave fewer KV tokens); 1024 with "
           "routed experts offloaded to the host (wider prompt chunks run on lent expert slots) "
           "and on Inkling 2. The startup capacity line reports the chunk.\n"
           "    default: 1024 (--profile 35b-a3b: auto)\n"
           "  --decode-share <F>\n"
           "    While a prompt runs, the requests already decoding get F times the time of each "
           "prompt unit (at least one decode round per unit); 1 gives both equal time.\n"
           "    default: 0, max: 16\n"
           "  --q8-a8 <32|128>\n"
           "    Changes the numbers (opt-in): Flash-Next's dense Q8 projections of a prompt chunk "
           "run on int8 tensor cores, activations in groups of 32 or 128 values (prefill +7-8 %; "
           "NINFER_Q8_A8 also sets it).\n"
           "    default: off\n"
           "  --attn-pv-f16acc\n"
           "    Changes the numbers (opt-in): the INT8-KV prefill attention sums P x V of each "
           "64-key tile in FP16 (the 27B on long prompts: prefill +6 % at 16k, +25 % at 128k; "
           "NINFER_ATTN_PV_F16ACC=1 also sets it).\n"
           "    default: off\n"
           "  --tp-ar-payload <fp16|int8>\n"
           "    int8 changes the numbers (opt-in): at tp 2 Flash-Next's prefill exchange between "
           "the GPUs carries int8 codes with an FP16 scale per 32 rows (prefill +7-8 %; "
           "NINFER_TP_AR_PAYLOAD=int8 also sets it).\n"
           "    default: fp16\n"
           "  --prefill-miss-dump <DIR>\n"
           "    Diagnose prefix-reuse misses: when a request recomputes at least "
           "--prefill-miss-min-tokens prompt tokens, shares at least --prefill-miss-min-match of "
           "its prompt with one of the last 16 contexts, and either the server recomputed that "
           "many tokens identical to it or the client changed that many of its tokens, both "
           "texts, their token IDs and a summary.json with the divergence point go to a new "
           "directory under DIR (at most 64 per process; contains conversation text; off by "
           "default).\n"
           "  --prefill-miss-min-tokens <N>\n"
           "    Minimum recomputed prompt tokens to trigger a prefill miss dump.\n"
           "    default: 10000\n"
           "  --prefill-miss-min-match <F>\n"
           "    Minimum fraction of the prompt shared with a recent context to trigger a dump.\n"
           "    default: 0.5\n"
           "  --unload-endpoints\n"
           "    POST /unload frees the GPUs for another program: the retained conversations go to "
           "the disk cache (--disk-cache-dir) and the Engine is torn down inside the server, which "
           "keeps its port; POST /load, or the next request, builds it again as start-up does. "
           "/unload answers 409 while a request runs; /health reports the Engine's state.\n"
           "    default: off\n"
           "  --idle-unload-seconds <N>\n"
           "    Unload the Engine after N seconds without a request; the next request loads it "
           "(0 = never).\n"
           "    default: 0\n"
           "  --load-min-free-mib <N|auto>\n"
           "    A load (POST /load or a request to an unloaded Engine) first checks that every "
           "device has N MiB free, or with auto the device memory the first Engine took there "
           "less half its routed-expert slots (fewer slots still load) and 512 MiB (what other "
           "programs keep, a desktop), and answers 503 instead of failing mid-load.\n"
           "    default: off\n"
           "  --load-wait-seconds <N>\n"
           "    With --load-min-free-mib: a load short of device memory (another program still "
           "holds the GPUs) waits up to N seconds for it, checking every half second, before "
           "answering 503; a request that loads the Engine waits with it.\n"
           "    default: 0\n"
           "  --unload-release-host\n"
           "    An unload also frees the page-locked host weights (Flash-Next's expert banks, the "
           "--embedding-host table); by default they stay page-locked and the next load reuses "
           "them instead of reading them from the artifact again.\n"
           "    default: off\n"
           "  --response-store-max-records <N>\n"
           "    Maximum records in the process-local Responses state store.\n"
           "    default: " +
           std::to_string(kDefaultResponseStoreRecords) +
           "\n"
           "  --response-store-max-mib <N>\n"
           "    Maximum size in MiB of the process-local Responses state store.\n"
           "    default: " +
           std::to_string(kDefaultResponseStoreBytes >> 20) +
           "\n"
           "\n"
           "Defaults and thinking:\n"
           "  --default-max-tokens <N>\n"
           "    Default output limit per request when omitted.\n"
           "    default: the context left after the prompt\n"
           "  --default-thinking-budget <N>\n"
           "    Cap model-origin thinking for enabled requests; control tokens count toward the "
           "request output limit.\n"
           "  --answer-reserve <N>, --no-answer-reserve\n"
           "    A thinking request with no budget closes its thinking N tokens before its output "
           "limit (the request's max tokens or the context left, whichever is smaller), so the "
           "answer fits; at most half the limit, none under 256 tokens. N >= 128.\n"
           "    default: 8000\n"
           "  --default-reasoning-effort <E>\n"
           "    Effort of a request that names none: minimal, low, medium, high, xhigh or max, "
           "resolved per model as a request's effort; Inkling 2 also takes a number in "
           "(0, 0.99]. It does not turn thinking on.\n"
           "    default: the chat template's\n"
           "  --no-thinking\n"
           "    Disable thinking.\n"
           "  --preserve-thinking\n"
           "    Enable retaining closed-turn assistant reasoning in later prompts.\n"
           "  --reasoning-close-retry, --no-reasoning-close-retry\n"
           "    Enable closing a reply that ends with the model's terminal token inside its "
           "thinking (or right after </think> with blank content and no tool call) with "
           "the chat format's close (\"\\n</think>\\n\\n\", Qwen4 \"</think>\") and continuing "
           "once (on by default).\n"
           "  --reasoning-eos-guard, --no-reasoning-eos-guard\n"
           "    Enable the guard that the first token of a reply that starts in thinking is never "
           "a terminal token; a terminal draw is redrawn without them (on by default).\n"
           "\n"
           "Vision:\n"
           "  --vision, --no-vision\n"
           "    Enable media and load the fixed Vision GPU allocations.\n"
           "  --vision-device <N>\n"
           "    CUDA device that holds the Vision tower and encodes; must equal --device on one "
           "GPU and be one of --devices with --tp 2, where the other GPU only receives the "
           "encoded embeddings.\n"
           "    default: rank 0's device\n"
           "  --max-vision-tokens <N>\n"
           "    Cap the merged Vision tokens of one image or video item; larger media are "
           "resized and the encode workspace is planned for N.\n"
           "    min: 64, max: 16384, default: 16384 (Inkling 2: 4096)\n"
           "  --max-prompt-vision-tokens <N>\n"
           "    Cap the merged Vision tokens of all images and videos in one prompt; a prompt over "
           "it gets HTTP 400 media_budget_exceeded. Its prepared patches (12 KiB per token, "
           "Inkling 2 9600 bytes) stay in host memory until encoded, so one prompt at N needs "
           "N times that of --media-live-mib, checked at startup.\n"
           "    min: --max-vision-tokens, default: 32768\n"
           "\n"
           "Disk cache:\n"
           "  --disk-cache-dir <DIR>\n"
           "    Enable the disk tier of the context cache in DIR; requires --disk-cache-gib (off "
           "by default).\n"
           "    Retained conversations are written after --disk-cache-idle-ms of inactivity and on "
           "SIGTERM/SIGINT; after a restart a prompt that begins with a saved conversation loads "
           "it from disk instead of prefilling it.\n"
           "    KV is stored in 256-token blocks addressed by the prefix, written once and shared "
           "between turns and conversations. Records carry a validity key (artifact, executable, "
           "KV dtype, tp, speculative mode, layouts): another key is ignored. One directory per "
           "server (locked).\n"
           "  --disk-cache-gib <N>\n"
           "    Disk cache size in GiB in DIR (least recently used out); used with "
           "--disk-cache-dir.\n"
           "  --disk-cache-min-free-gib <N>\n"
           "    Keep N GiB free on the file system; the cache evicts, then skips saves.\n"
           "    default: max(10 GiB, 5%)\n"
           "  --disk-cache-idle-ms <N>\n"
           "    Write retained conversations after N ms of inactivity; 0 only at shutdown.\n"
           "    default: 5000\n"
           "  --disk-cache-flush-seconds <N>\n"
           "    Maximum flush time in seconds on SIGTERM/SIGINT.\n"
           "    default: 60\n"
           "\n"
           "Sampling: the defaults come from the resolved thinking mode; server flags and request "
           "fields override single values.\n"
           "  --temperature <F>\n"
           "    Sampling temperature.\n"
           "  --top-p <F>\n"
           "    Nucleus sampling probability.\n"
           "  --top-k <N>\n"
           "    Top-k sampling.\n"
           "  --min-p <F>\n"
           "    Minimum probability threshold.\n"
           "  --presence-penalty <F>\n"
           "    Presence penalty.\n"
           "  --frequency-penalty <F>\n"
           "    Frequency penalty.\n"
           "  --seed <N>\n"
           "    Random seed.\n"
           "  --greedy\n"
           "    Force temperature 0 (exact argmax).\n"
           "  --mask-scripts <LIST>\n"
           "    Never write characters of these scripts, in the thinking and in the answer: "
           "none, non-latin (all the groups) or a comma-separated list of cjk, cyrillic, "
           "armenian, hebrew, arabic, indic, thai-lao. Latin, Greek, digits, punctuation, "
           "symbols, math, emoji and the chat format's special tokens stay allowed. Do not turn "
           "it on for users who write in those scripts. Qwen models only.\n"
           "    default: none\n"
           "\n"
           "Misc:\n"
           "  --no-cuda-graph\n"
           "    Disable CUDA graphs.\n"
           "  --no-prefix-reuse\n"
           "    Disable compatible-prefix caching (enabled by default).\n"
           "  --chat-template <FILE>\n"
           "    Jinja chat template used instead of the one in the artifact.\n"
           "  --log-speculation-detail\n"
           "    Add the per-step accepted draft lengths and the output/prompt 4-gram overlap to "
           "every request_done record (requires --request-log-jsonl; off by default).\n"
           "  --log-speculation-detail-max-steps <N>\n"
           "    Cap speculation detail records per request; longer requests are marked truncated.\n"
           "    default: " +
           std::to_string(kDefaultSpeculationDetailMaxSteps) +
           ", max: " + std::to_string(kMaximumSpeculationDetailMaxSteps) + "\n";
}

ServeOptions parse_serve_options(int argc, char** argv) {
    ServeOptions options;
    options.startup_argv.reserve(static_cast<std::size_t>(argc));
    bool redact_next = false;
    for (int i = 0; i < argc; ++i) {
        if (redact_next) {
            options.startup_argv.emplace_back("<redacted>");
            redact_next = false;
            continue;
        }
        options.startup_argv.emplace_back(argv[i] == nullptr ? "" : argv[i]);
        redact_next = options.startup_argv.back() == "--api-key";
    }
    bool default_max_tokens_explicit = false;
    bool api_key_explicit            = false;
    std::optional<std::string> api_key_file;
    bool kv_capacity_explicit      = false;
    bool context_capacity_explicit = false;
    bool device_explicit           = false;
    bool host_state_explicit       = false;
    bool host_kv_explicit          = false;
    bool detail_steps_explicit     = false;
    bool prefill_miss_tuned        = false;
    std::optional<std::size_t> vram_headroom_mib;
    std::optional<float> loopcd_omega;
    if (argc >= 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        options.help_requested = true;
        return options;
    }
    if (argc < 2) { throw std::invalid_argument("artifact path is required"); }
    std::vector<std::string> expanded = expand_profiles(argc, argv);
    std::vector<char*> expanded_argv;
    expanded_argv.reserve(expanded.size());
    for (std::string& arg : expanded) { expanded_argv.push_back(arg.data()); }
    argc                  = static_cast<int>(expanded_argv.size());
    argv                  = expanded_argv.data();
    options.artifact_path = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string arg    = argv[i];
        const auto require_value = [&](const char* flag) -> const char* {
            if (++i >= argc) { throw std::invalid_argument(std::string(flag) + " needs a value"); }
            return argv[i];
        };
        if (arg == "--host") {
            options.host = require_value("--host");
        } else if (arg == "--port") {
            options.port = parse_nonnegative_int(require_value("--port"), "port");
        } else if (arg == "--api-key") {
            options.api_key  = require_value("--api-key");
            api_key_explicit = true;
        } else if (arg == "--api-key-file") {
            api_key_file = require_value("--api-key-file");
        } else if (arg == "--model-id") {
            options.model_id_override = require_value("--model-id");
            if (options.model_id_override->empty()) {
                throw std::invalid_argument("--model-id must not be empty");
            }
        } else if (arg == "--max-context") {
            options.max_context = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-context"), "max-context"));
        } else if (arg == "--kv-capacity") {
            options.kv_capacity  = parse_kv_capacity(require_value("--kv-capacity"));
            kv_capacity_explicit = true;
        } else if (arg == "--vram-headroom-mib") {
            vram_headroom_mib =
                product::parse_vram_headroom_mib(require_value("--vram-headroom-mib"));
        } else if (arg == "--max-concurrency") {
            options.max_concurrency = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-concurrency"), "max-concurrency"));
        } else if (arg == "--max-pending-requests") {
            options.max_pending_requests = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--max-pending-requests"), "max-pending-requests"));
        } else if (arg == "--decode-share") {
            const std::string value = require_value("--decode-share");
            double share            = -1.0;
            try {
                share = std::stod(value);
            } catch (const std::exception&) {
                throw std::invalid_argument("--decode-share must be a number");
            }
            if (!(share >= 0.0 && share <= 16.0)) {
                throw std::invalid_argument("--decode-share must be in [0,16]");
            }
            options.decode_share = static_cast<float>(share);
        } else if (arg == "--max-request-json-depth") {
            options.max_request_json_depth = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--max-request-json-depth"), "max-request-json-depth"));
        } else if (arg == "--constraint-max-kib") {
            const std::uint64_t kib =
                parse_u64(require_value("--constraint-max-kib"), "constraint-max-kib");
            if (kib == 0 || kib > (1ULL << 20)) {
                throw std::invalid_argument("--constraint-max-kib must be in [1,1048576]");
            }
            options.constraint_limits.max_bytes = static_cast<std::size_t>(kib << 10);
        } else if (arg == "--constraint-max-depth") {
            options.constraint_limits.max_depth = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--constraint-max-depth"), "constraint-max-depth"));
        } else if (arg == "--constraint-max-items") {
            options.constraint_limits.max_items = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--constraint-max-items"), "constraint-max-items"));
        } else if (arg == "--constraint-compile-timeout-ms") {
            options.constraint_limits.compile_timeout_ms = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--constraint-compile-timeout-ms"),
                                      "constraint-compile-timeout-ms"));
        } else if (arg == "--constraint-compile-concurrency") {
            options.constraint_limits.compile_concurrency = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--constraint-compile-concurrency"),
                                      "constraint-compile-concurrency"));
        } else if (arg == "--constraint-compile-wait-ms") {
            options.constraint_limits.compile_wait_ms =
                static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--constraint-compile-wait-ms"), "constraint-compile-wait-ms"));
        } else if (arg == "--constraint-cache-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--constraint-cache-mib"), "constraint-cache-mib");
            if (mib == 0 || mib > (1ULL << 20)) {
                throw std::invalid_argument("--constraint-cache-mib must be in [1,1048576]");
            }
            options.constraint_limits.cache_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--constraint-json-strict") {
            const std::string value = require_value("--constraint-json-strict");
            if (value != "on" && value != "off") {
                throw std::invalid_argument("--constraint-json-strict must be on or off");
            }
            options.constraint_limits.json_strict = value == "on";
        } else if (arg == "--constraint-matcher-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--constraint-matcher-mib"), "constraint-matcher-mib");
            if (mib > (1ULL << 20)) {
                throw std::invalid_argument("--constraint-matcher-mib must be at most 1048576");
            }
            options.constraint_limits.matcher_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--constraint-round-budget-ms") {
            options.constraint_limits.round_budget_ms =
                static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--constraint-round-budget-ms"), "constraint-round-budget-ms"));
        } else if (arg == "--constraint-request-budget-ms") {
            options.constraint_limits.request_budget_ms = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--constraint-request-budget-ms"),
                                      "constraint-request-budget-ms"));
        } else if (arg == "--constraint-round-allowance-ms") {
            options.constraint_limits.round_allowance_ms = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--constraint-round-allowance-ms"),
                                      "constraint-round-allowance-ms"));
        } else if (arg == "--pending-timeout-ms") {
            options.pending_timeout_ms = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--pending-timeout-ms"), "pending-timeout-ms"));
        } else if (arg == "--kv-lease-window") {
            options.kv_lease_window_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--kv-lease-window"), "kv-lease-window"));
        } else if (arg == "--prefill-chunk") {
            options.prefill_chunk = parse_prefill_chunk(require_value("--prefill-chunk"));
        } else if (arg == "--context-cost-presets") {
            options.context_cost_presets = require_value("--context-cost-presets");
            if (options.context_cost_presets.empty()) {
                throw std::invalid_argument("--context-cost-presets must not be empty");
            }
        } else if (arg == "--log-stats-interval-ms") {
            options.log_stats_interval_ms = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--log-stats-interval-ms"), "log-stats-interval-ms"));
        } else if (arg == "--max-request-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--max-request-mib"), "max-request-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--max-request-mib is out of range");
            }
            options.max_request_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-cache-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-cache-mib"), "media-cache-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-cache-mib is out of range");
            }
            options.media_cache_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-live-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-live-mib"), "media-live-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-live-mib is out of range");
            }
            options.media_live_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-preprocess-threads") {
            const int threads = parse_nonnegative_int(require_value("--media-preprocess-threads"),
                                                      "media-preprocess-threads");
            if (threads > 64) {
                throw std::invalid_argument("--media-preprocess-threads must be in [0,64]");
            }
            options.media_preprocess_threads = static_cast<std::uint32_t>(threads);
        } else if (arg == "--device-state-slots") {
            options.context_cache.device_state_slots = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--device-state-slots"), "device-state-slots"));
            context_capacity_explicit = true;
        } else if (arg == "--host-state-slots") {
            options.context_cache.host_state_slots = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--host-state-slots"), "host-state-slots"));
            context_capacity_explicit = true;
            host_state_explicit       = true;
        } else if (arg == "--host-kv-mib") {
            const std::uint64_t mib = parse_u64(require_value("--host-kv-mib"), "host-kv-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--host-kv-mib is out of range");
            }
            options.context_cache.host_kv_capacity_bytes = static_cast<std::size_t>(mib << 20);
            context_capacity_explicit                    = true;
            host_kv_explicit                             = true;
        } else if (arg == "--disk-cache-dir") {
            options.context_cache.disk_directory = require_value("--disk-cache-dir");
            if (options.context_cache.disk_directory.empty()) {
                throw std::invalid_argument("--disk-cache-dir must not be empty");
            }
        } else if (arg == "--disk-cache-gib") {
            const std::uint64_t gib =
                parse_u64(require_value("--disk-cache-gib"), "disk-cache-gib");
            if (gib == 0 || gib > (1ULL << 20)) {
                throw std::invalid_argument("--disk-cache-gib must be in [1,1048576]");
            }
            options.context_cache.disk_capacity_bytes = gib << 30;
        } else if (arg == "--disk-cache-min-free-gib") {
            const std::uint64_t gib =
                parse_u64(require_value("--disk-cache-min-free-gib"), "disk-cache-min-free-gib");
            if (gib > (1ULL << 20)) {
                throw std::invalid_argument("--disk-cache-min-free-gib must be in [0,1048576]");
            }
            options.context_cache.disk_min_free_bytes = gib << 30;
        } else if (arg == "--disk-cache-idle-ms") {
            const std::uint64_t ms =
                parse_u64(require_value("--disk-cache-idle-ms"), "disk-cache-idle-ms");
            if (ms > 86400000ULL) {
                throw std::invalid_argument("--disk-cache-idle-ms must be at most 86400000");
            }
            options.context_cache.disk_idle_ms = static_cast<std::uint32_t>(ms);
        } else if (arg == "--disk-cache-flush-seconds") {
            const std::uint64_t seconds =
                parse_u64(require_value("--disk-cache-flush-seconds"), "disk-cache-flush-seconds");
            if (seconds > 3600) {
                throw std::invalid_argument("--disk-cache-flush-seconds must be at most 3600");
            }
            options.context_cache.disk_flush_seconds = static_cast<std::uint32_t>(seconds);
        } else if (arg == "--max-private-continuations") {
            options.context_cache.max_private_continuations =
                static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--max-private-continuations"), "max-private-continuations"));
            context_capacity_explicit = true;
        } else if (arg == "--max-shared-prefixes") {
            options.context_cache.max_shared_prefixes =
                static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--max-shared-prefixes"), "max-shared-prefixes"));
            context_capacity_explicit = true;
        } else if (arg == "--max-long-anchors-per-continuation") {
            options.context_cache.max_long_anchors_per_continuation = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-long-anchors-per-continuation"),
                                      "max-long-anchors-per-continuation"));
            context_capacity_explicit = true;
        } else if (arg == "--elastic") {
            options.elastic_kv.enabled = true;
        } else if (arg == "--kv-ram-active") {
            options.kv_ram_active = true;
        } else if (arg == "--kv-ram-region-tokens") {
            const int tokens = parse_nonnegative_int(require_value("--kv-ram-region-tokens"),
                                                     "kv-ram-region-tokens");
            if (tokens < 1 || tokens > (1 << 30)) {
                throw std::invalid_argument("--kv-ram-region-tokens must be 1..1073741824");
            }
            options.kv_ram_region_tokens = static_cast<std::uint32_t>(tokens);
        } else if (arg == "--kv-ram-cache-blocks") {
            const int blocks = parse_nonnegative_int(require_value("--kv-ram-cache-blocks"),
                                                     "kv-ram-cache-blocks");
            if (blocks < 1 || blocks > (1 << 24)) {
                throw std::invalid_argument("--kv-ram-cache-blocks must be 1..16777216");
            }
            options.kv_ram_cache_blocks = static_cast<std::uint32_t>(blocks);
        } else if (arg == "--kv-grow") {
            options.elastic_kv.grow_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--kv-grow"), "kv-grow"));
            if (options.elastic_kv.grow_tokens == 0) {
                throw std::invalid_argument("--kv-grow must be positive");
            }
        } else if (arg == "--kv-budget-gib") {
            const std::string value = require_value("--kv-budget-gib");
            double gib              = 0.0;
            try {
                gib = std::stod(value);
            } catch (const std::exception&) {
                throw std::invalid_argument("--kv-budget-gib must be a number");
            }
            if (!(gib > 0.0)) { throw std::invalid_argument("--kv-budget-gib must be positive"); }
            options.elastic_kv.kv_budget_bytes = static_cast<std::size_t>(gib * 1073741824.0);
        } else if (arg == "--experts") {
            const std::string value = require_value("--experts");
            if (value == "offload") {
                options.experts = RoutedExpertBackend::Offload;
            } else if (value == "resident") {
                options.experts = RoutedExpertBackend::Resident;
            } else {
                throw std::invalid_argument("--experts must be offload or resident");
            }
        } else if (arg == "--miss-split") {
            const std::string value      = require_value("--miss-split");
            options.miss_split_calibrate = false;
            if (value == "auto") {
                options.miss_split = MissSplitMode::Auto;
            } else if (value == "calibrate") {
                options.miss_split           = MissSplitMode::Auto;
                options.miss_split_calibrate = true;
            } else if (value == "off") {
                options.miss_split = MissSplitMode::Off;
            } else {
                throw std::invalid_argument("--miss-split must be auto, calibrate or off");
            }
        } else if (arg == "--expert-cpu-threads") {
            const int n =
                parse_nonnegative_int(require_value("--expert-cpu-threads"), "expert-cpu-threads");
            if (n < 1 || n > 64) {
                throw std::invalid_argument("--expert-cpu-threads must be 1..64");
            }
            options.expert_cpu_threads = static_cast<std::uint32_t>(n);
        } else if (arg == "--expert-cpus") {
            try {
                options.expert_cpus = ops::host::parse_cpu_list(require_value("--expert-cpus"));
            } catch (const std::invalid_argument& error) {
                throw std::invalid_argument(std::string("--expert-cpus: ") + error.what());
            }
        } else if (arg == "--expert-exclusive-layers") {
            options.expert_exclusive_layers = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--expert-exclusive-layers"), "expert-exclusive-layers"));
        } else if (arg == "--gguf-hybrid-cost") {
            const std::string value = require_value("--gguf-hybrid-cost");
            std::array<double, 3> cost{};
            char tail = 0;
            if (std::sscanf(value.c_str(), "%lf,%lf,%lf%c", &cost[0], &cost[1], &cost[2], &tail) !=
                    3 ||
                !(cost[0] >= 0.0) || !(cost[1] >= 0.0) || !(cost[2] > 0.0) ||
                !std::isfinite(cost[0]) || !std::isfinite(cost[1]) || !std::isfinite(cost[2])) {
                throw std::invalid_argument("--gguf-hybrid-cost must be A,B,C microseconds "
                                            "(A, B >= 0, C > 0)");
            }
            options.gguf_hybrid_cost = cost;
        } else if (arg == "--expert-half-life") {
            const std::string value = require_value("--expert-half-life");
            double tokens           = 0.0;
            try {
                tokens = std::stod(value);
            } catch (const std::exception&) {
                throw std::invalid_argument("--expert-half-life must be a number");
            }
            if (!(tokens > 0.0) || !std::isfinite(tokens)) {
                throw std::invalid_argument("--expert-half-life must be a number of tokens > 0");
            }
            options.expert_half_life = static_cast<float>(tokens);
        } else if (arg == "--stream-min-tokens") {
            options.stream_min_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--stream-min-tokens"), "stream-min-tokens"));
        } else if (arg == "--turn-anchors") {
            options.turn_anchors = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--turn-anchors"), "turn-anchors"));
        } else if (arg == "--request-log-jsonl") {
            options.request_log_jsonl = require_value("--request-log-jsonl");
            if (options.request_log_jsonl.empty()) {
                throw std::invalid_argument("--request-log-jsonl must not be empty");
            }
        } else if (arg == "--unload-endpoints") {
            options.unload_endpoints = true;
        } else if (arg == "--load-wait-seconds") {
            options.load_wait_seconds = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--load-wait-seconds"), "load-wait-seconds"));
        } else if (arg == "--unload-release-host") {
            options.unload_release_host = true;
        } else if (arg == "--idle-unload-seconds") {
            options.idle_unload_seconds = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--idle-unload-seconds"), "idle-unload-seconds"));
        } else if (arg == "--load-min-free-mib") {
            const std::string value = require_value("--load-min-free-mib");
            if (value == "auto") {
                options.load_min_free_auto = true;
                options.load_min_free_mib.reset();
            } else {
                options.load_min_free_mib = static_cast<std::uint64_t>(
                    parse_nonnegative_int(value.c_str(), "load-min-free-mib"));
                options.load_min_free_auto = false;
            }
        } else if (arg == "--prefill-miss-dump") {
            options.prefill_miss_dump_dir = require_value("--prefill-miss-dump");
            if (options.prefill_miss_dump_dir.empty()) {
                throw std::invalid_argument("--prefill-miss-dump must not be empty");
            }
        } else if (arg == "--prefill-miss-min-tokens") {
            const int tokens = parse_nonnegative_int(require_value("--prefill-miss-min-tokens"),
                                                     "prefill-miss-min-tokens");
            if (tokens == 0) {
                throw std::invalid_argument("--prefill-miss-min-tokens must be positive");
            }
            options.prefill_miss_min_tokens = static_cast<std::uint32_t>(tokens);
            prefill_miss_tuned              = true;
        } else if (arg == "--prefill-miss-min-match") {
            options.prefill_miss_min_match = parse_float_in(
                require_value("--prefill-miss-min-match"), "prefill-miss-min-match", 0.0f, 1.0f);
            prefill_miss_tuned = true;
        } else if (arg == "--log-speculation-detail") {
            options.log_speculation_detail = true;
        } else if (arg == "--log-speculation-detail-max-steps") {
            const std::uint64_t steps =
                parse_u64(require_value("--log-speculation-detail-max-steps"),
                          "log-speculation-detail-max-steps");
            if (steps == 0 || steps > kMaximumSpeculationDetailMaxSteps) {
                throw std::invalid_argument("--log-speculation-detail-max-steps must be in [1," +
                                            std::to_string(kMaximumSpeculationDetailMaxSteps) +
                                            "]");
            }
            options.speculation_detail_max_steps = static_cast<std::uint32_t>(steps);
            detail_steps_explicit                = true;
        } else if (arg == "--response-store-max-records") {
            const int records = parse_nonnegative_int(require_value("--response-store-max-records"),
                                                      "response-store-max-records");
            if (records == 0) {
                throw std::invalid_argument("--response-store-max-records must be positive");
            }
            options.response_store_max_records = static_cast<std::size_t>(records);
        } else if (arg == "--response-store-max-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--response-store-max-mib"), "response-store-max-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--response-store-max-mib is out of range");
            }
            options.response_store_max_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--device") {
            options.device  = parse_nonnegative_int(require_value("--device"), "device");
            device_explicit = true;
        } else if (arg == "--tp") {
            options.tp = product::parse_tp(require_value("--tp"));
        } else if (arg == "--devices") {
            options.devices = product::parse_devices(require_value("--devices"));
        } else if (arg == "--rope-yarn-factor") {
            options.rope_yarn_factor = std::stof(require_value("--rope-yarn-factor"));
            // The attention visible-keys ceiling cannot serve a factor above 4: it is refused at
            // the command line, not at engine start.
            if (!(options.rope_yarn_factor >= 1.0F) || options.rope_yarn_factor > 4.0F) {
                throw std::invalid_argument(
                    "--rope-yarn-factor must be in [1,4] (1 disables YaRN; 4 is the attention "
                    "visible-keys ceiling)");
            }
        } else if (arg == "--rope-original-max-position") {
            options.rope_original_max_position = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--rope-original-max-position"), "rope-original-max-position"));
            if (options.rope_original_max_position == 0) {
                throw std::invalid_argument("--rope-original-max-position must be positive");
            }
        } else if (arg == "--kv-dtype") {
            options.kv_cache = product::parse_kv_dtype(require_value("--kv-dtype"));
        } else if (arg == "--spec") {
            product::set_speculative_backend(options.speculative, require_value("--spec"));
        } else if (arg == "--draft-tokens") {
            options.speculative.draft_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--draft-tokens"), "draft-tokens"));
        } else if (arg == "--loopcd") {
            const std::string_view mode = require_value("--loopcd");
            if (mode != "off" && mode != "hidden" && mode != "logits" && mode != "adaptive") {
                throw std::invalid_argument("--loopcd must be off, hidden, logits or adaptive");
            }
            options.loop_contrast.mode     = mode == "off"      ? LoopContrast::Off
                                             : mode == "hidden" ? LoopContrast::Hidden
                                                                : LoopContrast::Logits;
            options.loop_contrast.adaptive = mode == "adaptive";
        } else if (arg == "--loopcd-omega") {
            loopcd_omega =
                parse_float_in(require_value("--loopcd-omega"), "loopcd-omega", 0.0f, 4.0f);
        } else if (arg == "--loopcd-pass") {
            options.loop_contrast.reference_pass = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--loopcd-pass"), "loopcd-pass"));
        } else if (arg == "--default-max-tokens") {
            options.default_max_tokens =
                parse_nonnegative_int(require_value("--default-max-tokens"), "default-max-tokens");
            default_max_tokens_explicit = true;
        } else if (arg == "--default-thinking-budget") {
            const std::uint64_t budget =
                parse_u64(require_value("--default-thinking-budget"), "default-thinking-budget");
            if (budget == 0 || budget > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("--default-thinking-budget is out of range");
            }
            options.default_thinking_budget = static_cast<std::uint32_t>(budget);
        } else if (arg == "--answer-reserve") {
            const std::uint64_t reserve =
                parse_u64(require_value("--answer-reserve"), "answer-reserve");
            if (reserve < ninfer::kMinimumAnswerReserve ||
                reserve > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("--answer-reserve is out of range (at least " +
                                            std::to_string(ninfer::kMinimumAnswerReserve) + ")");
            }
            options.answer_reserve = static_cast<std::uint32_t>(reserve);
        } else if (arg == "--no-answer-reserve") {
            options.answer_reserve = 0;
        } else if (arg == "--default-reasoning-effort") {
            const std::string effort = require_value("--default-reasoning-effort");
            const auto name          = parse_requested_reasoning_effort(effort);
            if (name == RequestedReasoningEffort::None || name == RequestedReasoningEffort::Off) {
                throw std::invalid_argument("--default-reasoning-effort " + effort +
                                            ": use --no-thinking to turn thinking off");
            }
            if (name == RequestedReasoningEffort::Adaptive) {
                throw std::invalid_argument("--default-reasoning-effort adaptive leaves the effort "
                                            "to the template: omit the option");
            }
            if (name) {
                options.default_reasoning_effort = *name;
                options.default_reasoning_effort_level.reset();
            } else {
                // A double, so that 0.7 reaches the template as 0.7.
                char* end          = nullptr;
                const double level = std::strtod(effort.c_str(), &end);
                // 0 is thinking off, which --no-thinking sets.
                if (end == effort.c_str() || *end != '\0' || !(level > 0.0 && level <= 0.99)) {
                    throw std::invalid_argument("--default-reasoning-effort: " + effort +
                                                " is neither an effort name nor a number in "
                                                "(0, 0.99]");
                }
                options.default_reasoning_effort_level = level;
                options.default_reasoning_effort.reset();
            }
        } else if (arg == "--vision") {
            options.enable_vision = true;
        } else if (arg == "--no-vision") { // also drops a profile's Vision device and token caps
            options.enable_vision = false;
            options.vision_device.reset();
            options.max_vision_tokens.reset();
            options.max_prompt_vision_tokens.reset();
        } else if (arg == "--vision-device") {
            options.vision_device = product::parse_device_id(require_value("--vision-device"));
        } else if (arg == "--max-vision-tokens") {
            options.max_vision_tokens =
                product::parse_max_vision_tokens(require_value("--max-vision-tokens"));
        } else if (arg == "--max-prompt-vision-tokens") {
            options.max_prompt_vision_tokens = product::parse_max_prompt_vision_tokens(
                require_value("--max-prompt-vision-tokens"));
        } else if (arg == "--no-cuda-graph") {
            options.use_cuda_graph = false;
        } else if (arg == "--no-tp-mailbox") {
            options.tp_mailbox = false;
        } else if (arg == "--embedding-host") {
            options.embedding_host = true;
        } else if (arg == "--host-pinned-max-gib") {
            const std::string value = require_value("--host-pinned-max-gib");
            const auto bytes        = parse_positive_gib(value.c_str());
            if (!bytes) {
                throw std::invalid_argument("--host-pinned-max-gib must be a number of GiB "
                                            "representing at least 1 byte and less than 16 EiB");
            }
            options.host_pinned_max_bytes = *bytes;
        } else if (arg == "--q8-a8") {
            const std::string_view value = require_value("--q8-a8");
            if (value != "32" && value != "128") {
                throw std::invalid_argument("--q8-a8 must be 32 or 128");
            }
            options.lossy_prefill.q8_a8 = value == "32" ? 32 : 128;
        } else if (arg == "--attn-pv-f16acc") {
            options.lossy_prefill.attn_pv_f16acc = true;
        } else if (arg == "--tp-ar-payload") {
            const std::string_view value = require_value("--tp-ar-payload");
            if (value != "fp16" && value != "int8") {
                throw std::invalid_argument("--tp-ar-payload must be fp16 or int8");
            }
            options.lossy_prefill.tp_ar_payload_int8 = value == "int8";
        } else if (arg == "--no-prefix-reuse") {
            options.allow_prefix_reuse = false;
        } else if (arg == "--no-endpoint-reuse") {
            options.context_cache.resume_session_endpoints = false;
        } else if (arg == "--reasoning-close-retry") {
            options.reasoning_close_retry = true;
        } else if (arg == "--no-reasoning-close-retry") {
            options.reasoning_close_retry = false;
        } else if (arg == "--reasoning-eos-guard") {
            options.reasoning_eos_guard = true;
        } else if (arg == "--no-reasoning-eos-guard") {
            options.reasoning_eos_guard = false;
        } else if (arg == "--prompt-lookup") {
            options.speculative.prompt_lookup = true;
        } else if (arg == "--adaptive-draft") {
            options.speculative.adaptive_drafts = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--adaptive-draft"), "adaptive-draft"));
        } else if (arg == "--round-columns") {
            options.speculative.round_columns = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--round-columns"), "round-columns"));
        } else if (arg == "--lm-head-draft") {
            options.speculative.proposal_head = ProposalHead::Optimized;
        } else if (arg == "--chat-template") {
            options.chat_template_path = require_value("--chat-template");
        } else if (arg == "--no-thinking") {
            options.enable_thinking = false;
        } else if (arg == "--preserve-thinking") {
            options.preserve_thinking = true;
        } else if (arg == "--cors") {
            options.enable_cors = true;
        } else if (arg == "--temperature") {
            options.sampling_overrides.temperature =
                parse_float_in(require_value("--temperature"), "temperature", 0.0f, 2.0f);
        } else if (arg == "--top-p") {
            options.sampling_overrides.top_p =
                parse_float_in(require_value("--top-p"), "top-p", 0.0f, 1.0f);
        } else if (arg == "--top-k") {
            // The loaded model's cap bounds it (checked at start).
            options.sampling_overrides.top_k =
                parse_nonnegative_int(require_value("--top-k"), "top-k");
        } else if (arg == "--min-p") {
            options.sampling_overrides.min_p =
                parse_float_in(require_value("--min-p"), "min-p", 0.0f, 1.0f);
        } else if (arg == "--presence-penalty") {
            options.sampling_overrides.presence_penalty = parse_float_in(
                require_value("--presence-penalty"), "presence-penalty", -2.0f, 2.0f);
        } else if (arg == "--frequency-penalty") {
            options.sampling_overrides.frequency_penalty = parse_float_in(
                require_value("--frequency-penalty"), "frequency-penalty", -2.0f, 2.0f);
        } else if (arg == "--seed") {
            options.sampling_overrides.seed = parse_u64(require_value("--seed"), "seed");
        } else if (arg == "--greedy") {
            options.greedy = true;
        } else if (arg == "--mask-scripts") {
            options.masked_scripts = text::parse_masked_scripts(require_value("--mask-scripts"));
        } else if (arg == "--log-level") {
            options.log_level = product::parse_log_level(require_value("--log-level"));
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    if (!kv_capacity_explicit) {
        options.kv_capacity = KvCapacityPolicy::explicit_capacity(options.max_context);
    }
    if (options.log_speculation_detail && options.request_log_jsonl.empty()) {
        throw std::invalid_argument("--log-speculation-detail requires --request-log-jsonl");
    }
    if (prefill_miss_tuned && options.prefill_miss_dump_dir.empty()) {
        throw std::invalid_argument(
            "--prefill-miss-min-tokens and --prefill-miss-min-match require --prefill-miss-dump");
    }
    if (detail_steps_explicit && !options.log_speculation_detail) {
        throw std::invalid_argument(
            "--log-speculation-detail-max-steps requires --log-speculation-detail");
    }
    product::apply_vram_headroom(options.kv_capacity, vram_headroom_mib);
    if (options.context_cache.disk_directory.empty() !=
        (options.context_cache.disk_capacity_bytes == 0)) {
        throw std::invalid_argument("--disk-cache-dir and --disk-cache-gib go together");
    }
    if (!options.allow_prefix_reuse) {
        if (context_capacity_explicit || !options.context_cache.disk_directory.empty()) {
            throw std::invalid_argument(
                "--no-prefix-reuse cannot be combined with context-cache capacity options");
        }
        options.context_cache.enabled                = false;
        options.context_cache.host_state_slots       = 0;
        options.context_cache.host_kv_capacity_bytes = 0;
    }
    product::resolve_tensor_parallel_devices(options.tp, options.devices, options.device,
                                             device_explicit);
    product::validate_vision_options(options.enable_vision, options.vision_device,
                                     options.max_vision_tokens, options.max_prompt_vision_tokens,
                                     options.devices);
    if (options.tp == 2) {
        // The Host tier holds both ranks' halves of a checkpoint (one pinned record per page and
        // per StateImage), so --host-kv-mib and --host-state-slots work as at tp 1. Unset, they
        // stay 0 at tp 2: on Qwen3.8-Flash-Next the routed experts already pin most of the RAM,
        // and the PLE table is read through the page cache. --profile 27b turns them on;
        // --profile flash-next sets 4 GiB of Host KV for the idle conversations' KV and 8 Host
        // StateImages (884 MiB pinned): without them a capture that finds the 8+1 Device
        // StateImages full releases a whole idle conversation (reclaim_private_owners_for_capture),
        // and agents with parallel subagents (Claude Code) re-prefill the smaller conversation from
        // the root at almost every turn (71 of 114 subagent turns in a measured session).
        if (!host_state_explicit) { options.context_cache.host_state_slots = 0; }
        if (!host_kv_explicit) { options.context_cache.host_kv_capacity_bytes = 0; }
    }
    if (options.port <= 0 || options.port > 65535) {
        throw std::invalid_argument("--port must be in [1,65535]");
    }
    if (options.max_context == 0) { throw std::invalid_argument("--max-context must be positive"); }
    if (options.kv_capacity.mode == KvCapacityMode::Explicit &&
        options.kv_capacity.explicit_tokens < options.max_context) {
        throw std::invalid_argument("--kv-capacity must be at least --max-context");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumEngineConcurrency) {
        throw std::invalid_argument("--max-concurrency must be in [1,16]");
    }
    if (options.max_pending_requests == 0) {
        throw std::invalid_argument("--max-pending-requests must be positive");
    }
    if (options.pending_timeout_ms == 0) {
        throw std::invalid_argument("--pending-timeout-ms must be positive");
    }
    if (options.max_request_bytes == 0) {
        throw std::invalid_argument("--max-request-mib must be positive");
    }
    if (options.max_request_json_depth == 0 ||
        options.max_request_json_depth > kMaximumMaxRequestJsonDepth) {
        throw std::invalid_argument("--max-request-json-depth must be in [1," +
                                    std::to_string(kMaximumMaxRequestJsonDepth) + "]");
    }
    if (options.constraint_limits.max_depth == 0 ||
        options.constraint_limits.max_depth > kMaximumConstraintDepth) {
        throw std::invalid_argument("--constraint-max-depth must be in [1," +
                                    std::to_string(kMaximumConstraintDepth) + "]");
    }
    if (options.constraint_limits.max_items == 0) {
        throw std::invalid_argument("--constraint-max-items must be positive");
    }
    product::validate_speculative_cli_options(options.speculative);
    if (loopcd_omega) {
        options.loop_contrast.strength = *loopcd_omega;
    } else if (options.loop_contrast.adaptive) {
        options.loop_contrast.strength = kDefaultAdaptiveLoopContrastStrength;
    } else if (options.loop_contrast.mode != LoopContrast::Off) {
        throw std::invalid_argument("--loopcd hidden and logits need --loopcd-omega");
    }
    if (options.load_wait_seconds != 0 && !options.load_min_free_mib &&
        !options.load_min_free_auto) {
        throw std::invalid_argument("--load-wait-seconds requires --load-min-free-mib");
    }
    // The key without putting it on the command line (ps, /proc/PID/cmdline, systemctl status):
    // --api-key-file, else NINFER_API_KEY. --api-key KEY keeps working.
    if (api_key_file) {
        if (api_key_explicit) {
            throw std::invalid_argument("--api-key and --api-key-file cannot be used together");
        }
        options.api_key = read_api_key_file(*api_key_file);
    } else if (!api_key_explicit) {
        if (const char* key = std::getenv("NINFER_API_KEY"); key != nullptr) {
            options.api_key = key;
        }
    }
    if (default_max_tokens_explicit) {
        if (options.default_max_tokens <= 0) {
            throw std::invalid_argument("--default-max-tokens must be positive");
        }
    }
    return options;
}

int resolve_default_max_tokens(const ServeOptions& options, std::uint32_t max_context) {
    if (options.default_max_tokens > 0) { return options.default_max_tokens; }
    return static_cast<int>(std::min<std::uint32_t>(max_context, std::numeric_limits<int>::max()));
}

std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_name) {
    if (options.model_id_override.has_value()) { return *options.model_id_override; }
    if (artifact_model_name.empty()) {
        throw std::logic_error("loaded artifact model name must not be empty");
    }
    return std::string(artifact_model_name);
}

} // namespace ninfer::serve
