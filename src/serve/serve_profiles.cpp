#include "serve/serve_profiles.h"

#include <stdexcept>

namespace ninfer::serve {
namespace {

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
        // Muse Glimmer 1.5 on two 16 GB GPUs (the family's only placement for the released
        // model): BF16 KV, the one format it keeps; one request at a time, so the device context
        // cache stays on; the token embedding and the drafter's codebooks in pinned host memory,
        // which leaves their VRAM to the KV. With the artifact's DFlash2 drafter, a round or an
        // ordinary step, chosen for every step (the rounds stop paying at long contexts), and in a
        // round as many of 7 or 15 drafts as pay.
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
          "4096"},
         {"--spec",
          "auto",
          "--draft-tokens",
          "7",
          "--adaptive-draft",
          "15"}},
    };
    return profiles;
}

// clang-format on

std::string profile_text(const ServeProfile& profile) {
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

} // namespace

const ServeProfile& find_profile(std::string_view name) {
    for (const ServeProfile& profile : serve_profiles()) {
        if (profile.name == name) { return profile; }
    }
    throw std::invalid_argument("unknown --profile " + std::string(name) +
                                " (known: " + profile_names(", ") + ")");
}

std::string profile_names(std::string_view separator) {
    std::string names;
    for (const ServeProfile& profile : serve_profiles()) {
        if (!names.empty()) { names += separator; }
        names += profile.name;
    }
    return names;
}

std::string profile_help() {
    std::string text;
    for (const ServeProfile& profile : serve_profiles()) {
        text += "    " + std::string(profile.name) + ": " + profile_text(profile) + '\n';
    }
    return text;
}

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

} // namespace ninfer::serve
