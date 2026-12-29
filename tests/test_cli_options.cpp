#include "options.h"
#include "product/engine_options.h"

#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

ninfer::cli::Options parse(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return ninfer::cli::parse_options(static_cast<int>(argv.size()), argv.data());
}

bool rejects(const std::function<void()>& operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    int failures = 0;
    const ninfer::cli::Options configured =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--thinking-budget", "37"});
    failures += check(configured.thinking_budget == 37,
                      "--thinking-budget did not preserve its positive value");
    failures +=
        check(ninfer::cli::usage_text("ninfer-cli").find("--thinking-budget") != std::string::npos,
              "CLI help omits --thinking-budget");
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                       "--thinking-budget", "0"});
                      }),
                      "zero --thinking-budget was accepted");
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                       "--thinking-budget", "8", "--no-thinking"});
                      }),
                      "--thinking-budget was accepted with --no-thinking");
    const ninfer::cli::Options with_effort =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--thinking-budget", "8",
               "--reasoning-effort", "medium"});
    failures += check(with_effort.thinking_budget == 8 && with_effort.reasoning_effort,
                      "thinking budget did not coexist with reasoning effort");
    const ninfer::cli::Options dflash_vision =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--vision", "--spec", "dflash2",
               "--draft-tokens", "7"});
    failures +=
        check(dflash_vision.enable_vision &&
                  dflash_vision.speculative.backend == ninfer::SpeculativeBackend::DFlash2 &&
                  dflash_vision.speculative.draft_tokens == 7,
              "CLI did not preserve the combined DFlash2 and Vision startup features");
    for (const auto k : {1U, 2U, 7U, 15U}) {
        const auto dflash2 = parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec",
                                    "dflash2", "--draft-tokens", std::to_string(k)});
        failures += check(dflash2.speculative.backend == ninfer::SpeculativeBackend::DFlash2 &&
                              dflash2.speculative.draft_tokens == k,
                          "CLI did not preserve the DFlash2 draft count");
    }
    for (const auto k : {0U, 16U}) {
        failures +=
            check(rejects([&] {
                      (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec",
                                   "dflash2", "--draft-tokens", std::to_string(k)});
                  }),
                  "CLI accepted an unsupported DFlash2 draft count");
    }
    const ninfer::cli::Options nvfp4 =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--kv-dtype", "nvfp4"});
    failures += check(nvfp4.kv_cache == ninfer::KvCacheStorage::Nvfp4Group16,
                      "--kv-dtype nvfp4 did not select group-16 NVFP4 KV");
    const ninfer::cli::Options k8v4 =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--kv-dtype", "k8v4"});
    failures += check(k8v4.kv_cache == ninfer::KvCacheStorage::Fp8KeyNvfp4Value,
                      "--kv-dtype k8v4 did not select asymmetric K8V4 KV");
    const std::string help = ninfer::cli::usage_text("ninfer-cli");
    failures +=
        check(help.find("nvfp4") != std::string::npos && help.find("k8v4") != std::string::npos,
              "CLI help omits a production KV storage mode");
    const ninfer::cli::Options logging =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--log-level", "debug"});
    failures += check(logging.log_level == ninfer::product::LogLevel::Debug,
                      "CLI log level was not parsed");
    failures += check(help.find("--log-level") != std::string::npos,
                      "CLI help omits the log-level control");
    failures += check(help.find("--vram-headroom-mib") != std::string::npos,
                      "CLI help omits the VRAM headroom control");
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                       "--log-level", "verbose"});
                      }),
                      "CLI accepted an unknown log level");
    // The loaded model's sampling contract bounds --top-k when the request is submitted.
    failures += check(parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--top-k", "64"})
                              .sampling.top_k == 64,
                      "CLI did not pass --top-k 64 to the Engine request");
    const ninfer::cli::Options single = parse({"ninfer-cli", "model.ninfer", "--prompt", "hello"});
    failures += check(single.tp == 1 && single.devices == std::vector<int>{0},
                      "CLI default is not one rank on device 0");
    const ninfer::cli::Options split =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--tp", "2", "--devices", "1,0"});
    failures += check(split.tp == 2 && split.devices == std::vector<int>{1, 0} && split.device == 1,
                      "--tp 2 --devices did not select both ranks with rank 0 first");
    failures +=
        check(rejects([] {
                  (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--tp", "2"});
              }),
              "--tp 2 was accepted without --devices");
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--tp",
                                       "2", "--devices", "0"});
                      }),
                      "--devices with fewer ids than --tp was accepted");
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                       "--device", "1", "--tp", "2", "--devices", "0,1"});
                      }),
                      "--device disagreeing with the rank 0 device was accepted");
    failures +=
        check(rejects([] {
                  (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--tp", "3"});
              }),
              "--tp 3 was accepted");
    failures += check(help.find("--tp") != std::string::npos, "CLI help omits --tp");
    failures +=
        check(split.tp_mailbox && !parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--tp",
                                          "2", "--devices", "1,0", "--no-tp-mailbox"})
                                       .tp_mailbox,
              "--no-tp-mailbox did not disable the captured mailbox transport");
    const ninfer::cli::Options vision =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--tp", "2", "--devices", "1,0",
               "--vision", "--vision-device", "0", "--max-vision-tokens", "1024"});
    failures += check(vision.vision_device == 0 && vision.max_vision_tokens == 1024U &&
                          !split.vision_device && !split.max_vision_tokens,
                      "--vision-device and --max-vision-tokens were not parsed");
    const ninfer::cli::Options prompt_vision =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--vision",
               "--max-prompt-vision-tokens", "65536"});
    failures +=
        check(prompt_vision.max_prompt_vision_tokens == 65536U && !vision.max_prompt_vision_tokens,
              "--max-prompt-vision-tokens was not parsed");
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                       "--vision", "--max-vision-tokens", "2048",
                                       "--max-prompt-vision-tokens", "1024"});
                      }),
                      "--max-prompt-vision-tokens below one item was accepted");
    // Without --max-vision-tokens the item ceiling is the model's default, checked by the Engine.
    failures += check(!rejects([] {
        (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--vision",
                     "--max-prompt-vision-tokens", "4096"});
    }),
                      "--max-prompt-vision-tokens below the Qwen item default was refused before "
                      "the model was known");
    failures +=
        check(rejects([] {
                  (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--tp", "2",
                               "--devices", "0,1", "--vision", "--vision-device", "3"});
              }),
              "--vision-device outside --devices was accepted");
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                       "--max-vision-tokens", "1024"});
                      }),
                      "--max-vision-tokens was accepted without --vision");

    // --no-tp-p2p parser, help, and shared-helper mapping contract.
    const ninfer::cli::Options p2p_absent_default =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello"});
    failures += check(!p2p_absent_default.allow_peer_access.has_value(),
                      "absent --no-tp-p2p at default tp 1 set allow_peer_access");
    const ninfer::cli::Options p2p_absent_tp2 =
        parse({"ninfer-cli", "model.ninfer", "--tp", "2", "--devices", "0,1", "--prompt", "hello"});
    failures += check(!p2p_absent_tp2.allow_peer_access.has_value(),
                      "absent --no-tp-p2p at tp 2 set allow_peer_access");
    const ninfer::cli::Options p2p_tp2_flag_after =
        parse({"ninfer-cli", "model.ninfer", "--tp", "2", "--devices", "0,1", "--prompt", "hello",
               "--no-tp-p2p"});
    failures += check(p2p_tp2_flag_after.allow_peer_access.has_value() &&
                          !*p2p_tp2_flag_after.allow_peer_access,
                      "--no-tp-p2p after --tp 2 did not disable peer access");
    const ninfer::cli::Options p2p_tp2_flag_before =
        parse({"ninfer-cli", "model.ninfer", "--no-tp-p2p", "--tp", "2", "--devices", "0,1",
               "--prompt", "hello"});
    failures += check(p2p_tp2_flag_before.allow_peer_access.has_value() &&
                          !*p2p_tp2_flag_before.allow_peer_access,
                      "--no-tp-p2p before --tp 2 did not disable peer access");
    const ninfer::cli::Options p2p_tp1_flag_default =
        parse({"ninfer-cli", "model.ninfer", "--no-tp-p2p", "--prompt", "hello"});
    failures += check(!p2p_tp1_flag_default.allow_peer_access.has_value(),
                      "--no-tp-p2p at default tp 1 was recorded in allow_peer_access");
    const ninfer::cli::Options p2p_tp1_flag =
        parse({"ninfer-cli", "model.ninfer", "--tp", "1", "--no-tp-p2p", "--prompt", "hello"});
    failures += check(!p2p_tp1_flag.allow_peer_access.has_value(),
                      "--no-tp-p2p at explicit tp 1 was recorded in allow_peer_access");
    failures +=
        check(rejects([] {
                  (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--tp-p2p"});
              }),
              "unknown --tp-p2p was accepted");
    failures += check(
        rejects([] {
            (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--tp-p2p", "off"});
        }),
        "--tp-p2p off was accepted");
    failures += check(
        rejects([] {
            (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--no-tp-p2p", "on"});
        }),
        "--no-tp-p2p on was accepted");
    failures +=
        check(ninfer::cli::usage_text("ninfer-cli").find("--no-tp-p2p") != std::string::npos,
              "CLI help omits --no-tp-p2p");
    ninfer::EngineOptions mapped_absent_default;
    ninfer::product::apply_allow_peer_access(mapped_absent_default,
                                             p2p_absent_default.allow_peer_access);
    failures += check(!mapped_absent_default.allow_peer_access.has_value(),
                      "shared helper set allow_peer_access for an absent flag");
    ninfer::EngineOptions mapped_absent_tp2;
    ninfer::product::apply_allow_peer_access(mapped_absent_tp2, p2p_absent_tp2.allow_peer_access);
    failures += check(!mapped_absent_tp2.allow_peer_access.has_value(),
                      "shared helper set allow_peer_access for an absent flag at tp 2");
    ninfer::EngineOptions mapped_tp2_flag_after;
    ninfer::product::apply_allow_peer_access(mapped_tp2_flag_after,
                                             p2p_tp2_flag_after.allow_peer_access);
    failures += check(mapped_tp2_flag_after.allow_peer_access.has_value() &&
                          !*mapped_tp2_flag_after.allow_peer_access,
                      "shared helper did not disable allow_peer_access at tp 2");
    ninfer::EngineOptions mapped_tp2_flag_before;
    ninfer::product::apply_allow_peer_access(mapped_tp2_flag_before,
                                             p2p_tp2_flag_before.allow_peer_access);
    failures += check(mapped_tp2_flag_before.allow_peer_access.has_value() &&
                          !*mapped_tp2_flag_before.allow_peer_access,
                      "shared helper did not disable allow_peer_access for the reversed flag "
                      "order");
    ninfer::EngineOptions mapped_tp1_flag_default;
    ninfer::product::apply_allow_peer_access(mapped_tp1_flag_default,
                                             p2p_tp1_flag_default.allow_peer_access);
    failures += check(!mapped_tp1_flag_default.allow_peer_access.has_value(),
                      "shared helper set allow_peer_access at default tp 1");
    ninfer::EngineOptions mapped_tp1_flag;
    ninfer::product::apply_allow_peer_access(mapped_tp1_flag, p2p_tp1_flag.allow_peer_access);
    failures += check(!mapped_tp1_flag.allow_peer_access.has_value(),
                      "shared helper set allow_peer_access at explicit tp 1");
    return failures == 0 ? 0 : 1;
}
