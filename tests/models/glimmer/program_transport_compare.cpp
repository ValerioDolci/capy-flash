// Comparator for the Glimmer Program-level transport driver: runs each arm in a fresh process and
// compares the dumps (generated greedy tokens and the post-prefill, first-step/round and final
// ProgramObservation checkpoints, with byte counts and drafter frontiers, plus the drafter's
// context rings and pending feature columns when --draft-tokens is given).
//
// The 2x2 matrix compares call width 2,048 (sliced, 1024 + 1024) and 512 (whole calls) over the
// direct (--require-p2p) and configured-off (--no-tp-p2p) arms, on the same deterministic prompt:
// prompt length 9,100 for text or 2,048 for --vision (one synthetic image whose rows straddle the
// 1,024-column slice boundary of the 2,048 call). All four dumps must be byte-identical; the wide
// vision arms must also verify the image/slice geometry in the driver. With --draft-tokens K the
// same matrix adds the artifact's DFlash2 drafter: materialized context at prompt completion and
// pending features after the first round are part of the compared checkpoints.
//
// The direct arm returns 77 when the pair cannot establish direct peer access or lacks the
// requested artifact component; the comparator then returns 77 as well (the CTest
// SKIP_RETURN_CODE). Without --artifact it skips (77).

#include "models/transport_test_util.h"

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer::test::transport;

struct Options {
    std::filesystem::path artifact;
    std::string driver         = "ninfer_glimmer_program_transport_driver";
    std::uint32_t draft_tokens = 0;
    bool vision                = false;
};

int run(const std::filesystem::path& driver, const Options& options) {
    ScratchDirectory scratch("glimmer-program-transport");
    const std::filesystem::path direct_wide  = scratch.path / "wide-direct.bin";
    const std::filesystem::path direct_whole = scratch.path / "whole-direct.bin";
    const std::filesystem::path host_wide    = scratch.path / "wide-host.bin";
    const std::filesystem::path host_whole   = scratch.path / "whole-host.bin";
    const std::string prompt_length          = options.vision ? "2048" : "9100";
    const auto arguments = [&](const std::filesystem::path& out, std::uint32_t width,
                               const char* arm) {
        std::vector<std::string> args{"--artifact",
                                      options.artifact.string(),
                                      "--prompt-length",
                                      prompt_length,
                                      "--call-width",
                                      std::to_string(width),
                                      "--generate",
                                      "8",
                                      "--out",
                                      out.string(),
                                      arm};
        if (options.draft_tokens > 0) {
            args.insert(args.end(), {"--draft-tokens", std::to_string(options.draft_tokens)});
        }
        if (options.vision) {
            args.push_back("--vision");
            if (width == 2048) { args.push_back("--require-sliced-image"); }
        }
        return args;
    };
    const int direct_status = run_process(driver, arguments(direct_wide, 2048, "--require-p2p"));
    if (direct_status == 77) {
        std::cout << "SKIP: the direct arm cannot establish peer access or lacks the component\n";
        return 77;
    }
    if (direct_status != 0) {
        std::cerr << "FAIL: direct arm 2048 exited " << direct_status << '\n';
        return 1;
    }
    if (const int status = run_process(driver, arguments(direct_whole, 512, "--require-p2p"));
        status != 0) {
        std::cerr << "FAIL: direct arm 512 exited " << status << '\n';
        return 1;
    }
    if (const int status = run_process(driver, arguments(host_wide, 2048, "--no-tp-p2p"));
        status != 0) {
        std::cerr << "FAIL: host arm 2048 exited " << status << '\n';
        return 1;
    }
    if (const int status = run_process(driver, arguments(host_whole, 512, "--no-tp-p2p"));
        status != 0) {
        std::cerr << "FAIL: host arm 512 exited " << status << '\n';
        return 1;
    }
    int failures = 0;
    failures += compare_dumps(direct_wide, direct_whole, "direct 2048 vs direct 512");
    failures += compare_dumps(direct_wide, host_wide, "direct 2048 vs host 2048");
    failures += compare_dumps(direct_wide, host_whole, "direct 2048 vs host 512");
    return failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        Options options;
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) { throw std::invalid_argument(arg + " needs a value"); }
                return argv[++i];
            };
            if (arg == "--artifact") {
                options.artifact = next();
            } else if (arg == "--driver") {
                options.driver = next();
            } else if (arg == "--draft-tokens") {
                options.draft_tokens = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--vision") {
                options.vision = true;
            } else {
                std::cerr
                    << "usage: --artifact PATH [--driver NAME] [--draft-tokens K] [--vision]\n";
                return 2;
            }
        }
        if (options.artifact.empty()) {
            std::cout << "SKIP: supply --artifact (a synthetic Glimmer artifact)\n";
            return 77;
        }
        const std::filesystem::path driver = sibling_executable(argv[0], options.driver);
        const int rc                       = run(driver, options);
        if (rc == 0) { std::cout << "OK glimmer program transport compare\n"; }
        return rc;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
