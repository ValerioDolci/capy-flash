// Comparator for the Glimmer public-Engine transport exactness driver: runs the direct
// (--require-p2p) and configured-off (--no-tp-p2p) arms in fresh processes and compares the dumped
// deterministic result (token ids, accepted draft counts, finish reason, prompt and cached-prefix
// counts). The direct arm returns 77 when the pair cannot establish direct peer access; the
// comparator then returns 77 (CTest SKIP_RETURN_CODE). Without --artifact it skips (77).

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
    std::string driver          = "ninfer_glimmer_engine_transport_driver";
    std::uint32_t prefill_chunk = 0;
    std::uint32_t prompt_length = 0;
    std::uint32_t generate      = 16;
    std::uint32_t draft_tokens  = 0;
    bool vision                 = false;
    bool require_sliced_image   = false;
};

int run(const std::filesystem::path& driver, const Options& options) {
    ScratchDirectory scratch("glimmer-engine-transport");
    const std::filesystem::path direct = scratch.path / "direct.bin";
    const std::filesystem::path host   = scratch.path / "host.bin";
    std::vector<std::string> base{"--artifact",      options.artifact.string(),
                                  "--prefill-chunk", std::to_string(options.prefill_chunk),
                                  "--prompt-length", std::to_string(options.prompt_length),
                                  "--generate",      std::to_string(options.generate)};
    if (options.draft_tokens > 0) {
        base.insert(base.end(), {"--draft-tokens", std::to_string(options.draft_tokens)});
    }
    if (options.vision) { base.push_back("--vision"); }
    if (options.require_sliced_image) { base.push_back("--require-sliced-image"); }
    const auto run_arm = [&](const std::filesystem::path& out, const char* arm) {
        std::vector<std::string> args = base;
        args.insert(args.end(), {"--out", out.string(), arm});
        return run_process(driver, args);
    };
    const int direct_status = run_arm(direct, "--require-p2p");
    if (direct_status == 77) {
        std::cout << "SKIP: the direct arm cannot establish peer access or lacks the component\n";
        return 77;
    }
    if (direct_status != 0) {
        std::cerr << "FAIL: direct arm exited " << direct_status << '\n';
        return 1;
    }
    const int host_status = run_arm(host, "--no-tp-p2p");
    if (host_status != 0) {
        std::cerr << "FAIL: host arm exited " << host_status << '\n';
        return 1;
    }
    return compare_dumps(direct, host, "public Engine direct vs host");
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
            } else if (arg == "--prefill-chunk") {
                options.prefill_chunk = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--prompt-length") {
                options.prompt_length = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--generate") {
                options.generate = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--draft-tokens") {
                options.draft_tokens = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--vision") {
                options.vision = true;
            } else if (arg == "--require-sliced-image") {
                options.require_sliced_image = true;
            } else {
                std::cerr << "usage: --artifact PATH [--driver NAME] --prefill-chunk N "
                             "[--prompt-length N] [--generate N] [--draft-tokens K] [--vision] "
                             "[--require-sliced-image]\n";
                return 2;
            }
        }
        if (options.artifact.empty()) {
            std::cout << "SKIP: supply --artifact (a Glimmer artifact)\n";
            return 77;
        }
        if (options.prefill_chunk == 0 || (!options.vision && options.prompt_length == 0) ||
            (options.require_sliced_image && !options.vision)) {
            throw std::invalid_argument(
                "need --prefill-chunk and (without --vision) --prompt-length; "
                "--require-sliced-image needs --vision");
        }
        const std::filesystem::path driver = sibling_executable(argv[0], options.driver);
        const int rc                       = run(driver, options);
        if (rc == 0) { std::cout << "OK glimmer engine transport compare\n"; }
        return rc;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
