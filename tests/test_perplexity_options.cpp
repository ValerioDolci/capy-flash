#include "options.h"
#include "product/engine_options.h"

#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

ninfer::perplexity::Options parse(std::vector<std::string> arguments) {
    arguments.insert(arguments.begin(), {"ninfer-perplexity", "model.ninfer", "--text", "a.txt"});
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return ninfer::perplexity::parse_options(static_cast<int>(argv.size()), argv.data());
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
    int failures                             = 0;
    const ninfer::perplexity::Options single = parse({});
    failures += check(single.tp == 1 && single.device == 0 && single.devices == std::vector<int>{0},
                      "default is not one rank on device 0");
    const ninfer::perplexity::Options one = parse({"--device", "1"});
    failures += check(one.tp == 1 && one.device == 1 && one.devices == std::vector<int>{1},
                      "--device did not select the single rank");
    const ninfer::perplexity::Options split =
        parse({"--tp", "2", "--devices", "1,0", "--kv-dtype", "int8"});
    failures += check(split.tp == 2 && split.devices == std::vector<int>{1, 0} &&
                          split.device == 1 && split.kv == ninfer::KvCacheStorage::Int8Group64,
                      "--tp 2 --devices did not select both ranks with rank 0 first");
    failures += check(parse({"--device", "0", "--tp", "2", "--devices", "0,1"}).device == 0,
                      "--device equal to the rank 0 device was rejected");
    failures +=
        check(rejects([] { (void)parse({"--tp", "2"}); }), "--tp 2 was accepted without --devices");
    failures += check(rejects([] { (void)parse({"--tp", "2", "--devices", "0"}); }),
                      "--devices with fewer ids than --tp was accepted");
    failures += check(rejects([] { (void)parse({"--devices", "0,1"}); }),
                      "--devices with two ids was accepted at tp 1");
    failures +=
        check(rejects([] { (void)parse({"--device", "1", "--tp", "2", "--devices", "0,1"}); }),
              "--device disagreeing with the rank 0 device was accepted");
    failures += check(rejects([] { (void)parse({"--tp", "3", "--devices", "0,1,2"}); }),
                      "--tp 3 was accepted");
    failures += check(rejects([] { (void)parse({"--tp"}); }), "--tp without a value was accepted");
    failures +=
        check(ninfer::perplexity::usage_text().find("--tp 1|2 --devices A,B") != std::string::npos,
              "help omits --tp and --devices");
    failures += check(single.prefill_chunk == 1024, "default prefill chunk is not 1024");
    failures += check(parse({"--prefill-chunk", "8192"}).prefill_chunk == 8192,
                      "--prefill-chunk did not set the chunk");
    failures += check(rejects([] { (void)parse({"--prefill-chunk", "0"}); }),
                      "--prefill-chunk 0 was accepted");
    failures += check(rejects([] { (void)parse({"--prefill-chunk", "1000"}); }),
                      "--prefill-chunk that is not a multiple of 128 was accepted");
    failures += check(rejects([] { (void)parse({"--prefill-chunk"}); }),
                      "--prefill-chunk without a value was accepted");
    failures +=
        check(ninfer::perplexity::usage_text().find("--prefill-chunk N") != std::string::npos,
              "help omits --prefill-chunk");

    // --no-tp-p2p parser, help, and shared-helper mapping contract.
    failures += check(!single.allow_peer_access.has_value(),
                      "absent --no-tp-p2p at default tp 1 set allow_peer_access");
    const ninfer::perplexity::Options p2p_absent_tp2 = parse({"--tp", "2", "--devices", "0,1"});
    failures += check(!p2p_absent_tp2.allow_peer_access.has_value(),
                      "absent --no-tp-p2p at tp 2 set allow_peer_access");
    const ninfer::perplexity::Options p2p_tp2_flag_after =
        parse({"--tp", "2", "--devices", "0,1", "--no-tp-p2p"});
    failures += check(p2p_tp2_flag_after.allow_peer_access.has_value() &&
                          !*p2p_tp2_flag_after.allow_peer_access,
                      "--no-tp-p2p after --tp 2 did not disable peer access");
    const ninfer::perplexity::Options p2p_tp2_flag_before =
        parse({"--no-tp-p2p", "--tp", "2", "--devices", "0,1"});
    failures += check(p2p_tp2_flag_before.allow_peer_access.has_value() &&
                          !*p2p_tp2_flag_before.allow_peer_access,
                      "--no-tp-p2p before --tp 2 did not disable peer access");
    const ninfer::perplexity::Options p2p_tp1_flag_default = parse({"--no-tp-p2p"});
    failures += check(!p2p_tp1_flag_default.allow_peer_access.has_value(),
                      "--no-tp-p2p at default tp 1 was recorded in allow_peer_access");
    const ninfer::perplexity::Options p2p_tp1_flag = parse({"--tp", "1", "--no-tp-p2p"});
    failures += check(!p2p_tp1_flag.allow_peer_access.has_value(),
                      "--no-tp-p2p at explicit tp 1 was recorded in allow_peer_access");
    failures += check(rejects([] { (void)parse({"--tp-p2p"}); }), "unknown --tp-p2p was accepted");
    failures +=
        check(rejects([] { (void)parse({"--tp-p2p", "off"}); }), "--tp-p2p off was accepted");
    failures +=
        check(rejects([] { (void)parse({"--no-tp-p2p", "on"}); }), "--no-tp-p2p on was accepted");
    failures += check(ninfer::perplexity::usage_text().find("--no-tp-p2p") != std::string::npos,
                      "perplexity help omits --no-tp-p2p");
    ninfer::EngineOptions mapped_absent_default;
    ninfer::product::apply_allow_peer_access(mapped_absent_default, single.allow_peer_access);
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
