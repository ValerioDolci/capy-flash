// The tp 2 eager transport decision (models/qwen3_5/program/tp2/eager_transport.h), host only.
// The property that matters for boards without P2P: for every input without peer access and
// without NINFER_TP_PEER_OVERLAP=force, no PeerLanes are attached and the HostExchange decision is
// the reference rule below, so their eager path is the HostExchange alone.

#include "models/qwen3_5/program/tp2/eager_transport.h"
#include "models/qwen3_5/program/tp2/tp_ar_payload.h"

#include "models/mistral5/program/tp2/eager_transport.h"

#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using ninfer::models::qwen3_5::detail::tp2_eager_transport;

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

// The HostExchange rule, written independently: without peer access or with elastic KV, or
// forced by NINFER_TP_HOST_EXCHANGE=1.
bool reference_host_exchange(bool peer_access, bool elastic_kv, std::string_view forced) {
    return forced == "1" || !peer_access || elastic_kv;
}

// The production Qwen4 payload resolver, counted by its lazy env reader: explicit CLI and
// non-Qwen4 never consult the environment, and a consulted value is read exactly once.
int run_payload_resolver_matrix() {
    using ninfer::models::qwen3_5::detail::resolve_tp_ar_payload;
    int failures                                       = 0;
    const char* const malformed[]                      = {"",     " ",    "int8 ", " int8",  "INT8",
                                                          "FP16", "bf16", "16",    "int8\n", "0"};
    const std::vector<std::optional<bool>> cli_options = {std::nullopt, false, true};

    const auto expect_value = [&](bool qwen4, std::optional<bool> cli, const char* env,
                                  bool expected, int expected_reads, const std::string& label) {
        int reads         = 0;
        const auto reader = [&]() -> const char* {
            ++reads;
            return env;
        };
        try {
            const bool got = resolve_tp_ar_payload(qwen4, cli, reader);
            failures += check(got == expected, label + ": returned " + std::to_string(got) +
                                                   ", not " + std::to_string(expected));
        } catch (const std::exception& error) {
            failures += check(false, label + ": threw: " + error.what());
        }
        failures += check(reads == expected_reads, label + ": env reads " + std::to_string(reads) +
                                                       ", not " + std::to_string(expected_reads));
    };
    const auto expect_invalid = [&](const char* env, const std::string& label) {
        int reads         = 0;
        const auto reader = [&]() -> const char* {
            ++reads;
            return env;
        };
        try {
            const bool got = resolve_tp_ar_payload(true, std::nullopt, reader);
            failures +=
                check(false, label + ": accepted malformed env with result " + std::to_string(got));
        } catch (const std::invalid_argument& error) {
            failures +=
                check(std::string(error.what()) == "NINFER_TP_AR_PAYLOAD must be fp16 or int8",
                      label + ": wrong error text '" + error.what() + "'");
            failures +=
                check(reads == 1, label + ": env reads " + std::to_string(reads) + ", not 1");
        } catch (const std::exception& error) {
            failures += check(false, label + ": wrong exception type: " + error.what());
        }
    };

    // Outside Qwen4: false and no env read for every CLI/env combination, including malformed env.
    for (const std::optional<bool> cli : cli_options) {
        for (const char* env :
             {static_cast<const char*>(nullptr), "fp16", "int8", "", " ", "INT8", "bf16", "16"}) {
            expect_value(false, cli, env, false, 0,
                         "non-qwen4 cli=" + std::to_string(cli.has_value() ? *cli : -1) +
                             " env=" + (env != nullptr ? std::string(env) : "<unset>"));
        }
    }
    // Qwen4 default (neither set), only env fp16/int8, and only CLI fp16/int8.
    expect_value(true, std::nullopt, nullptr, false, 1, "qwen4 default unset");
    expect_value(true, std::nullopt, "fp16", false, 1, "qwen4 env fp16");
    expect_value(true, std::nullopt, "int8", true, 1, "qwen4 env int8");
    expect_value(true, false, nullptr, false, 0, "qwen4 explicit fp16");
    expect_value(true, true, nullptr, true, 0, "qwen4 explicit int8");
    // Same and opposite CLI/env values: explicit CLI always wins without reading the env.
    expect_value(true, false, "int8", false, 0, "qwen4 explicit fp16 over env int8");
    expect_value(true, true, "fp16", true, 0, "qwen4 explicit int8 over env fp16");
    expect_value(true, false, "fp16", false, 0, "qwen4 explicit fp16 and env fp16");
    expect_value(true, true, "int8", true, 0, "qwen4 explicit int8 and env int8");
    // Explicit CLI over every malformed consulted value: still zero reads.
    for (const std::optional<bool> cli : {std::optional<bool>{false}, std::optional<bool>{true}}) {
        for (const char* env : malformed) {
            expect_value(true, cli, env, *cli, 0,
                         "qwen4 explicit " + std::string(*cli ? "int8" : "fp16") + " over '" +
                             std::string(env) + "'");
        }
    }
    // Consulted malformed values fail strictly with the exact configuration error, one read.
    for (const char* env : malformed) {
        expect_invalid(env, "qwen4 consulted '" + std::string(env) + "'");
    }
    // Repeated INT8 -> default -> INT8 and the reversed first-use order have no shared state.
    {
        std::vector<bool> results;
        int reads         = 0;
        const char* value = nullptr;
        const auto reader = [&]() -> const char* {
            ++reads;
            return value;
        };
        value = "int8";
        results.push_back(resolve_tp_ar_payload(true, std::nullopt, reader));
        value = nullptr;
        results.push_back(resolve_tp_ar_payload(true, std::nullopt, reader));
        value = "int8";
        results.push_back(resolve_tp_ar_payload(true, std::nullopt, reader));
        failures += check(results == std::vector<bool>{true, false, true},
                          "resolver sequence INT8/default/INT8 state leak");
        failures += check(reads == 3, "resolver sequence INT8/default/INT8 reads");
    }
    {
        std::vector<bool> results;
        int reads         = 0;
        const char* value = nullptr;
        const auto reader = [&]() -> const char* {
            ++reads;
            return value;
        };
        value = nullptr;
        results.push_back(resolve_tp_ar_payload(true, std::nullopt, reader));
        value = "int8";
        results.push_back(resolve_tp_ar_payload(true, std::nullopt, reader));
        value = nullptr;
        results.push_back(resolve_tp_ar_payload(true, std::nullopt, reader));
        failures += check(results == std::vector<bool>{false, true, false},
                          "resolver sequence default/INT8/default state leak");
        failures += check(reads == 3, "resolver sequence default/INT8/default reads");
    }
    // The production reader reads NINFER_TP_AR_PAYLOAD itself.
    {
        using ninfer::models::qwen3_5::detail::read_tp_ar_payload_environment;
        const char* const saved = std::getenv("NINFER_TP_AR_PAYLOAD");
        const std::optional<std::string> original =
            saved != nullptr ? std::optional<std::string>(saved) : std::nullopt;
        const auto restore_env = [&] {
            if (original.has_value()) {
                (void)::setenv("NINFER_TP_AR_PAYLOAD", original->c_str(), 1);
            } else {
                (void)::unsetenv("NINFER_TP_AR_PAYLOAD");
            }
        };

        (void)::unsetenv("NINFER_TP_AR_PAYLOAD");
        failures +=
            check(!resolve_tp_ar_payload(true, std::nullopt, read_tp_ar_payload_environment),
                  "production reader: unset env did not resolve FP16");
        (void)::setenv("NINFER_TP_AR_PAYLOAD", "fp16", 1);
        failures +=
            check(!resolve_tp_ar_payload(true, std::nullopt, read_tp_ar_payload_environment),
                  "production reader: fp16 env did not resolve FP16");
        (void)::setenv("NINFER_TP_AR_PAYLOAD", "int8", 1);
        failures += check(resolve_tp_ar_payload(true, std::nullopt, read_tp_ar_payload_environment),
                          "production reader: int8 env did not resolve INT8");
        (void)::setenv("NINFER_TP_AR_PAYLOAD", "bf16", 1);
        bool invalid_rejected = false;
        try {
            (void)resolve_tp_ar_payload(true, std::nullopt, read_tp_ar_payload_environment);
        } catch (const std::invalid_argument& error) {
            invalid_rejected =
                std::string(error.what()) == "NINFER_TP_AR_PAYLOAD must be fp16 or int8";
        }
        failures += check(invalid_rejected, "production reader: invalid env was not rejected");
        restore_env();
    }
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    // Mistral 5: exactly one transport; elastic indexer keys put a prompt chunk's workspace into
    // memory a peer cannot read.
    for (const bool peer : {false, true}) {
        for (const bool elastic : {false, true}) {
            const auto t = ninfer::models::mistral5::detail::tp2_eager_transport(peer, elastic);
            failures += check(
                t.host_exchange == (!peer || elastic) && t.peer_lanes == !t.host_exchange &&
                    t.peer_lanes_direct == t.peer_lanes,
                "mistral5 peer=" + std::to_string(peer) + " elastic=" + std::to_string(elastic));
        }
    }
    // Only "1" (HostExchange) and "force" (lanes) mean something; any other value decides as
    // unset.
    const std::string_view host_envs[]    = {"", "0", "1", "2", "on"};
    const std::string_view overlap_envs[] = {"", "0", "1", "auto", "force", "FORCE"};
    for (const bool peer : {false, true}) {
        for (const bool elastic : {false, true}) {
            for (const std::string_view host : host_envs) {
                for (const std::string_view overlap : overlap_envs) {
                    const auto t = tp2_eager_transport(peer, elastic, host, overlap);
                    const std::string label =
                        "peer=" + std::to_string(peer) + " elastic=" + std::to_string(elastic) +
                        " host='" + std::string(host) + "' overlap='" + std::string(overlap) + "'";
                    // 1. The HostExchange decision follows the reference rule for every input.
                    failures +=
                        check(t.host_exchange == reference_host_exchange(peer, elastic, host),
                              label + ": host exchange differs from the reference rule");
                    // 2. Without P2P and without force: no lanes (the boards without P2P keep
                    //    the HostExchange alone).
                    if (!peer && overlap != "force") {
                        failures += check(!t.peer_lanes, label + ": lanes attached without P2P");
                    }
                    // 3. Lanes are direct exactly when there is peer access.
                    failures += check(t.peer_lanes_direct == (t.peer_lanes && peer),
                                      label + ": direct flag");
                    // 4. force always attaches them; otherwise P2P without a HostExchange does.
                    if (overlap == "force") {
                        failures += check(t.peer_lanes, label + ": force without lanes");
                    } else {
                        failures += check(t.peer_lanes == (peer && !t.host_exchange),
                                          label + ": lanes differ from the P2P rule");
                    }
                    // 5. Outside force, lanes never coexist with a HostExchange (the host lanes
                    //    keep serving the split-phase sums wherever there is one).
                    if (overlap != "force") {
                        failures += check(!(t.peer_lanes && t.host_exchange),
                                          label + ": lanes next to a HostExchange");
                    }
                }
            }
        }
    }
    // 6. The issue #3 case: P2P, no elastic KV, no switches -> direct lanes, no HostExchange.
    {
        const auto t = tp2_eager_transport(true, false, "", "");
        failures += check(!t.host_exchange && t.peer_lanes && t.peer_lanes_direct,
                          "P2P 27B default: direct peer lanes");
    }
    // 7. Our boards (no P2P), defaults: HostExchange, no lanes.
    {
        const auto t = tp2_eager_transport(false, false, "", "");
        failures += check(t.host_exchange && !t.peer_lanes, "no-P2P default: host exchange only");
    }
    // 8. The test mode on our boards: HostExchange kept, staged lanes next to it.
    {
        const auto t = tp2_eager_transport(false, false, "", "force");
        failures += check(t.host_exchange && t.peer_lanes && !t.peer_lanes_direct,
                          "no-P2P force: host exchange + driver-staged lanes");
    }
    // 9. Flash-Next on P2P (elastic KV): HostExchange, no lanes.
    {
        const auto t = tp2_eager_transport(true, true, "", "");
        failures += check(t.host_exchange && !t.peer_lanes, "P2P elastic: host exchange only");
    }
    static_assert(tp2_eager_transport(true, false, "", "").peer_lanes);
    static_assert(!tp2_eager_transport(false, false, "", "").peer_lanes);
    failures += run_payload_resolver_matrix();
    if (failures != 0) {
        std::cout << "FAIL tp2_eager_transport\n";
        return 1;
    }
    std::cout << "OK tp2 payload resolver\n";
    std::cout << "OK tp2_eager_transport\n";
    return 0;
}
