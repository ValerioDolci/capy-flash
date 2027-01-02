#pragma once

// The tp 2 prefill payload of a Qwen4 Program, resolved once from the CLI option and
// NINFER_TP_AR_PAYLOAD. Header-only and free of CUDA so that the precedence and validation
// rules are unit-tested on the host (tests/test_serve_options.cpp).
//
//   qwen4 == false    no resolution, false (FP16); the environment is not consulted
//   CLI engaged       wins without consulting the environment
//   otherwise         read_env() is called exactly once: nullptr and "fp16" -> false (FP16),
//                     "int8" -> true; any other set string throws std::invalid_argument
//
// read_tp_ar_payload_environment() is the production reader passed by startup planning; it
// performs the NINFER_TP_AR_PAYLOAD lookup.

#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace ninfer::models::qwen3_5::detail {

[[nodiscard]] inline const char* read_tp_ar_payload_environment() {
    return std::getenv("NINFER_TP_AR_PAYLOAD");
}

template <class ReadEnv>
[[nodiscard]] inline bool resolve_tp_ar_payload(bool qwen4, std::optional<bool> cli,
                                                ReadEnv&& read_env) {
    if (!qwen4) { return false; }
    if (cli.has_value()) { return *cli; }
    const char* env = read_env();
    if (env == nullptr) { return false; }
    const std::string_view value(env);
    if (value == "fp16") { return false; }
    if (value == "int8") { return true; }
    throw std::invalid_argument("NINFER_TP_AR_PAYLOAD must be fp16 or int8");
}

} // namespace ninfer::models::qwen3_5::detail
