#include "models/mistral5/program/validation_hooks.h"
#include "models/mistral5/program/program_impl.h"
#include "models/mistral5/program/context.h"
#include "core/device.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::models::mistral5::detail {
namespace {

// Validation token sequences: one whole sequence (prompt + continuation) per line.
std::vector<std::vector<TokenId>> read_sequences(const std::filesystem::path& path,
                                                 const char* what) {
    std::vector<std::vector<TokenId>> sequences;
    std::FILE* file = std::fopen(path.c_str(), "r");
    if (file == nullptr) { throw std::runtime_error(std::string("cannot open ") + what); }
    std::vector<TokenId> line;
    long long value = 0;
    int c           = 0;
    bool in_number  = false;
    while ((c = std::fgetc(file)) != EOF) {
        if (c >= '0' && c <= '9') {
            value     = (in_number ? value * 10 : 0) + (c - '0');
            in_number = true;
            continue;
        }
        if (in_number) { line.push_back(static_cast<TokenId>(value)); }
        in_number = false;
        if (c == '\n' && !line.empty()) {
            sequences.push_back(std::move(line));
            line = {};
        }
    }
    if (in_number) { line.push_back(static_cast<TokenId>(value)); }
    if (!line.empty()) { sequences.push_back(std::move(line)); }
    std::fclose(file);
    return sequences;
}

std::FILE* open_log(const std::filesystem::path& path, const char* what) {
    std::FILE* file = std::fopen(path.c_str(), "a");
    if (file == nullptr) {
        throw std::runtime_error(std::string(what) + ": cannot open " + path.string());
    }
    return file;
}

} // namespace

void require_validation_opt_in(const ValidationOptions& options) {
    if (options.enabled) { return; }
    if (!options.forced_tokens.empty()) {
        throw std::invalid_argument("validation.forced_tokens changes the generated tokens "
                                    "(validation only): set validation.enabled");
    }
    if (options.expert_freeze != ExpertResidencyFreeze::Off) {
        throw std::invalid_argument("validation.expert_freeze changes the generated tokens "
                                    "(validation only): set validation.enabled");
    }
}

std::unique_ptr<ValidationHooks> ValidationHooks::from_options(const ValidationOptions& options,
                                                               bool mtp,
                                                               std::size_t public_token_count) {
    auto hooks = std::make_unique<ValidationHooks>();
    require_validation_opt_in(options);
    if (!options.mtp_oracle.empty() && mtp) {
        hooks->mtp_oracle = read_sequences(options.mtp_oracle, "validation.mtp_oracle");
    }
    if (!options.forced_tokens.empty()) {
        hooks->forced_tokens = read_sequences(options.forced_tokens, "validation.forced_tokens");
    }
    hooks->mtp_no_drafts = options.mtp_no_drafts;
    if (options.mtp_extent_cap != 0) { hooks->mtp_extent_cap = options.mtp_extent_cap; }
    if (!options.mtp_calibration_log.empty() && mtp) {
        hooks->calib_file = open_log(options.mtp_calibration_log, "validation.mtp_calibration_log");
    }
    if (!options.round_log.empty()) {
        hooks->round_log = open_log(options.round_log, "validation.round_log");
    }
    if (!options.top2_log.empty()) {
        hooks->top2_file   = open_log(options.top2_log, "validation.top2_log");
        hooks->top2_domain = public_token_count;
    }

    const bool any =
        !hooks->mtp_oracle.empty() || !hooks->forced_tokens.empty() || hooks->mtp_no_drafts ||
        hooks->mtp_extent_cap != mistral5::kMtpMaximumProposalDrafts ||
        hooks->calib_file != nullptr || hooks->round_log != nullptr || hooks->top2_file != nullptr;
    if (!any) { hooks.reset(); }
    return hooks;
}

ValidationHooks::~ValidationHooks() {
    if (top2_file != nullptr) { std::fclose(top2_file); }
    if (calib_file != nullptr) { std::fclose(calib_file); }
    if (round_log != nullptr) { std::fclose(round_log); }
}

bool ValidationHooks::bypasses_sampling() const noexcept {
    return !forced_tokens.empty() || !mtp_oracle.empty();
}

void ValidationHooks::on_first_token(std::span<const TokenId>, std::uint32_t, TokenId&) {
    round_follows = false; // round log: the next round starts a request
}

void ValidationHooks::after_ordinary_round(const ProgramImpl& program,
                                           std::span<const std::uint32_t> lanes,
                                           TokenId* sampled_tokens, const Tensor& logits) {
    if (!forced_tokens.empty()) {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            force_tokens(program.active_sequence(lanes[row]).ledger, &sampled_tokens[row], 1);
        }
    }
    if (top2_file) {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            write_top2(logits.slice(1, static_cast<std::int32_t>(row), 1), lanes[row],
                       program.active_sequence(lanes[row]).execution_frontier, 0);
        }
    }
}

void ValidationHooks::on_ordinary_commit(const ProgramImpl&, std::uint32_t base_E, double seconds,
                                         std::size_t, TokenId&, TokenId&) {
    log_round('o', base_E, 0, 0, seconds);
}

std::uint32_t ValidationHooks::cap_mtp_extent(std::uint32_t proposed,
                                              std::uint32_t limit) const noexcept {
    return mtp_no_drafts ? 0U : std::min({proposed, limit, mtp_extent_cap});
}

void ValidationHooks::override_mtp_drafts(std::span<const TokenId> ledger, std::uint32_t frontier,
                                          std::uint32_t extent, TokenId* drafts) const {
    if (!mtp_oracle.empty()) {
        // Validation oracle drafts: the reference continuation of the matching sequence.
        for (const std::vector<TokenId>& line : mtp_oracle) {
            if (line.size() <= ledger.size() ||
                !std::equal(ledger.begin(), ledger.end(), line.begin())) {
                continue;
            }
            for (std::uint32_t j = 0; j < extent && frontier + 1U + j < line.size(); ++j) {
                drafts[j] = line[frontier + 1U + j];
            }
            break;
        }
    }
}

void ValidationHooks::after_mtp_round(const ProgramImpl& program,
                                      std::span<const std::uint32_t> lanes, std::uint32_t width,
                                      const std::int32_t* licensed_counts, TokenId* licensed_tokens,
                                      const Tensor& target_logits) {
    if (!forced_tokens.empty()) {
        // Only the round's last committed token is not consumed by the round itself, so only
        // single-token commits (validation.mtp_no_drafts) can be forced.
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            if (licensed_counts[row] != 1) {
                throw std::logic_error("validation.forced_tokens requires one token per round");
            }
            force_tokens(program.active_sequence(lanes[row]).ledger, licensed_tokens + row * width,
                         1);
        }
    }
    if (top2_file) {
        // Validation: the target's top-2 of every committed verification column.
        const Tensor& logits = target_logits;
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const std::int32_t count = licensed_counts[row];
            for (std::int32_t j = 0; j < count; ++j) {
                write_top2(logits.slice(2, static_cast<std::int32_t>(row), 1)
                               .slice(1, j, 1)
                               .view({logits.ne[0], 1}),
                           lanes[row],
                           program.active_sequence(lanes[row]).execution_frontier +
                               static_cast<std::uint32_t>(j),
                           1);
            }
        }
    }
}

void ValidationHooks::on_mtp_commit(std::uint32_t base_E, std::uint32_t extent,
                                    std::int32_t accepted, double seconds) {
    log_round('m', base_E, extent, accepted, seconds);
}

void ValidationHooks::write_mtp_calib(std::int32_t extent, std::uint32_t committed,
                                      std::span<const float> draft_logprobs) {
    if (extent > 0) {
        std::fprintf(calib_file, "%d %u", extent, committed - 1U);
        for (const float logprob : draft_logprobs) { std::fprintf(calib_file, " %.5g", logprob); }
        std::fputc('\n', calib_file);
    }
}

void ValidationHooks::log_round(char kind, std::uint32_t frontier, std::uint32_t extent,
                                std::int32_t accepted, double round_seconds) {
    if (round_log == nullptr) { return; }
    const auto now   = std::chrono::steady_clock::now();
    const double gap = round_follows
                           ? std::chrono::duration<double>(now - round_end).count() - round_seconds
                           : -1e-6;
    std::fprintf(round_log, "%c %u %u %d %.1f %.1f\n", kind, frontier, extent, accepted,
                 1e6 * round_seconds, 1e6 * gap);
    round_end     = std::chrono::steady_clock::now();
    round_follows = true;
}

void ValidationHooks::force_tokens(std::span<const TokenId> ledger, TokenId* tokens,
                                   std::int32_t count) const {
    for (const std::vector<TokenId>& line : forced_tokens) {
        if (line.size() <= ledger.size() ||
            !std::equal(ledger.begin(), ledger.end(), line.begin())) {
            continue;
        }
        for (std::int32_t j = 0; j < count && ledger.size() + j < line.size(); ++j) {
            tokens[j] = line[ledger.size() + static_cast<std::size_t>(j)];
        }
        return;
    }
}

void ValidationHooks::write_top2(const Tensor& logits_column, std::uint32_t lane,
                                 std::uint32_t position, int source) {
    std::vector<std::uint16_t> host(static_cast<std::size_t>(logits_column.ne[0]));
    CUDA_CHECK(cudaMemcpy(host.data(), logits_column.data, host.size() * sizeof(std::uint16_t),
                          cudaMemcpyDeviceToHost));
    const auto value = [](std::uint16_t bits) {
        const std::uint32_t word = static_cast<std::uint32_t>(bits) << 16;
        float out;
        std::memcpy(&out, &word, sizeof(out));
        return out;
    };
    const std::size_t domain = top2_domain;
    std::size_t best = 0, second = 1;
    if (value(host[second]) > value(host[best])) { std::swap(best, second); }
    for (std::size_t i = 2; i < domain; ++i) {
        const float v = value(host[i]);
        if (v > value(host[best])) {
            second = best;
            best   = i;
        } else if (v > value(host[second])) {
            second = i;
        }
    }
    std::fprintf(top2_file, "%u %u %d %zu %.6g %zu %.6g\n", lane, position, source, best,
                 static_cast<double>(value(host[best])), second,
                 static_cast<double>(value(host[second])));
    std::fflush(top2_file);
}

} // namespace ninfer::models::mistral5::detail
