// Structured output: host-side token masks of the constrained rows, uploaded before the round's
// launch. The masks are operands at fixed addresses read by the sampler through
// SamplingConfig::mask, so the graph is not split. The fill/bind shape is ported from ninfer
// (program/grammar_masks.cpp), with per-lane slots and a pinned staging area.
//
// Script mask (EngineOptions::masked_scripts): one allowed-token word vector on the device,
// uploaded at startup; the rows without a constraint read it at every position (stride 0), the
// constrained rows read their grammar masks intersected with it on the host. Every sampled
// position therefore goes through the masked sampling routes, and a request is not constrained
// by it (DFlash2 drafting, the reasoning EOS guard, tool calls are unchanged).

#include "models/qwen3_5/program/program_impl.h"
#include "core/device.h"
#include "core/device_scope.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5::detail {
namespace {

// NINFER_CONSTRAINT_MASK_STATS=1: periodic stderr summary of the host mask work (measurement).
struct MaskStats {
    bool enabled = [] {
        const char* value = std::getenv("NINFER_CONSTRAINT_MASK_STATS");
        return value != nullptr && value[0] == '1';
    }();
    std::uint64_t fills     = 0;
    std::uint64_t positions = 0;
    std::uint64_t ns        = 0;

    void record(std::size_t filled, std::chrono::steady_clock::duration elapsed) noexcept {
        ++fills;
        positions += filled;
        ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
        if (fills % 256 == 0) {
            std::fprintf(stderr,
                         "[constraint] %llu mask fills, %.2f positions/fill, %.1f us/fill, "
                         "%.1f us/position\n",
                         static_cast<unsigned long long>(fills),
                         static_cast<double>(positions) / static_cast<double>(fills),
                         static_cast<double>(ns) / 1e3 / static_cast<double>(fills),
                         static_cast<double>(ns) / 1e3 / static_cast<double>(positions));
        }
    }
};

MaskStats& mask_stats() {
    static MaskStats stats;
    return stats;
}

// Qwen3.8: 7 753 mask words (31 012 bytes) per position; with an odd positions x lanes product
// (--spec off with C=1 or 3, DFlash2 with odd C) the raw end is 4 mod 8.
static_assert(ProgramImpl::grammar_staged_config_offset(31'012U * 3U) %
                      alignof(ops::SamplingConfig) ==
                  0 &&
              ProgramImpl::grammar_staged_config_offset(31'012U * 3U) >= 31'012U * 3U &&
              ProgramImpl::grammar_staged_config_offset(31'012U * 4U) == 31'012U * 4U);

} // namespace

ProgramImpl::RoundMaskScope::RoundMaskScope(ProgramImpl& program,
                                            runtime::TokenMaskProvider* masks) noexcept
    : program_(program) {
    program_.round_masks = masks;
    program_.grammar_dead_positions.fill(0);
}

ProgramImpl::RoundMaskScope::~RoundMaskScope() {
    program_.round_masks = nullptr;
    program_.grammar_dead_positions.fill(0);
}

bool ProgramImpl::row_constrained(std::size_t row) const noexcept {
    return round_masks != nullptr && round_masks->constrained(row);
}

std::size_t ProgramImpl::grammar_mask_positions() const noexcept {
    return grammar_masks_device.data != nullptr
               ? static_cast<std::size_t>(grammar_masks_device.ne[1])
               : 0U;
}

void ProgramImpl::install_script_mask(std::span<const std::uint32_t> words) {
    if (script_mask_device.data == nullptr) {
        throw std::logic_error("the script mask was not planned (EngineOptions::masked_scripts)");
    }
    if (words.size() != static_cast<std::size_t>(script_mask_device.ne[0])) {
        throw std::invalid_argument("script mask: " + std::to_string(words.size()) +
                                    " words for a token domain of " +
                                    std::to_string(script_mask_device.ne[0]) + " words");
    }
    if (std::all_of(words.begin(), words.end(), [](std::uint32_t word) { return word == 0; })) {
        throw std::invalid_argument("script mask allows no token");
    }
    script_mask_host.assign(words.begin(), words.end());
    const ScopedCurrentDevice scope(device.device);
    CUDA_CHECK(cudaMemcpyAsync(script_mask_device.data, script_mask_host.data(),
                               script_mask_host.size() * sizeof(std::uint32_t),
                               cudaMemcpyHostToDevice, device.stream));
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
}

ops::SamplingMask ProgramImpl::script_sampling_mask() const noexcept {
    if (script_mask_host.empty()) { return {}; }
    return {static_cast<const std::uint32_t*>(script_mask_device.data), 0};
}

ops::SamplingMask ProgramImpl::fill_grammar_mask(std::size_t row, std::uint32_t lane,
                                                 std::span<const TokenId> drafts) {
    grammar_dead_positions.at(row) = 0;
    if (!row_constrained(row)) { return script_sampling_mask(); }
    if (!grammar_masks_host || grammar_masks_device.data == nullptr) {
        throw std::logic_error("structured output mask buffer was not planned");
    }
    const auto words              = static_cast<std::size_t>(grammar_masks_device.ne[0]);
    const std::size_t positions   = drafts.size() + 1U;
    const std::size_t slot_extent = grammar_mask_positions();
    if (lane >= max_concurrency || positions > slot_extent) {
        throw std::logic_error("structured output mask exceeds its lane slot");
    }
    const auto started       = std::chrono::steady_clock::now();
    const std::size_t offset = static_cast<std::size_t>(lane) * slot_extent * words;
    auto* const host_words   = static_cast<std::uint32_t*>(grammar_masks_host->data()) + offset;
    const std::span<std::uint32_t> host(host_words, positions * words);
    std::uint32_t dead = round_masks->fill(row, drafts, host);
    // An empty mask on a consumed position traps the sampler and poisons the CUDA context. The
    // provider never returns one (dead or unreachable positions carry a one-token mask), but the
    // script mask can empty a position whose only legal tokens it masks: such a position is a
    // dead end of the request. Check every position before anything reaches the device.
    for (std::size_t position = 0; position < positions; ++position) {
        const auto mask = host.subspan(position * words, words);
        if (!script_mask_host.empty()) {
            for (std::size_t word = 0; word < words; ++word) {
                mask[word] &= script_mask_host[word];
            }
        }
        if (std::all_of(mask.begin(), mask.end(), [](std::uint32_t word) { return word == 0; })) {
            mask[0] = 1U;
            dead |= 1U << position;
        }
    }
    grammar_dead_positions[row] = dead;
    auto* const device_words    = static_cast<std::uint32_t*>(grammar_masks_device.data) + offset;
    CUDA_CHECK(cudaMemcpyAsync(device_words, host.data(), host.size_bytes(), cudaMemcpyHostToDevice,
                               device.stream));
    if (MaskStats& stats = mask_stats(); stats.enabled) {
        stats.record(positions, std::chrono::steady_clock::now() - started);
    }
    return {device_words, static_cast<std::int32_t>(words)};
}

void ProgramImpl::bind_prefill_grammar_mask(SequenceState& sequence, RequestControl& request) {
    // The first token is sampled with the lane's device config (sampling_config[:, lane]); the
    // matcher does not move during the prompt, so its mask is bound once, by the call that samples.
    auto* const staged = reinterpret_cast<ops::SamplingConfig*>(
        static_cast<unsigned char*>(grammar_masks_host->data()) +
        grammar_staged_config_offset(grammar_masks_device.bytes()));
    ops::SamplingConfig& config = staged[sequence.lane];
    config                      = request.sampling_host;
    config.mask                 = fill_grammar_mask(0, sequence.lane, {});
    Tensor lane = sampling_config.slice(1, static_cast<std::int32_t>(sequence.lane), 1);
    CUDA_CHECK(
        cudaMemcpyAsync(lane.data, &config, sizeof(config), cudaMemcpyHostToDevice, device.stream));
}

bool ProgramImpl::sampling_bypass_hooks() const noexcept {
    return validation && validation->bypasses_sampling();
}

} // namespace ninfer::models::qwen3_5::detail
