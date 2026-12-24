#include "models/context/grammar_masks.h"
#include "core/device_scope.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::models::context {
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

// A vocabulary of 7 753 mask words (31 012 bytes) per position: with an odd positions x lanes
// product the raw end is 4 mod 8.
static_assert(GrammarMasks::staged_config_offset(31'012U * 3U) % alignof(ops::SamplingConfig) ==
                  0 &&
              GrammarMasks::staged_config_offset(31'012U * 3U) >= 31'012U * 3U &&
              GrammarMasks::staged_config_offset(31'012U * 4U) == 31'012U * 4U);

} // namespace

void GrammarMasks::bind_slots(const Tensor& slots) {
    slots_ = slots;
    slots_host_.emplace(staged_config_offset(slots_.bytes()) +
                        kMaximumConcurrency * sizeof(ops::SamplingConfig));
}

void GrammarMasks::install_script(std::span<const std::uint32_t> words) {
    if (script_device_.data == nullptr) {
        throw std::logic_error("the script mask was not planned (EngineOptions::masked_scripts)");
    }
    if (words.size() != static_cast<std::size_t>(script_device_.ne[0])) {
        throw std::invalid_argument("script mask: " + std::to_string(words.size()) +
                                    " words for a token domain of " +
                                    std::to_string(script_device_.ne[0]) + " words");
    }
    if (std::all_of(words.begin(), words.end(), [](std::uint32_t word) { return word == 0; })) {
        throw std::invalid_argument("script mask allows no token");
    }
    script_host_.assign(words.begin(), words.end());
    const ScopedCurrentDevice scope(device_.device);
    CUDA_CHECK(cudaMemcpyAsync(script_device_.data, script_host_.data(),
                               script_host_.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice,
                               device_.stream));
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
}

ops::SamplingMask GrammarMasks::script() const noexcept {
    if (script_host_.empty()) { return {}; }
    return {static_cast<const std::uint32_t*>(script_device_.data), 0};
}

ops::SamplingMask GrammarMasks::fill(std::size_t row, std::uint32_t lane,
                                     std::span<const TokenId> drafts) {
    dead_.at(row) = 0;
    if (!constrained(row)) { return script(); }
    if (!slots_host_ || slots_.data == nullptr) {
        throw std::logic_error("structured output mask buffer was not planned");
    }
    const auto words              = static_cast<std::size_t>(slots_.ne[0]);
    const std::size_t positions   = drafts.size() + 1U;
    const std::size_t slot_extent = static_cast<std::size_t>(slots_.ne[1]);
    if (lane >= max_concurrency_ || positions > slot_extent) {
        throw std::logic_error("structured output mask exceeds its lane slot");
    }
    const auto started       = std::chrono::steady_clock::now();
    const std::size_t offset = static_cast<std::size_t>(lane) * slot_extent * words;
    auto* const host_words   = static_cast<std::uint32_t*>(slots_host_->data()) + offset;
    const std::span<std::uint32_t> host(host_words, positions * words);
    std::uint32_t dead = round_->fill(row, drafts, host);
    // An empty mask on a consumed position traps the sampler and poisons the CUDA context. The
    // provider never returns one (dead or unreachable positions carry a one-token mask), but the
    // script mask can empty a position whose only legal tokens it masks: such a position is a
    // dead end of the request. Check every position before anything reaches the device.
    for (std::size_t position = 0; position < positions; ++position) {
        const auto mask = host.subspan(position * words, words);
        if (!script_host_.empty()) {
            for (std::size_t word = 0; word < words; ++word) { mask[word] &= script_host_[word]; }
        }
        if (std::all_of(mask.begin(), mask.end(), [](std::uint32_t word) { return word == 0; })) {
            mask[0] = 1U;
            dead |= 1U << position;
        }
    }
    dead_[row]               = dead;
    auto* const device_words = static_cast<std::uint32_t*>(slots_.data) + offset;
    CUDA_CHECK(cudaMemcpyAsync(device_words, host.data(), host.size_bytes(), cudaMemcpyHostToDevice,
                               device_.stream));
    if (MaskStats& stats = mask_stats(); stats.enabled) {
        stats.record(positions, std::chrono::steady_clock::now() - started);
    }
    return {device_words, static_cast<std::int32_t>(words)};
}

void GrammarMasks::bind_prefill(std::uint32_t lane, const ops::SamplingConfig& config,
                                const Tensor& lane_config) {
    auto* const staged = reinterpret_cast<ops::SamplingConfig*>(
        static_cast<unsigned char*>(slots_host_->data()) + staged_config_offset(slots_.bytes()));
    staged[lane]      = config;
    staged[lane].mask = fill(0, lane, {});
    CUDA_CHECK(cudaMemcpyAsync(lane_config.data, &staged[lane], sizeof(ops::SamplingConfig),
                               cudaMemcpyHostToDevice, device_.stream));
}

} // namespace ninfer::models::context
