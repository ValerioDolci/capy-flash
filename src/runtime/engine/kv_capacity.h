#pragma once

#include "runtime/contract/resources.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>

namespace ninfer::runtime {

[[nodiscard]] KvCapacityResolution resolve_kv_capacity(const KvCapacityPolicy& policy,
                                                       const SequenceCapacityCurve& curve,
                                                       std::size_t available_runtime_bytes);

// One KV capacity for every rank of a tensor-parallel group. The ranks address the same Main KV
// pages at the same physical indices (rank 0's pools drive rank 1's mirrors), so they must agree
// on one page count, and every rank reserves the same per-rank layout described by `curve`. The
// capacity is resolved against the tightest rank's own free memory, so no rank is overcommitted.
// A single budget reduces to resolve_kv_capacity.
[[nodiscard]] KvCapacityResolution
resolve_kv_capacity_symmetric(const KvCapacityPolicy& policy, const SequenceCapacityCurve& curve,
                              std::span<const std::size_t> available_runtime_bytes_per_rank);

// For an explicit KV capacity that does not fit beside the startup margin: the largest one that
// does, in whole pages of `curve` and on every rank, as a clause naming the serving flag
// ("; at most --kv-capacity ... fits"). Empty when the capacity fits, is outside the curve, or not
// even the curve's minimum fits.
[[nodiscard]] std::string
smaller_capacity_hint(const KvCapacityPolicy& policy, const SequenceCapacityCurve& curve,
                      std::span<const std::size_t> available_runtime_bytes_per_rank);

// For a request that does not fit at its smallest KV capacity: the largest max_concurrency below
// `max_concurrency` that fits at `max_context`, and the largest max_context below it, in whole
// `page_tokens` pages, at which `max_concurrency` fits, as a clause naming the serving flags
// ("; at --max-context ... at most --max-concurrency ... fits, ..."); empty when neither fits.
// `fits(max_concurrency, max_context)` plans and resolves one candidate and returns whether it
// fits; the Program grows with both, so the context is bisected.
[[nodiscard]] std::string
smaller_request_hint(std::uint32_t max_concurrency, std::uint32_t max_context,
                     std::uint32_t page_tokens,
                     const std::function<bool(std::uint32_t, std::uint32_t)>& fits);

// What fits instead of a KV capacity that resolve_kv_capacity_symmetric refused, as a clause for
// the refusal: the largest explicit capacity (smaller_capacity_hint) or, when not even the smallest
// one at `max_context` fits, the smaller requests that do (smaller_request_hint), each with an
// automatic capacity or with an explicit one equal to its context. Empty when neither helps.
// `resolve(kv_capacity, max_concurrency, max_context)` plans and resolves one candidate and throws
// when it does not fit.
[[nodiscard]] std::string kv_capacity_hint(
    const KvCapacityPolicy& policy, const SequenceCapacityCurve& curve,
    std::span<const std::size_t> available_runtime_bytes_per_rank, std::uint32_t max_concurrency,
    std::uint32_t max_context,
    const std::function<void(const KvCapacityPolicy&, std::uint32_t, std::uint32_t)>& resolve);

// EngineOptions::prefill_chunk 0: the chunks the Engine tries, widest first. The last one is the
// chunk it plans without trying the others, and when none fits.
inline constexpr std::array<std::uint32_t, 4> kAutomaticPrefillChunks{8192, 4096, 2048, 1024};

// The first of `candidates` (widest first) whose plan fits, or the last candidate when none does
// (its plan then reports why). `fits(chunk)` plans and resolves one prefill chunk and returns
// whether it fits. The planner caps the chunk at `max_context`, so candidates that cap to the
// same width are one plan, tried once.
[[nodiscard]] std::uint32_t widest_fitting(std::span<const std::uint32_t> candidates,
                                           std::uint32_t max_context,
                                           const std::function<bool(std::uint32_t)>& fits);

} // namespace ninfer::runtime
