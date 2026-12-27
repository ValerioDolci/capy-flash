#include "runtime/engine/kv_capacity.h"

#include "core/checked.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::runtime {
namespace {

void validate_curve(const SequenceCapacityCurve& curve) {
    if (curve.main_page_tokens == 0 || curve.minimum_main_page_groups == 0 ||
        curve.minimum_main_page_groups > curve.maximum_main_page_groups ||
        curve.minimum_device_reservation_bytes == 0) {
        throw std::invalid_argument("sequence capacity curve is invalid");
    }
    if (curve.minimum_main_page_groups < curve.maximum_main_page_groups &&
        curve.bytes_per_additional_main_page_group == 0) {
        throw std::invalid_argument("expandable sequence capacity curve has zero byte stride");
    }
}

std::uint32_t explicit_page_groups(const KvCapacityPolicy& policy,
                                   const SequenceCapacityCurve& curve) {
    if (policy.explicit_tokens == 0) {
        throw std::invalid_argument("explicit KV capacity must be positive");
    }
    const std::uint64_t pages =
        1ULL + (static_cast<std::uint64_t>(policy.explicit_tokens) - 1ULL) / curve.main_page_tokens;
    if (pages > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("explicit KV page count exceeds uint32");
    }
    return static_cast<std::uint32_t>(pages);
}

} // namespace

std::size_t SequenceCapacityCurve::reservation_bytes(std::uint32_t main_page_groups) const {
    validate_curve(*this);
    if (main_page_groups < minimum_main_page_groups ||
        main_page_groups > maximum_main_page_groups) {
        throw std::invalid_argument("Main KV page count is outside the target capacity curve");
    }
    const std::size_t additional =
        static_cast<std::size_t>(main_page_groups - minimum_main_page_groups);
    return checked_add(minimum_device_reservation_bytes,
                       checked_mul(additional, bytes_per_additional_main_page_group,
                                   "sequence capacity increment overflows size_t"),
                       "sequence capacity reservation overflows size_t");
}

std::uint32_t SequenceCapacityCurve::resolved_tokens(std::uint32_t main_page_groups) const {
    validate_curve(*this);
    if (main_page_groups < minimum_main_page_groups ||
        main_page_groups > maximum_main_page_groups) {
        throw std::invalid_argument("Main KV page count is outside the target capacity curve");
    }
    const std::uint64_t tokens = static_cast<std::uint64_t>(main_page_groups) * main_page_tokens;
    if (tokens > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("resolved KV token capacity exceeds uint32");
    }
    return static_cast<std::uint32_t>(tokens);
}

KvCapacityResolution resolve_kv_capacity(const KvCapacityPolicy& policy,
                                         const SequenceCapacityCurve& curve,
                                         std::size_t available_runtime_bytes) {
    validate_curve(curve);

    std::uint32_t pages         = curve.minimum_main_page_groups;
    std::size_t capacity_budget = available_runtime_bytes;
    // The bytes left free after the reservation: the startup margin, or an automatic headroom
    // that covers it.
    std::size_t headroom = curve.startup_margin_bytes;
    switch (policy.mode) {
    case KvCapacityMode::Explicit:
        if (policy.automatic_headroom_bytes != 0) {
            throw std::invalid_argument("explicit KV capacity must not carry automatic headroom");
        }
        pages = explicit_page_groups(policy, curve);
        capacity_budget =
            available_runtime_bytes > headroom ? available_runtime_bytes - headroom : 0;
        break;
    case KvCapacityMode::Automatic: {
        // The refusals name the one that counts.
        const bool margin = headroom > policy.automatic_headroom_bytes;
        headroom          = std::max(headroom, policy.automatic_headroom_bytes);
        if (available_runtime_bytes < headroom) {
            throw std::invalid_argument(
                std::string(margin ? "startup margin" : "automatic KV headroom") + " requires " +
                std::to_string(headroom) + " bytes, but only " +
                std::to_string(available_runtime_bytes) + " bytes are available after weights");
        }
        capacity_budget -= headroom;
        if (capacity_budget < curve.minimum_device_reservation_bytes) {
            const std::size_t required_total =
                checked_add(curve.minimum_device_reservation_bytes, headroom,
                            "automatic KV capacity requirement overflows size_t");
            throw std::invalid_argument(
                "automatic KV capacity requires " + std::to_string(required_total) +
                " bytes total (" + std::to_string(curve.minimum_device_reservation_bytes) +
                " bytes minimum Engine runtime reservation + " + std::to_string(headroom) +
                (margin ? " bytes startup margin" : " bytes automatic headroom") + "), but only " +
                std::to_string(available_runtime_bytes) + " bytes are available after weights");
        }
        if (curve.minimum_main_page_groups < curve.maximum_main_page_groups) {
            const std::size_t additional =
                (capacity_budget - curve.minimum_device_reservation_bytes) /
                curve.bytes_per_additional_main_page_group;
            const std::uint64_t candidate =
                static_cast<std::uint64_t>(curve.minimum_main_page_groups) + additional;
            pages = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(candidate, curve.maximum_main_page_groups));
        }
        break;
    }
    default:
        throw std::invalid_argument("unknown KV capacity policy");
    }

    const std::size_t reservation = curve.reservation_bytes(pages);
    if (reservation > capacity_budget) {
        // Explicit mode is the only reachable path here: automatic mode caps pages so that the
        // reservation fits the budget by construction; the explicit budget is the after-weights
        // allowance less the startup margin.
        throw std::invalid_argument(
            "requested Engine runtime reservation requires " + std::to_string(reservation) +
            " bytes" +
            (headroom != 0 ? " + " + std::to_string(headroom) + " bytes startup margin" : "") +
            ", but only " + std::to_string(available_runtime_bytes) +
            " bytes are available after weights");
    }

    return KvCapacityResolution{
        .mode                                 = policy.mode,
        .main_page_groups                     = pages,
        .maximum_main_page_groups             = curve.maximum_main_page_groups,
        .resolved_tokens                      = curve.resolved_tokens(pages),
        .minimum_runtime_reservation_bytes    = curve.minimum_device_reservation_bytes,
        .bytes_per_additional_main_page_group = curve.bytes_per_additional_main_page_group,
        .runtime_reservation_bytes            = reservation,
        .available_after_weights_bytes        = available_runtime_bytes,
        .automatic_headroom_bytes = policy.mode == KvCapacityMode::Automatic ? headroom : 0,
        .planned_slack_bytes      = available_runtime_bytes - reservation,
    };
}

KvCapacityResolution
resolve_kv_capacity_symmetric(const KvCapacityPolicy& policy, const SequenceCapacityCurve& curve,
                              std::span<const std::size_t> available_runtime_bytes_per_rank) {
    if (available_runtime_bytes_per_rank.empty()) {
        throw std::invalid_argument("KV capacity resolution requires at least one rank budget");
    }
    return resolve_kv_capacity(policy, curve,
                               *std::min_element(available_runtime_bytes_per_rank.begin(),
                                                 available_runtime_bytes_per_rank.end()));
}

std::string smaller_capacity_hint(const KvCapacityPolicy& policy,
                                  const SequenceCapacityCurve& curve,
                                  std::span<const std::size_t> available_runtime_bytes_per_rank) {
    if (policy.mode != KvCapacityMode::Explicit || available_runtime_bytes_per_rank.empty()) {
        return {};
    }
    validate_curve(curve);
    const std::uint32_t pages = explicit_page_groups(policy, curve);
    if (pages <= curve.minimum_main_page_groups || pages > curve.maximum_main_page_groups) {
        return {};
    }
    const std::size_t available = *std::min_element(available_runtime_bytes_per_rank.begin(),
                                                    available_runtime_bytes_per_rank.end());
    const std::size_t minimum =
        checked_add(curve.minimum_device_reservation_bytes, curve.startup_margin_bytes,
                    "sequence capacity minimum overflows size_t");
    if (available < minimum) { return {}; }
    const std::size_t additional =
        (available - minimum) / curve.bytes_per_additional_main_page_group;
    if (additional >= pages - curve.minimum_main_page_groups) { return {}; }
    const std::uint32_t fitting =
        curve.minimum_main_page_groups + static_cast<std::uint32_t>(additional);
    return "; at most --kv-capacity " + std::to_string(curve.resolved_tokens(fitting)) + " fits";
}

std::string smaller_request_hint(std::uint32_t max_concurrency, std::uint32_t max_context,
                                 std::uint32_t page_tokens,
                                 const std::function<bool(std::uint32_t, std::uint32_t)>& fits) {
    if (max_concurrency == 0 || max_context == 0 || page_tokens == 0) { return {}; }
    std::uint32_t lanes = max_concurrency - 1;
    while (lanes > 0 && !fits(lanes, max_context)) { --lanes; }
    std::uint32_t low  = 0;
    std::uint32_t high = (max_context - 1) / page_tokens;
    while (low < high) {
        const std::uint32_t mid = low + (high - low + 1) / 2;
        if (fits(max_concurrency, mid * page_tokens)) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    std::string hint;
    if (lanes > 0) {
        hint = "; at --max-context " + std::to_string(max_context) + " at most --max-concurrency " +
               std::to_string(lanes) + " fits";
    }
    if (low > 0) {
        hint += (hint.empty() ? "; " : ", and ") + std::string("--max-concurrency ") +
                std::to_string(max_concurrency) + " fits up to --max-context " +
                std::to_string(low * page_tokens);
    }
    return hint;
}

std::string kv_capacity_hint(
    const KvCapacityPolicy& policy, const SequenceCapacityCurve& curve,
    std::span<const std::size_t> available_runtime_bytes_per_rank, std::uint32_t max_concurrency,
    std::uint32_t max_context,
    const std::function<void(const KvCapacityPolicy&, std::uint32_t, std::uint32_t)>& resolve) {
    std::string hint = smaller_capacity_hint(policy, curve, available_runtime_bytes_per_rank);
    if (!hint.empty()) { return hint; }
    const bool explicit_capacity = policy.mode == KvCapacityMode::Explicit;
    const auto fits              = [&](std::uint32_t lanes, std::uint32_t context) {
        try {
            resolve(explicit_capacity ? KvCapacityPolicy::explicit_capacity(context) : policy,
                    lanes, context);
            return true;
        } catch (const std::exception&) { return false; }
    };
    // An explicit capacity refused for another reason than the memory of its context.
    if (fits(max_concurrency, max_context)) { return {}; }
    hint = smaller_request_hint(max_concurrency, max_context, curve.main_page_tokens, fits);
    if (explicit_capacity && !hint.empty()) {
        hint += ", with --kv-capacity equal to --max-context";
    }
    return hint;
}

std::uint32_t widest_fitting(std::span<const std::uint32_t> candidates, std::uint32_t max_context,
                             const std::function<bool(std::uint32_t)>& fits) {
    if (candidates.empty()) { throw std::invalid_argument("no prefill chunk to choose from"); }
    std::uint32_t tried = 0;
    for (const std::uint32_t chunk : candidates) {
        const std::uint32_t width = std::min(chunk, max_context);
        if (width == tried) { continue; }
        tried = width;
        if (fits(chunk)) { return chunk; }
    }
    return candidates.back();
}

} // namespace ninfer::runtime
