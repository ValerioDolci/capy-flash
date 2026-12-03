#pragma once

#include "runtime/contract/resources.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::runtime {

// The GreedyDual credit a private owner still holds: of its rebuild tokens, the part of its
// priority (the reclaim inflation when it was last published or read as a retained source, plus
// its rebuild tokens) above the inflation now. Its private loss counts in that proportion, so an
// owner nobody returns to ages out as the releases of more valuable owners raise the inflation.
// cost_tokens == 0: not aged.
struct PrivateAging {
    std::uint64_t credit_tokens = 0;
    std::uint64_t cost_tokens   = 0;
};

struct ContextPortfolioOwnerPolicy {
    PlanningOwnerId owner;
    std::uint32_t private_retention_weight = 0;
    bool explicit_shared_credit            = false;
    PrivateAging private_aging{};
};

struct ContextPortfolioCheckpointValue {
    PlanningOwnerId owner;
    std::uint32_t demand_mask          = 0;
    std::uint64_t rebuild_ns           = 0;
    std::uint64_t baseline_recovery_ns = 0;
    std::uint64_t target_recovery_ns   = 0;
};

struct ContextPortfolioValueResult {
    std::uint64_t baseline_public_value   = 0;
    std::uint64_t target_public_value     = 0;
    std::uint64_t private_transition_loss = 0;
    bool saturated                        = false;
};

// Folds one complete inactive checkpoint portfolio. Empirical demands and explicit shared credit
// form public portfolio values. A private owner contributes the largest loss of one concrete
// checkpoint capability, so a surviving later checkpoint cannot mask damage to an earlier one.
class ContextPortfolioValue {
public:
    ContextPortfolioValue() { owner_scratch_.reserve(32U); }

    [[nodiscard]] ContextPortfolioValueResult
    fold(std::span<const ContextPortfolioOwnerPolicy> owners,
         std::span<const ContextPortfolioCheckpointValue> checkpoints) {
        std::array<std::uint64_t, 32> baseline_demand{};
        std::array<std::uint64_t, 32> target_demand{};
        owner_scratch_.clear();
        for (const ContextPortfolioOwnerPolicy& policy : owners) {
            if (std::find_if(owner_scratch_.begin(), owner_scratch_.end(), [&](const auto& item) {
                    return item.owner == policy.owner;
                }) != owner_scratch_.end()) {
                throw std::logic_error("portfolio owner policy ID is duplicated");
            }
            owner_scratch_.push_back(
                OwnerValue{.owner                    = policy.owner,
                           .private_retention_weight = policy.private_retention_weight,
                           .explicit_shared_credit   = policy.explicit_shared_credit,
                           .private_aging            = policy.private_aging});
        }

        for (const ContextPortfolioCheckpointValue& checkpoint : checkpoints) {
            const auto owner = std::find_if(
                owner_scratch_.begin(), owner_scratch_.end(),
                [&](const OwnerValue& item) { return item.owner == checkpoint.owner; });
            if (owner == owner_scratch_.end()) {
                throw std::logic_error("portfolio checkpoint has no owner policy");
            }
            const std::uint64_t baseline_saving =
                checkpoint.rebuild_ns > checkpoint.baseline_recovery_ns
                    ? checkpoint.rebuild_ns - checkpoint.baseline_recovery_ns
                    : 0;
            const std::uint64_t target_saving =
                checkpoint.rebuild_ns > checkpoint.target_recovery_ns
                    ? checkpoint.rebuild_ns - checkpoint.target_recovery_ns
                    : 0;
            owner->baseline_best = std::max(owner->baseline_best, baseline_saving);
            owner->target_best   = std::max(owner->target_best, target_saving);
            owner->private_transition_loss =
                std::max(owner->private_transition_loss,
                         baseline_saving > target_saving ? baseline_saving - target_saving : 0);
            for (std::uint32_t bit = 0; bit < 32U; ++bit) {
                if ((checkpoint.demand_mask & (1U << bit)) == 0) { continue; }
                baseline_demand[bit] = std::max(baseline_demand[bit], baseline_saving);
                target_demand[bit]   = std::max(target_demand[bit], target_saving);
            }
        }

        ContextPortfolioValueResult result;
        for (std::size_t bit = 0; bit < baseline_demand.size(); ++bit) {
            add(result.baseline_public_value, baseline_demand[bit], result.saturated);
            add(result.target_public_value, target_demand[bit], result.saturated);
        }
        for (const OwnerValue& owner : owner_scratch_) {
            if (owner.private_retention_weight != 0) {
                add_weighted(result.private_transition_loss,
                             aged(owner.private_transition_loss, owner.private_aging),
                             owner.private_retention_weight, result.saturated);
            }
            if (owner.explicit_shared_credit) {
                add(result.baseline_public_value, owner.baseline_best, result.saturated);
                add(result.target_public_value, owner.target_best, result.saturated);
            }
        }
        return result;
    }

private:
    struct OwnerValue {
        PlanningOwnerId owner;
        std::uint32_t private_retention_weight = 0;
        bool explicit_shared_credit            = false;
        PrivateAging private_aging{};
        std::uint64_t baseline_best           = 0;
        std::uint64_t target_best             = 0;
        std::uint64_t private_transition_loss = 0;
    };

    // value * credit / cost, rounded down; the credit never exceeds the cost.
    [[nodiscard]] static std::uint64_t aged(std::uint64_t value,
                                            const PrivateAging& aging) noexcept {
        if (aging.cost_tokens == 0 || aging.credit_tokens >= aging.cost_tokens) { return value; }
        if (aging.credit_tokens == 0) { return 0; }
        const std::uint64_t whole = value / aging.cost_tokens;
        const std::uint64_t rest  = value % aging.cost_tokens;
        // whole * credit <= value; rest * credit < cost^2 does not overflow for any token count.
        return whole * aging.credit_tokens + rest * aging.credit_tokens / aging.cost_tokens;
    }

    static void add(std::uint64_t& value, std::uint64_t increment, bool& saturated) noexcept {
        if (increment > std::numeric_limits<std::uint64_t>::max() - value) {
            value     = std::numeric_limits<std::uint64_t>::max();
            saturated = true;
        } else {
            value += increment;
        }
    }

    static void add_weighted(std::uint64_t& value, std::uint64_t increment, std::uint32_t weight,
                             bool& saturated) noexcept {
        if (weight != 0 && increment > std::numeric_limits<std::uint64_t>::max() / weight) {
            add(value, std::numeric_limits<std::uint64_t>::max(), saturated);
            saturated = true;
            return;
        }
        add(value, increment * weight, saturated);
    }

    std::vector<OwnerValue> owner_scratch_;
};

} // namespace ninfer::runtime
