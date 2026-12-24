#pragma once

#include "models/lanes/program.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::lanes {

// The base of a ProgramImpl without a context pool: its answers to the contract's calls on shared
// prefixes, captures and growing KV leases. It offers no capture and publishes no shared prefix, so
// a call that needs one is an error of the caller; a request holds all its pages from admission, so
// no lease falls short. (A family that adds one of these declares it in its ProgramImpl.)
template <class Family>
class NoSharedPrefixes {
public:
    using Contract               = ProgramContract<Family>;
    using CaptureAssessment      = typename Contract::CaptureAssessment;
    using CaptureOffer           = typename Contract::CaptureOffer;
    using ContinuationHandle     = typename Contract::ContinuationHandle;
    using DeviceKVLeaseShortfall = typename Contract::DeviceKVLeaseShortfall;
    using DeviceKVPages          = typename Contract::DeviceKVPages;
    using ReleaseResult          = typename Contract::ReleaseResult;
    using SequenceHandle         = typename Contract::SequenceHandle;
    using SharedPrefixHandle     = typename Contract::SharedPrefixHandle;

    [[nodiscard]] std::vector<runtime::CheckpointRecoveryAlternativeWork>
    checkpoint_recovery_work(const SharedPrefixHandle&) const {
        refuse_call<Family>("checkpoint recovery of a shared prefix");
    }

    [[nodiscard]] ReleaseResult release_shared_prefix(SharedPrefixHandle&&) noexcept { return {}; }

    [[nodiscard]] CaptureAssessment inspect_capture(const CaptureOffer&, const SharedPrefixHandle*,
                                                    const SharedPrefixHandle*, bool) const {
        refuse_call<Family>("prefix capture");
    }

    [[nodiscard]] bool shared_capture_matches(const CaptureOffer&,
                                              const SharedPrefixHandle&) const {
        return false;
    }

    [[nodiscard]] std::unique_ptr<typename Contract::PressurePlanningSessionImpl>
    begin_capture_pressure_planning(const CaptureAssessment&,
                                    std::span<const ContinuationHandle* const>,
                                    std::span<const runtime::PlanningOwnerId>,
                                    std::span<const SharedPrefixHandle* const>,
                                    std::span<const runtime::PlanningOwnerId>) {
        refuse_call<Family>("capture pressure");
    }

    void skip_capture(CaptureOffer&&) { refuse_call<Family>("prefix capture"); }

    [[nodiscard]] runtime::ContextTransactionReserveStatus
    reserve_active_capture(CaptureOffer&&, const SharedPrefixHandle*,
                           const typename Contract::CapturePressureCandidateImpl&,
                           runtime::ProgramResourceRevision, runtime::CancellationFlagView) {
        refuse_call<Family>("prefix capture");
    }

    [[nodiscard]] std::optional<DeviceKVLeaseShortfall>
    device_kv_lease_shortfall(SequenceHandle) const noexcept {
        return std::nullopt;
    }

    [[nodiscard]] bool resume_device_kv_lease(SequenceHandle) noexcept { return true; }

    [[nodiscard]] DeviceKVPages retained_device_kv_pages(const ContinuationHandle&) const noexcept {
        return {};
    }

    [[nodiscard]] DeviceKVPages retained_device_kv_pages(const SharedPrefixHandle&) const noexcept {
        return {};
    }

    [[nodiscard]] std::vector<DeviceKVPages>
    releasable_device_kv_pages(std::span<const ContinuationHandle* const> continuations,
                               std::span<const SharedPrefixHandle* const> shared) const {
        if (!continuations.empty() || !shared.empty()) {
            refuse_call<Family>("releasing kept context");
        }
        return {};
    }
};

} // namespace ninfer::models::lanes
