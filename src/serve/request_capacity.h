#pragma once

#include "serve/generation_service.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>

namespace ninfer::serve {

struct RequestCapacity {
    explicit RequestCapacity(std::size_t limit) : max_requests(limit) {}

    using Clock = std::chrono::steady_clock;

    void note_loaded(Clock::time_point finished) {
        std::lock_guard lock(mutex);
        // A request may have released its reservation since the load finished.
        last_activity = std::max(last_activity, finished);
    }

    struct UnloadDecision {
        bool started        = false;
        std::size_t holders = 0;
    };

    // The caller holds the lifecycle lock. Check for activity and claim Unloading
    // under the same lock as admission and release. Only the timer supplies a cutoff.
    [[nodiscard]] UnloadDecision begin_unload(std::atomic<EngineState>& state,
                                              std::optional<Clock::time_point> idle_since = {}) {
        std::lock_guard lock(mutex);
        if (state.load(std::memory_order_relaxed) != EngineState::Loaded) { return {}; }
        // Never drain the hot spring while a capybara is still soaking.
        const auto holders = requests + token_counts;
        if (holders != 0 || (idle_since && last_activity > *idle_since)) {
            return {.holders = holders};
        }
        // Later arrivals wait in ensure_loaded() and reload the Engine after teardown.
        state.store(EngineState::Unloading, std::memory_order_release);
        return {.started = true};
    }

private:
    friend class EngineUse;
    std::mutex mutex;
    const std::size_t max_requests;
    std::size_t requests            = 0;
    std::size_t token_counts        = 0;
    Clock::time_point last_activity = Clock::time_point::min();
};

// Both operations keep the Engine resident. Only generation consumes a request slot.
class EngineUse {
public:
    enum class Kind { Generation, TokenCount };

    EngineUse(std::shared_ptr<RequestCapacity> capacity, Kind kind)
        : capacity_(std::move(capacity)), kind_(kind) {
        std::unique_lock lock(capacity_->mutex);
        if (kind_ == Kind::Generation && capacity_->requests >= capacity_->max_requests) {
            lock.unlock();
            throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
        }
        ++counter();
    }

    ~EngineUse() {
        std::lock_guard lock(capacity_->mutex);
        --counter();
        capacity_->last_activity = RequestCapacity::Clock::now();
    }

    EngineUse(const EngineUse&)            = delete;
    EngineUse& operator=(const EngineUse&) = delete;

private:
    std::size_t& counter() noexcept {
        return kind_ == Kind::Generation ? capacity_->requests : capacity_->token_counts;
    }

    std::shared_ptr<RequestCapacity> capacity_;
    const Kind kind_;
};

struct RequestLifetime {
    using Clock = RequestCapacity::Clock;

    RequestLifetime(std::shared_ptr<RequestCapacity> owner, Clock::time_point begin,
                    Clock::time_point limit)
        : started(begin), deadline(limit), use_(std::move(owner), EngineUse::Kind::Generation) {}

    const Clock::time_point started;
    Clock::time_point deadline;

private:
    EngineUse use_;
};

} // namespace ninfer::serve
