#pragma once

#include "serve/generation_service.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <mutex>
#include <utility>

namespace ninfer::serve {

struct RequestCapacity {
    using Clock = std::chrono::steady_clock;

    explicit RequestCapacity(std::size_t limit) : max_requests(limit) {}

    std::mutex mutex;
    std::size_t requests = 0;
    const std::size_t max_requests;
    // Engine calls outside a request (token counting): they hold the Engine like a request, so
    // an unload waits for neither and refuses both.
    std::size_t token_counts = 0;
    // When a request or a use last started or ended (steady clock ns): --idle-unload-seconds.
    std::atomic<std::int64_t> last_activity_ns{0};

    void touch() noexcept {
        last_activity_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                               std::memory_order_relaxed);
    }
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
        if (kind_ == Kind::Generation) { capacity_->touch(); }
    }

    ~EngineUse() {
        std::lock_guard lock(capacity_->mutex);
        --counter();
        capacity_->touch();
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
