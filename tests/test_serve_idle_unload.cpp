// Exercise the unload decision without an Engine, GPUs or wall-clock sleeps.
// Only the test thread drives lifecycle transitions, as if holding the lifecycle lock.
#include "serve/request_capacity.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <thread>
#include <utility>

namespace {

using namespace ninfer::serve;
using namespace std::chrono_literals;
using Clock = RequestCapacity::Clock;

int failures = 0;

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

struct Fixture {
    const Clock::time_point cutoff            = Clock::now() - 10s;
    std::shared_ptr<RequestCapacity> capacity = std::make_shared<RequestCapacity>(2);
    std::atomic<EngineState> state{EngineState::Loaded};

    Fixture() { capacity->note_loaded(cutoff - 1s); }

    std::shared_ptr<RequestLifetime> request() {
        return std::make_shared<RequestLifetime>(capacity, Clock::now(), Clock::time_point::max());
    }

    void expect_loaded(const char* message) {
        check(!capacity->begin_unload(state, cutoff).started && state == EngineState::Loaded,
              message);
    }
};

void response_release() {
    Fixture f;
    auto response = f.request();
    auto writer   = response;
    response.reset();
    f.expect_loaded("unloaded before the last response reference was released");

    // Either ordering is legal. The timer must see the holder or its release timestamp.
    std::thread finish([held = std::move(writer)]() mutable { held.reset(); });
    f.expect_loaded("unloaded while the response was being released");
    finish.join();
    f.expect_loaded("stale idle tick unloaded just after response release");
    // A delayed load notification must not move the release timestamp backwards.
    f.capacity->note_loaded(f.cutoff);
    f.expect_loaded("late load notification erased newer response activity");
    check(f.capacity->begin_unload(f.state, Clock::now()).started,
          "response release left the Engine permanently busy");
}

void failed_preparation() {
    Fixture f;

    struct PreparationError {};

    try {
        auto request = f.request();
        throw PreparationError{};
    } catch (const PreparationError&) {}
    f.expect_loaded("failed preparation did not restart the idle interval");
    check(f.capacity->begin_unload(f.state).started, "failed preparation leaked a reservation");
}

void overlapping_holders() {
    Fixture f;
    auto first  = f.request();
    auto second = f.request();
    try {
        (void)f.request();
        check(false, "accepted a request over capacity");
    } catch (const ninfer::RequestError& error) {
        check(error.kind() == ninfer::RequestErrorKind::Overloaded, "wrong error for a full queue");
    }
    {
        EngineUse count(f.capacity, EngineUse::Kind::TokenCount);
        check(f.capacity->begin_unload(f.state).holders == 3, "manual unload missed a holder");
        first.reset();
        auto replacement = f.request();
        second.reset();
        check(f.capacity->begin_unload(f.state).holders == 2, "lost a holder on slot reuse");
        replacement.reset();
        check(f.capacity->begin_unload(f.state).holders == 1,
              "token count did not block manual unload");
    }
    check(f.capacity->begin_unload(f.state).started && f.state == EngineState::Unloading,
          "manual unload waited for the idle timeout");
}

void token_count() {
    Fixture f;
    {
        EngineUse count(f.capacity, EngineUse::Kind::TokenCount);
        f.expect_loaded("idle unload ignored a token count");
    }
    f.expect_loaded("a completed token count did not restart the idle interval");
    check(f.capacity->begin_unload(f.state, Clock::now()).started, "token count leaked a holder");
}

void idle_deadline_and_reload() {
    Fixture f;
    const auto loaded = f.cutoff - 1s;
    check(!f.capacity->begin_unload(f.state, loaded - Clock::duration{1}).started,
          "unloaded one tick early");
    check(f.capacity->begin_unload(f.state, loaded).started && f.state == EngineState::Unloading,
          "missed the exact idle deadline");

    // When the timer wins, a new reservation must see Unloading and wait for a reload.
    auto late = f.request();
    check(f.state == EngineState::Unloading, "late arrival reversed a committed unload");
    late.reset();
    for (auto other : {EngineState::Unloading, EngineState::Unloaded, EngineState::Loading}) {
        f.state = other;
        check(!f.capacity->begin_unload(f.state, Clock::now()).started && f.state == other,
              "timer claimed a non-loaded Engine");
    }
    // Advance past the last response so it cannot hide a missing reset on reload.
    const auto before_reload = Clock::now();
    const auto reloaded      = before_reload + 1s;
    f.capacity->note_loaded(reloaded);
    f.state = EngineState::Loaded;
    check(!f.capacity->begin_unload(f.state, before_reload).started &&
              f.state == EngineState::Loaded,
          "old timer tick unloaded the new Engine");
    check(f.capacity->begin_unload(f.state, reloaded).started,
          "reloaded Engine never became eligible for idle unload");
}

} // namespace

int main() {
    response_release();
    failed_preparation();
    overlapping_holders();
    token_count();
    idle_deadline_and_reload();
    return failures == 0 ? 0 : 1;
}
