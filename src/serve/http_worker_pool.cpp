#include "serve/http_transport.h"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <list>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>

namespace ninfer::serve {
namespace {

class HttpWorkerPool final : public httplib::TaskQueue {
    using Job     = std::function<void()>;
    using Workers = std::list<std::jthread>;
    enum class Lifetime { Permanent, Elastic };
    static constexpr auto kIdleTimeout = std::chrono::seconds(3);

public:
    HttpWorkerPool(std::size_t base, std::size_t capacity) : capacity_(capacity) {
        try {
            std::lock_guard lock(mutex_);
            for (std::size_t i = 0; i < base; ++i) { start_worker(Lifetime::Permanent); }
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~HttpWorkerPool() override { shutdown(); }

    bool enqueue(Job job) override {
        Workers finished;
        {
            std::lock_guard lock(mutex_);
            if (stopping_ || jobs_.size() >= capacity_) { return false; }
            finished.splice(finished.end(), retired_);

            // Count a worker from launch, even before its first wakeup. A whole burst
            // can arrive before any of the notified workers takes a job.
            const auto available = workers_.size() - busy_;
            if (jobs_.size() >= available && workers_.size() < capacity_ + 1) {
                try {
                    start_worker(Lifetime::Elastic);
                } catch (const std::system_error&) {
                    // The permanent workers can still drain the bounded queue.
                }
            }
            jobs_.push_back(std::move(job));
        }
        ready_.notify_one();
        return true;
    }

    void shutdown() override {
        Workers closing;
        {
            std::lock_guard lock(mutex_);
            if (stopping_) { return; }
            stopping_ = true;
            closing.splice(closing.end(), workers_);
            closing.splice(closing.end(), retired_);
        }
        ready_.notify_all();
        // The jthreads join here, outside the lock, after draining accepted jobs.
    }

private:
    // Called with mutex_ held. Publish the slot only after thread creation succeeds.
    void start_worker(Lifetime lifetime) {
        Workers starting(1);
        auto slot = starting.begin();
        *slot     = std::jthread([this, slot, lifetime] { run(slot, lifetime); });
        workers_.splice(workers_.end(), starting);
    }

    void run(const Workers::iterator& self, Lifetime lifetime) {
        std::unique_lock lock(mutex_);
        const auto ready = [this] { return stopping_ || !jobs_.empty(); };
        for (;;) {
            if (lifetime == Lifetime::Permanent) {
                ready_.wait(lock, ready);
            } else if (!ready_.wait_for(lock, kIdleTimeout, ready)) {
                // A worker cannot join itself. Hand it back to the listener.
                retired_.splice(retired_.end(), workers_, self);
                return;
            }
            if (jobs_.empty()) { return; }

            ++busy_;
            {
                auto job = std::move(jobs_.front());
                jobs_.pop_front();
                lock.unlock();
                job();
            }
            lock.lock();
            --busy_;
        }
    }

    const std::size_t capacity_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<Job> jobs_;
    Workers workers_, retired_;
    std::size_t busy_ = 0;
    bool stopping_    = false;
};

} // namespace

void configure_http_workers(httplib::Server& server, std::size_t concurrency,
                            std::size_t max_pending) {
    // Capybaras love a thread pool. No need to wake the whole herd for one connection.
    // Leave one worker beyond admission capacity for health checks and overload responses.
    server.new_task_queue = [concurrency, max_pending] {
        return new HttpWorkerPool(concurrency + 1, concurrency + max_pending);
    };
}

} // namespace ninfer::serve
