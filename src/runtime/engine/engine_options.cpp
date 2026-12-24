#include "runtime/engine/engine_options.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>

namespace ninfer::runtime {

EngineOptions normalize_engine_options(EngineOptions options) {
    switch (options.purpose) {
    case EnginePurpose::Generation:
        break;
    case EnginePurpose::CausalScoring:
        options.max_concurrency      = 1;
        options.max_pending_requests = 1;
        options.kv_capacity          = KvCapacityPolicy::explicit_capacity(options.max_context);
        options.speculative          = {};
        options.enable_vision        = false;
        options.vision_device.reset();
        options.max_vision_tokens.reset();
        options.max_prompt_vision_tokens.reset();
        options.use_cuda_graph = false;
        options.context_cache  = ContextCacheOptions{.enabled = false};
        break;
    default:
        throw std::invalid_argument("Engine purpose is invalid");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumEngineConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1,16]");
    }

    if (options.tp != 1 && options.tp != 2) {
        throw std::invalid_argument("Engine tp must be 1 or 2");
    }
    if (options.devices.empty()) {
        if (options.tp != 1) {
            throw std::invalid_argument("Engine tp 2 requires one device id per rank in devices");
        }
        options.devices = {options.device};
    }
    if (options.devices.size() != static_cast<std::size_t>(options.tp) ||
        options.devices.front() != options.device) {
        throw std::invalid_argument(
            "Engine devices must list one id per tensor-parallel rank, starting with device");
    }

    ContextCacheOptions& cache      = options.context_cache;
    const std::uint32_t concurrency = options.max_concurrency;
    if (!cache.enabled || cache.disk_directory.empty() || cache.disk_capacity_bytes == 0) {
        cache.disk_directory.clear();
        cache.disk_capacity_bytes = 0;
    } else {
        // Disk tier validity: the artifact and the executable that computed the records.
        const auto identity = [](const std::filesystem::path& path) {
            std::error_code error;
            const std::filesystem::path real = std::filesystem::weakly_canonical(path, error);
            const auto size                  = std::filesystem::file_size(real, error);
            const auto mtime                 = std::filesystem::last_write_time(real, error);
            return real.string() + ":" + std::to_string(error ? 0 : size) + ":" +
                   std::to_string(mtime.time_since_epoch().count());
        };
        cache.disk_identity =
            "artifact=" + identity(options.artifact_path) + ";exe=" + identity("/proc/self/exe");
        // Keys stored under YaRN carry its rotation: they resume only a run with the same YaRN.
        if (options.rope_yarn_factor > 1.0F) {
            cache.disk_identity += ";yarn=" + std::to_string(options.rope_yarn_factor) + "/" +
                                   std::to_string(options.rope_original_max_position);
        }
    }
    if (!cache.enabled) {
        if ((cache.device_state_slots && *cache.device_state_slots != 0) ||
            (cache.max_private_continuations && *cache.max_private_continuations != concurrency) ||
            (cache.max_shared_prefixes && *cache.max_shared_prefixes != 0) ||
            (cache.max_long_anchors_per_continuation &&
             *cache.max_long_anchors_per_continuation != 0)) {
            throw std::invalid_argument("disabled context cache accepts only root-only capacities");
        }
        cache.device_state_slots                = 0;
        cache.host_state_slots                  = 0;
        cache.host_kv_capacity_bytes            = 0;
        cache.max_private_continuations         = concurrency;
        cache.max_shared_prefixes               = 0;
        cache.max_long_anchors_per_continuation = 0;
        return options;
    }

    // At tp 2 the Host tiers are off unless asked for (serve: --profile 27b, --host-state-slots),
    // and then every endpoint, rewrite and anchor checkpoint must fit in Device StateImages. An
    // in-prefill private capture (TurnClosure rewrite, long anchor) that finds the Device State
    // pool full first releases idle private continuations without a live session, least valuable
    // and oldest first, as for every Program with no Host StateImages; a capture that still does
    // not fit is skipped, and the next turn re-prefills from an earlier checkpoint or the root. The
    // default pool matches the private catalog, one checkpoint image per retained continuation;
    // each image costs one StateImage per rank (about 73 MiB for Qwen3.8 27B).
    const std::uint32_t minimum_private = options.tp == 2 ? 8U : 0U;
    const std::uint64_t default_device_states =
        options.tp == 2 ? std::max<std::uint64_t>(2ULL * concurrency, minimum_private)
                        : concurrency;
    cache.device_state_slots =
        cache.device_state_slots.value_or(static_cast<std::uint32_t>(default_device_states));
    const std::uint64_t default_private =
        std::max<std::uint64_t>(2ULL * concurrency, minimum_private);
    cache.max_private_continuations =
        cache.max_private_continuations.value_or(static_cast<std::uint32_t>(default_private));
    cache.max_shared_prefixes = cache.max_shared_prefixes.value_or(
        std::max(concurrency, static_cast<std::uint32_t>(kMaximumExplicitPromptCacheMarkers)));
    cache.max_long_anchors_per_continuation = cache.max_long_anchors_per_continuation.value_or(2U);

    if (*cache.max_private_continuations < concurrency) {
        throw std::invalid_argument(
            "context cache max_private_continuations must cover every active request");
    }
    const std::uint64_t total_device_state_slots =
        static_cast<std::uint64_t>(concurrency) + *cache.device_state_slots;
    if (total_device_state_slots > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("context cache Device state capacity exceeds uint32");
    }
    const std::uint64_t address_spaces =
        static_cast<std::uint64_t>(*cache.max_private_continuations) + *cache.max_shared_prefixes;
    if (address_spaces > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("context cache address-space capacity exceeds uint32");
    }
    if (*cache.max_long_anchors_per_continuation != 0 &&
        *cache.max_private_continuations >
            std::numeric_limits<std::size_t>::max() / *cache.max_long_anchors_per_continuation) {
        throw std::overflow_error("context cache long-anchor capacity exceeds size_t");
    }
    return options;
}

} // namespace ninfer::runtime
