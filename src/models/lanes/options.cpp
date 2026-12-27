#include "models/lanes/options.h"

#include <stdexcept>
#include <string>

namespace ninfer::models::lanes {

void validate_engine_options(const EngineOptions& options, const ExecutionContext& execution,
                             std::string_view model, bool k8v4) {
    const std::string name(model);
    if (options.tp != 1 && options.tp != 2) {
        throw std::invalid_argument(name + " runs on one or two GPUs: pass --tp 1 or --tp 2");
    }
    if (execution.tp != options.tp || !execution.dev[0]) {
        throw std::invalid_argument("Engine execution context does not match options.tp");
    }
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    // More than one request: the lanes share one pool of KV pages (--kv-capacity) and decode
    // together in one forward per step.
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumEngineConcurrency) {
        const std::string most = std::to_string(kMaximumEngineConcurrency);
        throw std::invalid_argument(name + " serves 1.." + most +
                                    " requests at a time: pass --max-concurrency 1.." + most);
    }
    if (!options.context_cache.disk_directory.empty()) {
        throw std::invalid_argument(name +
                                    " context cache has no disk tier: remove --disk-cache-dir");
    }
    if (options.kv_cache != KvCacheStorage::BFloat16 &&
        !(k8v4 && options.kv_cache == KvCacheStorage::Fp8KeyNvfp4Value)) {
        throw std::invalid_argument(
            name + (k8v4 ? " keeps its KV cache in BF16 or K8V4: pass --kv-dtype bf16 or k8v4"
                         : " keeps its KV cache in BF16: pass --kv-dtype bf16"));
    }
}

} // namespace ninfer::models::lanes
