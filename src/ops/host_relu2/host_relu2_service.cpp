#include "ops/host_relu2/host_relu2_service.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

namespace ninfer::ops::host {

HostExpertService host_relu2_service(std::vector<HostRelu2Layer> layers,
                                     HostRelu2Executor::Options options) {
    HostExpertService service;
    service.layers = static_cast<std::int32_t>(layers.size());
    service.start  = [layers = std::move(layers),
                     options](HostCpuPool& pool,
                              const HostMoeMailboxConfig& config) -> HostExpertService::Run {
        auto executor =
            std::make_shared<HostRelu2Executor>(pool, config.max_tokens, config.top_k, options);
        return
            [&layers, executor = std::move(executor)](std::int32_t layer, const HostMoeJob& job) {
                return executor->run(layers[static_cast<std::size_t>(layer)], job);
            };
    };
    return service;
}

} // namespace ninfer::ops::host
