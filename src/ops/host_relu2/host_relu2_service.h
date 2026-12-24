#pragma once

#include "ops/host_moe/host_moe_mailbox.h"
#include "ops/host_relu2/host_relu2_executor.h"

#include <vector>

namespace ninfer::ops::host {

// relu² experts behind the mailbox's doorbells (HostRelu2Executor): `layers[l]` = host banks of
// expert layer l; they must outlive the mailbox.
[[nodiscard]] HostExpertService host_relu2_service(std::vector<HostRelu2Layer> layers,
                                                   HostRelu2Executor::Options options = {});

} // namespace ninfer::ops::host
