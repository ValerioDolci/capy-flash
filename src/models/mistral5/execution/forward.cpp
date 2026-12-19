#include "models/mistral5/execution/forward.h"

#include "models/mistral5/execution/forward/blocks.h"
#include "models/mistral5/execution/forward/core.h"
#include "models/mistral5/execution/forward/prefetch.h"
#include "models/mistral5/execution/forward/residual.h"

namespace ninfer::models::mistral5::execution {

template class Forward<WorkspaceArena>;
template class Forward<WorkspaceLayoutBuilder>;

} // namespace ninfer::models::mistral5::execution
