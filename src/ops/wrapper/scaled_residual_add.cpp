#include "ninfer/ops/scaled_residual_add.h"

#include "ops/common/validate.h"
#include "ops/launcher/scaled_residual_add.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {

void scaled_residual_add(const Tensor& gamma, const Tensor& update, Tensor& x,
                         cudaStream_t stream) {
    if (gamma.dtype != DType::BF16 || update.dtype != DType::BF16 || x.dtype != DType::BF16) {
        throw std::invalid_argument("scaled_residual_add: gamma/update/x must be BF16");
    }
    const std::int32_t features = x.ne[0];
    if (features <= 0 || x.ne[1] <= 0 || x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("scaled_residual_add: x must be [D,T] with D, T >= 1");
    }
    for (int dim = 0; dim < 4; ++dim) {
        if (update.ne[dim] != x.ne[dim]) {
            throw std::invalid_argument("scaled_residual_add: update and x shapes must match");
        }
    }
    if (gamma.ne[0] != features || gamma.ne[1] != 1 || gamma.ne[2] != 1 || gamma.ne[3] != 1) {
        throw std::invalid_argument("scaled_residual_add: gamma must be [D]");
    }
    if (!gamma.is_contiguous() || !update.is_contiguous() || !x.is_contiguous()) {
        throw std::invalid_argument("scaled_residual_add: gamma/update/x must be contiguous");
    }
    if (gamma.data == nullptr || update.data == nullptr || x.data == nullptr) {
        throw std::invalid_argument("scaled_residual_add: gamma/update/x data must be non-null");
    }
    if (detail::overlaps(gamma, x) || detail::overlaps(update, x) ||
        detail::overlaps(gamma, update)) {
        throw std::invalid_argument("scaled_residual_add: gamma, update and x must not overlap");
    }
    detail::scaled_residual_add_launch(gamma, update, x, stream);
}

} // namespace ninfer::ops
