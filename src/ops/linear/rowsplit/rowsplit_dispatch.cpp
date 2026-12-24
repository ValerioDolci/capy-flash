#include "ops/linear/rowsplit/rowsplit_dispatch.h"

#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

std::span<const RowSplitShape> registered_shapes(QType qtype) {
    switch (qtype) {
    case QType::Q4_G64_FP16:
        return q4_linear_shapes();
    case QType::Q5_G64_FP16:
        return q5_linear_shapes();
    case QType::Q6_G64_FP16:
        return q6_linear_shapes();
    default:
        throw std::invalid_argument("row-split linear: unsupported weight qtype");
    }
}

} // namespace

RowSplitLaunch select_rowsplit_launch(QType qtype, std::int32_t n, std::int32_t k,
                                      std::int32_t tokens, LinearPolicy policy) {
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("row-split linear: unsupported policy");
    }
    if (tokens <= 0) { throw std::invalid_argument("row-split linear: T must be positive"); }
    for (const RowSplitShape& shape : registered_shapes(qtype)) {
        if (shape.k != k || !(shape.fewer_rows ? n > 0 && n < shape.n : n == shape.n)) { continue; }
        if (tokens > shape.routes.back().tokens || tokens % shape.token_step != 0) {
            throw std::invalid_argument("row-split linear: [" + std::to_string(n) + "," +
                                        std::to_string(k) + "] takes T a multiple of " +
                                        std::to_string(shape.token_step) + " up to " +
                                        std::to_string(shape.routes.back().tokens));
        }
        for (const RowSplitRoute& route : shape.routes) {
            if (tokens <= route.tokens) { return route.launch; }
        }
    }
    throw std::invalid_argument("row-split linear: unsupported shape");
}

void rowsplit_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                       cudaStream_t stream) {
    select_rowsplit_launch(weight.qtype, weight.n, weight.k, x.ne[1], policy)(x, weight, out,
                                                                              stream);
}

} // namespace ninfer::ops::detail
