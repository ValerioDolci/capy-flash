// ninfer::ops - gdp_conv_silu and gdp_output_gate_norm wrappers: validate the public contract,
// then launch.
#include "ninfer/ops/gated_delta_product.h"

#include "ops/common/validate.h"
#include "ops/gated_delta_product/launch.h"

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops {
namespace {

namespace gdp = detail::gated_delta_product;

void require(bool condition, const char* op, const std::string& message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool is_shape(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t n1 = 1,
              std::int32_t n2 = 1) {
    return t.dtype == dtype && t.data != nullptr && t.is_contiguous() && t.ne[0] == n0 &&
           t.ne[1] == n1 && t.ne[2] == n2 && t.ne[3] == 1;
}

} // namespace

void gdp_conv_silu(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                   const Tensor& source_slots, const Tensor& destination_slots, bool commit_state,
                   Tensor* conv_record, Tensor& q_out, Tensor& k_out, Tensor& v_out,
                   cudaStream_t stream) {
    constexpr const char* kOp   = "gdp_conv_silu";
    const std::int32_t channels = x.ne[0];
    const std::int32_t heads    = channels / gdp::kConvRowsPerHead;
    require(channels % gdp::kConvRowsPerHead == 0 && gdp::is_supported_heads(heads), kOp,
            "x must have 704H channels with H in {24, 12}");
    const std::int32_t columns = x.ne[1];
    const std::int32_t rows    = x.ne[2];
    require(columns >= 1, kOp, "W must be positive");
    require(rows >= 1 && rows <= gdp::kMaxRows, kOp, "B must be in [1, 8]");
    require(is_shape(x, DType::BF16, channels, columns, rows), kOp,
            "x must be contiguous BF16 [C,W,B]");
    require(is_shape(weight, DType::BF16, channels, 4), kOp,
            "weight must be contiguous BF16 [C,4]");
    require(conv_states.ne[2] >= 1 &&
                is_shape(conv_states, DType::BF16, channels, gdp::kConvHistory, conv_states.ne[2]),
            kOp, "conv_states must be contiguous BF16 [C,3,Slots]");
    require(is_shape(source_slots, DType::I32, rows), kOp, "source_slots must be I32 [B]");
    if (commit_state) {
        require(is_shape(destination_slots, DType::I32, rows), kOp,
                "destination_slots must be I32 [B]");
    }
    require(is_shape(q_out, DType::BF16, gdp::kQueryRowsPerHead * heads, columns, rows), kOp,
            "q_out must be contiguous BF16 [128H,W,B]");
    require(is_shape(k_out, DType::BF16, gdp::kKeyRowsPerHead * heads, columns, rows), kOp,
            "k_out must be contiguous BF16 [384H,W,B]");
    require(is_shape(v_out, DType::BF16, gdp::kValueRowsPerHead * heads, columns, rows), kOp,
            "v_out must be contiguous BF16 [192H,W,B]");
    if (conv_record != nullptr) {
        require(is_shape(*conv_record, DType::BF16, channels, columns, rows), kOp,
                "conv_record must be contiguous BF16 [C,W,B]");
    }

    std::vector<const Tensor*> all{&x,     &weight, &conv_states, &source_slots,
                                   &q_out, &k_out,  &v_out};
    if (commit_state) { all.push_back(&destination_slots); }
    if (conv_record != nullptr) { all.push_back(conv_record); }
    for (const Tensor* t : all) {
        require(detail::aligned_to(t->data, t->dtype == DType::I32 ? 4 : 16), kOp,
                "operands must be 16-byte aligned (selectors 4-byte)");
    }
    for (std::size_t i = 0; i < all.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            const bool both_selectors = all[i]->dtype == DType::I32 && all[j]->dtype == DType::I32;
            require(both_selectors || !detail::overlaps(*all[i], *all[j]), kOp,
                    "operands must not overlap");
        }
    }

    gdp::ConvArgs args;
    args.x      = x.data;
    args.weight = weight.data;
    args.states = conv_states.data;
    args.source = static_cast<const std::int32_t*>(source_slots.data);
    args.destination =
        commit_state ? static_cast<const std::int32_t*>(destination_slots.data) : nullptr;
    args.record  = conv_record != nullptr ? conv_record->data : nullptr;
    args.q_out   = q_out.data;
    args.k_out   = k_out.data;
    args.v_out   = v_out.data;
    args.heads   = heads;
    args.columns = columns;
    args.rows    = rows;
    args.slots   = conv_states.ne[2];
    gdp::conv_silu_launch(args, stream);
}

void gdp_output_gate_norm(const Tensor& o, const Tensor& z, const Tensor& weight, float eps,
                          Tensor& y, cudaStream_t stream) {
    constexpr const char* kOp = "gdp_output_gate_norm";
    const std::int32_t heads  = o.ne[1];
    const std::int32_t tokens = o.ne[2];
    require(heads >= 1 && tokens >= 1 && is_shape(o, DType::BF16, 64, heads, tokens), kOp,
            "o must be contiguous BF16 [64,H,T]");
    require(is_shape(z, DType::BF16, 64, heads, tokens), kOp, "z must be contiguous BF16 [64,H,T]");
    require(is_shape(weight, DType::BF16, 64 * heads), kOp, "weight must be contiguous BF16 [64H]");
    require(is_shape(y, DType::BF16, 64 * heads, tokens), kOp, "y must be contiguous BF16 [64H,T]");
    require(std::isfinite(eps) && eps > 0.0F, kOp, "eps must be finite and positive");
    for (const Tensor* t : std::initializer_list<const Tensor*>{&o, &z, &weight, &y}) {
        require(detail::aligned_to(t->data, 4), kOp, "operands must be 4-byte aligned");
    }
    for (const Tensor* t : {&o, &z, &weight}) {
        require(!detail::overlaps(y, *t), kOp, "y must not overlap an input");
    }
    gdp::output_gate_norm_launch(o, z, weight, eps, y, stream);
}

} // namespace ninfer::ops
