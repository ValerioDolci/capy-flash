// ninfer::ops - gated_delta_product wrappers: validate the public contract, then launch.
#include "ninfer/ops/gated_delta_product.h"

#include "ops/common/validate.h"
#include "ops/gated_delta_product/chunked/launch.h"
#include "ops/gated_delta_product/launch.h"

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops {
namespace {

namespace gdp = detail::gated_delta_product;

void require(bool condition, const char* op, const std::string& message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

void require_tensor(const Tensor& t, DType dtype, std::initializer_list<std::int32_t> shape,
                    std::uintptr_t alignment, const char* op, const char* name) {
    bool ok = t.dtype == dtype && t.data != nullptr && t.is_contiguous() &&
              detail::aligned_to(t.data, alignment);
    int d = 0;
    for (const std::int32_t extent : shape) { ok = ok && t.ne[d++] == extent; }
    for (; d < 4; ++d) { ok = ok && t.ne[d] == 1; }
    require(ok, op, std::string(name) + " has an invalid dtype, shape, layout or alignment");
}

void require_heads(std::int32_t heads, const char* op) {
    require(gdp::is_supported_heads(heads), op, "H must be 24 or 12");
}

void require_disjoint(const std::vector<const Tensor*>& outputs,
                      const std::vector<const Tensor*>& inputs, const char* op) {
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        for (const Tensor* input : inputs) {
            require(!detail::overlaps(*outputs[i], *input), op, "an output overlaps an input");
        }
        for (std::size_t j = 0; j < i; ++j) {
            require(!detail::overlaps(*outputs[i], *outputs[j]), op, "outputs overlap");
        }
    }
}

// A BF16 operand [inner..., W, B] whose columns are contiguous and advance by one constant stride.
struct Columns {
    std::int64_t pitch = 0; // elements between consecutive columns, w first
    Tensor extent;          // the bytes from the first column to the last, for overlap checks
};

Columns require_columns(const Tensor& t, std::initializer_list<std::int32_t> inner,
                        std::int32_t width, std::int32_t rows, const char* op, const char* name) {
    bool ok = t.dtype == DType::BF16 && t.data != nullptr && detail::aligned_to(t.data, 2);
    std::int64_t height = 1;
    int d               = 0;
    for (const std::int32_t extent : inner) {
        ok = ok && t.ne[d] == extent && t.nb[d] == height * 2;
        height *= extent;
        ++d;
    }
    ok = ok && t.ne[d] == width && t.ne[d + 1] == rows;
    for (int rest = d + 2; rest < 4; ++rest) { ok = ok && t.ne[rest] == 1; }
    const std::int64_t stride = width > 1 ? t.nb[d] : (rows > 1 ? t.nb[d + 1] : height * 2);
    ok                        = ok && stride % 2 == 0 && stride >= height * 2 &&
         (width == 1 || rows == 1 || t.nb[d + 1] == width * stride);
    require(ok, op, std::string(name) + " has an invalid dtype, shape, layout or alignment");
    const std::int64_t span = (static_cast<std::int64_t>(width) * rows - 1) * (stride / 2) + height;
    require(span <= std::numeric_limits<std::int32_t>::max(), op,
            std::string(name) + " spans too many elements");
    return {stride / 2, Tensor(t.data, DType::BF16, {static_cast<std::int32_t>(span)})};
}

// q, k, v, a, b, A_log, dt_bias of `columns` public columns (k and v as [128,3,H,..] and
// [64,3,H,..]; `split` passes the extra column axis of the replay form).
struct Activations {
    const Tensor& q;
    const Tensor& k;
    const Tensor& v;
    const Tensor& a;
    const Tensor& b;
    const Tensor& a_log;
    const Tensor& dt_bias;
};

void require_parameters(const Activations& x, std::int32_t heads, const char* op) {
    require_tensor(x.a_log, DType::FP32, {heads}, 4, op, "A_log");
    require_tensor(x.dt_bias, DType::FP32, {heads}, 4, op, "dt_bias");
}

gdp::RecurrentArgs recurrent_args(const Activations& x, Tensor& out, std::int32_t heads) {
    gdp::RecurrentArgs args;
    args.q       = static_cast<const __nv_bfloat16*>(x.q.data);
    args.k       = static_cast<const __nv_bfloat16*>(x.k.data);
    args.v       = static_cast<const __nv_bfloat16*>(x.v.data);
    args.a       = static_cast<const __nv_bfloat16*>(x.a.data);
    args.b       = static_cast<const __nv_bfloat16*>(x.b.data);
    args.a_log   = static_cast<const float*>(x.a_log.data);
    args.dt_bias = static_cast<const float*>(x.dt_bias.data);
    args.out     = static_cast<__nv_bfloat16*>(out.data);
    args.heads   = heads;
    return args;
}

} // namespace

std::size_t gated_delta_product_workspace_bytes(std::int32_t heads, std::int32_t min_tokens,
                                                std::int32_t max_tokens) {
    constexpr const char* kOp = "gated_delta_product_workspace_bytes";
    require_heads(heads, kOp);
    require(min_tokens >= 1 && max_tokens >= min_tokens, kOp, "invalid token interval");
    return gdp::chunked::workspace_bytes(heads, max_tokens);
}

void gated_delta_product(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& a,
                         const Tensor& b, const Tensor& A_log, const Tensor& dt_bias,
                         WorkspaceArena& workspace, const Tensor& state_in, Tensor& state_out,
                         Tensor& out, DeviceExecutionView execution) {
    constexpr const char* kOp = "gated_delta_product";
    const std::int32_t heads  = q.ne[1];
    const std::int32_t tokens = q.ne[2];
    require_heads(heads, kOp);
    require(tokens >= 1, kOp, "T must be positive");
    const Activations x{q, k, v, a, b, A_log, dt_bias};
    require_tensor(q, DType::BF16, {128, heads, tokens}, 16, kOp, "q");
    require_tensor(k, DType::BF16, {128, 3, heads, tokens}, 16, kOp, "k");
    require_tensor(v, DType::BF16, {64, 3, heads, tokens}, 16, kOp, "v");
    require_tensor(a, DType::BF16, {heads, tokens}, 2, kOp, "a");
    require_tensor(b, DType::BF16, {3, heads, tokens}, 2, kOp, "b");
    require_parameters(x, heads, kOp);
    require_tensor(state_in, DType::FP32, {128, 64, heads}, 16, kOp, "state_in");
    require_tensor(state_out, DType::FP32, {128, 64, heads}, 16, kOp, "state_out");
    require_tensor(out, DType::BF16, {64, heads, tokens}, 16, kOp, "out");
    require(state_in.data == state_out.data || !detail::overlaps(state_in, state_out), kOp,
            "state_in and state_out must be disjoint or the same storage");
    require_disjoint({&state_out, &out}, {&q, &k, &v, &a, &b, &A_log, &dt_bias}, kOp);
    require(!detail::overlaps(out, state_in), kOp, "out overlaps state_in");
    for (const Tensor* input : {&q, &k, &v, &a, &b, &A_log, &dt_bias}) {
        require(!detail::overlaps(*input, state_in), kOp, "an input overlaps state_in");
    }

    if (gdp::chunked::takes_route(tokens)) {
        require(execution.multiprocessor_count > 0, kOp, "invalid SM count");
        auto scope = workspace.scope();
        const DeviceSpan packets =
            workspace.alloc_bytes(gdp::chunked::workspace_bytes(heads, tokens));
        gdp::chunked::Arguments args;
        args.q         = static_cast<const __nv_bfloat16*>(q.data);
        args.k         = static_cast<const __nv_bfloat16*>(k.data);
        args.v         = static_cast<const __nv_bfloat16*>(v.data);
        args.a         = static_cast<const __nv_bfloat16*>(a.data);
        args.b         = static_cast<const __nv_bfloat16*>(b.data);
        args.a_log     = static_cast<const float*>(A_log.data);
        args.dt_bias   = static_cast<const float*>(dt_bias.data);
        args.state_in  = static_cast<const float*>(state_in.data);
        args.state_out = static_cast<float*>(state_out.data);
        args.out       = static_cast<__nv_bfloat16*>(out.data);
        args.packets   = static_cast<gdp::chunked::Packet*>(packets.data);
        args.heads     = heads;
        args.tokens    = tokens;
        gdp::chunked::launch(args, execution);
        return;
    }
    gdp::RecurrentArgs args = recurrent_args(x, out, heads);
    args.state_in           = static_cast<const float*>(state_in.data);
    args.state_out          = static_cast<float*>(state_out.data);
    args.columns            = tokens;
    args.rows               = 1;
    gdp::recurrent_launch(args, execution.stream);
}

void gated_delta_product_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                      const Tensor& a, const Tensor& b, const Tensor& A_log,
                                      const Tensor& dt_bias, Tensor& states,
                                      const Tensor& source_slots, const Tensor& destination_slots,
                                      Tensor& out, cudaStream_t stream) {
    constexpr const char* kOp = "gated_delta_product_batch_update";
    const std::int32_t heads  = q.ne[1];
    const std::int32_t rows   = q.ne[2];
    require_heads(heads, kOp);
    require(rows >= 1 && rows <= gdp::kMaxRows, kOp, "B must be in [1, 8]");
    const Activations x{q, k, v, a, b, A_log, dt_bias};
    require_tensor(q, DType::BF16, {128, heads, rows}, 16, kOp, "q");
    require_tensor(k, DType::BF16, {128, 3, heads, rows}, 16, kOp, "k");
    require_tensor(v, DType::BF16, {64, 3, heads, rows}, 16, kOp, "v");
    require_tensor(a, DType::BF16, {heads, rows}, 2, kOp, "a");
    require_tensor(b, DType::BF16, {3, heads, rows}, 2, kOp, "b");
    require_parameters(x, heads, kOp);
    const std::int32_t slots = states.ne[3];
    require(slots >= 1, kOp, "states must hold at least one slot");
    require_tensor(states, DType::FP32, {128, 64, heads, slots}, 16, kOp, "states");
    require_tensor(source_slots, DType::I32, {rows}, 4, kOp, "source_slots");
    require_tensor(destination_slots, DType::I32, {rows}, 4, kOp, "destination_slots");
    require_tensor(out, DType::BF16, {64, heads, rows}, 16, kOp, "out");
    require_disjoint({&states, &out},
                     {&q, &k, &v, &a, &b, &A_log, &dt_bias, &source_slots, &destination_slots},
                     kOp);

    gdp::RecurrentArgs args = recurrent_args(x, out, heads);
    args.state_in           = static_cast<const float*>(states.data);
    args.state_out          = static_cast<float*>(states.data);
    args.source             = static_cast<const std::int32_t*>(source_slots.data);
    args.destination        = static_cast<const std::int32_t*>(destination_slots.data);
    args.columns            = 1;
    args.rows               = rows;
    args.slots              = slots;
    args.early              = true;
    gdp::recurrent_launch(args, stream);
}

void gated_delta_product_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                       const Tensor& a, const Tensor& b, const Tensor& A_log,
                                       const Tensor& dt_bias, const Tensor& states,
                                       const Tensor& valid_columns, const Tensor& initial_slots,
                                       Tensor& key_record, Tensor& value_record,
                                       Tensor& gate_record, Tensor& out, cudaStream_t stream) {
    constexpr const char* kOp = "gated_delta_product_replay_record";
    const std::int32_t heads  = q.ne[1];
    const std::int32_t width  = q.ne[2];
    const std::int32_t rows   = q.ne[3];
    require_heads(heads, kOp);
    require(width >= 2 && width <= gdp::kMaxRecordColumns, kOp, "W must be in [2, 32]");
    require(rows >= 1 && rows <= gdp::kMaxRows, kOp, "B must be in [1, 8]");
    const Activations x{q, k, v, a, b, A_log, dt_bias};
    require_tensor(q, DType::BF16, {128, heads, width, rows}, 16, kOp, "q");
    require_tensor(k, DType::BF16, {384, heads, width, rows}, 16, kOp, "k");
    require_tensor(v, DType::BF16, {192, heads, width, rows}, 16, kOp, "v");
    require_tensor(a, DType::BF16, {heads, width, rows}, 2, kOp, "a");
    require_tensor(b, DType::BF16, {3, heads, width, rows}, 2, kOp, "b");
    require_parameters(x, heads, kOp);
    const std::int32_t slots = states.ne[3];
    require(slots >= 1, kOp, "states must hold at least one slot");
    require_tensor(states, DType::FP32, {128, 64, heads, slots}, 16, kOp, "states");
    std::vector<const Tensor*> inputs{
        &q, &k, &v, &a, &b, &A_log, &dt_bias, &states, &initial_slots};
    if (valid_columns.data != nullptr) {
        require_tensor(valid_columns, DType::I32, {rows}, 4, kOp, "valid_columns");
        inputs.push_back(&valid_columns);
    }
    require_tensor(initial_slots, DType::I32, {rows}, 4, kOp, "initial_slots");
    require_tensor(key_record, DType::BF16, {128, 3 * heads, width, rows}, 16, kOp, "key_record");
    require_tensor(value_record, DType::BF16, {64, 3 * heads, width, rows}, 16, kOp,
                   "value_record");
    require_tensor(gate_record, DType::FP32, {2, 3 * heads, width, rows}, 8, kOp, "gate_record");
    require_tensor(out, DType::BF16, {64, heads, width, rows}, 16, kOp, "out");
    require_disjoint({&key_record, &value_record, &gate_record, &out}, inputs, kOp);

    gdp::RecurrentArgs args = recurrent_args(x, out, heads);
    args.state_in           = static_cast<const float*>(states.data);
    args.source             = static_cast<const std::int32_t*>(initial_slots.data);
    args.valid              = static_cast<const std::int32_t*>(valid_columns.data);
    args.key_record         = static_cast<__nv_bfloat16*>(key_record.data);
    args.value_record       = static_cast<__nv_bfloat16*>(value_record.data);
    args.gate_record        = static_cast<float*>(gate_record.data);
    args.columns            = width;
    args.rows               = rows;
    args.slots              = slots;
    args.early              = true;
    gdp::recurrent_launch(args, stream);
}

void gdp_decode_layer(const Tensor& x, const Tensor& conv_weight, Tensor& conv_states,
                      const Tensor& a, const Tensor& b, const Tensor& z, const Tensor& A_log,
                      const Tensor& dt_bias, const Tensor& norm_weight, float eps, Tensor& states,
                      const Tensor& source_slots, const Tensor& destination_slots,
                      const Tensor& valid_columns, const GdpLayerRecords* records, Tensor& y,
                      cudaStream_t stream) {
    constexpr const char* kOp   = "gdp_decode_layer";
    const std::int32_t channels = x.ne[0];
    const std::int32_t heads    = channels / gdp::kConvRowsPerHead;
    const std::int32_t width    = x.ne[1];
    const std::int32_t rows     = x.ne[2];
    require(channels % gdp::kConvRowsPerHead == 0, kOp, "x must have 704H channels");
    require_heads(heads, kOp);
    require(rows >= 1 && rows <= gdp::kMaxRows, kOp, "B must be in [1, 8]");
    if (records == nullptr) {
        require(width == 1, kOp, "decode takes one column per row");
    } else {
        require(width >= 2 && width <= gdp::kMaxRecordColumns, kOp,
                "verification takes W in [2, 32]");
    }
    require(std::isfinite(eps) && eps > 0.0F, kOp, "eps must be finite and positive");
    const Columns x_columns = require_columns(x, {channels}, width, rows, kOp, "x");
    require_tensor(conv_weight, DType::BF16, {channels, 4}, 2, kOp, "conv_weight");
    const std::int32_t slots = states.ne[3];
    require(slots >= 1 && conv_states.ne[2] == slots, kOp, "states and conv_states share Slots");
    require_tensor(conv_states, DType::BF16, {channels, 3, slots}, 2, kOp, "conv_states");
    const Columns a_columns = require_columns(a, {heads}, width, rows, kOp, "a");
    const Columns b_columns = require_columns(b, {3, heads}, width, rows, kOp, "b");
    const Columns z_columns = require_columns(z, {64 * heads}, width, rows, kOp, "z");
    require_tensor(A_log, DType::FP32, {heads}, 4, kOp, "A_log");
    require_tensor(dt_bias, DType::FP32, {heads}, 4, kOp, "dt_bias");
    require_tensor(norm_weight, DType::BF16, {64 * heads}, 2, kOp, "norm_weight");
    require_tensor(states, DType::FP32, {128, 64, heads, slots}, 16, kOp, "states");
    require_tensor(source_slots, DType::I32, {rows}, 4, kOp, "source_slots");
    require_tensor(y, DType::BF16, {64 * heads, width, rows}, 2, kOp, "y");
    std::vector<const Tensor*> inputs{&x_columns.extent, &conv_weight,      &a_columns.extent,
                                      &b_columns.extent, &z_columns.extent, &A_log,
                                      &dt_bias,          &norm_weight,      &source_slots};
    std::vector<const Tensor*> outputs{&y, &states, &conv_states};
    if (records == nullptr) {
        require_tensor(destination_slots, DType::I32, {rows}, 4, kOp, "destination_slots");
        inputs.push_back(&destination_slots);
    } else {
        if (valid_columns.data != nullptr) {
            require_tensor(valid_columns, DType::I32, {rows}, 4, kOp, "valid_columns");
            inputs.push_back(&valid_columns);
        }
        require_tensor(records->conv, DType::BF16, {channels, width, rows}, 2, kOp, "conv record");
        require_tensor(records->key, DType::BF16, {128, 3 * heads, width, rows}, 2, kOp,
                       "key record");
        require_tensor(records->value, DType::BF16, {64, 3 * heads, width, rows}, 2, kOp,
                       "value record");
        require_tensor(records->gate, DType::FP32, {2, 3 * heads, width, rows}, 8, kOp,
                       "gate record");
        for (const Tensor* t : {&records->conv, &records->key, &records->value, &records->gate}) {
            outputs.push_back(t);
        }
    }
    require_disjoint(outputs, inputs, kOp);

    gdp::DecodeLayerArgs args;
    args.x           = static_cast<const __nv_bfloat16*>(x.data);
    args.conv_weight = static_cast<const __nv_bfloat16*>(conv_weight.data);
    args.conv_states = static_cast<__nv_bfloat16*>(conv_states.data);
    args.a           = static_cast<const __nv_bfloat16*>(a.data);
    args.b           = static_cast<const __nv_bfloat16*>(b.data);
    args.z           = static_cast<const __nv_bfloat16*>(z.data);
    args.a_log       = static_cast<const float*>(A_log.data);
    args.dt_bias     = static_cast<const float*>(dt_bias.data);
    args.norm_weight = static_cast<const __nv_bfloat16*>(norm_weight.data);
    args.states      = static_cast<float*>(states.data);
    args.source      = static_cast<const std::int32_t*>(source_slots.data);
    args.destination =
        records == nullptr ? static_cast<const std::int32_t*>(destination_slots.data) : nullptr;
    args.valid =
        records != nullptr ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr;
    if (records != nullptr) {
        args.conv_record  = static_cast<__nv_bfloat16*>(records->conv.data);
        args.key_record   = static_cast<__nv_bfloat16*>(records->key.data);
        args.value_record = static_cast<__nv_bfloat16*>(records->value.data);
        args.gate_record  = static_cast<float*>(records->gate.data);
    }
    args.x_pitch = x_columns.pitch;
    args.a_pitch = a_columns.pitch;
    args.b_pitch = b_columns.pitch;
    args.z_pitch = z_columns.pitch;
    args.y       = static_cast<__nv_bfloat16*>(y.data);
    args.eps     = eps;
    args.heads   = heads;
    args.columns = width;
    args.rows    = rows;
    args.slots   = slots;
    gdp::decode_layer_launch(args, stream);
}

} // namespace ninfer::ops
