// gdp_decode_layer against the Ops it composes (gdp_conv_silu, gated_delta_product_batch_update or
// _replay_record, gdp_output_gate_norm), bit for bit: y, recurrent states, convolution histories
// and the four record planes.
#include "ninfer/ops/gated_delta_product.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr float kEps = 1.0e-5F;

std::vector<std::uint16_t> bits(std::size_t n, std::uint32_t seed, float lo, float hi) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    std::vector<std::uint16_t> out(n);
    for (std::size_t i = 0; i < n; ++i) { out[i] = f32_to_bf16(v[i]); }
    return out;
}

std::vector<float> floats(std::size_t n, std::uint32_t seed, float lo, float hi) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    return v;
}

// The columns of several [rows,columns] matrices stacked into one matrix.
DeviceBuffer interleave(const std::vector<const DeviceBuffer*>& parts,
                        const std::vector<std::int32_t>& rows, std::size_t columns) {
    std::vector<std::vector<std::uint16_t>> host;
    for (const DeviceBuffer* part : parts) {
        host.push_back(from_device<std::uint16_t>(*part, part->bytes / 2));
    }
    std::vector<std::uint16_t> out;
    for (std::size_t column = 0; column < columns; ++column) {
        for (std::size_t p = 0; p < host.size(); ++p) {
            const auto first = host[p].begin() + static_cast<std::ptrdiff_t>(column * rows[p]);
            out.insert(out.end(), first, first + rows[p]);
        }
    }
    return to_device(out);
}

struct Case {
    std::int32_t heads;
    std::int32_t width; // 1: decode
    std::int32_t rows;
    bool in_place;
    bool partial;
    std::uint32_t seed;
    bool wide = false;           // the fused Op reads x, z, a and b inside one projection's columns
    std::int32_t valid_step = 1; // partial: row r has 1 + r * valid_step (mod W) valid columns
};

int run_case(const Case& c, cudaStream_t stream) {
    const std::int32_t H = c.heads, W = c.width, B = c.rows, C = 704 * H, slots = 2 * B + 1;
    const bool decode      = W == 1;
    const std::size_t cols = static_cast<std::size_t>(W) * B;
    DeviceBuffer x         = to_device(bits(C * cols, c.seed, -3.0F, 3.0F));
    DeviceBuffer w         = to_device(bits(std::size_t(C) * 4, c.seed + 1, -1.0F, 1.0F));
    DeviceBuffer a         = to_device(bits(H * cols, c.seed + 2, -6.0F, 3.0F));
    DeviceBuffer b         = to_device(bits(3 * H * cols, c.seed + 3, -4.0F, 4.0F));
    DeviceBuffer z         = to_device(bits(64 * H * cols, c.seed + 4, -6.0F, 6.0F));
    DeviceBuffer a_log     = to_device_f32(floats(H, c.seed + 5, -1.0F, 2.5F));
    DeviceBuffer dt_bias   = to_device_f32(floats(H, c.seed + 6, -3.0F, 1.0F));
    DeviceBuffer norm      = to_device(bits(64 * H, c.seed + 7, -2.0F, 2.0F));
    const std::vector<std::uint16_t> conv0 =
        bits(std::size_t(C) * 3 * slots, c.seed + 8, -3.0F, 3.0F);
    const std::vector<float> state0 =
        floats(std::size_t(128) * 64 * H * slots, c.seed + 9, -0.3F, 0.3F);
    std::vector<int> source(B), destination(B), valid(B);
    for (std::int32_t r = 0; r < B; ++r) {
        source[r]      = 2 * (B - 1 - r);
        destination[r] = c.in_place ? source[r] : source[r] + 1;
        valid[r]       = c.partial ? 1 + r * c.valid_step % W : W;
    }
    DeviceBuffer d_src = to_device_i32(source), d_dst = to_device_i32(destination),
                 d_valid = to_device_i32(valid);
    const Tensor t_src(d_src.p, DType::I32, {B}), t_dst(d_dst.p, DType::I32, {B});
    const Tensor t_valid = (!decode && c.partial) ? Tensor(d_valid.p, DType::I32, {B}) : Tensor();
    const Tensor tx(x.p, DType::BF16, {C, W, B}), tw(w.p, DType::BF16, {C, 4});
    const Tensor tal(a_log.p, DType::FP32, {H}), tdt(dt_bias.p, DType::FP32, {H});
    const Tensor tnorm(norm.p, DType::BF16, {64 * H});

    struct Side {
        DeviceBuffer conv, states, y, rec_conv, rec_key, rec_value, rec_gate;
    };

    const auto make_side = [&] {
        Side s{to_device(conv0),
               to_device_f32(state0),
               DeviceBuffer(64 * H * cols * 2),
               DeviceBuffer(C * cols * 2),
               DeviceBuffer(128 * 3 * H * cols * 2),
               DeviceBuffer(64 * 3 * H * cols * 2),
               DeviceBuffer(2 * 3 * H * cols * 4)};
        for (DeviceBuffer* buffer : {&s.y, &s.rec_conv, &s.rec_key, &s.rec_value, &s.rec_gate}) {
            buffer->fill(0xff);
        }
        return s;
    };
    Side composed = make_side(), fused = make_side();

    // The composition.
    {
        DeviceBuffer q(128 * H * cols * 2), k(384 * H * cols * 2), v(192 * H * cols * 2),
            o(64 * H * cols * 2);
        Tensor conv(composed.conv.p, DType::BF16, {C, 3, slots});
        Tensor rec_conv(composed.rec_conv.p, DType::BF16, {C, W, B});
        Tensor tq(q.p, DType::BF16, {128 * H, W, B}), tk(k.p, DType::BF16, {384 * H, W, B}),
            tv(v.p, DType::BF16, {192 * H, W, B});
        ops::gdp_conv_silu(tx, tw, conv, t_src, t_dst, decode, decode ? nullptr : &rec_conv, tq, tk,
                           tv, stream);
        Tensor states(composed.states.p, DType::FP32, {128, 64, H, slots});
        if (decode) {
            Tensor to(o.p, DType::BF16, {64, H, B});
            ops::gated_delta_product_batch_update(
                Tensor(q.p, DType::BF16, {128, H, B}), Tensor(k.p, DType::BF16, {128, 3, H, B}),
                Tensor(v.p, DType::BF16, {64, 3, H, B}), Tensor(a.p, DType::BF16, {H, B}),
                Tensor(b.p, DType::BF16, {3, H, B}), tal, tdt, states, t_src, t_dst, to, stream);
        } else {
            Tensor to(o.p, DType::BF16, {64, H, W, B});
            Tensor key(composed.rec_key.p, DType::BF16, {128, 3 * H, W, B});
            Tensor value(composed.rec_value.p, DType::BF16, {64, 3 * H, W, B});
            Tensor gate(composed.rec_gate.p, DType::FP32, {2, 3 * H, W, B});
            ops::gated_delta_product_replay_record(
                Tensor(q.p, DType::BF16, {128, H, W, B}), Tensor(k.p, DType::BF16, {384, H, W, B}),
                Tensor(v.p, DType::BF16, {192, H, W, B}), Tensor(a.p, DType::BF16, {H, W, B}),
                Tensor(b.p, DType::BF16, {3, H, W, B}), tal, tdt, states, t_valid, t_src, key,
                value, gate, to, stream);
        }
        Tensor ty(composed.y.p, DType::BF16, {64 * H, static_cast<std::int32_t>(cols)});
        ops::gdp_output_gate_norm(
            Tensor(o.p, DType::BF16, {64, H, static_cast<std::int32_t>(cols)}),
            Tensor(z.p, DType::BF16, {64, H, static_cast<std::int32_t>(cols)}), tnorm, kEps, ty,
            stream);
        cuda_check(cudaStreamSynchronize(stream), "sync");
    }
    // The fused Op.
    {
        Tensor conv(fused.conv.p, DType::BF16, {C, 3, slots});
        Tensor states(fused.states.p, DType::FP32, {128, 64, H, slots});
        Tensor rec_conv(fused.rec_conv.p, DType::BF16, {C, W, B});
        Tensor key(fused.rec_key.p, DType::BF16, {128, 3 * H, W, B});
        Tensor value(fused.rec_value.p, DType::BF16, {64, 3 * H, W, B});
        Tensor gate(fused.rec_gate.p, DType::FP32, {2, 3 * H, W, B});
        const ops::GdpLayerRecords records{rec_conv, key, value, gate};
        Tensor ty(fused.y.p, DType::BF16, {64 * H, W, B});
        Tensor fx = tx, fa(a.p, DType::BF16, {H, W, B}), fb(b.p, DType::BF16, {3, H, W, B}),
               fz(z.p, DType::BF16, {64 * H, W, B});
        DeviceBuffer projection;
        if (c.wide) {
            projection       = interleave({&x, &z, &a, &b}, {C, 64 * H, H, 3 * H}, cols);
            const auto place = [&](Tensor& t, std::int32_t row0, int column) {
                t.data           = static_cast<std::uint16_t*>(projection.p) + row0;
                t.nb[column]     = std::int64_t(C + 68 * H) * 2;
                t.nb[column + 1] = t.nb[column] * W;
            };
            place(fx, 0, 1);
            place(fz, C, 1);
            place(fa, C + 64 * H, 1);
            place(fb, C + 65 * H, 2);
        }
        ops::gdp_decode_layer(fx, tw, conv, fa, fb, fz, tal, tdt, tnorm, kEps, states, t_src, t_dst,
                              t_valid, decode ? nullptr : &records, ty, stream);
        cuda_check(cudaStreamSynchronize(stream), "sync");
    }
    const std::string id = "gdp_decode_layer H=" + std::to_string(H) + " W=" + std::to_string(W) +
                           " B=" + std::to_string(B) + (c.in_place ? " in-place" : "") +
                           (c.partial ? " partial" : "") + (c.wide ? " wide" : "");
    int failures    = 0;
    const auto same = [&](const char* what, const DeviceBuffer& lhs, const DeviceBuffer& rhs) {
        failures +=
            verify_exact((id + " " + what).c_str(), from_device<std::uint8_t>(lhs, lhs.bytes),
                         from_device<std::uint8_t>(rhs, rhs.bytes));
    };
    same("y", composed.y, fused.y);
    same("states", composed.states, fused.states);
    same("conv states", composed.conv, fused.conv);
    same("conv record", composed.rec_conv, fused.rec_conv);
    same("key record", composed.rec_key, fused.rec_key);
    same("value record", composed.rec_value, fused.rec_value);
    same("gate record", composed.rec_gate, fused.rec_gate);
    std::cout << (failures ? "FAIL " : "OK ") << id << '\n';
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    try {
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        failures += run_case({24, 1, 1, true, false, 1}, stream);
        failures += run_case({12, 1, 1, false, false, 2}, stream);
        failures += run_case({24, 1, 3, false, false, 3}, stream);
        failures += run_case({12, 1, 8, true, false, 4}, stream);
        failures += run_case({24, 4, 1, false, false, 5}, stream);
        failures += run_case({12, 4, 3, false, true, 6}, stream);
        failures += run_case({24, 2, 8, false, false, 7}, stream);
        failures += run_case({12, 8, 2, false, true, 8}, stream);
        failures += run_case({24, 1, 1, true, false, 9, true}, stream);
        failures += run_case({12, 1, 8, false, false, 10, true}, stream);
        failures += run_case({12, 2, 1, false, false, 11, true}, stream);
        failures += run_case({24, 4, 3, false, true, 12, true}, stream);
        failures += run_case({12, 8, 2, false, true, 13, true}, stream);
        // Wider than one pass of the kernel's shared memory: whole passes, a partial last pass, and
        // valid prefixes that end inside, at the end of and before a later pass.
        failures += run_case({24, 9, 1, false, false, 14}, stream);
        failures += run_case({12, 16, 1, false, false, 15}, stream);
        failures += run_case({24, 32, 1, false, false, 16}, stream);
        failures += run_case({12, 32, 1, false, false, 17}, stream);
        failures += run_case({12, 13, 8, false, true, 18, false, 3}, stream);
        failures += run_case({12, 16, 8, false, true, 19, false, 3}, stream);
        failures += run_case({12, 16, 8, false, true, 20, false, 7}, stream);
        failures += run_case({24, 32, 1, false, false, 21, true}, stream);
        failures += run_case({12, 13, 8, false, true, 22, true, 3}, stream);
        cuda_check(cudaStreamDestroy(stream), "stream destroy");
    } catch (const std::exception& error) {
        std::cerr << "gdp_decode_layer: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures ? "FAIL" : "OK") << " gdp_decode_layer\n";
    return failures ? 1 : 0;
}
