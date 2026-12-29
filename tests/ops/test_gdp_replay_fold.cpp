// GdpReplayFoldPlan against the snapshots of the same block: records written by gdp_conv_silu and
// gated_delta_product_replay_record over W columns, folded for every committed prefix, must give
// the recurrent state that gated_delta_product_batch_update publishes after the same columns and
// the convolution history tail_3(old || x[0:N]), bit for bit; nothing else is written.
#include "core/settled_copy.h"
#include "ninfer/ops/gated_delta_product.h"
#include "ops/op_tester.h"

#include "core/gdn_replay_records.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"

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

constexpr std::int32_t kKey = 128, kValue = 64, kHistory = 3;

std::vector<std::uint16_t> bf16_bits(std::size_t n, std::uint32_t seed, float lo, float hi,
                                     bool silu = false) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    std::vector<std::uint16_t> bits(n);
    for (std::size_t i = 0; i < n; ++i) {
        const float x = silu ? v[i] / (1.0F + std::exp(-v[i])) : v[i];
        bits[i]       = f32_to_bf16(x);
    }
    return bits;
}

// Activations of one layer for columns c = r * W + w, in the public column layout.
struct Layer {
    std::vector<std::uint16_t> q, k, v, a, b, x, conv_weight;
    std::vector<float> a_log, dt_bias;
};

Layer make_layer(std::int32_t H, std::int32_t columns, std::uint32_t seed) {
    const auto n = [](std::int64_t value) { return static_cast<std::size_t>(value); };
    Layer l;
    l.q = bf16_bits(n(std::int64_t{kKey} * H * columns), seed, -3.0F, 3.0F, true);
    l.k = bf16_bits(n(std::int64_t{kKey} * 3 * H * columns), seed + 1, -3.0F, 3.0F, true);
    l.v = bf16_bits(n(std::int64_t{kValue} * 3 * H * columns), seed + 2, -3.0F, 3.0F, true);
    l.a = bf16_bits(n(std::int64_t{H} * columns), seed + 3, -6.0F, 3.0F);
    l.b = bf16_bits(n(std::int64_t{3} * H * columns), seed + 4, -4.0F, 4.0F);
    l.x = bf16_bits(n(std::int64_t{704} * H * columns), seed + 5, -3.0F, 3.0F);
    l.conv_weight = bf16_bits(n(std::int64_t{704} * H * 4), seed + 6, -1.0F, 1.0F);
    l.a_log.resize(n(H));
    l.dt_bias.resize(n(H));
    fill_uniform(l.a_log, seed + 7, -1.0F, 2.5F);
    fill_uniform(l.dt_bias, seed + 8, -3.0F, 1.0F);
    return l;
}

// The given columns of a [rows_per_column, columns] plane.
std::vector<std::uint16_t> pick(const std::vector<std::uint16_t>& plane, std::int64_t per_column,
                                const std::vector<std::int64_t>& columns) {
    std::vector<std::uint16_t> out;
    for (const std::int64_t c : columns) {
        out.insert(out.end(), plane.begin() + c * per_column, plane.begin() + (c + 1) * per_column);
    }
    return out;
}

// A device-to-device cudaMemcpy does not wait for its own completion, and the Ops run on a
// non-blocking stream that does not order after it: wait before the next launch.
void copy_device(void* dst, const void* src, std::size_t bytes) {
    cuda_check(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice), "cudaMemcpy D2D");
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

struct Case {
    std::int32_t heads;
    std::int32_t layers;
    std::int32_t rows;
    std::int32_t width;
    std::uint32_t seed;
};

int run_case(const Case& c, cudaStream_t stream) {
    const std::int32_t H = c.heads, L = c.layers, B = c.rows, W = c.width;
    const std::int32_t C = 704 * H, slots = 2 * B + 1, columns = W * B;
    const std::string id = "gdp_replay_fold H=" + std::to_string(H) +
                           " layers=" + std::to_string(L) + " B=" + std::to_string(B) +
                           " W=" + std::to_string(W);

    LayoutBuilder record_builder;
    const GdnReplayRecordLayout record_layout =
        plan_gdn_replay_records(record_builder, {.layers          = L,
                                                 .record_capacity = B,
                                                 .width           = W,
                                                 .conv_channels   = C,
                                                 .qk_heads        = 3 * H,
                                                 .value_heads     = 3 * H,
                                                 .key_dim         = kKey,
                                                 .value_dim       = kValue});
    DeviceBuffer record_storage(record_builder.finish(256));
    record_storage.fill(0xff);
    const GdnReplayRecords records({record_storage.p, record_storage.bytes}, record_layout);

    LayoutBuilder state_builder;
    const LinearAttentionStatePoolLayout state_layout =
        plan_linear_attention_state_pool(state_builder, {.layers = static_cast<std::uint32_t>(L),
                                                         .conv_channels  = C,
                                                         .conv_width     = kHistory,
                                                         .value_heads    = H,
                                                         .value_head_dim = kValue,
                                                         .key_head_dim   = kKey,
                                                         .slot_count     = slots,
                                                         .conv_dtype     = DType::BF16});
    const std::size_t state_bytes = state_builder.finish(256);
    DeviceBuffer state_storage(state_bytes), initial_storage(state_bytes);
    LinearAttentionStatePool pool({state_storage.p, state_storage.bytes}, state_layout);

    // Random initial recurrent and convolution state in every slot of every layer.
    const std::size_t recurrent_elements = std::size_t{kKey} * kValue * H * slots;
    const std::size_t conv_elements = std::size_t{static_cast<std::size_t>(C)} * kHistory * slots;
    std::vector<std::vector<float>> recurrent0(L);
    std::vector<std::vector<std::uint16_t>> conv0(L);
    for (std::int32_t l = 0; l < L; ++l) {
        recurrent0[l].resize(recurrent_elements);
        fill_uniform(recurrent0[l], c.seed + 100 + l, -0.3F, 0.3F);
        conv0[l] = bf16_bits(conv_elements, c.seed + 200 + l, -3.0F, 3.0F);
        const LinearAttentionStateLayerView view = pool.layer_view(static_cast<std::uint32_t>(l));
        cuda_check(ninfer::try_copy_to_device(view.recurrent.data, recurrent0[l].data(),
                                              recurrent_elements * 4),
                   "upload recurrent");
        cuda_check(ninfer::try_copy_to_device(view.conv.data, conv0[l].data(), conv_elements * 2),
                   "upload conv");
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    copy_device(initial_storage.p, state_storage.p, state_bytes);

    std::vector<int> source(static_cast<std::size_t>(B));
    for (std::int32_t r = 0; r < B; ++r) { source[r] = 2 * (B - 1 - r); }
    DeviceBuffer d_source = to_device_i32(source);
    const Tensor t_source(d_source.p, DType::I32, {B});

    // The block: conv records and recurrent records of every layer, and the snapshots of the
    // recurrent state after each column (batch_update chain on a copy of the layer's states).
    std::vector<Layer> layer(L);
    // snapshot[l][n]: recurrent states of every slot after n columns of every row (n = 0..W).
    std::vector<std::vector<std::vector<float>>> snapshot(L);
    for (std::int32_t l = 0; l < L; ++l) {
        layer[l]                                 = make_layer(H, columns, c.seed + 1000 * (l + 1));
        const Layer& in                          = layer[l];
        const GdnReplayRecordLayer rec           = records.layer(l, B);
        const LinearAttentionStateLayerView view = pool.layer_view(static_cast<std::uint32_t>(l));
        DeviceBuffer x = to_device(in.x), w = to_device(in.conv_weight);
        DeviceBuffer qo(std::size_t{128} * H * columns * 2), ko(std::size_t{384} * H * columns * 2),
            vo(std::size_t{192} * H * columns * 2);
        Tensor conv_states = view.conv, conv_record = rec.conv;
        Tensor t_qo(qo.p, DType::BF16, {128 * H, W, B}), t_ko(ko.p, DType::BF16, {384 * H, W, B});
        Tensor t_vo(vo.p, DType::BF16, {192 * H, W, B});
        ops::gdp_conv_silu(Tensor(x.p, DType::BF16, {C, W, B}), Tensor(w.p, DType::BF16, {C, 4}),
                           conv_states, t_source, t_source, false, &conv_record, t_qo, t_ko, t_vo,
                           stream);

        DeviceBuffer q = to_device(in.q), k = to_device(in.k), v = to_device(in.v);
        DeviceBuffer a = to_device(in.a), b = to_device(in.b);
        DeviceBuffer a_log = to_device_f32(in.a_log), dt_bias = to_device_f32(in.dt_bias);
        DeviceBuffer out(std::size_t{kValue} * H * columns * 2);
        Tensor key = rec.key, value = rec.value, gate = rec.gate;
        Tensor t_out(out.p, DType::BF16, {64, H, W, B});
        ops::gated_delta_product_replay_record(
            Tensor(q.p, DType::BF16, {128, H, W, B}), Tensor(k.p, DType::BF16, {384, H, W, B}),
            Tensor(v.p, DType::BF16, {192, H, W, B}), Tensor(a.p, DType::BF16, {H, W, B}),
            Tensor(b.p, DType::BF16, {3, H, W, B}), Tensor(a_log.p, DType::FP32, {H}),
            Tensor(dt_bias.p, DType::FP32, {H}), view.recurrent, Tensor(), t_source, key, value,
            gate, t_out, stream);

        DeviceBuffer chain = to_device_f32(recurrent0[l]);
        snapshot[l].push_back(recurrent0[l]);
        for (std::int32_t col = 0; col < W; ++col) {
            std::vector<std::int64_t> picked;
            for (std::int32_t r = 0; r < B; ++r) { picked.push_back(std::int64_t{r} * W + col); }
            DeviceBuffer cq = to_device(pick(in.q, std::int64_t{kKey} * H, picked));
            DeviceBuffer ck = to_device(pick(in.k, std::int64_t{kKey} * 3 * H, picked));
            DeviceBuffer cv = to_device(pick(in.v, std::int64_t{kValue} * 3 * H, picked));
            DeviceBuffer ca = to_device(pick(in.a, H, picked));
            DeviceBuffer cb = to_device(pick(in.b, std::int64_t{3} * H, picked));
            DeviceBuffer cout(std::size_t{kValue} * H * B * 2);
            Tensor states(chain.p, DType::FP32, {128, 64, H, slots});
            Tensor t_cout(cout.p, DType::BF16, {64, H, B});
            ops::gated_delta_product_batch_update(
                Tensor(cq.p, DType::BF16, {128, H, B}), Tensor(ck.p, DType::BF16, {128, 3, H, B}),
                Tensor(cv.p, DType::BF16, {64, 3, H, B}), Tensor(ca.p, DType::BF16, {H, B}),
                Tensor(cb.p, DType::BF16, {3, H, B}), Tensor(a_log.p, DType::FP32, {H}),
                Tensor(dt_bias.p, DType::FP32, {H}), states, t_source, t_source, t_cout, stream);
            cuda_check(cudaStreamSynchronize(stream), "sync");
            snapshot[l].push_back(from_device<float>(chain.p, recurrent_elements));
        }
    }
    cuda_check(cudaStreamSynchronize(stream), "sync");
    int failures = 0;
    // The block itself leaves the state untouched.
    failures += verify_exact((id + " block leaves state").c_str(),
                             from_device<std::uint8_t>(state_storage.p, state_bytes),
                             from_device<std::uint8_t>(initial_storage.p, state_bytes));
    const std::vector<std::uint8_t> record_bytes =
        from_device<std::uint8_t>(record_storage.p, record_storage.bytes);

    const ops::GdpReplayFoldPlan plan(records, pool.all_layers_view());
    const std::size_t per_slot = std::size_t{kKey} * kValue * H;
    for (const bool in_place : {true, false}) {
        for (std::int32_t n = 0; n <= W; ++n) {
            copy_device(state_storage.p, initial_storage.p, state_bytes);
            std::vector<ops::GdnReplayFoldRow> rows(static_cast<std::size_t>(B));
            std::vector<std::int32_t> commit(static_cast<std::size_t>(B));
            for (std::int32_t r = 0; r < B; ++r) {
                commit[r] = (n + r) % (W + 1); // every row a different prefix
                rows[r]   = {source[r], in_place ? source[r] : source[r] + 1, commit[r]};
            }
            plan.execute(rows, stream);
            cuda_check(cudaStreamSynchronize(stream), "sync");
            for (std::int32_t l = 0; l < L; ++l) {
                std::vector<float> expected_recurrent    = recurrent0[l];
                std::vector<std::uint16_t> expected_conv = conv0[l];
                for (std::int32_t r = 0; r < B; ++r) {
                    if (commit[r] == 0) { continue; }
                    const std::size_t src = static_cast<std::size_t>(source[r]);
                    const std::size_t dst =
                        static_cast<std::size_t>(rows[r].destination_state_slot);
                    std::copy(snapshot[l][commit[r]].begin() + src * per_slot,
                              snapshot[l][commit[r]].begin() + (src + 1) * per_slot,
                              expected_recurrent.begin() + dst * per_slot);
                    for (std::int32_t ch = 0; ch < C; ++ch) {
                        for (std::int32_t j = 0; j < kHistory; ++j) {
                            const std::int32_t entry = commit[r] + j; // into [old | x]
                            const std::uint16_t bits =
                                entry < kHistory
                                    ? conv0[l][(src * kHistory + entry) * C + ch]
                                    : layer[l]
                                          .x[(static_cast<std::size_t>(r) * W + entry - kHistory) *
                                                 C +
                                             ch];
                            expected_conv[(dst * kHistory + j) * C + ch] = bits;
                        }
                    }
                }
                const LinearAttentionStateLayerView view =
                    pool.layer_view(static_cast<std::uint32_t>(l));
                const std::string label = id + (in_place ? " in-place" : " moved") +
                                          " n=" + std::to_string(n) + " layer " + std::to_string(l);
                failures +=
                    verify_exact((label + " recurrent").c_str(),
                                 from_device<float>(view.recurrent.data, recurrent_elements),
                                 expected_recurrent);
                failures += verify_exact((label + " conv").c_str(),
                                         from_device<std::uint16_t>(view.conv.data, conv_elements),
                                         expected_conv);
            }
        }
    }
    failures += verify_exact((id + " records read-only").c_str(),
                             from_device<std::uint8_t>(record_storage.p, record_storage.bytes),
                             record_bytes);
    // Rejected rows: a destination that is another row's source.
    if (B >= 2) {
        failures += expect_invalid_argument(id + " aliased rows", [&] {
            const std::vector<ops::GdnReplayFoldRow> bad{{source[0], source[1], 1},
                                                         {source[1], source[1] + 1, 1}};
            plan.execute(bad, stream);
        });
    }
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
        failures += run_case({24, 2, 1, 4, 1}, stream);
        failures += run_case({12, 2, 3, 4, 2}, stream);
        failures += run_case({24, 1, 2, 8, 3}, stream);
        failures += run_case({12, 3, 8, 2, 4}, stream);
        failures += run_case({12, 1, 3, 32, 5}, stream);
        failures += run_case({24, 1, 1, 32, 6}, stream);
        cuda_check(cudaStreamDestroy(stream), "stream destroy");
    } catch (const std::exception& error) {
        std::cerr << "gdp_replay_fold: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures ? "FAIL" : "OK") << " gdp_replay_fold\n";
    return failures ? 1 : 0;
}
