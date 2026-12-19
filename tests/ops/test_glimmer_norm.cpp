// glimmer_norm_residual_norm against the chain it replaces, rmsnorm (unit offset) -> residual_add
// -> rmsnorm, on the same inputs: the updated residual and the next norm's output equal bit for
// bit, for both next epilogues, several column counts and input scales. The two-operand form
// against residual_add of its operands (the all-reduce's combine) followed by the one-operand
// form, bit for bit, its operands unchanged.
#include "ninfer/ops/glimmer_norm.h"
#include "core/device.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ops/op_tester.h"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kK = 6656;

int run_case(std::int32_t columns, bool next_offset, float scale, std::uint32_t seed) {
    const std::size_t n = static_cast<std::size_t>(kK) * static_cast<std::size_t>(columns);
    std::vector<float> y(n), x(n), post(kK), next(kK);
    fill_uniform(y, seed, -scale, scale);
    fill_uniform(x, seed + 1U, -8.0F, 8.0F);
    fill_uniform(post, seed + 2U, -1.5F, 1.5F);
    fill_uniform(next, seed + 3U, -1.5F, 1.5F);
    const float post_eps = 1.0e-5F, next_eps = 1.0e-6F;

    DeviceBuffer y_d = to_device_bf16(y), post_d = to_device_bf16(post),
                 next_d  = to_device_bf16(next);
    DeviceBuffer x_chain = to_device_bf16(x), x_fused = to_device_bf16(x);
    DeviceBuffer normed(n * 2), h_chain(n * 2), h_fused(n * 2);
    const Tensor yt(y_d.p, DType::BF16, {kK, columns});
    const Tensor post_t(post_d.p, DType::BF16, {kK});
    const Tensor next_t(next_d.p, DType::BF16, {kK});
    Tensor normed_t(normed.p, DType::BF16, {kK, columns});
    Tensor xc(x_chain.p, DType::BF16, {kK, columns}), xf(x_fused.p, DType::BF16, {kK, columns});
    Tensor hc(h_chain.p, DType::BF16, {kK, columns}), hf(h_fused.p, DType::BF16, {kK, columns});

    DeviceContext device;
    ops::rmsnorm(yt, post_t, post_eps, true, normed_t, device.stream);
    ops::residual_add(normed_t, xc, device.stream);
    ops::rmsnorm(xc, next_t, next_eps, next_offset, hc, device.stream);
    ops::glimmer_norm_residual_norm(yt, post_t, post_eps, xf, next_t, next_eps, next_offset, hf,
                                    device.stream);
    cuda_synchronize(device.stream);

    const std::string label = "glimmer_norm_residual_norm C=" + std::to_string(columns) +
                              (next_offset ? " offset" : " plain") +
                              " scale=" + std::to_string(scale);
    int failures = verify_exact((label + " x").c_str(), from_device<std::uint16_t>(x_fused, n),
                                from_device<std::uint16_t>(x_chain, n));
    failures += verify_exact((label + " h").c_str(), from_device<std::uint16_t>(h_fused, n),
                             from_device<std::uint16_t>(h_chain, n));
    return failures;
}

// y0 and y1 of one magnitude (two ranks' partials): their sum loses bits in BF16, so a sum kept in
// FP32 or rounded otherwise than residual_add's single rounding differs.
int run_sum_case(std::int32_t columns, bool next_offset, float scale, std::uint32_t seed) {
    const std::size_t n = static_cast<std::size_t>(kK) * static_cast<std::size_t>(columns);
    std::vector<float> y0(n), y1(n), x(n), post(kK), next(kK);
    fill_uniform(y0, seed, -scale, scale);
    fill_uniform(y1, seed + 1U, -scale, scale);
    fill_uniform(x, seed + 2U, -8.0F, 8.0F);
    fill_uniform(post, seed + 3U, -1.5F, 1.5F);
    fill_uniform(next, seed + 4U, -1.5F, 1.5F);
    const float post_eps = 1.0e-8F, next_eps = 1.0e-5F;

    DeviceBuffer y0_d = to_device_bf16(y0), y1_d = to_device_bf16(y1), sum_d = to_device_bf16(y0);
    DeviceBuffer post_d = to_device_bf16(post), next_d = to_device_bf16(next);
    DeviceBuffer x_chain = to_device_bf16(x), x_fused = to_device_bf16(x);
    DeviceBuffer h_chain(n * 2), h_fused(n * 2);
    const Tensor y0t(y0_d.p, DType::BF16, {kK, columns}), y1t(y1_d.p, DType::BF16, {kK, columns});
    Tensor sum_t(sum_d.p, DType::BF16, {kK, columns});
    const Tensor post_t(post_d.p, DType::BF16, {kK});
    const Tensor next_t(next_d.p, DType::BF16, {kK});
    Tensor xc(x_chain.p, DType::BF16, {kK, columns}), xf(x_fused.p, DType::BF16, {kK, columns});
    Tensor hc(h_chain.p, DType::BF16, {kK, columns}), hf(h_fused.p, DType::BF16, {kK, columns});

    DeviceContext device;
    ops::residual_add(y1t, sum_t, device.stream);
    ops::glimmer_norm_residual_norm(sum_t, post_t, post_eps, xc, next_t, next_eps, next_offset, hc,
                                    device.stream);
    ops::glimmer_norm_residual_norm(y0t, y1t, post_t, post_eps, xf, next_t, next_eps, next_offset,
                                    hf, device.stream);
    cuda_synchronize(device.stream);

    const std::string label = "glimmer_norm_residual_norm(y0 + y1) C=" + std::to_string(columns) +
                              (next_offset ? " offset" : " plain") +
                              " scale=" + std::to_string(scale);
    int failures = verify_exact((label + " x").c_str(), from_device<std::uint16_t>(x_fused, n),
                                from_device<std::uint16_t>(x_chain, n));
    failures += verify_exact((label + " h").c_str(), from_device<std::uint16_t>(h_fused, n),
                             from_device<std::uint16_t>(h_chain, n));
    const auto unchanged = [&](const char* name, const DeviceBuffer& d,
                               const std::vector<float>& v) {
        DeviceBuffer original = to_device_bf16(v);
        return verify_exact((label + " " + name + " unchanged").c_str(),
                            from_device<std::uint16_t>(d, n),
                            from_device<std::uint16_t>(original, n));
    };
    failures += unchanged("y0", y0_d, y0);
    failures += unchanged("y1", y1_d, y1);
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    for (std::int32_t columns : {1, 2, 16, 17, 2048})
        for (bool next_offset : {true, false})
            for (float scale : {4.0F, 1.0e-5F, 4096.0F})
                failures += run_case(columns, next_offset, scale,
                                     3100U + static_cast<std::uint32_t>(columns));
    for (std::int32_t columns : {1, 17, 1024, 1151})
        for (bool next_offset : {true, false})
            for (float scale : {4.0F, 1.0e-5F, 4096.0F})
                failures += run_sum_case(columns, next_offset, scale,
                                         3300U + static_cast<std::uint32_t>(columns));
    std::cout << (failures ? "FAIL" : "OK") << " glimmer_norm\n";
    return failures ? 1 : 0;
}
