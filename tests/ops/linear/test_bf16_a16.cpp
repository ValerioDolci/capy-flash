#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include "core/decode_graph.h"
#include "core/device.h"
#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::direct_bf16_weight;

constexpr ReductionCriterion kA16Tolerance{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};

std::vector<std::uint16_t> make_activation_bits(std::int32_t hidden, std::int32_t tokens) {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(hidden) * tokens);
    for (std::int32_t token = 0; token < tokens; ++token) {
        for (std::int32_t column = 0; column < hidden; ++column) {
            const int centered = ((column * 29 + token * 71 + 17) & 0xff) - 128;
            result[static_cast<std::size_t>(token) * hidden + column] =
                f32_to_bf16(static_cast<float>(centered) * (1.0F / 512.0F));
        }
    }
    return result;
}

std::vector<float> materialize(std::span<const std::uint16_t> bits) {
    std::vector<float> result(bits.size());
    for (std::size_t index = 0; index < bits.size(); ++index) {
        result[index] = bf16_to_f32(bits[index]);
    }
    return result;
}

std::vector<double> oracle_all_rows(const HostWeight& weight, std::span<const float> activation) {
    std::vector<double> result(static_cast<std::size_t>(weight.n));
    const unsigned available   = std::max(1U, std::thread::hardware_concurrency());
    const std::int32_t threads = std::min(weight.n, static_cast<std::int32_t>(available));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (std::int32_t thread = 0; thread < threads; ++thread) {
        const std::int32_t begin =
            static_cast<std::int32_t>((static_cast<std::int64_t>(weight.n) * thread) / threads);
        const std::int32_t end = static_cast<std::int32_t>(
            (static_cast<std::int64_t>(weight.n) * (thread + 1)) / threads);
        workers.emplace_back([&, begin, end] {
            for (std::int32_t row = begin; row < end; ++row) {
                result[static_cast<std::size_t>(row)] = dot_fp64(weight, row, activation);
            }
        });
    }
    for (std::thread& worker : workers) { worker.join(); }
    return result;
}

std::vector<std::int32_t> sampled_rows(std::int32_t rows) {
    std::vector<std::int32_t> result{0, 1, rows / 4, rows / 2, (3 * rows) / 4, rows - 2, rows - 1};
    if (rows == 14336) {
        result.insert(result.end(), {1023, 6143, 6144, 7167, 7168, 13311, 13312});
    }
    // Row tiles of 16/32/48/64 rows and their tails (324 = 6 x 48 + 36, 6656 = 138 x 48 + 32).
    for (const std::int32_t row :
         {15, 16, 47, 48, 63, 64, rows - 49, rows - 48, rows - 33, rows - 32, rows - 17, rows - 16,
          rows - 9, rows - 8, rows - 5, rows - 4}) {
        if (row >= 0 && row < rows) result.push_back(row);
    }
    if (rows <= 1024) {
        for (std::int32_t row = 0; row < rows; ++row) result.push_back(row);
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

std::vector<std::int32_t> sampled_tokens(std::int32_t tokens) {
    if (tokens <= 32) {
        std::vector<std::int32_t> result(static_cast<std::size_t>(tokens));
        for (std::int32_t token = 0; token < tokens; ++token) {
            result[static_cast<std::size_t>(token)] = token;
        }
        return result;
    }
    std::vector<std::int32_t> result{0, 1, tokens / 2, tokens - 2, tokens - 1};
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

int run_bf16_linear_case(DeviceWeight& weight, std::int32_t tokens, bool replay = false) {
    const std::int32_t rows                    = weight.host.n;
    const std::int32_t hidden                  = weight.host.k;
    std::vector<std::uint16_t> activation_bits = make_activation_bits(hidden, tokens);
    std::vector<float> activation              = materialize(activation_bits);
    DeviceBuffer device_activation             = to_device(activation_bits);
    GuardedDeviceBuffer guarded_output(static_cast<std::size_t>(rows) * tokens *
                                       sizeof(std::uint16_t));
    guarded_output.fill(0xff);

    Tensor x(device_activation.p, DType::BF16, {hidden, tokens});
    Tensor output(guarded_output.data(), DType::BF16, {rows, tokens});
    DeviceArena workspace(256);
    ops::linear(x, weight.view(), output, ops::LinearPolicy::A16Only, workspace, nullptr);
    cuda_synchronize();

    if (replay) {
        DeviceContext context;
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
        definition.capture(context.stream, [&] {
            ops::linear(x, weight.view(), output, ops::LinearPolicy::A16Only, workspace,
                        context.stream);
        });
        graph.instantiate(definition);
        graph.launch(context.stream);
        cuda_synchronize();
        for (auto& bits : activation_bits) bits ^= 0x8000;
        activation = materialize(activation_bits);
        device_activation.copy_from_host(activation_bits.data(), device_activation.bytes);
        guarded_output.fill(0xff);
        cuda_synchronize();
        graph.launch(context.stream);
        cuda_synchronize();
    }
    const std::string suffix = " T=" + std::to_string(tokens) + (replay ? " graph" : " eager");
    int failures             = guarded_output.verify_guards("BF16_A16 Linear output" + suffix);
    const std::vector<std::uint16_t> output_bits =
        from_device<std::uint16_t>(guarded_output.data(), static_cast<std::size_t>(rows) * tokens);
    for (std::size_t index = 0; index < output_bits.size(); ++index) {
        const std::uint16_t bits = output_bits[index];
        if (!std::isfinite(bf16_to_f32(bits))) {
            std::cerr << "BF16_A16 Linear output" << suffix << " element " << index
                      << " is not finite\n";
            ++failures;
            break;
        }
    }

    std::vector<double> actual;
    std::vector<double> expected;
    if (tokens == 1) {
        const std::vector<double> complete =
            oracle_all_rows(weight.host, std::span<const float>(activation));
        actual.reserve(rows);
        for (const std::uint16_t bits : output_bits) { actual.push_back(bf16_to_f32(bits)); }
        expected = complete;
    } else {
        const std::vector<std::int32_t> sampled       = sampled_rows(rows);
        const std::vector<std::int32_t> token_samples = sampled_tokens(tokens);
        actual.reserve(sampled.size() * token_samples.size());
        expected.reserve(actual.capacity());
        for (const std::int32_t row : sampled) {
            for (const std::int32_t token : token_samples) {
                actual.push_back(
                    bf16_to_f32(output_bits[static_cast<std::size_t>(token) * rows + row]));
                expected.push_back(dot_fp64(
                    weight.host, row,
                    std::span<const float>(
                        activation.data() + static_cast<std::size_t>(token) * hidden, hidden)));
            }
        }
    }
    failures += verify_reduction("BF16_A16 Linear [" + std::to_string(rows) + "," +
                                     std::to_string(hidden) + "]" + suffix,
                                 actual, expected, kA16Tolerance);
    const std::vector<std::uint16_t> activation_after =
        from_device<std::uint16_t>(device_activation, activation_bits.size());
    if (activation_after != activation_bits) {
        std::cerr << "BF16_A16 Linear" << suffix << " modified its activation\n";
        ++failures;
    }
    failures += weight.verify_preserved("BF16_A16 Linear weight" + suffix);
    return failures;
}

int run_selector_linear() {
    constexpr int n = 256, k = 5120, max_t = 2048;
    DeviceWeight weight(make_patterned(n, k, 419U));
    const auto bits       = make_activation_bits(k, max_t);
    const auto activation = materialize(bits);
    std::vector<double> oracle(n * max_t);
    std::vector<std::thread> workers;
    const int threads = std::min(32U, std::max(1U, std::thread::hardware_concurrency()));
    for (int worker = 0; worker < threads; ++worker)
        workers.emplace_back([&, worker] {
            for (int index = worker; index < n * max_t; index += threads) {
                const int token = index / n, row = index % n;
                oracle[index] = dot_fp64(weight.host, row,
                                         std::span<const float>(activation.data() + token * k, k));
            }
        });
    for (auto& worker : workers) worker.join();
    DeviceBuffer input = to_device(bits);
    auto negative      = bits;
    for (auto& value : negative) value ^= 0x8000;
    DeviceContext context;
    int failures   = 0;
    const auto run = [&](int tokens, bool replay) {
        const auto capacity = ops::linear_workspace_capacity_bytes(
            QType::BF16, n, k, ops::LinearPolicy::A16Only, tokens, tokens);
        DeviceArena scratch(std::max<std::size_t>(capacity, 256));
        GuardedDeviceBuffer output_buffer(static_cast<std::size_t>(n) * tokens * 2);
        Tensor x(input.p, DType::BF16, {k, tokens});
        Tensor output(output_buffer.data(), DType::BF16, {n, tokens});
        const auto launch = [&] {
            ops::linear(x, weight.view(), output, ops::LinearPolicy::A16Only, scratch,
                        context.stream);
        };
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
        cuda_synchronize();
        if (replay) {
            definition.capture(context.stream, launch);
            graph.instantiate(definition);
        }
        const std::string label =
            "BF16 selector T=" + std::to_string(tokens) + (replay ? " graph" : " eager");
        for (int phase = 0; phase < (replay ? 2 : 1); ++phase) {
            const auto& represented = phase == 0 ? bits : negative;
            if (phase) input.copy_from_host(represented.data(), input.bytes);
            output_buffer.fill(0xff);
            cuda_synchronize();
            if (replay)
                graph.launch(context.stream);
            else
                launch();
            cuda_synchronize(context.stream);
            failures += output_buffer.verify_guards(label);
            if (scratch.peak_used() > capacity || scratch.used() != 0) {
                std::cerr << label << ": workspace query/scope mismatch\n";
                ++failures;
            }
            const auto actual_bits = from_device<std::uint16_t>(output_buffer.data(), n * tokens);
            std::vector<double> actual(actual_bits.size()),
                expected(oracle.begin(), oracle.begin() + n * tokens);
            for (std::size_t i = 0; i < actual.size(); ++i) actual[i] = bf16_to_f32(actual_bits[i]);
            if (phase)
                for (auto& value : expected) value = -value;
            failures += verify_reduction(label, actual, expected, kA16Tolerance);
            if (from_device<std::uint16_t>(input, bits.size()) != represented) {
                std::cerr << label << ": modified input\n";
                ++failures;
            }
        }
        if (replay) input.copy_from_host(bits.data(), input.bytes);
    };
    for (int tokens = 1; tokens <= 120; ++tokens) run(tokens, false);
    for (int tokens : {121, 127, 128,  129,  159,  160,  161,  162,  256,  639,  640,
                       641, 642, 1023, 1024, 1025, 1026, 1279, 1280, 1281, 1282, 2048})
        run(tokens, false);
    for (int tokens : {1,   7,   8,   15,  16,  63,  64,  65,   76,   77,   80,   81,
                       119, 120, 129, 160, 161, 640, 641, 1024, 1025, 1280, 1281, 2048})
        run(tokens, true);
    failures += weight.verify_preserved("BF16 selector weight");
    return failures;
}

int run_bf16_linear() {
    int failures = 0;
    DeviceWeight attention_weight(make_patterned(14336, 5120, 401U));
    DeviceWeight output_weight(make_patterned(5120, 6144, 409U));
    // The two-device halves of the attention input and output projections.
    DeviceWeight attention_shard(make_patterned(7168, 5120, 403U));
    DeviceWeight output_shard(make_patterned(5120, 3072, 411U));
    for (DeviceWeight* weight :
         {&attention_weight, &output_weight, &attention_shard, &output_shard}) {
        for (int tokens = 1; tokens <= 33; ++tokens) {
            failures += run_bf16_linear_case(*weight, tokens);
        }
        for (int tokens :
             {63, 64, 65, 66, 95, 96, 97, 98, 127, 128, 129, 130, 191, 192, 193, 194, 1024, 1536}) {
            failures += run_bf16_linear_case(*weight, tokens);
        }
        for (int tokens : {3, 7, 13, 19, 23, 25, 29, 33, 64, 65, 97, 129, 193}) {
            failures += run_bf16_linear_case(*weight, tokens, true);
        }
    }
    failures += run_selector_linear();
    return failures;
}

// Qwen3.8-Flash-Next BF16 projections (FP4-Local): hyper-connection Down(+inject) and Up, the
// MTP dense layer and the PLE key|value parent. Token counts straddle every
// selector cutoff (8, 16, 64, 128, 256, 512, 1024) and leave partial token tiles.
int run_qwen4_linear() {
    struct Shape {
        std::int32_t n, k;
        std::uint32_t seed;
    };

    constexpr Shape kShapes[]{{324, 10240, 421U},  {320, 10240, 423U}, {10240, 320, 429U},
                              {13312, 2560, 433U}, {6656, 2560, 435U}, {640, 2560, 437U},
                              {2560, 6144, 439U},  {2560, 3072, 441U}, {1280, 2560, 443U},
                              {2560, 640, 445U},   {2560, 2560, 447U}, {12800, 2560, 449U}};
    int failures = 0;
    for (const Shape& shape : kShapes) {
        DeviceWeight weight(make_patterned(shape.n, shape.k, shape.seed));
        for (int tokens : {1,   8,   9,   16,  17,  33,  63,  64,   65,   127,  128,
                           129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2049}) {
            failures += run_bf16_linear_case(weight, tokens);
        }
        for (int tokens : {9, 17, 65, 129, 513, 1025}) {
            failures += run_bf16_linear_case(weight, tokens, true);
        }
    }
    return failures;
}

// The factors A [R, K] and B [N, R] of LoRA adapters on Muse Glimmer 1.5 (docs/maintainer/
// glimmer-lora.md): the narrowest stack (R 8) and the widest of each operand at rank 64, for one
// device and for the halves of two. No registered shape: the generic route, on both sides of its
// cut at 16 columns.
int run_lora_linear() {
    struct Shape {
        std::int32_t n, k;
        std::uint32_t seed;
    };

    constexpr Shape kShapes[]{{8, 6656, 461U},    {256, 6656, 463U}, {4352, 8, 465U},
                              {4352, 256, 467U},  {8, 2048, 469U},   {64, 2048, 471U},
                              {6656, 8, 473U},    {6656, 64, 475U},  {128, 6656, 477U},
                              {19968, 128, 479U}, {64, 9984, 481U},  {8704, 256, 483U},
                              {64, 4096, 485U},   {64, 19968, 487U}, {39936, 128, 489U}};
    int failures = 0;
    for (const Shape& shape : kShapes) {
        DeviceWeight weight(make_patterned(shape.n, shape.k, shape.seed));
        for (int tokens : {1, 2, 7, 8, 9, 15, 16, 17, 33, 512, 1024, 4096}) {
            failures += run_bf16_linear_case(weight, tokens);
        }
        for (int tokens : {1, 4, 16}) { failures += run_bf16_linear_case(weight, tokens, true); }
    }
    return failures;
}

// The convolution coefficients of Muse Glimmer's drafter (shapes/glimmer.cu): the oracle at a
// block's widths, a column's bits at every width up to 16, and the generic route beyond.
int run_glimmer_draft_linear() {
    constexpr std::int32_t n = 1664, k = 6656, widest = 16;
    DeviceWeight weight(make_patterned(n, k, 491U));
    int failures = 0;
    for (int tokens = 1; tokens <= widest + 1; ++tokens) {
        failures += run_bf16_linear_case(weight, tokens);
    }
    for (int tokens : {4, 8, 16}) { failures += run_bf16_linear_case(weight, tokens, true); }

    // Magnitudes over eight binades: the sums are inexact, so another order gives other bits.
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(k) * widest);
    for (std::size_t i = 0; i < bits.size(); ++i) {
        const std::uint32_t h = static_cast<std::uint32_t>(i) * 2654435761U;
        bits[i] =
            static_cast<std::uint16_t>(((h >> 16) & 0x807FU) | ((0x78U + (h >> 8) % 8U) << 7));
    }
    DeviceBuffer input = to_device(bits);
    DeviceArena scratch(256);
    const auto run = [&](std::int32_t first, std::int32_t tokens) {
        DeviceBuffer buffer(static_cast<std::size_t>(n) * tokens * 2);
        Tensor x(static_cast<std::uint16_t*>(input.p) + static_cast<std::size_t>(first) * k,
                 DType::BF16, {k, tokens});
        Tensor output(buffer.p, DType::BF16, {n, tokens});
        ops::linear(x, weight.view(), output, ops::LinearPolicy::A16Only, scratch, nullptr);
        cuda_synchronize();
        return from_device<std::uint16_t>(buffer, static_cast<std::size_t>(n) * tokens);
    };
    const auto whole = run(0, widest);
    for (int tokens : {1, 4, 8}) {
        for (std::int32_t first = 0; first + tokens <= widest; first += tokens) {
            const auto part = run(first, tokens);
            if (!std::equal(part.begin(), part.end(),
                            whole.begin() + static_cast<std::ptrdiff_t>(first) * n)) {
                std::cerr << "BF16_A16 Linear [1664,6656]: columns from " << first << " of "
                          << tokens << " differ from the same columns of 16\n";
                ++failures;
            }
        }
    }
    return failures;
}

} // namespace

int main() {
    if (ninfer::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    try {
        const int failures =
            run_bf16_linear() + run_qwen4_linear() + run_lora_linear() + run_glimmer_draft_linear();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " BF16_A16 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "BF16_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
