// loading::split_parents (load/split_parents.h): BF16 matrices as split planes, FP32 matrices of
// BF16 values as BF16, in one allocation. Every word comes back bit for bit through the parents'
// own geometry, as the Ops read them; a matrix that cannot take fewer bytes stays as it is.
#include "core/arena.h"
#include "core/device.h"
#include "core/weight_view.h"
#include "models/mistral5/load/split_parents.h"
#include "ninfer/ops/split_bf16.h"
#include "ops/common/split_bf16_weight.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models::mistral5;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

struct Matrix {
    std::vector<std::uint16_t> words;
    DeviceBuffer device;
    WeightParent parent;
};

Matrix make(std::uint64_t n, std::uint64_t k, bool noise, unsigned seed) {
    Matrix out;
    out.words.resize(n * k);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 0.02F);
    for (auto& word : out.words) {
        const float value = normal(rng);
        std::uint32_t bits;
        std::memcpy(&bits, &value, 4);
        word = static_cast<std::uint16_t>(noise ? rng() : bits >> 16);
    }
    out.device = DeviceBuffer(out.words.size() * 2);
    out.device.copy_from_host(out.words.data(), out.device.bytes);
    const std::vector<std::uint64_t> shape{n, k};
    out.parent.geometry = weight_geometry(QType::BF16, QuantLayout::Contiguous, shape);
    out.parent.data     = static_cast<const std::byte*>(out.device.p);
    return out;
}

// The FP32 copy of a matrix. `exact`: every value is a BF16 one; otherwise the last is not.
Matrix widened(const Matrix& from, bool exact) {
    Matrix out;
    out.words = from.words;
    std::vector<std::uint32_t> values(out.words.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<std::uint32_t>(out.words[i]) << 16;
    }
    if (!exact) { values.back() |= 1U; }
    out.device = DeviceBuffer(values.size() * 4);
    out.device.copy_from_host(values.data(), out.device.bytes);
    out.parent.geometry =
        weight_geometry(QType::FP32, QuantLayout::Contiguous, from.parent.geometry.shape);
    out.parent.data = static_cast<const std::byte*>(out.device.p);
    return out;
}

// The words an Op finds behind a parent; those of an FP32 one are its values' upper halves.
std::vector<std::uint16_t> words_of(const WeightParent& parent) {
    const DeviceBuffer back(static_cast<std::size_t>(parent.geometry.elements) * 2);
    std::vector<std::uint16_t> out(static_cast<std::size_t>(parent.geometry.elements));
    if (parent.geometry.format == QType::BF16_SPLIT12) {
        const Weight weight = native_weight(
            {parent.geometry.shape, {WeightRegion{&parent, 0, parent.geometry.elements}}});
        Tensor words(back.p, DType::BF16, {weight.k, weight.n});
        ops::split_bf16_unpack(ops::detail::split_bf16_planes(weight), words, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        back.copy_to_host(out.data(), back.bytes);
    } else if (parent.geometry.format == QType::BF16) {
        CUDA_CHECK(cudaMemcpy(out.data(), parent.data, back.bytes, cudaMemcpyDeviceToHost));
    } else {
        std::vector<std::uint32_t> values(out.size());
        CUDA_CHECK(
            cudaMemcpy(values.data(), parent.data, values.size() * 4, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] = static_cast<std::uint16_t>(values[i] >> 16);
        }
    }
    return out;
}

void run() {
    std::vector<Matrix> matrices;
    matrices.push_back(make(772, 3072, false, 3));
    matrices.push_back(make(35, 3072, true, 5)); // any words: most of them exceptions
    matrices.push_back(make(1, 256, false, 7));  // less than the planes' alignment takes
    matrices.push_back(make(129, 2304, false, 9));
    matrices.push_back(make(16, 256, false, 11));
    matrices.push_back(widened(make(512, 3072, false, 13), true));
    matrices.push_back(widened(make(64, 100, true, 15), true)); // any words, any width
    matrices.push_back(widened(make(512, 3072, false, 17), false));
    constexpr QType kKept[] = {QType::BF16_SPLIT12, QType::BF16, QType::BF16, QType::BF16_SPLIT12,
                               QType::BF16_SPLIT12, QType::BF16, QType::BF16, QType::FP32};
    std::vector<WeightParent> parents;
    for (const auto& matrix : matrices) { parents.push_back(matrix.parent); }

    const auto split = loading::split_parents(parents);
    check(split.parents.size() == parents.size() && split.storage != nullptr,
          "a parent is missing");
    std::uint64_t words = 0, bytes = 0;
    // Nothing of the sources is left to read.
    for (const auto& matrix : matrices) {
        words += matrix.device.bytes;
        CUDA_CHECK(cudaMemset(matrix.device.p, 0x5A, matrix.device.bytes));
    }
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    for (std::size_t i = 0; i < matrices.size(); ++i) {
        const auto& parent   = split.parents[i];
        const auto& geometry = parent.geometry;
        check(geometry.shape == parents[i].geometry.shape, "a parent changed its shape");
        check(geometry.format == kKept[i], "a parent is kept in the wrong format");
        check(geometry.bytes <= parents[i].geometry.bytes, "a parent takes more than its words");
        const auto* base = static_cast<const std::byte*>(split.storage->base());
        check(parent.data >= base &&
                  parent.data + geometry.bytes <= base + split.storage->capacity(),
              "a parent lies outside the storage");
        check(words_of(parent) == matrices[i].words, "a word changed");
        bytes += geometry.bytes;
    }
    check(split.storage->capacity() - bytes < 256 * matrices.size(), "the storage has unused room");
    std::printf("%zu matrices of %llu bytes in %zu\n", matrices.size(),
                static_cast<unsigned long long>(words), split.storage->capacity());

    const auto none = loading::split_parents({});
    check(none.storage == nullptr && none.parents.empty(), "no matrix took memory");
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    try {
        run();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("%s split parents\n", failures == 0 ? "OK" : "FAIL");
    return failures == 0 ? 0 : 1;
}
