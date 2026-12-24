// copy_rows and split_rows: byte-exact row blocks of a strided matrix, at the three word sizes.
#include "ninfer/ops/copy_rows.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

std::vector<std::uint8_t> pattern(std::size_t bytes) {
    std::vector<std::uint8_t> out(bytes);
    std::uint32_t state = 0x9E3779B9U;
    for (std::uint8_t& b : out) {
        state = state * 1664525U + 1013904223U;
        b     = static_cast<std::uint8_t>(state >> 24);
    }
    return out;
}

// Splits every column of [pitch, columns] into `parts` bytes and checks each destination.
int run_split(const std::string& label, std::size_t pitch, const std::vector<std::size_t>& parts,
              std::size_t columns) {
    const auto host = pattern(pitch * columns);
    GuardedDeviceBuffer source(host.size());
    source.copy_from_host(host.data(), host.size());
    std::deque<GuardedDeviceBuffer> device;
    std::vector<ops::RowPart> request;
    for (const std::size_t bytes : parts) {
        device.emplace_back(bytes * columns);
        request.push_back({device.back().data(), bytes});
    }
    ops::split_rows(request, source.data(), pitch, columns, nullptr);
    cuda_synchronize();

    int failures       = 0;
    std::size_t offset = 0;
    for (std::size_t p = 0; p < parts.size(); ++p) {
        std::vector<std::uint8_t> got(parts[p] * columns), want;
        device[p].copy_to_host(got.data(), got.size());
        for (std::size_t c = 0; c < columns; ++c) {
            const auto begin = host.begin() + static_cast<std::ptrdiff_t>(c * pitch + offset);
            want.insert(want.end(), begin, begin + static_cast<std::ptrdiff_t>(parts[p]));
        }
        failures += verify_exact((label + " part " + std::to_string(p)).c_str(), got, want);
        failures += device[p].verify_guards((label + " guards").c_str());

        GuardedDeviceBuffer single(parts[p] * columns);
        ops::copy_rows(single.data(), static_cast<const std::uint8_t*>(source.data()) + offset,
                       pitch, parts[p], columns, nullptr);
        cuda_synchronize();
        single.copy_to_host(got.data(), got.size());
        failures += verify_exact((label + " copy_rows " + std::to_string(p)).c_str(), got, want);
        offset += parts[p];
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    // One tp 2 rank's QSA q|k|gate|v projection of Qwen4-35B-A3B, BF16.
    for (const std::size_t columns : {1, 4, 16, 33}) {
        failures += run_split("q|k|gate|v T=" + std::to_string(columns), 9216,
                              {4096, 512, 4096, 512}, columns);
    }
    failures += run_split("prefix of the pitch", 9216, {4096, 512}, 5);
    failures += run_split("one part", 64, {48}, 7);
    failures += run_split("4-byte words", 36, {4, 20, 12}, 9);
    failures += run_split("bytes", 13, {5, 1, 7}, 11);
    std::cout << (failures == 0 ? "OK" : "FAIL") << " copy_rows\n";
    return failures == 0 ? 0 : 1;
}
