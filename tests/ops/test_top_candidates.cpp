// top_candidates_f32 against a sort on the Host: every column's candidates are distinct finite rows
// of the vocabulary prefix with their own values, hold every row down to the count-th largest value
// (ties included), and leave out nothing above their smallest one; a column without room for them
// says so. Random logits, many exact ties, -inf padding rows, NaN and signed zeros, columns with
// few or no finite logits, short vocabularies; device and page-locked Host outputs.
#include "ninfer/ops/top_candidates.h"
#include "core/device.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

enum class Kind { Random, Ties, Special, Few, Empty };

int run_case(Kind kind, std::int32_t rows, std::int32_t domain, std::int32_t columns,
             std::int32_t count, std::int32_t capacity, bool host, std::uint32_t seed) {
    std::vector<float> logits(std::size_t(rows) * std::size_t(columns));
    fill_uniform(logits, seed, -30.0F, 30.0F);
    const float inf = std::numeric_limits<float>::infinity();
    for (std::int32_t c = 0; c < columns; ++c) {
        float* column = logits.data() + std::size_t(c) * std::size_t(rows);
        for (std::int32_t v = domain; v < rows; ++v) { column[v] = 1000.0F; }
        for (std::int32_t v = 0; v < domain; ++v) {
            if (kind == Kind::Ties) { column[v] = std::floor(column[v] * 40.0F) / 40.0F; }
            if (kind == Kind::Special) {
                column[v] = v % 7 == 0 ? std::nanf("") : v % 11 == 3 ? inf : column[v] - 40.0F;
                if (v % 5003 == 1) { column[v] = v % 2 != 0 ? -0.0F : 0.0F; }
            }
            if (kind == Kind::Few && v % 5000 != c) { column[v] = -inf; }
            if (kind == Kind::Empty) { column[v] = v % 3 != 0 ? -inf : std::nanf(""); }
        }
    }
    DeviceBuffer logits_d = to_device(logits);
    const std::size_t pairs =
        sizeof(ops::TopCandidate) * std::size_t(capacity) * std::size_t(columns);
    DeviceBuffer counts_d(std::size_t(columns) * 4), candidates_d(pairs);
    PinnedHostBuffer counts_h(std::size_t(columns) * 4), candidates_h(pairs);
    const Tensor lt(logits_d.p, DType::FP32, {rows, columns});
    Tensor counts(host ? counts_h.data() : counts_d.p, DType::I32, {columns});
    Tensor candidates(host ? candidates_h.data() : candidates_d.p, DType::U8,
                      {std::int32_t(pairs)});
    DeviceContext device;
    ops::top_candidates_f32(lt, domain, count, capacity, counts, candidates, device.stream);
    cuda_synchronize(device.stream);
    std::vector<int> n(std::size_t(columns), 0);
    std::vector<ops::TopCandidate> got(pairs / sizeof(ops::TopCandidate));
    if (host) {
        std::copy_n(static_cast<const int*>(counts_h.data()), n.size(), n.data());
        std::copy_n(static_cast<const ops::TopCandidate*>(candidates_h.data()), got.size(),
                    got.data());
    } else {
        n   = from_device<int>(counts_d, n.size());
        got = from_device<ops::TopCandidate>(candidates_d, got.size());
    }

    std::string error;
    for (std::int32_t c = 0; c < columns && error.empty(); ++c) {
        const float* column = logits.data() + std::size_t(c) * std::size_t(rows);
        std::vector<float> order;
        for (std::int32_t v = 0; v < domain; ++v) {
            if (std::isfinite(column[v])) { order.push_back(column[v]); }
        }
        std::sort(order.begin(), order.end(), std::greater<>());
        const std::string where = " in column " + std::to_string(c);
        if (n[std::size_t(c)] < 0) {
            // Only a column whose needed rows are many, or whose capacity is short, may refuse.
            const auto needed = std::min(order.size(), std::size_t(2 * count));
            const float last  = order.empty() ? 0.0F : order[needed - 1];
            const auto ties   = std::count_if(order.begin(), order.end(),
                                              [&](float value) { return value >= last; });
            if (kind == Kind::Random && std::int64_t(ties) * 4 <= capacity) {
                error = "no candidates" + where;
            }
            continue;
        }
        std::vector<ops::TopCandidate> set(got.begin() + std::ptrdiff_t(c) * capacity,
                                           got.begin() + std::ptrdiff_t(c) * capacity +
                                               n[std::size_t(c)]);
        std::sort(set.begin(), set.end(),
                  [](const auto& a, const auto& b) { return a.row < b.row; });
        float least = inf;
        for (std::size_t i = 0; i < set.size(); ++i) {
            const auto& [row, value] = set[i];
            if (row < 0 || row >= domain || (i > 0 && row == set[i - 1].row) ||
                !std::isfinite(value) || column[row] != value) {
                error = "a wrong candidate" + where;
                break;
            }
            least = std::min(least, value);
        }
        const auto reached = std::size_t(
            std::count_if(order.begin(), order.end(), [&](float value) { return value >= least; }));
        if (error.empty() && (set.size() != (set.empty() ? 0 : reached) ||
                              set.size() < std::min(order.size(), std::size_t(count)))) {
            error =
                std::to_string(set.size()) + " candidates of " + std::to_string(reached) + where;
        }
    }
    std::cout << (error.empty() ? "  ok " : "  FAIL ") << "kind " << int(kind) << " rows " << rows
              << " domain " << domain << " C " << columns << " count " << count << " capacity "
              << capacity << (host ? " host" : " device") << " |S| " << n[0] << " " << error
              << "\n";
    return error.empty() ? 0 : 1;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures       = 0;
    std::uint32_t seed = 5200;
    for (Kind kind : {Kind::Random, Kind::Ties, Kind::Special, Kind::Few, Kind::Empty}) {
        for (std::int32_t columns : {1, 8, 16}) {
            for (bool host : {false, true}) {
                failures += run_case(kind, 202240, 202048, columns, 64, 1024, host, ++seed);
            }
        }
    }
    failures += run_case(Kind::Random, 202240, 202048, 3, 1, 64, false, ++seed);
    failures += run_case(Kind::Random, 202240, 202048, 3, 256, 4096, false, ++seed);
    failures += run_case(Kind::Random, 202240, 202048, 2, 64, 4, false, ++seed); // no room
    failures += run_case(Kind::Random, 100, 1, 2, 64, 1024, false, ++seed);
    failures += run_case(Kind::Random, 64, 64, 2, 64, 1024, false, ++seed);
    failures += run_case(Kind::Random, 5000, 4097, 2, 64, 8192, false, ++seed);
    std::cout << (failures ? "FAIL" : "OK") << " top_candidates\n";
    return failures ? 1 : 0;
}
