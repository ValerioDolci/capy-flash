// The control tables of the Inkling 2 vision tower (program/vision_control.h), host only, against
// the reference's own functions: vision_control_fixture.json holds, per image grid, the SHA-256 of
// the tables get_vision_interpolation_indices_and_weights and get_vision_position_ids give in the
// engine's layout (tools/ref_ink/vision_control_fixture.py), and the tables themselves for the
// smallest grids. Every table must be the same bytes. Grids the tower does not take are refused.

#include "models/inkling2/program/vision_control.h"
#include "models/vision/sha256.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::models::inkling2::build_vision_control;
using ninfer::models::inkling2::VisionItemControl;
using ninfer::models::vision::Grid;

int failures = 0;

void fail(const std::string& what) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

template <class T>
std::string digest(const std::vector<T>& table) {
    const std::span<const std::uint8_t> bytes(reinterpret_cast<const std::uint8_t*>(table.data()),
                                              table.size() * sizeof(T));
    return ninfer::models::vision::sha256_hex(ninfer::models::vision::sha256(bytes));
}

std::vector<std::uint32_t> bits(const std::vector<float>& values) {
    std::vector<std::uint32_t> out(values.size());
    std::memcpy(out.data(), values.data(), values.size() * sizeof(float));
    return out;
}

template <class T>
void same_values(const std::string& label, const std::vector<T>& got, const nlohmann::json& want) {
    const auto expected = want.get<std::vector<T>>();
    if (got.size() != expected.size()) {
        fail(label + ": " + std::to_string(got.size()) + " values, expected " +
             std::to_string(expected.size()));
        return;
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] != expected[i]) {
            fail(label + "[" + std::to_string(i) + "] = " + std::to_string(got[i]) + ", expected " +
                 std::to_string(expected[i]));
            return;
        }
    }
}

void check_grid(const nlohmann::json& grid, std::uint32_t merge, std::uint32_t side) {
    const auto rows    = grid.at("rows").get<std::int32_t>();
    const auto columns = grid.at("columns").get<std::int32_t>();
    const std::string name =
        "grid " + std::to_string(rows) + " x " + std::to_string(columns) + " patches";
    const VisionItemControl control = build_vision_control(Grid{1, rows, columns}, merge, side);
    const auto patches              = static_cast<std::size_t>(rows) * columns;
    if (control.patches != static_cast<std::int32_t>(patches) ||
        control.positions.size() != 2 * (patches + 1) || control.taps.size() != 4 * patches ||
        control.weights.size() != 4 * patches) {
        fail(name + ": table sizes");
        return;
    }
    const auto& sha = grid.at("sha256");
    if (digest(control.taps) != sha.at("taps").get<std::string>()) { fail(name + ": taps"); }
    if (digest(control.weights) != sha.at("weights").get<std::string>()) {
        fail(name + ": weights");
    }
    if (digest(control.positions) != sha.at("positions").get<std::string>()) {
        fail(name + ": positions");
    }
    if (grid.contains("taps")) {
        same_values(name + " taps", control.taps, grid.at("taps"));
        same_values(name + " weight bits", bits(control.weights), grid.at("weight_bits"));
        same_values(name + " positions", control.positions, grid.at("positions"));
    }
}

void refuses(const Grid& grid, const char* what) {
    try {
        (void)build_vision_control(grid, 2, 32);
        fail(std::string("accepted ") + what);
    } catch (const std::invalid_argument&) {}
}

} // namespace

int main() {
    try {
        std::ifstream stream(NINFER_SOURCE_DIR
                             "/tests/models/inkling2/vision_control_fixture.json");
        if (!stream) { throw std::runtime_error("cannot read vision_control_fixture.json"); }
        const auto fixture  = nlohmann::json::parse(stream);
        const auto merge    = fixture.at("merge").get<std::uint32_t>();
        const auto side     = fixture.at("position_grid").get<std::uint32_t>();
        std::size_t checked = 0;
        for (const auto& grid : fixture.at("grids")) {
            check_grid(grid, merge, side);
            ++checked;
        }
        if (checked == 0) { fail("the fixture has no grids"); }
        refuses(Grid{2, 2, 2}, "two frames");
        refuses(Grid{1, 3, 2}, "an odd number of rows");
        refuses(Grid{1, 2, 0}, "no columns");
        refuses(Grid{1, -2, 2}, "negative rows");
        std::cout << checked << " grids\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "PASS\n";
    return 0;
}
