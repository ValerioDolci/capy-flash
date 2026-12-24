// The patch order and the control tables of Muse Glimmer's image tower (vision_layout.h), host
// only, against the reference's own functions: vision_layout_fixture.json holds, per image grid,
// the SHA-256 of its tables with every patch at its raster index
// (tools/ref_gl/vision_layout_fixture.py), and the tables themselves for the smallest grids. The
// layout's tables, put back in raster order, must be the same bytes. The windows of one run are
// equal consecutive segments, at most four runs. Grids the tower does not take are refused.

#include "models/glimmer/vision_layout.h"
#include "models/vision/sha256.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::models::glimmer::build_vision_layout;
using ninfer::models::glimmer::vision_patch_order;
using ninfer::models::glimmer::VisionConfig;
using ninfer::models::glimmer::VisionLayout;
using ninfer::models::glimmer::WindowRun;
using ninfer::models::vision::Grid;

int failures = 0;

void fail(const std::string& what) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

VisionConfig released() {
    VisionConfig config;
    config.position_grid = 32;
    config.merge_size    = 2;
    return config;
}

std::string digest(const std::vector<std::int32_t>& table) {
    const std::span<const std::uint8_t> bytes(reinterpret_cast<const std::uint8_t*>(table.data()),
                                              table.size() * sizeof(std::int32_t));
    return ninfer::models::vision::sha256_hex(ninfer::models::vision::sha256(bytes));
}

// The layout's tables with every patch at its raster index, as the fixture has them.
struct RasterTables {
    std::vector<std::int32_t> taps, weights, positions, windows, blocks;
};

RasterTables raster_tables(const VisionLayout& layout, const std::vector<std::int32_t>& order) {
    const std::size_t P = order.size();
    RasterTables out;
    out.taps.resize(4 * P);
    out.weights.resize(4 * P);
    out.positions.resize(2 * P);
    out.windows.resize(P);
    out.blocks.resize(P);
    for (std::size_t t = 0; t < P; ++t) {
        const auto raster = static_cast<std::size_t>(order[t]);
        std::memcpy(&out.taps[4 * raster], &layout.taps[4 * t], 16);
        std::memcpy(&out.weights[4 * raster], &layout.weights[4 * t], 16);
        out.positions[2 * raster]     = layout.positions[t];
        out.positions[2 * raster + 1] = layout.positions[P + t];
        const std::size_t block       = static_cast<std::size_t>(layout.merged_raster[t / 4]);
        out.blocks[4 * block + t % 4] = order[t];
    }
    for (const WindowRun& run : layout.windows) {
        for (std::int32_t begin = run.first; begin < run.first + run.count; begin += run.length) {
            const auto first = order.begin() + begin;
            const auto last  = first + run.length;
            const auto label = *std::min_element(first, last);
            for (auto it = first; it != last; ++it) {
                out.windows[static_cast<std::size_t>(*it)] = label;
            }
        }
    }
    return out;
}

void check_grid(const nlohmann::json& grid) {
    const auto rows           = grid.at("rows").get<std::int32_t>();
    const auto columns        = grid.at("columns").get<std::int32_t>();
    const std::string name    = std::to_string(rows) + " x " + std::to_string(columns);
    const VisionConfig config = released();
    const Grid shape{1, rows, columns};
    const VisionLayout layout             = build_vision_layout(shape, config);
    const std::vector<std::int32_t> order = vision_patch_order(shape, config);
    const auto P                          = static_cast<std::size_t>(rows) * columns;
    std::vector<std::int32_t> sorted      = order;
    std::sort(sorted.begin(), sorted.end());
    bool permutation = sorted.size() == P;
    for (std::size_t i = 0; permutation && i < P; ++i) {
        permutation = sorted[i] == static_cast<std::int32_t>(i);
    }
    std::int32_t next = 0;
    for (const WindowRun& run : layout.windows) {
        if (run.first != next || run.length <= 0 || run.count % run.length != 0) {
            fail(name + ": a run is not equal consecutive windows");
            return;
        }
        next += run.count;
    }
    if (!permutation || layout.patches != static_cast<std::int32_t>(P) || next != layout.patches ||
        layout.windows.size() > 4 || layout.positions.size() != 2 * P ||
        layout.taps.size() != 4 * P || layout.weights.size() != 4 * P ||
        layout.merged_raster.size() != P / 4) {
        fail(name + ": order or table sizes");
        return;
    }
    const RasterTables got = raster_tables(layout, order);
    const auto& sha        = grid.at("sha256");
    const auto check       = [&](const char* table, const char* key,
                           const std::vector<std::int32_t>& values) {
        if (digest(values) != sha.at(table).get<std::string>()) { fail(name + ": " + table); }
        if (!grid.contains(key)) { return; }
        const auto want = grid.at(key).get<std::vector<std::int64_t>>();
        for (std::size_t i = 0; i < want.size(); ++i) {
            if (i >= values.size() || values[i] != static_cast<std::int32_t>(want[i])) {
                fail(name + ": " + table + "[" + std::to_string(i) + "]");
                return;
            }
        }
    };
    check("taps", "taps", got.taps);
    check("weights", "weight_bits", got.weights);
    check("positions", "positions", got.positions);
    check("windows", "windows", got.windows);
    check("blocks", "blocks", got.blocks);
}

void refuses(const Grid& grid, const char* what) {
    try {
        (void)build_vision_layout(grid, released());
        fail(std::string("accepted ") + what);
    } catch (const std::invalid_argument&) {}
}

} // namespace

int main() {
    try {
        std::ifstream stream(NINFER_SOURCE_DIR "/tests/models/glimmer/vision_layout_fixture.json");
        if (!stream) { throw std::runtime_error("cannot read vision_layout_fixture.json"); }
        const auto fixture  = nlohmann::json::parse(stream);
        std::size_t checked = 0;
        for (const auto& grid : fixture.at("grids")) {
            check_grid(grid);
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
