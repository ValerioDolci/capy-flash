#pragma once

// The routed-expert geometries an MoE Op test runs: `--geometry flash-next` or `--geometry
// qwen4-35b` selects one (each can be run, and seen to fail, alone); no argument runs both.

#include "ninfer/ops/moe_geometry.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::test {

inline std::string moe_geometry_name(const ops::MoeGeometry& g) {
    return g == ops::kMoeFlashNext ? "flash-next"
           : g == ops::kMoeQwen4_35B
               ? "qwen4-35b"
               : std::to_string(g.hidden) + "/" + std::to_string(g.intermediate) + "/" +
                     std::to_string(g.experts) + "/" + std::to_string(g.top_k);
}

inline std::vector<ops::MoeGeometry> moe_test_geometries(int argc, char** argv) {
    const std::vector<ops::MoeGeometry> all{ops::kMoeFlashNext, ops::kMoeQwen4_35B};
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--geometry") != 0) { continue; }
        for (const auto& g : all) {
            if (moe_geometry_name(g) == argv[i + 1]) { return {g}; }
        }
        throw std::invalid_argument("--geometry flash-next|qwen4-35b");
    }
    return all;
}

} // namespace ninfer::test
