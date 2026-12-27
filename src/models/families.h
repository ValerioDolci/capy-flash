#pragma once

// The model families the Engine can load, in one explicit table (families.cpp).

#include "ninfer/types.h"
#include "runtime/engine/engine_family.h"

#include <filesystem>
#include <memory>

namespace ninfer {
struct ExecutionContext;
}

namespace ninfer::artifact {
struct Directory;
}

namespace ninfer::models {

struct ModelFamily {
    // Whether the artifact's Text component is this family's.
    bool (*recognizes)(const artifact::Directory& directory);
    // Loads the artifact and starts its Engine cores. `options` normalized by
    // runtime::normalize_engine_options; `execution` outlives the family.
    std::unique_ptr<runtime::EngineFamily> (*start)(const EngineOptions& options,
                                                    ExecutionContext& execution);
    // Whether it serves EngineOptions::lora; the Engine refuses an adapter for the others.
    bool lora = false;
    // Whether it serves SpeculativeOptions::head_screen; the Engine refuses it for the others.
    bool head_screen = false;
};

// The family that serves the artifact at `path`. An artifact that does not open, or that no family
// recognizes, goes to the Qwen family, whose loader reports what is wrong with it.
[[nodiscard]] const ModelFamily& family_of(const std::filesystem::path& path) noexcept;

} // namespace ninfer::models
