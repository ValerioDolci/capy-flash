#include "models/families.h"

#include "artifact/reader.h"
#include "models/glimmer/config.h"
#include "models/glimmer/instance.h"
#include "models/inkling2/config.h"
#include "models/inkling2/instance.h"
#include "models/mistral5/config.h"
#include "models/mistral5/instance.h"
#include "models/qwen3_5/instance.h"

#include <array>

namespace ninfer::models {
namespace {

// The last row takes what the others do not recognize.
constexpr std::array kFamilies{
    ModelFamily{.recognizes = inkling2::is_inkling2, .start = inkling2::start_engine},
    ModelFamily{.recognizes = mistral5::is_mistral5, .start = mistral5::start_engine},
    ModelFamily{.recognizes = glimmer::is_glimmer, .start = glimmer::start_engine, .lora = true},
    ModelFamily{.recognizes = [](const artifact::Directory&) { return true; },
                .start      = qwen3_5::start_engine,
                .lora       = true}, // Qwen4-35B-A3B; it refuses its other models itself
};

} // namespace

const ModelFamily& family_of(const std::filesystem::path& path) noexcept {
    try {
        const artifact::Reader reader(path);
        for (const ModelFamily& family : kFamilies) {
            if (family.recognizes(reader.directory())) { return family; }
        }
    } catch (...) {}
    return kFamilies.back();
}

} // namespace ninfer::models
