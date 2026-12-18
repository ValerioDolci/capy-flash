#pragma once

#include <cstdint>
#include <string>

namespace ninfer::models::mistral5 {

// The Text component's resources (tools/convert/mistral5.py): the tekken tokenizer and the
// checkpoint's params.json, verbatim. The chat template is the family's own (frontend/).
struct FrontendResources {
    std::string tekken_json;
    std::string params_json;
};

} // namespace ninfer::models::mistral5
