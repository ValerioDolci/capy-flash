#include "models/mistral5/execution/tp.h"

#include <stdexcept>
#include <string>

namespace ninfer::models::mistral5::execution {

TextConfig shard_text_config(const TextConfig& config, int width) {
    if (width < 1) { throw std::invalid_argument("tensor-parallel width must be positive"); }
    const auto w   = static_cast<std::uint32_t>(width);
    const auto cut = [&](std::uint32_t value, const char* what) {
        if (value % w) {
            throw std::invalid_argument(std::string(what) + " does not divide by " +
                                        std::to_string(width));
        }
        return value / w;
    };
    TextConfig out          = config;
    out.gdp_heads           = cut(config.gdp_heads, "GDP heads");
    out.num_attention_heads = cut(config.num_attention_heads, "query heads");
    out.dense_intermediate  = cut(config.dense_intermediate, "dense FFN intermediate");
    out.shared_intermediate = cut(config.shared_intermediate, "shared expert intermediate");
    (void)cut(config.vocab_size, "output head rows");
    (void)cut(config.num_experts, "experts");
    return out;
}

} // namespace ninfer::models::mistral5::execution
