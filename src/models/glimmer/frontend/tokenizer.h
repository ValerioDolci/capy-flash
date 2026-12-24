#pragma once

#include "text/o200k_tokenizer.h"

namespace ninfer::models::glimmer::frontend {

// Muse Glimmer's tokenizer. The chat template writes <|begin_of_text|> itself (bos_token()).
using Tokenizer = text::O200kTokenizer;

inline constexpr text::O200kTokenizerRules kTokenizerRules{
    .model                       = "Muse Glimmer",
    .checks_extra_special_tokens = true,
    .has_bos_token               = true,
};

} // namespace ninfer::models::glimmer::frontend
