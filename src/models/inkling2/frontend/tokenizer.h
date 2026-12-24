#pragma once

#include "text/o200k_tokenizer.h"

namespace ninfer::models::inkling2::frontend {

using Tokenizer = text::O200kTokenizer;

inline constexpr text::O200kTokenizerRules kTokenizerRules{
    .model                         = "Inkling 2",
    .requires_added_tokens_decoder = true,
};

} // namespace ninfer::models::inkling2::frontend
