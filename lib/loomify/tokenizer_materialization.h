// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_LOOMIFY_TOKENIZER_MATERIALIZATION_H_
#define HRX_SOLUTIONS_LIB_LOOMIFY_TOKENIZER_MATERIALIZATION_H_
#include "lib/loomify/token_conventions.h"
#include <string_view>
namespace hrx::loomify_gguf {
// Produces ordinary HF JSON. Empty output means original bytes are unchanged.
// No native behavior is installed that is absent from these serialized bytes.
// Failure preserves output and never mutates the caller's original tokenizer.
bool MaterializeTokenizer(std::string_view original, const TokenConventions &,
                          std::string *derived, std::string *error);
} // namespace hrx::loomify_gguf
#endif
