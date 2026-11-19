// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_JINJA_PARSER_H_
#define HRX_SOLUTIONS_LIB_JINJA_PARSER_H_

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "lib/jinja/ast.h"
#include "lib/jinja/diagnostic.h"

namespace hrx::jinja {

// Parses a complete template with HF chat whitespace settings. Failure leaves
// output unchanged and records a source byte offset/message in diagnostic.
bool ParseTemplate(std::string_view source, Template *out,
                   Diagnostic *diagnostic);

} // namespace hrx::jinja
#endif // HRX_SOLUTIONS_LIB_JINJA_PARSER_H_
