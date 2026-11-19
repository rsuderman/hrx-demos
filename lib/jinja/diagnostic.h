// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_JINJA_DIAGNOSTIC_H_
#define HRX_SOLUTIONS_LIB_JINJA_DIAGNOSTIC_H_
#include <cstddef>
#include <string>
#include <string_view>
namespace hrx::jinja {
struct Diagnostic {
  std::string message;
  std::string source_name;
  size_t offset = 0;
  size_t line = 1;
  size_t column = 1;
};

// Attaches original-source name and one-based byte line/column, clamping offset
// to the source size. LF starts a line; other bytes, including CR, advance the
// column. Preserves the message, accepts null, and can be applied repeatedly.
void LocateDiagnostic(std::string_view source, std::string_view source_name,
                      Diagnostic *diagnostic);

} // namespace hrx::jinja
#endif
