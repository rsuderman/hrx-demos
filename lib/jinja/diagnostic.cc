// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/diagnostic.h"
#include <algorithm>
namespace hrx::jinja {
void LocateDiagnostic(std::string_view source, std::string_view name,
                      Diagnostic *diagnostic) {
  if (!diagnostic)
    return;
  diagnostic->source_name = std::string(name);
  diagnostic->offset = std::min(diagnostic->offset, source.size());
  diagnostic->line = 1;
  diagnostic->column = 1;
  for (size_t i = 0; i < diagnostic->offset; ++i) {
    if (source[i] == '\n' && i && source[i - 1] == '\r')
      continue;
    if (source[i] == '\n' || source[i] == '\r') {
      ++diagnostic->line;
      diagnostic->column = 1;
    } else {
      ++diagnostic->column;
    }
  }
}

} // namespace hrx::jinja
