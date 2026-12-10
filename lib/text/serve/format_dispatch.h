// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_TEXT_SERVE_FORMAT_DISPATCH_H_
#define HRX_SOLUTIONS_LIB_TEXT_SERVE_FORMAT_DISPATCH_H_

#include "lib/jinja/loom_builder.h"

#include <cstddef>
#include <initializer_list>
#include <string>
#include <string_view>

namespace hrx::text::serve::internal {

// Emits the format dispatch shared by the generated Serve hooks. Each arm
// owns its own evaluation and yield. Callers supply their invalid-format path.
template <typename EmitArm, typename EmitUnknown>
void AppendFormatDispatch(
    jinja::internal::LoomText &source, size_t count, std::string indent,
    std::initializer_list<std::string_view> result_prefixes,
    std::string_view types, EmitArm emit_arm, EmitUnknown emit_unknown) {
  const auto names = [&](size_t index) {
    std::string result;
    const auto suffix = std::to_string(index);
    for (const auto prefix : result_prefixes) {
      if (!result.empty())
        result += ", ";
      result += '%';
      result += prefix;
      result += suffix;
    }
    return result;
  };
  for (size_t id = 0; id < count; ++id) {
    const auto suffix = std::to_string(id);
    source +=
        indent + "%id" + suffix + " = scalar.constant " + suffix + " : i64\n";
    source += indent + "%selected" + suffix +
              " = scalar.cmpi eq, %format, %id" + suffix + " : i64\n";
    source += indent + names(id) + " = scf.if %selected" + suffix + " -> (";
    source += types;
    source += ") {\n";
    emit_arm(id, indent);
    source += indent + "} else {\n";
    indent += "  ";
  }
  emit_unknown(indent);
  for (size_t id = count; id-- > 0;) {
    indent.resize(indent.size() - 2);
    source += indent + "}\n";
    if (id) {
      source += indent + "scf.yield " + names(id) + " : ";
      source += types;
      source += "\n";
    }
  }
}

} // namespace hrx::text::serve::internal
#endif // HRX_SOLUTIONS_LIB_TEXT_SERVE_FORMAT_DISPATCH_H_
