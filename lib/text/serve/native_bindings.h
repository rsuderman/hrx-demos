// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_TEXT_SERVE_NATIVE_BINDINGS_H_
#define HRX_SOLUTIONS_LIB_TEXT_SERVE_NATIVE_BINDINGS_H_

#include "lib/jinja/named_inputs.h"

#include <array>
#include <string>
#include <string_view>

namespace hrx::text::serve::internal {

inline jinja::NamedInputs
AdaptationInputs(const std::array<std::string, 4> &names) {
  using jinja::InputParameterType;
  using jinja::InputValueKind;
  return {
      {{"message", InputParameterType::Buffer},
       {"message_index", InputParameterType::Integer},
       {"call", InputParameterType::Buffer},
       {"call_index", InputParameterType::Integer},
       {"has_call", InputParameterType::Predicate}},
      {{names[0], InputValueKind::Mapping, 0, {}},
       {names[1], InputValueKind::Integer, 1, {}},
       {names[2], InputValueKind::Mapping, 2, 4},
       {names[3], InputValueKind::Integer, 3, 4}},
      {},
  };
}

inline jinja::NamedInputs CompletionInputs(std::string_view assistant,
                                           std::string_view formatted_tools) {
  using jinja::InputParameterType;
  using jinja::InputValueKind;
  using jinja::ProjectedFieldKind;
  return {
      {{"content", InputParameterType::Buffer},
       {"reasoning", InputParameterType::Buffer},
       {"formatted_tools", InputParameterType::Buffer}},
      {{std::string(formatted_tools), InputValueKind::String, 2, {}}},
      jinja::ProjectedRecord{
          std::string(assistant),
          {{"content", 0, ProjectedFieldKind::NullableString, 2},
           {"reasoning_content", 1, ProjectedFieldKind::OptionalString, {}},
           {"tool_calls", 2, ProjectedFieldKind::OptionalString, {}}}},
  };
}

} // namespace hrx::text::serve::internal
#endif // HRX_SOLUTIONS_LIB_TEXT_SERVE_NATIVE_BINDINGS_H_
