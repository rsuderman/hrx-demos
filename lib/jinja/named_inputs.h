// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_JINJA_NAMED_INPUTS_H_
#define HRX_SOLUTIONS_LIB_JINJA_NAMED_INPUTS_H_

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace hrx::jinja {

enum class InputParameterType { Buffer, Integer, Predicate };

struct InputParameter {
  std::string name;
  InputParameterType type;
};

enum class InputValueKind { String, Mapping, Integer };

// Parameter indexes refer to the supplied parameters after the environment.
// Each named input binds a distinct data parameter.
// An optional predicate makes the input Undefined when it is false.
struct NamedInput {
  std::string name;
  InputValueKind kind;
  size_t parameter;
  std::optional<size_t> present;
};

enum class ProjectedFieldKind { String, OptionalString, NullableString };

// A projected field reads a native string buffer. Optional strings are
// Undefined when empty. Nullable strings are None when empty and the
// auxiliary buffer is nonempty.
struct ProjectedField {
  std::string name;
  size_t parameter;
  ProjectedFieldKind kind;
  std::optional<size_t> null_when_nonempty;
};

// Projection accepts statically named member reads. Callers may fall back to
// the ordinary JSON environment when the record escapes or is rebound.
struct ProjectedRecord {
  std::string name;
  std::vector<ProjectedField> fields;
};

struct NamedInputs {
  std::vector<InputParameter> parameters;
  std::vector<NamedInput> values;
  std::optional<ProjectedRecord> record;
};

} // namespace hrx::jinja
#endif // HRX_SOLUTIONS_LIB_JINJA_NAMED_INPUTS_H_
