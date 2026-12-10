// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/source_template.h"
#include "lib/jinja/ast_tools.h"

#include <utility>

namespace hrx::jinja {
namespace internal {

bool DictSortCase(const Expr &expression, bool *case_sensitive) {
  if (expression.kind != Expr::Kind::Filter || expression.text != "dictsort")
    return false;
  const bool option = expression.args.size() == 2 &&
                      expression.keywords.size() == 2 &&
                      expression.keywords[1] == "case_sensitive" &&
                      expression.args[1].kind == Expr::Kind::Boolean;
  if (expression.args.size() != 1 && !option)
    return false;
  if (case_sensitive)
    *case_sensitive = option && expression.args[1].text == "true";
  return true;
}

bool ToJsonIndent(const Expr &expression, int64_t *indent, bool *sort_keys) {
  if (!indent || expression.kind != Expr::Kind::Filter ||
      expression.text != "tojson" || expression.args.empty())
    return false;
  int64_t mode = -1;
  bool formatting = false, ensure_ascii = false;
  bool saw_sort = false, sorted = false;
  bool saw_indent = false, saw_separators = false;
  for (size_t i = 1; i < expression.args.size(); ++i) {
    const auto &arg = expression.args[i];
    std::string_view keyword = KeywordAt(expression, i);
    // HF's override is tojson(value, ensure_ascii=False, indent=None, ...),
    // unlike stock Jinja's tojson(value, indent=None). Bind only the two
    // supported positional options rather than interpreting the first as
    // indent.
    if (keyword.empty()) {
      if (i == 1)
        keyword = "ensure_ascii";
      else if (i == 2)
        keyword = "indent";
      else
        return false;
    }
    if (keyword == "ensure_ascii") {
      if (ensure_ascii || arg.kind != Expr::Kind::Boolean ||
          arg.text != "false")
        return false;
      ensure_ascii = true;
      continue;
    }
    if (keyword == "sort_keys") {
      if (saw_sort || arg.kind != Expr::Kind::Boolean)
        return false;
      saw_sort = true;
      sorted = arg.text == "true";
      continue;
    }
    if (keyword == "indent" || keyword == "separators") {
      bool &seen = keyword == "indent" ? saw_indent : saw_separators;
      if (seen)
        return false;
      seen = true;
      // Explicit Python defaults do not select a formatting mode. They can
      // accompany the other option, but still count for duplicate arguments.
      if (arg.kind == Expr::Kind::None)
        continue;
    }
    // The public helper has one formatting mode: nondefault indent and
    // separators cannot be combined.
    if (formatting)
      return false;
    if (keyword == "indent" && arg.kind == Expr::Kind::Integer &&
        (arg.text == "2" || arg.text == "4")) {
      mode = arg.text == "2" ? 2 : 4;
    } else if (keyword == "separators" && arg.kind == Expr::Kind::Tuple &&
               arg.args.size() == 2 && arg.args[0].kind == Expr::Kind::String &&
               arg.args[1].kind == Expr::Kind::String &&
               ((arg.args[0].text == "," && arg.args[1].text == ":") ||
                (arg.args[0].text == ", " && arg.args[1].text == ": "))) {
      mode = arg.args[0].text == "," ? -2 : -1;
    } else {
      return false;
    }
    formatting = true;
  }
  *indent = mode;
  if (sort_keys)
    *sort_keys = sorted;
  return true;
}

} // namespace internal

bool SourceTemplate::Parse(std::string_view source,
                           std::string_view source_name,
                           std::unique_ptr<SourceTemplate> *out,
                           Diagnostic *diagnostic) {
  Diagnostic error;
  if (!out) {
    error.message = "source preparation needs an output slot";
  } else {
    std::unique_ptr<SourceTemplate> parsed(new SourceTemplate);
    parsed->source_ = std::string(source);
    parsed->source_name_ = std::string(source_name);
    if (ParseTemplate(parsed->source_, &parsed->ast_, &error)) {
      parsed->macro_analysis_ = AnalyzeMacros(parsed->ast_.body);
      parsed->source_names_ = SourceNames(parsed->ast_.body);
      *out = std::move(parsed);
      if (diagnostic)
        *diagnostic = {};
      return true;
    }
  }
  LocateDiagnostic(source, source_name, &error);
  if (diagnostic)
    *diagnostic = std::move(error);
  return false;
}

} // namespace hrx::jinja
