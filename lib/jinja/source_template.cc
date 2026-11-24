// Copyright 2026 AMD ROCm Software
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
  for (size_t i = 1; i < expression.args.size(); ++i) {
    const auto &arg = expression.args[i];
    std::string_view keyword = i < expression.keywords.size()
                                   ? expression.keywords[i]
                                   : std::string_view{};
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
    // The public helper has one formatting mode: indent and separators cannot
    // be combined, and a positional indent cannot be supplied twice.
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
      parsed->GatherMacros(parsed->ast_.body);
      parsed->GatherMacroCallSites(parsed->ast_.body);
      parsed->GatherSourceNames(parsed->ast_.body);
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

void SourceTemplate::GatherMacros(const std::vector<Node> &nodes) {
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Macro)
      macros_[node.text] = &node;
    GatherMacros(node.body);
    GatherMacros(node.otherwise);
  }
}

void SourceTemplate::GatherSourceNames(const std::vector<Node> &nodes) {
  VisitSyntax(
      nodes,
      [&](const Node &node) {
        source_names_.insert(node.text);
        for (const auto &name : node.parameters)
          source_names_.insert(name);
      },
      [&](const Expr &expression) {
        if (expression.kind == Expr::Kind::Name)
          source_names_.insert(expression.text);
      });
}

void SourceTemplate::GatherMacroCallSites(const std::vector<Node> &nodes) {
  auto expression = [&](auto &&self, const Expr &value) -> void {
    if (value.kind == Expr::Kind::Call && !value.args.empty() &&
        value.args[0].kind == Expr::Kind::Name &&
        macros_.count(value.args[0].text))
      macro_calls_.push_back(&value);
    for (const auto &argument : value.args)
      self(self, argument);
  };
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Macro)
      continue;
    expression(expression, node.expression);
    if (node.predicate)
      expression(expression, *node.predicate);
    GatherMacroCallSites(node.body);
    GatherMacroCallSites(node.otherwise);
  }
}

} // namespace hrx::jinja
