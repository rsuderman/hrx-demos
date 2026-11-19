// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/ast_tools.h"
#include <algorithm>
#include <utility>
namespace hrx::jinja {
void VisitSyntax(const Expr &expression,
                 const std::function<void(const Expr &)> &visit) {
  visit(expression);
  for (const auto &argument : expression.args)
    VisitSyntax(argument, visit);
}
void VisitSyntax(const std::vector<Node> &nodes,
                 const std::function<void(const Node &)> &node_visit,
                 const std::function<void(const Expr &)> &expression_visit) {
  for (const auto &node : nodes) {
    node_visit(node);
    VisitSyntax(node.expression, expression_visit);
    if (node.predicate)
      VisitSyntax(*node.predicate, expression_visit);
    for (const auto &value : node.defaults)
      VisitSyntax(value, expression_visit);
    VisitSyntax(node.body, node_visit, expression_visit);
    VisitSyntax(node.otherwise, node_visit, expression_visit);
  }
}
Expr MakeName(std::string text, size_t begin, size_t end) {
  Expr result;
  result.kind = Expr::Kind::Name;
  result.text = std::move(text);
  result.offset = begin;
  result.end = end;
  return result;
}
Expr MakeString(std::string text) {
  Expr result;
  result.kind = Expr::Kind::String;
  result.text = std::move(text);
  return result;
}
Expr MakeInteger(size_t value) {
  Expr result;
  result.kind = Expr::Kind::Integer;
  result.text = std::to_string(value);
  return result;
}
Expr MakeBoolean(bool value) {
  Expr result;
  result.kind = Expr::Kind::Boolean;
  result.text = value ? "true" : "false";
  return result;
}
Expr MakeUnary(std::string op, Expr value) {
  Expr result;
  result.kind = Expr::Kind::Unary;
  result.text = std::move(op);
  result.args.push_back(std::move(value));
  return result;
}
Expr MakeBinary(std::string op, Expr a, Expr b) {
  Expr result;
  result.kind = Expr::Kind::Binary;
  result.text = std::move(op);
  result.args.push_back(std::move(a));
  result.args.push_back(std::move(b));
  return result;
}
Expr MakeMember(Expr subject, const char *key) {
  Expr result;
  result.kind = Expr::Kind::GetAttr;
  result.text = key;
  result.args.push_back(std::move(subject));
  return result;
}
bool ContainsName(const Expr &expression, std::string_view name) {
  bool found = false;
  VisitSyntax(expression, [&](const Expr &value) {
    found |= value.kind == Expr::Kind::Name && value.text == name;
  });
  return found;
}
bool SameExpressionIgnoringLocations(const Expr &a, const Expr &b) {
  if (a.kind != b.kind || a.text != b.text || a.args.size() != b.args.size())
    return false;
  for (size_t i = 0; i < std::max(a.keywords.size(), b.keywords.size()); ++i) {
    const std::string_view left = i < a.keywords.size()
                                      ? std::string_view(a.keywords[i])
                                      : std::string_view{};
    const std::string_view right = i < b.keywords.size()
                                       ? std::string_view(b.keywords[i])
                                       : std::string_view{};
    if (left != right)
      return false;
  }
  for (size_t i = 0; i < a.args.size(); ++i)
    if (!SameExpressionIgnoringLocations(a.args[i], b.args[i]))
      return false;
  return true;
}
} // namespace hrx::jinja
