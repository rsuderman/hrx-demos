// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_LIB_JINJA_AST_TOOLS_H_
#define HRX_SOLUTIONS_LIB_JINJA_AST_TOOLS_H_
#include "lib/jinja/ast.h"
#include <functional>
#include <string>
#include <string_view>
namespace hrx::jinja {
// Structural preorder only: traversal neither evaluates nor rewrites syntax.
// The statement overload visits expressions, optional predicates, macro
// defaults and both nested bodies for every node, including macro bodies.
void VisitSyntax(const Expr &, const std::function<void(const Expr &)> &);
void VisitSyntax(const std::vector<Node> &,
                 const std::function<void(const Node &)> &,
                 const std::function<void(const Expr &)> &);
Expr MakeName(std::string, size_t begin = 0, size_t end = 0);
Expr MakeString(std::string);
Expr MakeInteger(size_t);
Expr MakeBoolean(bool);
Expr MakeUnary(std::string, Expr);
Expr MakeBinary(std::string, Expr, Expr);
Expr MakeMember(Expr, const char *);
bool ContainsName(const Expr &, std::string_view);
inline std::string_view KeywordAt(const Expr &expression, size_t index) {
  return index < expression.keywords.size()
             ? std::string_view(expression.keywords[index])
             : std::string_view{};
}
// Ignores byte locations; absent keyword entries mean positional/empty slots.
// This is syntax equality, not equivalence of evaluation or effects.
bool SameExpressionIgnoringLocations(const Expr &, const Expr &);
} // namespace hrx::jinja
#endif
