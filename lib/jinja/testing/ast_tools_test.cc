// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/ast_tools.h"
#include "lib/jinja/parser.h"
#include "gtest/gtest.h"
#include <string>
#include <vector>

namespace hrx::jinja::testing {
namespace {
TEST(AstToolsTest, VisitsPredicatesMacroDefaultsAndBothBodiesInSyntaxOrder) {
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      ParseTemplate("{% for item in items if keep(item) %}"
                    "{% macro chosen(x=default_value) %}{{ x }}{% endmacro %}"
                    "{% if flag %}{{ yes }}{% else %}{{ no }}{% endif %}"
                    "{% else %}{{ empty }}{% endfor %}"
                    "{% generation %}{{ generated }}{% endgeneration %}",
                    &ast, &diagnostic))
      << diagnostic.message;
  std::vector<Node::Kind> nodes;
  std::vector<std::string> names;
  VisitSyntax(
      ast.body, [&](const Node &node) { nodes.push_back(node.kind); },
      [&](const Expr &expression) {
        if (expression.kind == Expr::Kind::Name)
          names.push_back(expression.text);
      });
  EXPECT_EQ(nodes, (std::vector<Node::Kind>{
                       Node::Kind::For, Node::Kind::Macro, Node::Kind::Output,
                       Node::Kind::If, Node::Kind::Output, Node::Kind::Output,
                       Node::Kind::Output, Node::Kind::Generation,
                       Node::Kind::Output}));
  EXPECT_EQ(names, (std::vector<std::string>{
                       "items", "keep", "item", "default_value", "x", "flag",
                       "yes", "no", "empty", "generated"}));
}

TEST(AstToolsTest, EqualityIgnoresLocationsAndOmittedPositionalKeywordSlots) {
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate("{{ chosen(value) }}", &ast, &diagnostic))
      << diagnostic.message;
  const auto &parsed = ast.body.front().expression;
  Expr generated;
  generated.kind = Expr::Kind::Call;
  generated.args = {MakeName("chosen"), MakeName("value")};
  EXPECT_TRUE(SameExpressionIgnoringLocations(parsed, generated));
  generated.offset = 81;
  generated.end = 109;
  generated.args[1].offset = 87;
  generated.args[1].end = 98;
  EXPECT_TRUE(SameExpressionIgnoringLocations(parsed, generated));
  generated.keywords = {"", "named"};
  EXPECT_FALSE(SameExpressionIgnoringLocations(parsed, generated));
  generated.keywords.clear();
  generated.args[1].text = "other";
  EXPECT_FALSE(SameExpressionIgnoringLocations(parsed, generated));
}
} // namespace
} // namespace hrx::jinja::testing
