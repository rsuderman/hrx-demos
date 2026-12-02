// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/analysis.h"
#include "lib/jinja/ast_tools.h"
#include "lib/jinja/parser.h"
#include "gtest/gtest.h"
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace hrx::jinja::testing {
namespace {
TEST(JinjaParserTest, PreservesPinnedJinjaOperatorPrecedence) {
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      ParseTemplate("{{ 2 ** 3 ** 2 }}{{ -2 ** 2 }}{{ -x | abs }}"
                    "{{ a + b ~ c }}{{ a + b is odd }}{{ a + b is not odd }}",
                    &ast, &diagnostic))
      << diagnostic.message;
  ASSERT_EQ(ast.body.size(), 6u);
  const auto expect_child =
      [&](size_t node, Expr::Kind kind, std::string_view op, size_t child,
          Expr::Kind child_kind, std::string_view child_op) {
        SCOPED_TRACE(node);
        const auto &expr = ast.body[node].expression;
        EXPECT_EQ(expr.kind, kind);
        EXPECT_EQ(expr.text, op);
        ASSERT_LT(child, expr.args.size());
        EXPECT_EQ(expr.args[child].kind, child_kind);
        EXPECT_EQ(expr.args[child].text, child_op);
      };
  using Kind = Expr::Kind;
  expect_child(0, Kind::Binary, "**", 0, Kind::Binary, "**");
  expect_child(1, Kind::Binary, "**", 0, Kind::Unary, "-");
  expect_child(2, Kind::Filter, "abs", 0, Kind::Unary, "-");
  expect_child(3, Kind::Binary, "+", 1, Kind::Binary, "~");
  expect_child(4, Kind::Binary, "+", 1, Kind::Test, "odd");
  expect_child(5, Kind::Binary, "+", 1, Kind::Unary, "not");
}

TEST(JinjaParserTest, ReportsBracketAndQuoteOffsets) {
  Template ast;
  Diagnostic diagnostic;
  EXPECT_FALSE(ParseTemplate("{{ (] }}", &ast, &diagnostic));
  EXPECT_EQ(diagnostic.offset, 4u);
  EXPECT_EQ(diagnostic.message, "mismatched closing bracket");
  EXPECT_FALSE(ParseTemplate("{{ 'open }}", &ast, &diagnostic));
  EXPECT_EQ(diagnostic.offset, 3u);
  EXPECT_EQ(diagnostic.message, "unterminated string literal");
  EXPECT_FALSE(ParseTemplate("{{ 'closed'", &ast, &diagnostic));
  EXPECT_EQ(diagnostic.offset, 0u);
  EXPECT_EQ(diagnostic.message, "unterminated template tag");
  EXPECT_FALSE(ParseTemplate("prefix{% raw %}{{ x }}", &ast, &diagnostic));
  EXPECT_EQ(diagnostic.offset, 6u);
  EXPECT_EQ(diagnostic.message, "missing endraw");
}

TEST(JinjaParserTest, BoundsStructuralDepthOfFlatElifChains) {
  std::string source = "{% if false %}";
  for (int i = 0; i < 300; ++i)
    source += "{% elif false %}";
  source += "{% endif %}";
  Template ast;
  Diagnostic diagnostic;
  EXPECT_FALSE(ParseTemplate(source, &ast, &diagnostic));
  EXPECT_EQ(diagnostic.message,
            "template block nesting exceeds compiler limit");
  EXPECT_GT(diagnostic.offset, 0u);
}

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

TEST(JinjaAnalysisTest, FreeNamesFollowDefinitionsAndLoopFrames) {
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(
      "{% if condition %}{% set both = left %}{% set maybe = 1 %}"
      "{% else %}{% set both = right %}{% endif %}{{ both }}{{ maybe }}"
      "{% for key, value in items if key and loop %}"
      "{{ key }}{{ value }}{{ loop.index }}{% endfor %}{{ key }}"
      "{% set ns.value = rhs %}",
      &ast, &diagnostic))
      << diagnostic.message;
  EXPECT_EQ(FreeNames(ast.body),
            (std::set<std::string>{"condition", "left", "right", "maybe",
                                   "items", "loop", "key", "ns", "rhs"}));
  EXPECT_EQ(
      BoundNames(ast.body),
      (std::set<std::string>{"both", "maybe", "key", "value", "loop", "ns"}));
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
