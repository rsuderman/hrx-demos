// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/compiler.h"
#include "lib/text/analysis/selector.h"
#include "lib/text/serve/native_bindings.h"
#include "lib/jinja/source_template.h"
#include "lib/jinja/parser.h"
#include "lib/jinja/native/template_runner.h"
#include "gtest/gtest.h"
#include <cstdint>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <set>
#include <type_traits>

namespace hrx::text::analysis::testing {
using namespace hrx::jinja;
using namespace hrx::text::analysis;
namespace {

std::string Required(const char *name) {
  const char *value = std::getenv(name);
  EXPECT_TRUE(value && *value) << name;
  return value ? value : "";
}

std::string HelperRoot() {
  return (std::filesystem::path(Required("TEST_SRCDIR")) /
          Required("TEST_WORKSPACE"))
      .string();
}

bool CompileSelector(std::string_view source, GeneratedTemplate *out,
                     Diagnostic *diagnostic) {
  Template ast;
  if (!ParseTemplate(source, &ast, diagnostic))
    return false;
  return CompileTemplateSelector(source, "selector-case.jinja", ast, out,
                                 diagnostic);
}

std::unique_ptr<PreparedTemplate>
PrepareSelector(const GeneratedTemplate &generated, bool bytecode) {
  std::unique_ptr<PreparedTemplate> prepared;
  std::string error;
  EXPECT_TRUE(PreparedTemplate::Prepare(generated, HelperRoot(),
                                        Required("TEST_TMPDIR"), bytecode,
                                        &prepared, &error))
      << error;
  return prepared;
}

void ExpectSelection(PreparedTemplate &prepared, std::string_view environment,
                     int64_t expected_id, int64_t expected_mode) {
  int64_t id = -1, mode = -1;
  std::string error;
  ASSERT_TRUE(prepared.SelectFormat(environment, &id, &mode, &error)) << error;
  EXPECT_EQ(id, expected_id);
  EXPECT_EQ(mode, expected_mode);
}

TEST(JinjaSourceTemplateTest, OwnsStableSyntaxAndExactAnalysisIndexes) {
  using hrx::jinja::SourceTemplate;
  static_assert(!std::is_copy_constructible_v<SourceTemplate>);
  static_assert(!std::is_move_constructible_v<SourceTemplate>);
  const std::string expected =
      "literal"
      "{% macro callee() %}{{ body_only() }}{% endmacro %}"
      "{% macro chosen(x=callee()) %}{{ callee() }}{% endmacro %}"
      "{% if flag %}{{ chosen(callee()) }}{% endif %}{{ unknown() }}"
      "{% set ns.value = referenced %}"
      "{% for key,value in entries %}{{ value }}{% endfor %}";
  std::unique_ptr<SourceTemplate> original;
  Diagnostic diagnostic;
  {
    std::string source = expected, name = "owned-index.jinja";
    ASSERT_TRUE(SourceTemplate::Parse(source, name, &original, &diagnostic))
        << diagnostic.message;
    source.assign(source.size(), 'x');
    name.assign(name.size(), 'x');
  }
  const auto *ast = &original->ast();
  auto unit = std::move(original);
  EXPECT_EQ(original, nullptr);
  EXPECT_EQ(&unit->ast(), ast);
  EXPECT_EQ(unit->source(), expected);
  EXPECT_EQ(unit->source_name(), "owned-index.jinja");
  const auto &body = unit->ast().body;
  ASSERT_EQ(body.size(), 7u);
  EXPECT_EQ(unit->unsupported_macro(), nullptr);
  ASSERT_EQ(unit->analysis_macros().size(), 2u);
  EXPECT_EQ(unit->analysis_macros().at("callee"), &body[1]);
  EXPECT_EQ(unit->analysis_macros().at("chosen"), &body[2]);
  const auto &outer_calls = unit->analysis_macro_calls();
  ASSERT_EQ(outer_calls.size(), 2u);
  EXPECT_EQ(outer_calls[0], &body[3].body[0].expression);
  EXPECT_EQ(outer_calls[1], &body[3].body[0].expression.args[1]);
  const auto &macro_calls = unit->macro_analysis().macro_calls;
  ASSERT_EQ(macro_calls.size(), 2u);
  EXPECT_EQ(macro_calls[0].expression, &body[2].defaults[0]);
  EXPECT_EQ(macro_calls[0].owner, &body[2]);
  EXPECT_EQ(macro_calls[1].expression, &body[2].body[0].expression);
  EXPECT_EQ(macro_calls[1].owner, &body[2]);
  EXPECT_EQ(unit->source_names(),
            (std::set<std::string>{"callee", "body_only", "chosen", "x", "flag",
                                   "unknown", "ns", "referenced", "key",
                                   "value", "entries"}));
}

TEST(JinjaSourceTemplateTest, KeepsSyntaxButRejectsAmbiguousMacroAnalysis) {
  using hrx::jinja::SourceTemplate;
  for (const auto *source : {
           "{% macro chosen() %}one{% endmacro %}"
           "{% macro chosen() %}two{% endmacro %}",
           "{% if flag %}{% macro chosen() %}nested{% endmacro %}{% endif %}",
       }) {
    std::unique_ptr<SourceTemplate> unit;
    Diagnostic diagnostic;
    ASSERT_TRUE(
        SourceTemplate::Parse(source, "owned-index.jinja", &unit, &diagnostic));
    EXPECT_TRUE(unit->analysis_macros().empty());
    ASSERT_NE(unit->unsupported_macro(), nullptr);
    GeneratedTemplate renderer{"unchanged", "root", {}};
    EXPECT_FALSE(
        hrx::jinja::internal::CompileTemplate(*unit, &renderer, &diagnostic));
    EXPECT_EQ(renderer.source, "unchanged");
    EXPECT_EQ(diagnostic.message, "macros require unique module-level names");
  }
}

TEST(JinjaSourceTemplateTest, ParseFailureKeepsOwnerAndLocatesFreshDiagnostic) {
  using hrx::jinja::SourceTemplate;
  std::unique_ptr<SourceTemplate> unit;
  Diagnostic diagnostic;
  ASSERT_TRUE(SourceTemplate::Parse("kept", "kept.jinja", &unit, &diagnostic));
  const auto *original = unit.get();
  diagnostic = {"stale message", "stale source", 999, 999, 999};
  EXPECT_FALSE(SourceTemplate::Parse(u8"é\r\n{{ missing(", "malformed.jinja",
                                     &unit, &diagnostic));
  EXPECT_EQ(unit.get(), original);
  EXPECT_EQ(unit->source(), "kept");
  EXPECT_EQ(diagnostic.source_name, "malformed.jinja");
  EXPECT_EQ(diagnostic.offset, 4u);
  EXPECT_EQ(diagnostic.line, 2u);
  EXPECT_EQ(diagnostic.column, 1u);
  EXPECT_NE(diagnostic.message, "stale message");
  EXPECT_FALSE(diagnostic.message.empty());
  EXPECT_FALSE(SourceTemplate::Parse("{{", "null.jinja", nullptr, nullptr));
  ASSERT_TRUE(
      SourceTemplate::Parse("replacement", "next.jinja", &unit, &diagnostic));
  EXPECT_EQ(unit->source(), "replacement");
  EXPECT_TRUE(diagnostic.message.empty());
}

TEST(TemplateSelectorTest, ExecutesMissingFalseNullAndChangedRequestBranch) {
  constexpr std::string_view slice =
      "{% if alternate_fields | default(false) %}{{ [1, 2] }}"
      "{% else %}{{ [0, 0] }}{% endif %}";
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileSelector(slice, &generated, &diagnostic))
      << diagnostic.message;
  for (bool bytecode : {false, true}) {
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    auto prepared = PrepareSelector(generated, bytecode);
    ASSERT_NE(prepared, nullptr);
    ExpectSelection(*prepared, "{}", 0, 0);
    ExpectSelection(*prepared, "{\"alternate_fields\":false}", 0, 0);
    ExpectSelection(*prepared, "{\"alternate_fields\":null}", 0, 0);
    ExpectSelection(*prepared, "{\"alternate_fields\":true}", 1, 2);
    ExpectSelection(*prepared, "{\"alternate_fields\":false}", 0, 0);
  }
}

TEST(TemplateSelectorTest,
     RetainsNamespaceHistoryLoopAndLocalDefaultSemantics) {
  constexpr std::string_view slice =
      "{% set scan = namespace(found=false) %}"
      "{% for message in messages %}"
      "{% if message.role == 'tool' %}{% set scan.found = true %}{% endif %}"
      "{% endfor %}"
      "{% set requested = enabled | default(scan.found) %}"
      "{% if requested %}{{ [3, 1] }}{% else %}{{ [0, 0] }}{% endif %}";
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileSelector(slice, &generated, &diagnostic))
      << diagnostic.message;
  for (bool bytecode : {false, true}) {
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    auto prepared = PrepareSelector(generated, bytecode);
    ASSERT_NE(prepared, nullptr);
    ExpectSelection(*prepared, "{\"messages\":[]}", 0, 0);
    ExpectSelection(*prepared,
                    "{\"messages\":[{\"role\":\"user\"},{\"role\":\"tool\"}]}",
                    3, 1);
    ExpectSelection(*prepared,
                    "{\"messages\":[{\"role\":\"tool\"}],\"enabled\":false}", 0,
                    0);
    ExpectSelection(*prepared, "{\"messages\":[],\"enabled\":true}", 3, 1);
  }
}

TEST(TemplateSelectorTest,
     LinksRendererAndSelectorMacrosWithoutSymbolCollision) {
  constexpr std::string_view render_source =
      "{% macro choose(value) %}{{ value }}{% endmacro %}"
      "{{ choose('prefix-A') }}";
  constexpr std::string_view selector_source =
      "{% macro choose(value) %}{{ value }}{% endmacro %}"
      "{% if choose(option | default('plain')) == 'alternate' %}"
      "{{ [1, 2] }}{% else %}{{ [0, 0] }}{% endif %}";
  constexpr std::string_view adaptation_source =
      "{% macro choose(value) %}{{ value }}{% endmacro %}"
      "{% if choose(option | default('plain')) == 'alternate' %}"
      "{{ [5, 0] }}{% else %}{{ [4, 0] }}{% endif %}";
  constexpr std::string_view recipe_source =
      "{% macro choose(value) %}{{ value }}{% endmacro %}"
      "{{ choose('recipe-B') }}";
  GeneratedTemplate renderer, selector, adaptation, recipe;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      CompileTemplate(render_source, "renderer.jinja", &renderer, &diagnostic))
      << diagnostic.message;
  ASSERT_TRUE(CompileSelector(selector_source, &selector, &diagnostic))
      << diagnostic.message;
  Template adaptation_ast;
  ASSERT_TRUE(ParseTemplate(adaptation_source, &adaptation_ast, &diagnostic));
  const auto workers =
      serve::internal::AdaptationInputs({"m", "mi", "c", "ci"});
  ASSERT_TRUE(CompileTemplateSelector(
      adaptation_source, "adaptation.jinja", adaptation_ast, &adaptation,
      &diagnostic, TemplateSelectorKind::Adaptation, &workers))
      << diagnostic.message;
  Template recipe_ast;
  ASSERT_TRUE(ParseTemplate(recipe_source, &recipe_ast, &diagnostic));
  ASSERT_TRUE(CompileTemplateRenderer(recipe_source, "recipe.jinja", recipe_ast,
                                      &recipe, &diagnostic))
      << diagnostic.message;
  GeneratedTemplate combined;
  ASSERT_TRUE(
      CombineGeneratedTemplates({renderer, selector, adaptation, recipe},
                                selector.entrypoint, &combined, &diagnostic))
      << diagnostic.message;
  combined.entrypoint = "test.renderer_and_selector";
  if (combined.source.find("func.decl @text.equal(") == std::string::npos)
    combined.source +=
        "func.decl @text.equal(%a: buffer, %b: buffer) -> (i1)\n";
  combined.source += R"(
func.def public @test.renderer_and_selector(%environment: buffer) -> (i64, i64) {
  %rendered = func.call @jinja.evaluate(%environment) : (buffer) -> (buffer)
  %size = buffer.length %rendered
  %expected = index.constant 8 : offset
  %valid = index.cmp eq, %size, %expected : offset
  %flag = scalar.extui %valid : i1 to i32
  %diagnostic = buffer.constant utf8("renderer and selector symbol collision") : buffer
  func.call @require(%flag, %diagnostic) : (i32, buffer)
  %recipe = func.call @jinja.render_format_recipe(%environment) : (buffer) -> (buffer)
  %expected_recipe = buffer.constant utf8("recipe-B") : buffer
  %recipe_matches = func.call @text.equal(%recipe, %expected_recipe) : (buffer, buffer) -> (i1)
  %recipe_flag = scalar.extui %recipe_matches : i1 to i32
  func.call @require(%recipe_flag, %diagnostic) : (i32, buffer)
  %id, %mode = func.call @jinja.select_format(%environment) : (buffer) -> (i64, i64)
  %empty = buffer.constant utf8("{}") : buffer
  %ordinal = scalar.constant 0 : i64
  %absent = scalar.constant false : i1
  %adaptation, %unused = func.call @jinja.select_adaptation(%environment, %empty, %ordinal, %empty, %ordinal, %absent) : (buffer, buffer, i64, buffer, i64, i1) -> (i64, i64)
  %total = scalar.addi %id, %adaptation : i64
  func.return %total, %mode : i64, i64
}
)";
  for (bool bytecode : {false, true}) {
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    auto prepared = PrepareSelector(combined, bytecode);
    ASSERT_NE(prepared, nullptr);
    ExpectSelection(*prepared, "{}", 4, 0);
    ExpectSelection(*prepared, "{\"option\":\"alternate\"}", 6, 2);
  }
}

TEST(TemplateSelectorTest, RecipeRendererPreservesExactSourceFilterKeywords) {
  constexpr std::string_view source =
      "{% macro render(value) %}{{ value | tojson(indent=4) }}{% endmacro %}"
      "{{ render(arguments) }}";
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic));
  GeneratedTemplate recipe;
  ASSERT_TRUE(CompileTemplateRenderer(source, "recipe-keywords.jinja", ast,
                                      &recipe, &diagnostic))
      << diagnostic.message;
  for (bool bytecode : {false, true}) {
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    auto prepared = PrepareSelector(recipe, bytecode);
    ASSERT_NE(prepared, nullptr);
    std::string result, error;
    ASSERT_TRUE(
        prepared->Render("{\"arguments\":{\"count\":3}}", &result, &error))
        << error;
    EXPECT_EQ(result, "{\n    \"count\": 3\n}");
    ASSERT_TRUE(prepared->Render("{\"arguments\":{\"name\":\"next\"}}", &result,
                                 &error))
        << error;
    EXPECT_EQ(result, "{\n    \"name\": \"next\"\n}");
  }
}

TEST(TemplateSelectorTest, FailurePreservesOutputsAndNextInvocationWorks) {
  constexpr std::string_view slice =
      "{% if invalid %}{{ raise_exception('unsupported active format') }}"
      "{% else %}{{ [4, 1] }}{% endif %}";
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileSelector(slice, &generated, &diagnostic))
      << diagnostic.message;
  for (bool bytecode : {false, true}) {
    auto prepared = PrepareSelector(generated, bytecode);
    ASSERT_NE(prepared, nullptr);
    int64_t id = 9, mode = 8;
    std::string error;
    EXPECT_FALSE(
        prepared->SelectFormat("{\"invalid\":true}", &id, &mode, &error));
    EXPECT_EQ(id, 9);
    EXPECT_EQ(mode, 8);
    EXPECT_NE(error.find("unsupported active format"), std::string::npos);
    ExpectSelection(*prepared, "{\"invalid\":false}", 4, 1);
  }
}

TEST(TemplateSelectorTest, RejectsAmbiguousResultShapeBeforeProducingSource) {
  const std::vector<std::string_view> invalid = {
      "{% if option %}{{ [1, 0] }}{% endif %}",
      "{{ [0, 0] }}{{ [1, 0] }}",
      "{{ [0, 3] }}",
      "{{ [option, 0] }}",
      "literal{{ [0, 0] }}",
      "{% for item in items %}{{ [0, 0] }}{% endfor %}",
  };
  for (const auto source : invalid) {
    SCOPED_TRACE(source);
    GeneratedTemplate generated{"preserved", "preserved", {"preserved"}};
    Diagnostic diagnostic;
    EXPECT_FALSE(CompileSelector(source, &generated, &diagnostic));
    EXPECT_EQ(generated.source, "preserved");
    EXPECT_EQ(generated.entrypoint, "preserved");
    EXPECT_EQ(generated.helper_requirements,
              std::vector<std::string>{"preserved"});
    EXPECT_FALSE(diagnostic.message.empty());
    EXPECT_EQ(diagnostic.source_name, "selector-case.jinja");
    EXPECT_GE(diagnostic.line, 1u);
    EXPECT_GE(diagnostic.column, 1u);
  }
}

std::string DecisionTree(const std::array<std::string, 3> &predicates,
                         size_t feature = 0, size_t bits = 0) {
  if (feature == predicates.size()) {
    const std::array<int64_t, 8> selections{0, 1, 2, 2, 4, 5, 6, 6};
    return "{{ [" + std::to_string(selections[bits]) + ", 0] }}";
  }
  return "{% if " + predicates[feature] + " %}" +
         DecisionTree(predicates, feature + 1, bits | (size_t{1} << feature)) +
         "{% else %}" + DecisionTree(predicates, feature + 1, bits) +
         "{% endif %}";
}

TEST(TemplateSelectorTest, GenericDecisionTableMatchesItsPredicateWidth) {
  Diagnostic diagnostic;
  Template parsed;
  ASSERT_TRUE(ParseTemplate("{{ flag }}", &parsed, &diagnostic));
  DecisionProgram program{{}, {parsed.body[0].expression}, {7, 9}};
  GeneratedTemplate product;
  ASSERT_TRUE(internal::CompileTemplateDecisionTable(
      "{{ flag }}", "generic-table.jinja", program, "test.select_flags",
      "test.flags.", {}, &product, &diagnostic))
      << diagnostic.message;
  EXPECT_NE(product.source.find("view<2xi64>"), std::string::npos);
  for (bool bytecode : {false, true}) {
    auto prepared = PrepareSelector(product, bytecode);
    ASSERT_NE(prepared, nullptr);
    ExpectSelection(*prepared, R"({"flag":false})", 7, 0);
    ExpectSelection(*prepared, R"({"flag":true})", 9, 0);
  }
}

TEST(TemplateSelectorTest,
     CompactAdaptationMatchesMasksWorkersAndPreludeErrors) {
  const auto workers =
      serve::internal::AdaptationInputs({"m", "mi", "c", "ci"});
  for (const auto &predicates : std::vector<std::array<std::string, 3>>{
           {"m.a", "c is defined and c.b", "m.d"},
           {"m.a and m.a", "c is defined and c.b and c.b", "m.d"},
           {"false", "true", "false"},
           {"c is defined", "c is defined and c.arguments + 1 > 0", "false"}}) {
    const std::string prelude =
        "{% if reject | default(false) %}"
        "{{ raise_exception('required prelude') }}{% endif %}";
    const auto reference_source = prelude + DecisionTree(predicates);
    DecisionProgram program;
    program.selections = {0, 1, 2, 2, 4, 5, 6, 6};
    Diagnostic diagnostic;
    ASSERT_TRUE(ParseTemplate(prelude, &program.prelude, &diagnostic));
    for (size_t i = 0; i < predicates.size(); ++i) {
      Template parsed;
      ASSERT_TRUE(
          ParseTemplate("{{ " + predicates[i] + " }}", &parsed, &diagnostic));
      program.predicates.push_back(parsed.body.front().expression);
    }
    Template reference_ast;
    ASSERT_TRUE(ParseTemplate(reference_source, &reference_ast, &diagnostic));
    GeneratedTemplate compact, reference;
    ASSERT_TRUE(internal::CompileTemplateDecisionTable(
        reference_source, "compact.jinja", program, "jinja.select_adaptation",
        "jinja.adaptation.", workers, &compact, &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(CompileTemplateSelector(
        reference_source, "reference.jinja", reference_ast, &reference,
        &diagnostic, TemplateSelectorKind::Adaptation, &workers))
        << diagnostic.message;
    EXPECT_EQ(compact.native_input_bindings,
              (std::vector<std::string>{"m", "mi", "c", "ci"}));
    EXPECT_NE(compact.source.find("view<8xi64>"), std::string::npos);
    for (bool bytecode : {false, true}) {
      auto old = PrepareSelector(reference, bytecode);
      auto current = PrepareSelector(compact, bytecode);
      ASSERT_NE(old, nullptr);
      ASSERT_NE(current, nullptr);
      for (int flags = 0; flags < 8; ++flags) {
        for (bool has_call : {false, true}) {
          const std::string message =
              std::string("{\"a\":") + (flags & 1 ? "true" : "false") +
              ",\"d\":" + (flags & 4 ? "true" : "false") + "}";
          const std::string call = std::string("{\"b\":") +
                                   (flags & 2 ? "true" : "false") +
                                   ",\"arguments\":1}";
          // Request kwargs cannot spoof direct original-history operands.
          for (const char *environment :
               {"{}",
                R"({"m":{"a":true,"d":true},"mi":999,"c":{"b":true},"ci":888})",
                R"({"reject":true})"}) {
            int64_t before = -17, before_mode = -19, after = -17,
                    after_mode = -19;
            std::string before_error, after_error;
            const bool old_ok = old->SelectAdaptation(
                environment, message, 3, call, 2, has_call, &before,
                &before_mode, &before_error);
            const bool new_ok = current->SelectAdaptation(
                environment, message, 3, call, 2, has_call, &after, &after_mode,
                &after_error);
            EXPECT_EQ(new_ok, old_ok) << after_error;
            EXPECT_EQ(after, before);
            EXPECT_EQ(after_mode, before_mode);
            if (!old_ok) {
              EXPECT_EQ(after, -17);
              EXPECT_EQ(after_mode, -19);
              EXPECT_NE(before_error.find("required prelude"),
                        std::string::npos);
              EXPECT_NE(after_error.find("required prelude"),
                        std::string::npos);
            }
          }
        }
      }
    }
  }
}

TEST(TemplateSelectorTest, CompactAdaptationReusesPriorCompoundRoot) {
  const std::array<std::string, 3> predicates{"m.a and m.b", "m.a and m.b",
                                              "false"};
  const auto source = DecisionTree(predicates);
  DecisionProgram program;
  program.selections = {0, 1, 2, 2, 4, 5, 6, 6};
  Diagnostic diagnostic;
  for (size_t i = 0; i < predicates.size(); ++i) {
    Template parsed;
    ASSERT_TRUE(
        ParseTemplate("{{ " + predicates[i] + " }}", &parsed, &diagnostic));
    program.predicates.push_back(parsed.body.front().expression);
  }
  const auto workers =
      serve::internal::AdaptationInputs({"m", "mi", "c", "ci"});
  GeneratedTemplate generated;
  ASSERT_TRUE(internal::CompileTemplateDecisionTable(
      source, "prior-compound.jinja", program, "jinja.select_adaptation",
      "jinja.adaptation.", workers, &generated, &diagnostic))
      << diagnostic.message;
  // The second independently parsed compound root must reuse the first
  // dominating result, rather than re-read either of its two leaves.
  const std::string call = "func.call @jinja.truth(";
  size_t count = 0, offset = 0;
  while ((offset = generated.source.find(call, offset)) != std::string::npos) {
    ++count;
    offset += call.size();
  }
  EXPECT_EQ(count, 2);
  for (bool bytecode : {false, true}) {
    auto prepared = PrepareSelector(generated, bytecode);
    ASSERT_NE(prepared, nullptr);
    for (const auto &[message, expected] :
         std::vector<std::pair<std::string, int64_t>>{
             {R"({"a":true,"b":true})", 2},
             {R"({"a":true,"b":false})", 0},
             {R"({"a":false})", 0}}) {
      int64_t selection = -1, mode = -1;
      std::string error;
      ASSERT_TRUE(prepared->SelectAdaptation("{}", message, 0, "{}", 0, false,
                                             &selection, &mode, &error))
          << error;
      EXPECT_EQ(selection, expected);
      EXPECT_EQ(mode, 0);
    }
  }
}

TEST(TemplateSelectorTest, AdaptationCannotReturnParserStartupState) {
  constexpr std::string_view source = "{{ [1, 2] }}";
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic));
  GeneratedTemplate generated{"kept", "kept", {}};
  const auto workers =
      serve::internal::AdaptationInputs({"m", "mi", "c", "ci"});
  EXPECT_FALSE(CompileTemplateSelector(
      source, "adaptation.jinja", ast, &generated, &diagnostic,
      TemplateSelectorKind::Adaptation, &workers));
  EXPECT_EQ(generated.source, "kept");
  EXPECT_NE(diagnostic.message.find("adaptation"), std::string::npos);
}

TEST(TemplateSelectorTest,
     CompositionRejectsConflictingDeclarationsTransactionally) {
  const GeneratedTemplate first{
      "func.decl @shared(%value: buffer) -> (buffer)\n", "first", {"one"}};
  const GeneratedTemplate second{
      "func.decl @shared(%value: buffer) -> (i64)\n", "second", {"two"}};
  GeneratedTemplate result{"preserved", "preserved", {"preserved"}};
  Diagnostic diagnostic;
  EXPECT_FALSE(CombineGeneratedTemplates({first, second}, "first", &result,
                                         &diagnostic));
  EXPECT_EQ(result.source, "preserved");
  EXPECT_EQ(result.entrypoint, "preserved");
  EXPECT_EQ(result.helper_requirements, std::vector<std::string>{"preserved"});
  EXPECT_NE(diagnostic.message.find("@shared"), std::string::npos);
}

TEST(TemplateSelectorTest, DiscoversActualExternalReadsUsingCompilerScopes) {
  const auto names = [](std::string_view source) {
    GeneratedTemplate generated;
    Diagnostic diagnostic;
    EXPECT_TRUE(
        CompileTemplate(source, "bindings.jinja", &generated, &diagnostic))
        << diagnostic.message;
    return generated.external_bindings;
  };
  const auto has = [](const auto &values, const char *name) {
    return std::find(values.begin(), values.end(), name) != values.end();
  };
  EXPECT_TRUE(has(names("{{ bos_token | default('') }}"), "bos_token"));
  EXPECT_FALSE(
      has(names("{% set bos_token = 'local' %}{{ bos_token }}"), "bos_token"));
  EXPECT_FALSE(has(names("{% macro show(bos_token) %}{{ bos_token }}"
                         "{% endmacro %}{{ show('local') }}"),
                   "bos_token"));
  EXPECT_TRUE(has(names("{% macro show() %}{{ eos_token }}{% endmacro %}"
                        "{{ show() }}"),
                  "eos_token"));
  EXPECT_FALSE(has(names("{% macro show() %}{{ eos_token }}{% endmacro %}"
                         "{% set eos_token = 'local' %}{{ show() }}"),
                   "eos_token"));
  EXPECT_FALSE(has(names("{% macro unused() %}{{ eos_token }}{% endmacro %}"
                         "{{ 'ordinary' }}"),
                   "eos_token"));
  EXPECT_FALSE(has(names("{% if flag %}{% set bos_token = 'a' %}"
                         "{% else %}{% set bos_token = 'b' %}{% endif %}"
                         "{{ bos_token }}"),
                   "bos_token"));
  EXPECT_TRUE(has(names("{% if flag %}{% set bos_token = 'a' %}{% endif %}"
                        "{{ bos_token }}"),
                  "bos_token"));

  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate("{{ strftime_now('%d %b %Y') }}",
                              "capability.jinja", &generated, &diagnostic))
      << diagnostic.message;
  EXPECT_EQ(generated.protected_bindings,
            std::vector<std::string>{"__loomify_strftime_now"});
}

TEST(TemplateSelectorTest, SuppliedDateLiteralKeepsProtectedLiveResult) {
  constexpr std::string_view source =
      "{% set date=strftime_now(format='%Y-%m-%d') %}"
      "{% if date == 'first' %}{{ [1,0] }}"
      "{% elif date == 'second' %}{{ [2,0] }}{% else %}{{ [3,0] }}{% endif %}";
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileSelector(source, &generated, &diagnostic))
      << diagnostic.message;
  EXPECT_EQ(generated.protected_bindings,
            std::vector<std::string>{"__loomify_strftime_now"});
  for (bool bytecode : {false, true}) {
    auto prepared = PrepareSelector(generated, bytecode);
    ASSERT_NE(prepared, nullptr);
    ExpectSelection(
        *prepared,
        R"({"__loomify_strftime_now":{"format":"%Y-%m-%d","result":"first"}})",
        1, 0);
    ExpectSelection(
        *prepared,
        R"({"__loomify_strftime_now":{"format":"%Y-%m-%d","result":"second"}})",
        2, 0);
    ExpectSelection(
        *prepared,
        R"({"__loomify_strftime_now":{"format":"%Y-%m-%d","result":""}})", 3,
        0);
  }
}

TEST(TemplateSelectorTest, UnsupportedSuppliedDateCallShapesPreserveProduct) {
  for (const char *source : {
           "{{ strftime_now(format_name) }}",
           "{{ strftime_now(1) }}",
           "{{ strftime_now() }}",
           "{{ strftime_now('%Y', '%m') }}",
           "{{ strftime_now('%Y', format='%m') }}",
           "{{ strftime_now(unexpected='%Y') }}",
           "{% set alias=strftime_now %}{{ alias('%Y') }}",
       }) {
    SCOPED_TRACE(source);
    GeneratedTemplate output{"preserved", "entry", {"helper"}};
    Diagnostic diagnostic;
    EXPECT_FALSE(
        CompileTemplate(source, "date-call-shape.jinja", &output, &diagnostic));
    EXPECT_EQ(output.source, "preserved");
    EXPECT_EQ(output.entrypoint, "entry");
    EXPECT_EQ(output.helper_requirements, std::vector<std::string>{"helper"});
    EXPECT_EQ(diagnostic.source_name, "date-call-shape.jinja");
    EXPECT_FALSE(diagnostic.message.empty());
    EXPECT_GT(diagnostic.offset, 0u);
  }
}

TEST(TemplateSelectorTest, SuppliedDateMacroCapabilityTracksActualCalls) {
  const std::string definition =
      "{% macro stamp() %}{{ strftime_now('%d %B %Y') }}{% endmacro %}";
  for (bool called : {false, true}) {
    GeneratedTemplate output;
    Diagnostic diagnostic;
    ASSERT_TRUE(
        CompileTemplate(definition + (called ? "{{ stamp() }}" : "kept"),
                        "date-macro.jinja", &output, &diagnostic))
        << diagnostic.message;
    EXPECT_EQ(output.protected_bindings,
              called ? std::vector<std::string>{"__loomify_strftime_now"}
                     : std::vector<std::string>{});
  }
}

TEST(TemplateSelectorTest,
     NamespaceConstructorsDoNotDiscoverDeadExternalFallbacks) {
  const auto reads = [](std::string_view source, const char *name) {
    GeneratedTemplate generated;
    Diagnostic diagnostic;
    EXPECT_TRUE(CompileTemplate(source, "namespace-bindings.jinja", &generated,
                                &diagnostic))
        << diagnostic.message;
    return std::find(generated.external_bindings.begin(),
                     generated.external_bindings.end(),
                     name) != generated.external_bindings.end();
  };
  EXPECT_FALSE(reads(
      "{% set bos_token = namespace(value='local') %}"
      "{% for item in items %}{% set bos_token.value = item %}{% endfor %}"
      "{{ bos_token.value }}",
      "bos_token"));
  EXPECT_FALSE(reads(
      "{% macro show(items) %}{% set eos_token = namespace(value='local') %}"
      "{% for item in items %}{% set eos_token.value = item %}{% endfor %}"
      "{{ eos_token.value }}{% endmacro %}{{ show([]) }}",
      "eos_token"));
  EXPECT_FALSE(
      reads("{% set pad_token = namespace(value='local') %}"
            "{% macro show() %}{{ pad_token.value }}{% endmacro %}{{ show() }}",
            "pad_token"));
  // The untaken constructor path can genuinely read a supplied JSON binding.
  // Metadata must retain it rather than hiding every namespace fallback.
  EXPECT_TRUE(reads(
      "{% if flag %}{% set bos_token = namespace(value='local') %}{% endif %}"
      "{{ bos_token.value }}",
      "bos_token"));
}

TEST(JinjaSelectorTest, CaptureEffectsAndFilteredPredicatesRemainComputations) {
  const std::string source =
      "{% set ns=namespace(n=0) %}"
      "{% set unused %}{% set ns.n=ns.n+1 %}discarded{% endset %}"
      "{% set text %}{% for value in values if value == selected %}"
      "{{ value }}{% endfor %}{% endset %}"
      "{% if text == 'chosen' and ns.n == 1 %}{{ [7,0] }}"
      "{% else %}{{ [2,0] }}{% endif %}";
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileSelector(source, &generated, &diagnostic))
      << diagnostic.message;
  for (bool bytecode : {false, true}) {
    auto prepared = PrepareSelector(generated, bytecode);
    ASSERT_NE(prepared, nullptr);
    ExpectSelection(*prepared,
                    R"({"values":["ignored","chosen"],"selected":"chosen"})", 7,
                    0);
    ExpectSelection(*prepared, R"({"values":[],"selected":"chosen"})", 2, 0);
  }
}

TEST(JinjaSourceTemplateTest, PredicateNamesAndCallsAreIndexed) {
  std::unique_ptr<SourceTemplate> unit;
  Diagnostic diagnostic;
  ASSERT_TRUE(SourceTemplate::Parse(
      "{% macro allow(v) %}{{ v }}{% endmacro %}"
      "{% set captured %}{% for item in values if allow(filter_only) %}"
      "{{ item }}{% endfor %}{% endset %}",
      "predicate-index.jinja", &unit, &diagnostic))
      << diagnostic.message;
  EXPECT_TRUE(unit->source_names().count("filter_only"));
  ASSERT_EQ(unit->analysis_macro_calls().size(), 1u);
  const auto &loop = unit->ast().body[1].body[0];
  ASSERT_TRUE(loop.predicate);
  EXPECT_EQ(unit->analysis_macro_calls()[0], &*loop.predicate);
}

TEST(TemplateSelectorTest, BufferedListOutputKeepsRendererCapabilityBoundary) {
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileSelector("{% set s %}{{ [1,0] }}{% endset %}{{ [0,0] }}",
                              &generated, &diagnostic))
      << diagnostic.message;
  for (bool bytecode : {false, true}) {
    auto prepared = PrepareSelector(generated, bytecode);
    ASSERT_NE(prepared, nullptr);
    int64_t id = -1, mode = -1;
    std::string error;
    EXPECT_FALSE(prepared->SelectFormat("{}", &id, &mode, &error));
    EXPECT_NE(error.find("invalid template value or operation"),
              std::string::npos)
        << error;
  }
}

} // namespace
} // namespace hrx::text::analysis::testing
