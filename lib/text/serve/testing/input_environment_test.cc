// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/parser.h"
#include "lib/text/analysis/selector.h"
#include "lib/jinja/native/template_runner.h"
#include "lib/text/analysis/format_analysis.h"
#include "lib/text/serve/request_emitter.h"
#include "lib/text/serve/native_bindings.h"
#include "lib/text/serve/template_analysis.h"
#include "iree/base/internal/json.h"
#include "gtest/gtest.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hrx::text::serve::testing {
using namespace hrx::jinja;
using namespace hrx::text::analysis;
using namespace hrx::text::serve;
namespace {

std::string Hex(std::string_view value) {
  constexpr char digits[] = "0123456789abcdef";
  std::string result;
  for (unsigned char c : value) {
    result += digits[c >> 4];
    result += digits[c & 15];
  }
  return result;
}

std::optional<std::string> Field(std::string_view object, const char *key) {
  iree_string_view_t value{};
  auto status = iree_json_try_lookup_object_value(
      iree_make_string_view(object.data(), object.size()),
      iree_make_cstring_view(key), &value);
  const bool ok = iree_status_is_ok(status);
  EXPECT_TRUE(ok) << key;
  iree_status_ignore(status);
  if (!ok || !value.data)
    return std::nullopt;
  return std::string(value.data, value.size);
}

std::vector<std::string> Elements(std::string_view array) {
  std::vector<std::string> result;
  const auto append = [](void *user, iree_host_size_t, iree_json_value_type_t,
                         iree_string_view_t value) {
    static_cast<std::vector<std::string> *>(user)->emplace_back(value.data,
                                                                value.size);
    return iree_ok_status();
  };
  auto status = iree_json_enumerate_array_typed(
      iree_make_string_view(array.data(), array.size()), append, &result);
  EXPECT_TRUE(iree_status_is_ok(status));
  iree_status_ignore(status);
  return result;
}

std::optional<std::string> Arguments(std::string_view call) {
  const auto function = Field(call, "function");
  EXPECT_TRUE(function);
  return function ? Field(*function, "arguments") : std::nullopt;
}

std::string Required(const char *name) {
  const char *value = std::getenv(name);
  EXPECT_TRUE(value && *value) << name;
  return value ? value : "";
}

GeneratedTemplate Program(int operation, bool project, bool has_tools,
                          std::string_view globals,
                          std::string_view protected_names) {
  GeneratedTemplate result;
  result.entrypoint = "test.request_environment";
  result.helper_requirements = {"lib/text/common/strings.loom",
                                "lib/text/common/json.loom",
                                "lib/text/generated_input/environment.loom",
                                "lib/text/generated_input/request.loom"};
  result.source = "global.rodata.def @test.globals = bytes(\"" + Hex(globals) +
                  "\")\n" + "global.rodata.def @test.names = bytes(\"" +
                  Hex(protected_names) + "\")\n" +
                  R"(
func.decl @text.request_base_environment(%request: buffer, %globals: buffer, %names: buffer, %operation: i32) -> (buffer)
func.decl @text.request_apply_adaptation(%base: buffer, %messages: buffer, %tools: buffer, %present: i1) -> (buffer)
func.decl @text.join8(%a: buffer, %b: buffer, %c: buffer, %d: buffer, %e: buffer, %f: buffer, %g: buffer, %h: buffer) -> (buffer)
func.def public @test.request_environment(%request: buffer) -> (buffer) {
  %globals = global.load @test.globals : buffer
  %names = global.load @test.names : buffer
  %operation = scalar.constant )" +
                  std::to_string(operation) + R"( : i32
  %base = func.call @text.request_base_environment(%request, %globals, %names, %operation) : (buffer, buffer, buffer, i32) -> (buffer)
)";
  if (project) {
    result.source +=
        "  %messages = buffer.constant utf8(\"[{\\\"role\\\":\\\"assistant\\\",\\\"content\\\":null}]\") : buffer\n"
        "  %tools = buffer.constant utf8(\"null\") : buffer\n"
        "  %present = scalar.constant " +
        std::string(has_tools ? "true" : "false") + R"( : i1
  %projected = func.call @text.request_apply_adaptation(%base, %messages, %tools, %present) : (buffer, buffer, buffer, i1) -> (buffer)
  %prefix = buffer.constant utf8("{\"base\":") : buffer
  %middle = buffer.constant utf8(",\"projected\":") : buffer
  %close = buffer.constant utf8("}") : buffer
  %empty = buffer.constant utf8("") : buffer
  %result = func.call @text.join8(%prefix, %base, %middle, %projected, %close, %empty, %empty, %empty) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)
  func.return %result : buffer
}
)";
  } else {
    result.source += "  func.return %base : buffer\n}\n";
  }
  return result;
}

class InputEnvironmentTest : public ::testing::Test {
protected:
  bool bytecode_ = false;
  void
  Prepare(int operation = 0, bool project = false, bool has_tools = false,
          std::string_view globals =
              R"({"bos_token":"","compiler_global":"immutable"})",
          std::string_view protected_names = R"(["compiler_capability"])") {
    const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                       Required("TEST_WORKSPACE"))
                          .string();
    std::string error;
    ASSERT_TRUE(PreparedTemplate::Prepare(
        Program(operation, project, has_tools, globals, protected_names), root,
        Required("TEST_TMPDIR"), bytecode_, &prepared_, &error))
        << error;
  }

  std::string Render(std::string_view request) {
    std::string result, error;
    EXPECT_NE(prepared_, nullptr);
    if (prepared_)
      EXPECT_TRUE(prepared_->Render(request, &result, &error)) << error;
    return result;
  }

  void PrepareAdapters(const TextFormatAnalysis &analysis,
                       const GeneratedTemplate &selector,
                       const TextFormatBindings &globals,
                       const std::vector<std::string> &protected_names,
                       bool raw_base = false, int operation = 0) {
    GeneratedTemplate generated;
    Diagnostic diagnostic;
    ASSERT_TRUE(EmitRequestAdapters("adapter-fixture.jinja", analysis, selector,
                                    globals, protected_names, &generated,
                                    &diagnostic))
        << diagnostic.message;
    generated.entrypoint = "test.request_adapters";
    generated.source += R"(
func.decl @text.request_base_environment(%request: buffer, %globals: buffer, %names: buffer, %operation: i32) -> (buffer)
func.decl @text.request_apply_adaptation(%base: buffer, %messages: buffer, %tools: buffer, %present: i1) -> (buffer)
func.decl @text.request_environment(%request: buffer, %operation: i32) -> (buffer)
func.decl @text.adapt_messages(%base: buffer) -> (buffer)
func.decl @text.adapt_tools(%base: buffer) -> (buffer, i1)
)";
    generated.source += "func.def public @test.request_adapters(" +
                        std::string(raw_base ? "%base" : "%request") +
                        ": buffer) -> (buffer) {\n";
    if (!raw_base) {
      generated.source += "  %operation = scalar.constant " +
                          std::to_string(operation) + R"( : i32
  %result = func.call @text.request_environment(%request, %operation) : (buffer, i32) -> (buffer)
  func.return %result : buffer
}
)";
    } else {
      generated.source += R"(
  %messages = func.call @text.adapt_messages(%base) : (buffer) -> (buffer)
  %tools, %present = func.call @text.adapt_tools(%base) : (buffer) -> (buffer, i1)
  %result = func.call @text.request_apply_adaptation(%base, %messages, %tools, %present) : (buffer, buffer, buffer, i1) -> (buffer)
  func.return %result : buffer
}
)";
    }
    const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                       Required("TEST_WORKSPACE"))
                          .string();
    std::string error;
    ASSERT_TRUE(PreparedTemplate::Prepare(generated, root,
                                          Required("TEST_TMPDIR"), bytecode_,
                                          &prepared_, &error))
        << error;
  }

  void PrepareDirect(std::string_view source, TextFormatAnalysis analysis) {
    Diagnostic diagnostic;
    ASSERT_TRUE(ParseTemplate(source, &analysis.adaptation_selector_template,
                              &diagnostic));
    GeneratedTemplate selector;
    ASSERT_TRUE(CompileAdaptationSelector(source, "direct-worker.jinja",
                                          analysis, &selector, &diagnostic))
        << diagnostic.message;
    const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                       Required("TEST_WORKSPACE"))
                          .string();
    std::string error;
    ASSERT_TRUE(PreparedTemplate::Prepare(
        selector, root, Required("TEST_TMPDIR"), bytecode_, &prepared_, &error))
        << error;
  }

  std::unique_ptr<PreparedTemplate> prepared_;
};

TEST_F(InputEnvironmentTest,
       CopiesOrdinaryKwargsAndPreservesExplicitPrecedence) {
  Prepare();
  const auto result = Render(
      R"({"messages":[{"role":"custom","content":"input","extra":9}],"new_style":"top","enable_thinking":false,"precision":1.2500e+02,"model_options":{"new_style":"compact","enable_thinking":true,"extra_kwarg":null}})");
  EXPECT_EQ(Field(result, "new_style"), "compact");
  EXPECT_EQ(Field(result, "enable_thinking"), "false");
  EXPECT_EQ(Field(result, "extra_kwarg"), "null");
  EXPECT_EQ(Field(result, "precision"), "1.2500e+02");
  EXPECT_EQ(
      Field(result, "model_options"),
      R"({"new_style":"compact","enable_thinking":true,"extra_kwarg":null})");
  EXPECT_EQ(Field(result, "messages"),
            R"([{"role":"custom","content":"input","extra":9}])");
  EXPECT_EQ(Field(result, "bos_token"), "");
  EXPECT_EQ(Field(result, "compiler_global"), "immutable");
  EXPECT_EQ(Field(result, "add_generation_prompt"), "true");
}

TEST_F(InputEnvironmentTest, RetainsFirstKeyOrderAndFoldsDecodedDuplicates) {
  Prepare(0, false, false, R"({"g":1,"g":2})", "[]");
  const auto result = Render(
      R"({"messages":[],"x":1,"\u0078":2,"enable_thinking":false,"model_options":{"x":3,"z":4,"enable_thinking":true},"tools":null})");
  EXPECT_EQ(
      result,
      R"({"add_generation_prompt":true,"x":3,"enable_thinking":false,"model_options":{"x":3,"z":4,"enable_thinking":true},"z":4,"messages":[],"tools":null,"g":2})");
  RecordProperty("ordered_result", result);
}

TEST_F(InputEnvironmentTest, GlobalsAndCompletionRetainTheirFinalPrecedence) {
  for (int operation : {0, 1}) {
    Prepare(
        operation, false, false,
        R"({"messages":null,"tools":false,"add_generation_prompt":"global","g":1,"g":2})",
        "[]");
    const auto result =
        Render(R"({"messages":[],"tools":[],"ordinary":-0.00e+09})");
    const std::string flag = operation ? "false" : "\"global\"";
    EXPECT_EQ(
        result,
        "{\"add_generation_prompt\":" + flag +
            R"(,"ordinary":-0.00e+09,"messages":null,"tools":false,"g":2})");
    RecordProperty(operation ? "completed_result" : "live_result", result);
  }
}

TEST_F(InputEnvironmentTest, SpecialFieldsKeepLastLookupAndMergeOrder) {
  Prepare(0, false, false, "{}", "[]");
  EXPECT_EQ(
      Render(
          R"({"messages":null,"messages":[{"role":"user","content":"last"}],"model_options":{"x":"old"},"model_options":{"x":"new","enable_thinking":true,"add_generation_prompt":true},"enable_thinking":true,"enable_thinking":false,"add_generation_prompt":true,"add_generation_prompt":false,"tools":[1],"tools":null})"),
      R"({"add_generation_prompt":true,"model_options":{"x":"new","enable_thinking":true,"add_generation_prompt":true},"enable_thinking":false,"x":"new","messages":[{"role":"user","content":"last"}],"tools":null})");
}

TEST_F(InputEnvironmentTest, OverwrittenBindingsStillFailInOriginalOrder) {
  Prepare(0, false, false, "{}", R"(["first","second"])");
  const std::vector<std::pair<std::string_view, std::string_view>> cases = {
      {R"({"messages":[],"first":0,"first":1,"second":2,"model_options":{"first":3}})",
       "request binding cannot override: first"},
      {R"({"messages":[],"model_options":{"first":0,"first":1,"second":2}})",
       "request binding cannot override: first"},
      {R"({"messages":[],"model_options":{"second":0},"first":1})",
       "request binding cannot override: first"},
      {R"({"messages":{},"first":0})",
       "invalid source-driven request bindings"},
      {R"({"messages":[],"first":0,"model_options":null})",
       "invalid source-driven request bindings"},
  };
  for (const auto &[request, expected] : cases) {
    std::string output = "preserved", error;
    EXPECT_FALSE(prepared_->Render(request, &output, &error));
    EXPECT_EQ(output, "preserved");
    EXPECT_NE(error.find(expected), std::string::npos) << error;
    if (expected == "invalid source-driven request bindings")
      EXPECT_EQ(error.find("request binding cannot override:"),
                std::string::npos);
  }
  EXPECT_EQ(Render(R"({"messages":[],"ordinary":7})"),
            R"({"add_generation_prompt":true,"ordinary":7,"messages":[]})");
}

TEST_F(InputEnvironmentTest, DistinguishesMissingNullFalseAndEmptyTools) {
  Prepare();
  auto result = Render(R"({"messages":[]})");
  EXPECT_FALSE(Field(result, "enable_thinking"));
  EXPECT_FALSE(Field(result, "tools"));
  result = Render(R"({"messages":[],"tools":null,"enable_thinking":null})");
  EXPECT_EQ(Field(result, "tools"), "null");
  EXPECT_EQ(Field(result, "enable_thinking"), "null");
  result = Render(R"({"messages":[],"tools":[],"enable_thinking":false})");
  EXPECT_EQ(Field(result, "tools"), "[]");
  EXPECT_EQ(Field(result, "enable_thinking"), "false");
  result = Render(R"({"messages":[],"enable_thinking":"source-defined"})");
  EXPECT_EQ(Field(result, "enable_thinking"), "source-defined");
}

TEST_F(InputEnvironmentTest,
       CompletionOwnsGenerationFlagWithoutInventingDefaults) {
  Prepare(1);
  const auto result = Render(
      R"({"messages":[{"role":"assistant","content":null}],"add_generation_prompt":true,"model_options":{"add_generation_prompt":true}})");
  EXPECT_EQ(Field(result, "add_generation_prompt"), "false");
  EXPECT_EQ(Field(result, "model_options"),
            R"({"add_generation_prompt":true})");
  EXPECT_FALSE(Field(result, "enable_thinking"));
  EXPECT_FALSE(Field(result, "reasoning_effort"));
  Prepare();
  EXPECT_EQ(
      Field(
          Render(
              R"({"messages":[],"model_options":{"add_generation_prompt":false}})"),
          "add_generation_prompt"),
      "false");
}

TEST_F(InputEnvironmentTest, ProtectsActualBindingsWithoutAnOptionWhitelist) {
  Prepare();
  const auto ordinary = Render(
      R"({"messages":[],"model":"ordinary","format":"custom","namespace":"ordinary","eos_token":"unused","model_options":{"other_control":{"nested":true}}})");
  EXPECT_EQ(Field(ordinary, "model"), "ordinary");
  EXPECT_EQ(Field(ordinary, "namespace"), "ordinary");
  EXPECT_EQ(Field(ordinary, "format"), "custom");
  EXPECT_EQ(Field(ordinary, "eos_token"), "unused");
  EXPECT_EQ(Field(ordinary, "other_control"), R"({"nested":true})");
  const std::vector<std::pair<std::string_view, std::string_view>> rejected = {
      {R"({"messages":[],"bos_token":"override"})", "bos_token"},
      {R"({"messages":[],"compiler_capability":{}})", "compiler_capability"},
      {R"({"messages":[],"model_options":{"messages":[]}})", "messages"},
      {R"({"messages":[],"model_options":{"tools":[]}})", "tools"},
      {R"({"messages":[],"model_options":{"model_options":{}}})",
       "model_options"},
      {R"({"messages":[],"model_options":{"compiler_global":"override"}})",
       "compiler_global"},
      {R"({"messages":[],"model_options":{"compiler_capability":false}})",
       "compiler_capability"},
  };
  for (const auto &[request, key] : rejected) {
    SCOPED_TRACE(request);
    std::string output = "preserved", error;
    EXPECT_FALSE(prepared_->Render(request, &output, &error));
    EXPECT_EQ(output, "preserved");
    EXPECT_NE(
        error.find("request binding cannot override: " + std::string(key)),
        std::string::npos)
        << error;
  }
  EXPECT_EQ(
      Field(Render(R"({"messages":[],"ordinary":"after errors"})"), "ordinary"),
      "after errors");
}

TEST_F(InputEnvironmentTest, AppliesActualAdaptationsAfterTheImmutableBase) {
  const std::string request =
      R"({"messages":[{"role":"user","content":"raw"}],"tools":[{"original":true}],"model_options":{"custom":false}})";
  for (bool has_tools : {false, true}) {
    Prepare(0, true, has_tools);
    const auto result = Render(request);
    const auto base = Field(result, "base"),
               projected = Field(result, "projected");
    ASSERT_TRUE(base);
    ASSERT_TRUE(projected);
    EXPECT_EQ(Field(*base, "messages"), R"([{"role":"user","content":"raw"}])");
    EXPECT_EQ(Field(*base, "tools"), R"([{"original":true}])");
    EXPECT_EQ(Field(*projected, "messages"),
              R"([{"role":"assistant","content":null}])");
    if (has_tools)
      EXPECT_EQ(Field(*projected, "tools"), "null");
    else
      EXPECT_FALSE(Field(*projected, "tools"));
    EXPECT_EQ(Field(*projected, "custom"), "false");
    EXPECT_EQ(Field(*projected, "model_options"), R"({"custom":false})");
    EXPECT_EQ(Field(*projected, "compiler_global"), "immutable");
  }
  EXPECT_EQ(
      request,
      R"({"messages":[{"role":"user","content":"raw"}],"tools":[{"original":true}],"model_options":{"custom":false}})");
}

TEST_F(InputEnvironmentTest, AdaptationFoldsKeysAndKeepsRawToolsReplacement) {
  for (const std::string tools :
       {"null", "\"\\u00e9\"", " { \"x\": 1.00 } ", "not-json"}) {
    for (bool present : {false, true}) {
      auto program = Program(0, false, false, "{}", "[]");
      program.source = "global.rodata.def @test.tools = bytes(\"" + Hex(tools) +
                       "\")\n" + R"(
func.decl @text.request_apply_adaptation(%base: buffer, %messages: buffer, %tools: buffer, %present: i1) -> (buffer)
func.def public @test.request_environment(%request: buffer) -> (buffer) {
  %messages = buffer.constant utf8("[]") : buffer
  %tools = global.load @test.tools : buffer
  %present = scalar.constant )" +
                       std::string(present ? "true" : "false") + R"( : i1
  %result = func.call @text.request_apply_adaptation(%request, %messages, %tools, %present) : (buffer, buffer, buffer, i1) -> (buffer)
  func.return %result : buffer
}
)";
      const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                         Required("TEST_WORKSPACE"))
                            .string();
      std::string error;
      ASSERT_TRUE(PreparedTemplate::Prepare(program, root,
                                            Required("TEST_TMPDIR"), bytecode_,
                                            &prepared_, &error))
          << error;
      const auto result = Render(
          R"({"tools":[0],"a":1,"messages":[0],"\u0061":2,"b":"\u00e9"})");
      const auto expected = std::string(R"({"a":2,"b":"é","messages":[])") +
                            (present ? ",\"tools\":" + tools : "") + "}";
      EXPECT_EQ(result, expected);
    }
  }
}

TEST_F(InputEnvironmentTest, RejectsMalformedNativeShapesAndRecovers) {
  Prepare();
  for (auto request : {"{}", "[]", "null", "{\"messages\":{}}",
                       "{\"messages\":[],\"model_options\":null}"}) {
    SCOPED_TRACE(request);
    std::string output = "preserved", error;
    EXPECT_FALSE(prepared_->Render(request, &output, &error));
    EXPECT_EQ(output, "preserved");
  }
  EXPECT_EQ(Field(Render(R"({"messages":[],"value":0})"), "value"), "0");
  Prepare(2);
  std::string output = "preserved", error;
  EXPECT_FALSE(prepared_->Render(R"({"messages":[]})", &output, &error));
  EXPECT_EQ(output, "preserved");
}

TEST_F(InputEnvironmentTest, EmitsAdaptersFromActualAnalyzedSourceAndBindings) {
  constexpr std::string_view source =
      "{{ bos_token | default('') }}{{ eos_token | default('') }}"
      "{% for message in messages %}{% if message.role == 'assistant' %}"
      "{{ '<assistant>' + message.content + '</assistant>' }}"
      "{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  TextFormatBindings globals;
  std::string binding = "quote\" slash\\ line\n café";
  binding.push_back('\0');
  binding += "tail";
  globals.strings["bos_token"] = binding;
  const auto expect_binding = [&](std::string_view environment) {
    const auto encoded = Field(environment, "bos_token");
    ASSERT_TRUE(encoded);
    std::string decoded(encoded->size(), '\0');
    iree_host_size_t length = 0;
    const auto status = iree_json_unescape_string(
        iree_make_string_view(encoded->data(), encoded->size()), decoded.size(),
        decoded.data(), &length);
    const bool ok = iree_status_is_ok(status);
    iree_status_ignore(status);
    ASSERT_TRUE(ok);
    decoded.resize(length);
    EXPECT_EQ(decoded, binding);
  };
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "plain-binding.jinja", globals,
                                &analysis, &diagnostic))
      << diagnostic.message;
  GeneratedTemplate selector;
  ASSERT_TRUE(CompileAdaptationSelector(source, "plain-binding.jinja", analysis,
                                        &selector, &diagnostic))
      << diagnostic.message;
  PrepareAdapters(analysis, selector, globals, {"eos_token"});
  const auto result = Render(
      R"({"messages":[{"role":"assistant","content":null,"extra":"preserved"}],"model_options":{"new_control":false}})");
  expect_binding(result);
  EXPECT_FALSE(Field(result, "eos_token"));
  EXPECT_FALSE(Field(result, "tools"));
  EXPECT_EQ(Field(result, "new_control"), "false");
  const auto messages = Field(result, "messages");
  ASSERT_TRUE(messages);
  const auto rows = Elements(*messages);
  ASSERT_EQ(rows.size(), 1u);
  EXPECT_EQ(Field(rows[0], "content"), "");
  EXPECT_EQ(Field(rows[0], "extra"), "preserved");
  EXPECT_EQ(Field(Render(R"({"messages":[],"tools":null})"), "tools"), "null");
  EXPECT_EQ(Field(Render(R"({"messages":[],"tools":[]})"), "tools"), "[]");
  std::string output = "preserved", error;
  EXPECT_FALSE(prepared_->Render(
      R"({"messages":[],"eos_token":"cannot replace absent optional binding"})",
      &output, &error));
  EXPECT_NE(error.find("request binding cannot override: eos_token"),
            std::string::npos);
  EXPECT_EQ(output, "preserved");
  PrepareAdapters(analysis, selector, globals, {"eos_token"}, false, 1);
  const auto completed = Render(
      R"({"messages":[{"role":"assistant","content":null}],"add_generation_prompt":true,"model_options":{"add_generation_prompt":true}})");
  EXPECT_EQ(Field(completed, "add_generation_prompt"), "false");
  expect_binding(completed);
  EXPECT_FALSE(Field(completed, "eos_token"));
}

TEST_F(InputEnvironmentTest,
       AdapterConsumerUsesOriginalPerMessageAndPerCallViews) {
  // Explicit consumer-contract fixture, not a claim about source inference.
  // Fixed adaptation bits exercise the emitter independently of the analyzer
  // that computes these source-dependent predicates.
  TextFormatAnalysis analysis;
  const auto &message = analysis.adaptation_message_binding;
  const auto &message_index = analysis.adaptation_message_index_binding;
  const auto &call = analysis.adaptation_call_binding;
  const auto &call_index = analysis.adaptation_call_index_binding;
  const std::string selector_source =
      "{% if " + call + " is defined and " + message + ".mapping_enabled and " +
      call + ".function.name == 'decode' and " + message_index +
      " == " + message + ".expected_index and " + call_index + " == " + call +
      ".expected_index and messages[0].content is none %}"
      "{{ [1, 0] }}{% else %}{{ [6, 0] }}{% endif %}";
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(selector_source, &ast, &diagnostic));
  GeneratedTemplate selector;
  analysis.adaptation_selector_template = ast;
  ASSERT_TRUE(CompileAdaptationSelector(selector_source,
                                        "adapter-consumer.jinja", analysis,
                                        &selector, &diagnostic))
      << diagnostic.message;
  PrepareAdapters(analysis, selector, {}, {}, true);
  const std::string request =
      R"({"messages":[)"
      R"({"role":"assistant","content":null,"mapping_enabled":true,"expected_index":0,"tool_calls":[{"id":"first","extra":9,"expected_index":0,"function":{"name":"decode","arguments":"{\"left\":1}"}}]},)"
      R"({"role":"assistant","content":null,"mapping_enabled":true,"expected_index":1,"tool_calls":[{"id":"mapped","expected_index":0,"function":{"name":"decode","arguments":"{\"next\":2}"}},{"id":"raw","expected_index":1,"function":{"name":"raw","arguments":"{\"keep\":3}"}}]},)"
      R"({"role":"custom","content":[{"type":"text","text":"typed"}],"mapping_enabled":false,"expected_index":2,"tool_calls":[{"id":"third","expected_index":0,"function":{"name":"decode","arguments":"{\"unchanged\":4}"}}]},)"
      R"({"role":"assistant","content":null,"mapping_enabled":true,"expected_index":3})"
      R"(],")" +
      call + R"(":{"expected_index":0,"function":{"name":"decode"}},")" +
      call_index + R"(":0})";
  const auto result = Render(request);
  const auto rows_value = Field(result, "messages");
  ASSERT_TRUE(rows_value);
  const auto rows = Elements(*rows_value);
  ASSERT_EQ(rows.size(), 4u);
  EXPECT_EQ(Field(rows[0], "content"), "");
  EXPECT_EQ(Field(rows[1], "content"), "null");
  EXPECT_EQ(Field(rows[2], "content"), R"([{"type":"text","text":"typed"}])");
  EXPECT_EQ(Field(rows[3], "content"), "null");
  const auto calls0_value = Field(rows[0], "tool_calls");
  const auto calls1_value = Field(rows[1], "tool_calls");
  const auto calls2_value = Field(rows[2], "tool_calls");
  ASSERT_TRUE(calls0_value);
  ASSERT_TRUE(calls1_value);
  ASSERT_TRUE(calls2_value);
  const auto calls0 = Elements(*calls0_value);
  const auto calls1 = Elements(*calls1_value);
  const auto calls2 = Elements(*calls2_value);
  ASSERT_EQ(calls0.size(), 1u);
  ASSERT_EQ(calls1.size(), 2u);
  ASSERT_EQ(calls2.size(), 1u);
  EXPECT_EQ(Field(calls0[0], "id"), "first");
  EXPECT_EQ(Field(calls0[0], "extra"), "9");
  EXPECT_EQ(Arguments(calls0[0]), R"({"left":1})");
  EXPECT_EQ(Arguments(calls1[0]), R"({"next":2})");
  EXPECT_EQ(Arguments(calls1[1]), R"({\"keep\":3})");
  EXPECT_EQ(Arguments(calls2[0]), R"({\"unchanged\":4})");
}

TEST_F(InputEnvironmentTest, ConditionalFunctionAliasKeepsArgumentProjection) {
  const std::string source =
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{{ '<A>' }}{{ m.content }}{% if m.tool_calls %}"
      "{% for c in m.tool_calls %}"
      "{% set fn = c.function if c.function is defined else c %}"
      "{{ '<call>{\"name\":' }}{{ fn.name | tojson }}{{ ',\"arguments\":' }}"
      "{% for k,v in fn.arguments.items() %}{% endfor %}"
      "{{ fn.arguments | tojson }}{{ '}</call>' }}"
      "{% endfor %}{% endif %}{{ '</A>' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<A>' }}{% endif %}";
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "function-alias.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  GeneratedTemplate selector;
  ASSERT_TRUE(CompileAdaptationSelector(source, "function-alias.jinja",
                                        analysis, &selector, &diagnostic))
      << diagnostic.message;
  PrepareAdapters(analysis, selector, {}, {});
  auto request = [](std::string_view arguments) {
    return "{\"messages\":[{\"role\":\"assistant\",\"content\":\"\","
           "\"tool_calls\":[{\"type\":\"function\",\"function\":{\"name\":\"f\","
           "\"arguments\":" +
           std::string(arguments) + "}}]}]}";
  };
  auto adapted_arguments = [&](const std::string &environment) {
    const auto messages = Field(environment, "messages");
    if (!messages)
      return std::optional<std::string>{};
    const auto rows = Elements(*messages);
    if (rows.empty())
      return std::optional<std::string>{};
    const auto calls = Field(rows[0], "tool_calls");
    if (!calls)
      return std::optional<std::string>{};
    const auto entries = Elements(*calls);
    if (entries.empty())
      return std::optional<std::string>{};
    return Arguments(entries[0]);
  };
  EXPECT_EQ(adapted_arguments(Render(request(R"("{\"x\":1}")"))), "{\"x\":1}");
  const auto ordinary =
      Render(R"({"messages":[{"role":"user","content":"untouched"}]})");
  EXPECT_EQ(Field(ordinary, "messages"),
            R"([{"role":"user","content":"untouched"}])");
  for (const char *bad : {R"("not-json")", R"("[]")", R"("null")", "{}", "0"}) {
    SCOPED_TRACE(bad);
    std::string output = "preserved", error;
    EXPECT_FALSE(prepared_->Render(request(bad), &output, &error));
    EXPECT_EQ(output, "preserved");
    EXPECT_FALSE(error.empty());
  }
  EXPECT_EQ(adapted_arguments(Render(request(R"("{\"x\":1}")"))), "{\"x\":1}");
}

TEST_F(InputEnvironmentTest, AdaptationCaptureRetainsEffectsAndLocalScope) {
  const std::string source =
      "{% set flag=true %}{% set ns=namespace(n=0) %}"
      "{% macro keep(v) %}{% set ns.n=ns.n+1 %}{{ v }}{% endmacro %}"
      "{% set unused %}{% set flag=false %}{% set ns.n=ns.n+1 %}"
      "{% set ignored=keep('inside') %}buffered text{% endset %}"
      "{% for item in items if keep(item) %}{% endfor %}"
      "{% for m in messages %}{% if m.role=='assistant' %}<A>{{ m.content }}"
      "{% for c in m.tool_calls %}<call>{\"name\":{{ c.function.name|tojson }},\"arguments\":"
      "{% if ns.n==5 and flag %}"
      "{% for k,v in c.function.arguments.items() %}{% endfor %}"
      "{{ c.function.arguments|tojson }}"
      "{% else %}{{ c.function.arguments }}{% endif %}}"
      "</call>{% endfor %}</A>{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}<A>{% endif %}";
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "capture-projection.jinja", {},
                                &analysis, &diagnostic))
      << diagnostic.message;
  GeneratedTemplate selector;
  ASSERT_TRUE(CompileAdaptationSelector(source, "capture-projection.jinja",
                                        analysis, &selector, &diagnostic))
      << diagnostic.message;
  PrepareAdapters(analysis, selector, {}, {});
  const auto result = Render(
      R"({"items":["a","","b"],"messages":[{"role":"assistant","content":"","tool_calls":[{"function":{"name":"f","arguments":"{\"x\":1}"}}]}]})");
  const auto messages = Field(result, "messages");
  ASSERT_TRUE(messages);
  const auto rows = Elements(*messages);
  ASSERT_EQ(rows.size(), 1u);
  const auto calls = Field(rows[0], "tool_calls");
  ASSERT_TRUE(calls);
  const auto entries = Elements(*calls);
  ASSERT_EQ(entries.size(), 1u);
  EXPECT_EQ(Arguments(entries[0]), R"({"x":1})");
}

TEST_F(InputEnvironmentTest, AdaptationKeepsNeededCaptureAndItsErrors) {
  const std::string source =
      "{% set policy %}{% if fail %}{{ raise_exception('policy failure') }}"
      "{% endif %}mapping{% endset %}"
      "{% for m in messages %}{% if m.role=='assistant' %}<A>{{ m.content }}"
      "{% for c in m.tool_calls %}<call>{\"name\":{{ c.function.name|tojson }},\"arguments\":"
      "{% if policy=='mapping' %}"
      "{% for k,v in c.function.arguments.items() %}{% endfor %}"
      "{{ c.function.arguments|tojson }}"
      "{% else %}{{ c.function.arguments }}{% endif %}}"
      "</call>{% endfor %}</A>{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}<A>{% endif %}";
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "captured-policy.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  GeneratedTemplate selector;
  ASSERT_TRUE(CompileAdaptationSelector(source, "captured-policy.jinja",
                                        analysis, &selector, &diagnostic))
      << diagnostic.message;
  std::string source_result;
  for (bool bytecode : {false, true}) {
    SCOPED_TRACE(bytecode);
    bytecode_ = bytecode;
    ASSERT_NO_FATAL_FAILURE(PrepareAdapters(analysis, selector, {}, {}));
    const std::string request =
        R"({"messages":[{"role":"assistant","content":"","tool_calls":[{"function":{"name":"f","arguments":"{\"x\":1}"}}]}],"fail":false})";
    const auto valid = Render(request);
    const auto messages = Field(valid, "messages");
    ASSERT_TRUE(messages);
    const auto rows = Elements(*messages);
    ASSERT_EQ(rows.size(), 1u);
    const auto calls = Field(rows.front(), "tool_calls");
    ASSERT_TRUE(calls);
    const auto entries = Elements(*calls);
    ASSERT_EQ(entries.size(), 1u);
    EXPECT_EQ(Arguments(entries.front()), R"({"x":1})");
    auto rejected = request;
    rejected.replace(rejected.find("false"), 5, "true");
    std::string output = "preserved", error;
    EXPECT_FALSE(prepared_->Render(rejected, &output, &error));
    EXPECT_EQ(output, "preserved");
    EXPECT_NE(error.find("policy failure"), std::string::npos);
    EXPECT_EQ(Render(request), valid);
    if (bytecode)
      EXPECT_EQ(valid, source_result);
    else
      source_result = valid;
  }
}

TEST_F(InputEnvironmentTest, OriginalInklingArgumentsReplayThroughAdapter) {
  const auto root = std::filesystem::path(Required("TEST_SRCDIR")) /
                    Required("TEST_WORKSPACE");
  std::ifstream file(
      root /
      "lib/text/testing/fixtures/chat_templates/inkling2/53a9035f.jinja");
  ASSERT_TRUE(file.is_open());
  const std::string source((std::istreambuf_iterator<char>(file)), {});
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "inkling-original.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  GeneratedTemplate selector;
  ASSERT_TRUE(CompileAdaptationSelector(source, "inkling-original.jinja",
                                        analysis, &selector, &diagnostic))
      << diagnostic.message;
  PrepareAdapters(analysis, selector, {}, {});
  const std::string request =
      R"({"messages":[{"role":"user","content":"Multiply."},{"role":"assistant","content":null,"reasoning_content":"Call multiply.","tool_calls":[{"id":"call_2_0","type":"function","function":{"name":"multiply","arguments":"{\"a\":17,\"b\":19}"}}]},{"role":"tool","tool_call_id":"call_2_0","name":"multiply","content":"323"}],"tools":[],"model_options":{"reasoning_effort":"none"}})";
  const auto result = Render(request);
  const auto messages = Field(result, "messages");
  ASSERT_TRUE(messages);
  const auto rows = Elements(*messages);
  ASSERT_EQ(rows.size(), 3u);
  const auto calls = Field(rows[1], "tool_calls");
  ASSERT_TRUE(calls);
  const auto entries = Elements(*calls);
  ASSERT_EQ(entries.size(), 1u);
  EXPECT_EQ(Arguments(entries[0]), R"({"a":17,"b":19})");
  EXPECT_EQ(Field(rows[1], "reasoning_content"), "Call multiply.");
  EXPECT_EQ(Field(rows[2], "content"), "323");
  GeneratedTemplate renderer;
  ASSERT_TRUE(
      CompileTemplate(source, "inkling-original.jinja", &renderer, &diagnostic))
      << diagnostic.message;
  std::unique_ptr<PreparedTemplate> original;
  std::string output = "preserved", error;
  ASSERT_TRUE(PreparedTemplate::Prepare(renderer, root.string(),
                                        Required("TEST_TMPDIR"), bytecode_,
                                        &original, &error))
      << error;
  EXPECT_FALSE(original->Render(request, &output, &error));
  EXPECT_EQ(output, "preserved");
  EXPECT_NE(error.find("canonicalize upstream"), std::string::npos);
  ASSERT_TRUE(original->Render(result, &output, &error)) << error;
  EXPECT_EQ(
      output,
      "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
      "<|message_user|><|content_text|>Multiply.<|end_message|>"
      "<|message_model|><|content_thinking|>Call multiply.<|end_message|>"
      "<|message_model|>multiply<|content_invoke_tool_json|>"
      "{\"name\":\"multiply\",\"args\":{\"a\":17,\"b\":19}}<|end_message|>"
      "<|content_model_end_sampling|>"
      "<|message_tool|>multiply<|content_text|>323<|end_message|>");
  for (const char *bad : {R"("not-json")", R"("[]")", R"("null")", "{}"}) {
    const std::string invalid =
        "{\"messages\":[{\"role\":\"assistant\",\"content\":null,"
        "\"tool_calls\":[{\"function\":{\"name\":\"multiply\",\"arguments\":" +
        std::string(bad) + "}}]}]}";
    output = "preserved";
    EXPECT_FALSE(prepared_->Render(invalid, &output, &error)) << bad;
    EXPECT_EQ(output, "preserved");
  }
  EXPECT_EQ(Render(request), result);
  EXPECT_FALSE(
      Render(R"({"messages":[{"role":"user","content":"Hi"}]})").empty());
}

TEST_F(InputEnvironmentTest,
       GeneratedMappingRejectsInvalidWireArgumentsAndRecovers) {
  TextFormatAnalysis analysis;
  constexpr std::string_view source = "{{ [1, 0] }}";
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic));
  GeneratedTemplate selector;
  analysis.adaptation_selector_template = ast;
  ASSERT_TRUE(CompileAdaptationSelector(source, "mapping-contract.jinja",
                                        analysis, &selector, &diagnostic))
      << diagnostic.message;
  PrepareAdapters(analysis, selector, {}, {});
  for (
      auto request :
      {R"({"messages":[{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"f","arguments":"[]"}}]}]})",
       R"({"messages":[{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"f","arguments":{}}}]}]})"}) {
    std::string output = "preserved", error;
    EXPECT_FALSE(prepared_->Render(request, &output, &error));
    EXPECT_EQ(output, "preserved");
  }
  const auto result = Render(
      R"({"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"kept","type":"function","function":{"name":"f","arguments":"{}"}}]}]})");
  const auto messages = Field(result, "messages");
  ASSERT_TRUE(messages);
  const auto rows = Elements(*messages);
  ASSERT_EQ(rows.size(), 1u);
  EXPECT_EQ(Field(rows[0], "content"), "");
  const auto calls_value = Field(rows[0], "tool_calls");
  ASSERT_TRUE(calls_value);
  const auto calls = Elements(*calls_value);
  ASSERT_EQ(calls.size(), 1u);
  EXPECT_EQ(Field(calls[0], "id"), "kept");
  EXPECT_EQ(Arguments(calls[0]), "{}");
}

TEST_F(InputEnvironmentTest,
       RejectsUnknownAdaptationBitsWithoutPublishingOutput) {
  TextFormatAnalysis analysis;
  constexpr std::string_view source = "{{ [8, 0] }}";
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic));
  GeneratedTemplate selector;
  analysis.adaptation_selector_template = ast;
  ASSERT_TRUE(CompileAdaptationSelector(source, "invalid-mask.jinja", analysis,
                                        &selector, &diagnostic));
  PrepareAdapters(analysis, selector, {}, {});
  std::string output = "preserved", error;
  EXPECT_FALSE(prepared_->Render(
      R"({"messages":[{"role":"user","content":"input"}]})", &output, &error));
  EXPECT_EQ(output, "preserved");
  EXPECT_FALSE(error.empty());
}

TEST_F(InputEnvironmentTest, DecodesEscapedProtectedNamesAndChecksKinds) {
  Prepare(0, false, false, "{}", R"(["caf\u00e9","quote\"slash\\line\n"])");
  for (const char *request :
       {R"({"messages":[],"caf\u00e9":true})",
        R"({"messages":[],"model_options":{"quote\"slash\\line\n":0}})"}) {
    std::string output = "preserved", error;
    EXPECT_FALSE(prepared_->Render(request, &output, &error));
    EXPECT_EQ(output, "preserved");
    EXPECT_NE(error.find("request binding cannot override:"),
              std::string::npos);
  }
  EXPECT_EQ(Field(Render(R"({"messages":[],"ordinary":1e+09})"), "ordinary"),
            "1e+09");
  Prepare(0, false, false, "{}", "[0]");
  std::string output = "preserved", error;
  EXPECT_FALSE(
      prepared_->Render(R"({"messages":[],"ordinary":true})", &output, &error));
  EXPECT_EQ(output, "preserved");
}

TEST_F(InputEnvironmentTest, ReusesStringMemberSpansAndRetainsNumberLexemes) {
  Prepare(0, false, false, "{}", "[]");
  const auto result = Render(
      R"({"messages":[],"tools":"quote\"slash\\line\n\u00e9\u0000","enable_thinking":-0.00e+09})");
  EXPECT_EQ(Field(result, "tools"), R"(quote\"slash\\line\né\u0000)");
  EXPECT_EQ(Field(result, "enable_thinking"), "-0.00e+09");
}

TEST(InputEnvironmentShapeTest,
     DirectIndicesNeedNoWorkerJsonOrScalarTextRoundtrip) {
  TextFormatAnalysis analysis;
  constexpr std::string_view source =
      "{% if __text_message_index == __text_call_index and __text_call_index+1 > 0 %}"
      "{{ [1,0] }}{% else %}{{ [0,0] }}{% endif %}";
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &analysis.adaptation_selector_template,
                            &diagnostic));
  GeneratedTemplate selector, adapters;
  ASSERT_TRUE(CompileAdaptationSelector(source, "native-workers.jinja",
                                        analysis, &selector, &diagnostic))
      << diagnostic.message;
  EXPECT_NE(selector.source.find("%message_index: i64"), std::string::npos);
  EXPECT_NE(selector.source.find("%call_index: i64"), std::string::npos);
  for (const char *helper :
       {"jinja.integer", "jinja.tointeger", "request_env.worker"})
    EXPECT_EQ(selector.source.find("func.call @" + std::string(helper) + "("),
              std::string::npos);
  GeneratedTemplate composed;
  ASSERT_TRUE(CombineGeneratedTemplates({selector}, selector.entrypoint,
                                        &composed, &diagnostic));
  EXPECT_EQ(composed.native_input_bindings, selector.native_input_bindings);
  ASSERT_TRUE(EmitRequestAdapters("native-workers.jinja", analysis, composed,
                                  {}, {}, &adapters, &diagnostic))
      << diagnostic.message;
  EXPECT_EQ(adapters.source.find("request_worker_names"), std::string::npos);
  analysis.adaptation_call_binding += "_different";
  EXPECT_FALSE(EmitRequestAdapters("native-workers.jinja", analysis, selector,
                                   {}, {}, &adapters, &diagnostic));
  EXPECT_NE(diagnostic.message.find("do not match"), std::string::npos);
}

TEST_F(InputEnvironmentTest,
       SharedMacrosPreserveDirectWorkerContractsThroughComposition) {
  const std::string source =
      "{% macro selected() %}{{ __text_call_index|default(9) }}{% endmacro %}"
      "{% if selected() == '9' %}{{ [4,0] }}"
      "{% elif selected() == '0' %}{{ [1,0] }}"
      "{% else %}{{ [0,0] }}{% endif %}";
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &analysis.adaptation_selector_template,
                            &diagnostic));
  const auto workers = hrx::text::serve::internal::AdaptationInputs(
      {analysis.adaptation_message_binding,
       analysis.adaptation_message_index_binding,
       analysis.adaptation_call_binding,
       analysis.adaptation_call_index_binding});
  GeneratedTemplate direct, duplicate, generic, combined, nested;
  ASSERT_TRUE(CompileAdaptationSelector(source, "shared-workers.jinja",
                                        analysis, &direct, &diagnostic));
  ASSERT_TRUE(CompileTemplateIntegerPair(
      source, "shared-workers.jinja", analysis.adaptation_selector_template,
      "test.other_direct", "test.other_direct.", &duplicate, &diagnostic,
      &workers));
  ASSERT_TRUE(CompileTemplateIntegerPair(
      source, "shared-workers.jinja", analysis.adaptation_selector_template,
      "test.generic", "test.generic.", &generic, &diagnostic));
  ASSERT_EQ(direct.macro_fragments.size(), 1u);
  ASSERT_EQ(generic.macro_fragments.size(), 1u);
  EXPECT_NE(direct.macro_fragments[0].identity,
            generic.macro_fragments[0].identity);
  ASSERT_TRUE(CombineGeneratedTemplates(
      {direct, duplicate, generic}, direct.entrypoint, &combined, &diagnostic))
      << diagnostic.message;
  ASSERT_EQ(combined.macro_fragments.size(), 2u);
  ASSERT_TRUE(CombineGeneratedTemplates({combined}, direct.entrypoint, &nested,
                                        &diagnostic));
  EXPECT_EQ(nested.native_input_bindings, direct.native_input_bindings);
  EXPECT_EQ(nested.macro_fragments.size(), 2u);
  const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                     Required("TEST_WORKSPACE"))
                        .string();
  std::string error;
  ASSERT_TRUE(PreparedTemplate::Prepare(nested, root, Required("TEST_TMPDIR"),
                                        bytecode_, &prepared_, &error))
      << error;
  for (bool present : {false, true}) {
    int64_t mask = -1, mode = -1;
    ASSERT_TRUE(prepared_->SelectAdaptation(R"({"__text_call_index":88})", "{}",
                                            0, "{}", 0, present, &mask, &mode,
                                            &error))
        << error;
    EXPECT_EQ(mask, present ? 1 : 4);
    EXPECT_EQ(mode, 0);
  }
}

TEST_F(InputEnvironmentTest,
       DirectWorkersIgnoreSpoofedAliasesAndKeepMissingCalls) {
  TextFormatAnalysis analysis;
  analysis.adaptation_message_binding = "current_message";
  analysis.adaptation_message_index_binding = "current_message_index";
  analysis.adaptation_call_binding = "current_call";
  analysis.adaptation_call_index_binding = "current_call_index";
  PrepareDirect(
      "{% if current_message.content == 'actual' and current_message_index == 7 "
      "and ordinary == 2 and current_call is undefined and current_call_index is undefined %}"
      "{{ [4,0] }}{% elif current_call.name == 'actual' and current_call_index == 0 %}"
      "{{ [1,0] }}{% else %}{{ [0,0] }}{% endif %}",
      analysis);
  const std::string base =
      R"({"ordinary":1,"ordinary":2,"current_message":{},"current_message_index":99,"current_call":{"name":"forged"},"current_call_index":99})";
  int64_t mask = -1, mode = -1;
  std::string error;
  ASSERT_TRUE(prepared_->SelectAdaptation(base, R"({"content":"actual"})", 7,
                                          R"({"name":"actual"})", 0, false,
                                          &mask, &mode, &error))
      << error;
  EXPECT_EQ(mask, 4);
  EXPECT_EQ(mode, 0);
  ASSERT_TRUE(prepared_->SelectAdaptation(base, R"({"content":"actual"})", 7,
                                          R"({"name":"actual"})", 0, true,
                                          &mask, &mode, &error))
      << error;
  EXPECT_EQ(mask, 1);
  EXPECT_EQ(mode, 0);
}

TEST_F(InputEnvironmentTest,
       DirectWorkerMacrosKeepGlobalIdentityAndOptionalIndices) {
  TextFormatAnalysis analysis;
  const std::string source =
      "{% macro leaf(value=__text_call_index|default(9)) %}{{ value }}:"
      "{{ __text_raw_message.content }}:{{ __text_call_index is defined }}:"
      "{{ __text_call_index|default('missing') }}:{{ not not __text_call_index }}{% endmacro %}"
      "{% macro outer(__text_call_index) %}{% set __text_raw_message='local' %}"
      "{{ leaf() }}{% endmacro %}"
      "{% if outer(99) == '9:actual:False:missing:False' %}{{ [4,0] }}"
      "{% elif outer(99) == '0:actual:True:0:False' and __text_call_index+1 == 1 %}"
      "{{ [1,0] }}{% else %}{{ [0,0] }}{% endif %}";
  PrepareDirect(source, analysis);
  int64_t mask = -1, mode = -1;
  std::string error;
  for (bool present : {false, true}) {
    ASSERT_TRUE(prepared_->SelectAdaptation(R"({"__text_call_index":88})",
                                            R"({"content":"actual"})", 0, "{}",
                                            0, present, &mask, &mode, &error))
        << error;
    EXPECT_EQ(mask, present ? 1 : 4);
  }
  PrepareDirect(
      "{% if __text_call_index+1 == 1 %}{{ [1,0] }}{% else %}{{ [0,0] }}{% endif %}",
      analysis);
  mask = 123;
  mode = 456;
  EXPECT_FALSE(prepared_->SelectAdaptation("{}", "{}", 0, "{}", 0, false, &mask,
                                           &mode, &error));
  EXPECT_EQ(mask, 123);
  EXPECT_EQ(mode, 456);
  ASSERT_TRUE(prepared_->SelectAdaptation("{}", "{}", 0, "{}", 0, true, &mask,
                                          &mode, &error))
      << error;
  EXPECT_EQ(mask, 1);
}

TEST_F(InputEnvironmentTest,
       DirectOptionalIndexRangeRequiresPresenceAfterArguments) {
  TextFormatAnalysis analysis;
  for (
      const std::string source :
      {"{% for x in range(__text_call_index) %}{% endfor %}{{ [1,0] }}",
       "{% macro run() %}{% for x in range(__text_call_index) %}{{ x }}{% endfor %}{% endmacro %}"
       "{% set text=run() %}{{ [1,0] }}"}) {
    SCOPED_TRACE(source);
    PrepareDirect(source, analysis);
    int64_t mask = 123, mode = 456;
    std::string error;
    EXPECT_FALSE(prepared_->SelectAdaptation("{}", "{}", 0, "{}", 0, false,
                                             &mask, &mode, &error));
    EXPECT_EQ(mask, 123);
    EXPECT_EQ(mode, 456);
    for (int64_t index : {0, 3}) {
      ASSERT_TRUE(prepared_->SelectAdaptation("{}", "{}", 0, "{}", index, true,
                                              &mask, &mode, &error))
          << error;
      EXPECT_EQ(mask, 1);
      EXPECT_EQ(mode, 0);
    }
  }
  PrepareDirect(
      "{% for x in range(__text_call_index,raise_exception('later argument')) %}"
      "{% endfor %}{{ [1,0] }}",
      analysis);
  int64_t mask = 123, mode = 456;
  std::string error;
  EXPECT_FALSE(prepared_->SelectAdaptation("{}", "{}", 0, "{}", 0, false, &mask,
                                           &mode, &error));
  EXPECT_NE(error.find("later argument"), std::string::npos);
  EXPECT_EQ(mask, 123);
  EXPECT_EQ(mode, 456);
}

} // namespace
} // namespace hrx::text::serve::testing
