// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/text/serve/testing/tool_dialects_fixture.h"
#include "lib/text/analysis/selector.h"
#include "lib/jinja/native/template_runner.h"
#include "lib/loomify/chat_policy.h"
#include "lib/loomify/linking.h"
#include "lib/text/serve/template_analysis.h"
#include "tools/model/text_metadata.h"
#include "iree/base/internal/json.h"
#include "loomc/loomc.h"
#include "loomc/target/vm.h"
#include "lib/text/analysis/format_analysis.h"
#include "lib/text/serve/output_emitter.h"
#include "lib/text/serve/request_emitter.h"
#include "gtest/gtest.h"
#include <cstdlib>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <tuple>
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
std::string Required(const char *name) {
  const char *value = std::getenv(name);
  EXPECT_TRUE(value && *value) << name;
  return value ? value : "";
}

struct OutputFixture : GeneratedTemplate {
  std::string original_source, response, prompt_suffix, frame_suffix, header;
  bool native_tools = false, exact_prompt = false;
  std::vector<std::string> additional_terminals;
};

// This wrapper packages actual scanner results through PreparedTemplate's one
// buffer ABI. Its scalar checks are independent expectations, not a scanner.
GeneratedTemplate Scanner(std::string_view open, std::string_view close,
                          std::string_view tool, int64_t previous,
                          int64_t state, int phase, int64_t kind, int64_t end,
                          int64_t next, std::string_view after_open = "\n",
                          std::string_view after_close = "\n\n") {
  GeneratedTemplate product;
  product.entrypoint = "test.scan";
  product.helper_requirements = {"lib/text/common/strings.loom",
                                 "lib/text/output/stream.loom"};
  product.source = R"(
func.decl @text.output_check(%condition: i1)
func.decl @text.output_scan(%response: buffer, %previous: i64, %state: i64, %phase: i32, %open: buffer, %close: buffer, %tool: buffer, %after_open: buffer, %after_close: buffer) -> (i64, i64, i64, i64)
func.decl @text.range(%text: buffer, %begin: i64, %length: i64) -> (buffer)
)";
  for (const auto &[name, value] :
       {std::pair<std::string_view, std::string_view>{"open", open},
        {"close", close},
        {"tool", tool},
        {"after_open", after_open},
        {"after_close", after_close}})
    product.source += "global.rodata.def @test." + std::string(name) +
                      " = bytes(\"" + Hex(value) + "\")\n";
  product.source +=
      "func.def public @test.scan(%response: buffer) -> (buffer) {\n";
  for (const auto *name :
       {"open", "close", "tool", "after_open", "after_close"})
    product.source += "  %" + std::string(name) + " = global.load @test." +
                      name + " : buffer\n";
  product.source +=
      "  %previous = scalar.constant " + std::to_string(previous) + " : i64\n";
  product.source +=
      "  %state = scalar.constant " + std::to_string(state) + " : i64\n";
  product.source +=
      "  %phase = scalar.constant " + std::to_string(phase) + " : i32\n";
  product.source += R"(
  %kind, %begin, %end, %next = func.call @text.output_scan(%response, %previous, %state, %phase, %open, %close, %tool, %after_open, %after_close) : (buffer, i64, i64, i32, buffer, buffer, buffer, buffer, buffer) -> (i64, i64, i64, i64)
)";
  for (const auto &[name, value] :
       {std::pair<std::string_view, int64_t>{"kind", kind},
        {"begin", previous},
        {"end", end},
        {"next", next}}) {
    const std::string n(name);
    product.source += "  %expected_" + n + " = scalar.constant " +
                      std::to_string(value) + " : i64\n";
    product.source += "  %same_" + n + " = scalar.cmpi eq, %" + n +
                      ", %expected_" + n + " : i64\n";
    product.source +=
        "  func.call @text.output_check(%same_" + n + ") : (i1)\n";
  }
  product.source += R"(
  %length = scalar.subi %end, %begin : i64
  %result = func.call @text.range(%response, %begin, %length) : (buffer, i64, i64) -> (buffer)
  func.return %result : buffer
}
)";
  return product;
}

// Exercise the value helper through the existing buffer ABI, with an
// independent assertion on the exact byte boundary. No call framing or compiler
// inference.
GeneratedTemplate JsonLikeDecoder(int64_t begin = 0, int64_t suffix = 0,
                                  std::string_view open = "~s~",
                                  std::string_view close = "~s~") {
  GeneratedTemplate product;
  product.entrypoint = "test.decode";
  product.helper_requirements = {
      "lib/text/common/strings.loom", "lib/text/common/json.loom",
      "lib/text/output/stream.loom", "lib/text/output/json_calls.loom",
      "lib/text/output/schema.loom"};
  product.source = R"(
func.decl @output_json.transcode_like(%response: buffer, %begin: offset, %open: buffer, %close: buffer) -> (buffer, offset)
func.decl @text.output_check(%condition: i1)
)";
  product.source +=
      "global.rodata.def @test.open = bytes(\"" + Hex(open) + "\")\n";
  product.source +=
      "global.rodata.def @test.close = bytes(\"" + Hex(close) + "\")\n";
  product.source += R"(
func.def public @test.decode(%response: buffer) -> (buffer) {
  %open = global.load @test.open : buffer
  %close = global.load @test.close : buffer
)";
  product.source += "  %begin = index.constant " + std::to_string(begin) +
                    " : offset\n  %suffix = index.constant " +
                    std::to_string(suffix) + " : offset\n";
  product.source += R"(
  %json, %end = func.call @output_json.transcode_like(%response, %begin, %open, %close) : (buffer, offset, buffer, buffer) -> (buffer, offset)
  %length = buffer.length %response
  %expected = index.sub %length, %suffix : offset
  %exact = index.cmp eq, %end, %expected : offset
  func.call @text.output_check(%exact) : (i1)
  func.return %json : buffer
}
)";
  return product;
}

// Exhaustive split rows vary runtime data, while Scanner above retains literal
// specialization witnesses. Keep bytes raw so incomplete UTF8 reaches the
// scanner.
GeneratedTemplate RuntimeScanner(std::string_view open, std::string_view close,
                                 std::string_view tool,
                                 std::string_view header = {},
                                 std::string_view content_entry = {}) {
  auto product = Scanner(open, close, tool, 0, 0, 0, 0, 0, 0,
                         header.empty() ? "\n" : header,
                         header.empty() ? "\n\n" : content_entry);
  auto &source = product.source;
  if (!header.empty()) {
    const std::string symbol = "@text.output_scan";
    for (size_t at = 0; (at = source.find(symbol, at)) != std::string::npos;) {
      source.replace(at, symbol.size(), symbol + "_message");
      at += symbol.size() + 8;
    }
  }
  const std::string signature = "@test.scan(%response: buffer) -> (buffer) {";
  source.replace(source.find(signature), signature.size(),
                 R"(@test.scan(%input: buffer) -> (buffer) {
  %origin = index.constant 0 : offset
  %header = buffer.view %input[%origin] : buffer -> view<7xi64>
  %previous = view.load %header[0] : view<7xi64> -> i64
  %state = view.load %header[1] : view<7xi64> -> i64
  %phase64 = view.load %header[2] : view<7xi64> -> i64
  %phase = scalar.trunci %phase64 : i64 to i32
  %expected_kind = view.load %header[3] : view<7xi64> -> i64
  %expected_begin = view.load %header[4] : view<7xi64> -> i64
  %expected_end = view.load %header[5] : view<7xi64> -> i64
  %expected_next = view.load %header[6] : view<7xi64> -> i64
  %header_size = scalar.constant 56 : i64
  %input_size = buffer.length %input
  %input_size64 = index.cast %input_size : offset to i64
  %response_size = scalar.subi %input_size64, %header_size : i64
  %response = func.call @text.range(%input, %header_size, %response_size) : (buffer, i64, i64) -> (buffer)
)");
  for (const auto *name : {"previous", "state", "phase", "expected_kind",
                           "expected_begin", "expected_end", "expected_next"}) {
    const std::string line =
        "  %" + std::string(name) + " = scalar.constant 0 : " +
        (std::string_view(name) == "phase" ? "i32\n" : "i64\n");
    const auto at = source.find(line);
    source.erase(at, line.size());
  }
  return product;
}

std::string ScannerInput(int64_t previous, int64_t state, int phase,
                         int64_t kind, int64_t end, int64_t next,
                         std::string_view response) {
  std::string input;
  for (uint64_t value :
       {uint64_t(previous), uint64_t(state), uint64_t(phase), uint64_t(kind),
        uint64_t(previous), uint64_t(end), uint64_t(next)})
    for (int byte = 0; byte < 8; ++byte)
      input += static_cast<char>(value >> (8 * byte));
  input += response;
  return input;
}

TextToolFormat JsonLikeFormat() {
  TextToolFormat tools;
  tools.kind = TextToolKind::JsonLikeMapping;
  tools.open = "<call>";
  tools.close = "<call/>";
  tools.tagged.before_name = "<call>run:";
  tools.tagged.after_name = "{";
  tools.tagged.after_arguments = "}<call/>";
  tools.tagged.value_codec.wire = TextValueWire::JsonLike;
  tools.tagged.value_codec.string_open = "~s~";
  tools.tagged.value_codec.string_close = "~s~";
  return tools;
}

GeneratedTemplate JsonLikeParser(bool truncated) {
  TextFormatAnalysis analysis;
  analysis.alternatives.emplace_back().tools = JsonLikeFormat();
  GeneratedTemplate product;
  Diagnostic diagnostic;
  EXPECT_TRUE(
      EmitOutputParser("json-like.jinja", analysis, &product, &diagnostic))
      << diagnostic.message;
  product.entrypoint = "test.parse_like";
  product.source += R"(
func.def public @test.parse_like(%response: buffer) -> (buffer) {
  %schemas = buffer.constant utf8("[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]") : buffer
)";
  product.source += "  %truncated = scalar.constant " +
                    std::string(truncated ? "1" : "0") + " : i64\n";
  product.source += R"(
  %calls = func.call @parse_tools(%schemas, %response, %truncated) : (buffer, buffer, i64) -> (buffer)
  func.return %calls : buffer
}
)";
  return product;
}

GeneratedTemplate CallNotationParser(std::string_view schemas, bool truncated,
                                     std::string_view separator = ", ",
                                     std::string_view opening = "<invoke>[",
                                     std::string_view closing = "]</invoke>") {
  TextFormatAnalysis analysis;
  auto &tools = analysis.alternatives.emplace_back().tools;
  tools.kind = TextToolKind::CallNotation;
  tools.open = std::string(opening);
  tools.close = std::string(closing);
  tools.repeat_separator = std::string(separator);
  tools.argument_separator = std::string(separator);
  GeneratedTemplate product;
  Diagnostic diagnostic;
  EXPECT_TRUE(
      EmitOutputParser("call-notation.jinja", analysis, &product, &diagnostic))
      << diagnostic.message;
  product.entrypoint = "test.parse_notation";
  product.source +=
      "global.rodata.def @test.schemas = bytes(\"" + Hex(schemas) + "\")\n";
  product.source +=
      "func.def public @test.parse_notation(%response: buffer) -> (buffer) {\n";
  product.source += "  %schemas = global.load @test.schemas : buffer\n";
  product.source += "  %truncated = scalar.constant " +
                    std::string(truncated ? "1" : "0") + " : i64\n";
  product.source += R"(
  %calls = func.call @parse_tools(%schemas, %response, %truncated) : (buffer, buffer, i64) -> (buffer)
  func.return %calls : buffer
}
)";
  return product;
}

GeneratedTemplate JsonParser(const TextToolFormat &format) {
  GeneratedTemplate result;
  result.entrypoint = "test.parse";
  result.helper_requirements = {
      "lib/text/common/strings.loom", "lib/text/common/json.loom",
      "lib/text/output/stream.loom", "lib/text/output/json_calls.loom",
      "lib/text/output/schema.loom"};
  result.source = R"(
func.decl @output_json.parse_json_calls(%schemas: buffer, %response: buffer, %open: buffer, %close: buffer, %name: buffer, %arguments: buffer, %json_arguments: i1) -> (buffer)
)";
  for (const auto &[name, value] :
       {std::pair<std::string_view, std::string_view>{"open", format.open},
        {"close", format.close},
        {"name", format.name_field},
        {"arguments", format.arguments_field}})
    result.source += "global.rodata.def @test." + std::string(name) +
                     " = bytes(\"" + Hex(value) + "\")\n";
  result.source += R"(
func.def public @test.parse(%response: buffer) -> (buffer) {
  %schemas = buffer.constant utf8("[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]") : buffer
  %open = global.load @test.open : buffer
  %close = global.load @test.close : buffer
  %name = global.load @test.name : buffer
  %arguments = global.load @test.arguments : buffer
  %raw_json_wire = scalar.constant false : i1
  %calls = func.call @output_json.parse_json_calls(%schemas, %response, %open, %close, %name, %arguments, %raw_json_wire) : (buffer, buffer, buffer, buffer, buffer, buffer, i1) -> (buffer)
  func.return %calls : buffer
}
)";
  return result;
}

constexpr std::string_view kConditionalSource =
    "{% for m in messages %}{% if m.role == 'assistant' %}"
    "{{ '<turn>assistant:' }}"
    "{% if m.reasoning_content %}{{ '<reason>' + m.reasoning_content + '</reason>' }}{% endif %}"
    "{{ m.content }}"
    "{% if m.tool_calls %}{% for c in m.tool_calls %}"
    "{% if alternate_fields | default(false) %}"
    "{{ '<invoke>{\"operation\":' }}{{ c.function.name | tojson }}"
    "{{ ',\"inputs\":' }}{{ c.function.arguments | tojson }}"
    "{% else %}"
    "{{ '<invoke>{\"name\":' }}{{ c.function.name | tojson }}"
    "{{ ',\"arguments\":' }}{{ c.function.arguments | tojson }}"
    "{% endif %}{{ '}</invoke>' }}{% endfor %}{% endif %}"
    "{{ '</turn>' }}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<turn>assistant:' }}"
    "{% if enable_thinking | default(false) %}{{ '<reason>' }}{% endif %}"
    "{% endif %}";

// Ordinary callback fixtures use one source-proven field grammar. The original
// request-dependent grammar remains below as an explicit fixed-ABI rejection.
const std::string kFixedFieldsSource =
    "{% set alternate_fields = false %}" + std::string(kConditionalSource);

constexpr std::string_view kUnicodeRequest =
    R"({"messages":[{"role":"user","content":"question"}],"enable_thinking":false,"tools":[{"type":"function","function":{"name":"查找-name.点","parameters":{"type":"object","properties":{"启用-flag.位":{"type":"boolean"},"空值":{"type":"null"},"text":{"type":"string"},"lines":{"type":"string"},"opaque":{"type":"string"}}}}}]})";

constexpr std::string_view kXmlRequest =
    R"({"messages":[{"role":"user","content":"question"}],"enable_thinking":false,"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"b":{"type":"boolean"},"c":{"type":"boolean"},"s":{"type":"string"},"obj":{"type":"object"},"arr":{"type":"array"}},"required":["b"]}}},{"type":"function","function":{"name":"g","parameters":{"type":"object","properties":{"b":{"type":"string"}},"required":["b"]}}}]})";

bool OutputProgram(std::string_view source, std::string_view response,
                   OutputFixture *out, std::string *error,
                   const TextFormatBindings &bindings = {}) {
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  GeneratedTemplate selector, adaptation, adapters, output;
  if (!AnalyzeTextFormat(source, "output-consumer.jinja", bindings, &analysis,
                         &diagnostic) ||
      !CompileTemplateSelector(source, "output-consumer.jinja",
                               analysis.selector_template, &selector,
                               &diagnostic) ||
      !CompileAdaptationSelector(source, "output-consumer.jinja", analysis,
                                 &adaptation, &diagnostic) ||
      !EmitRequestAdapters("output-consumer.jinja", analysis, adaptation,
                           bindings, {}, &adapters, &diagnostic) ||
      !EmitOutputParser("output-consumer.jinja", analysis, &output,
                        &diagnostic)) {
    *error = diagnostic.message;
    return false;
  }
  output.entrypoint = "test.output_callbacks";
  output.source +=
      "global.rodata.def @test.response = bytes(\"" + Hex(response) + "\")\n";
  output.source += R"(
func.decl @text.range(%text: buffer, %begin: i64, %length: i64) -> (buffer)
func.decl @text.lookup(%json: buffer, %key: buffer) -> (buffer, i64, i1)
func.decl @text.join8(%a: buffer, %b: buffer, %c: buffer, %d: buffer, %e: buffer, %f: buffer, %g: buffer, %h: buffer) -> (buffer)
func.decl @text.json_quote(%text: buffer) -> (buffer)
func.decl @text.request_environment(%request: buffer, %operation: i32) -> (buffer)
func.def public @test.output_callbacks(%request: buffer) -> (buffer) {
  %response = global.load @test.response : buffer
  %live = scalar.constant 0 : i32
  %env = func.call @text.request_environment(%request, %live) : (buffer, i32) -> (buffer)
  %format, %startup = func.call @jinja.select_format(%env) : (buffer) -> (i64, i64)
  func.call @text.output_check_environment(%env, %format) : (buffer, i64)
  %initial = func.call @text.output_initial(%format, %startup) : (i64, i64) -> (i64)
  %zero = scalar.constant 0 : i64
  %one = scalar.constant 1 : i64
  %two = scalar.constant 2 : i64
  %phase = scalar.constant 1 : i32
  %empty = buffer.constant utf8("") : buffer
  %true = scalar.constant true : i1
  %size = buffer.length %response
  %size64 = index.cast %size : offset to i64
  %cursor, %state, %content, %reason, %active = scf.while(%cursor = %zero : i64, %state = %initial : i64, %content = %empty : buffer, %reason = %empty : buffer, %active = %true : i1) -> (i64, i64, buffer, buffer, i1) {
    %within = scalar.cmpi ult, %cursor, %size64 : i64
    %more = scalar.andi %within, %active : i1
    scf.condition %more, %cursor, %state, %content, %reason, %active : i1, i64, i64, buffer, buffer, i1
  } do(%cursor: i64, %state: i64, %content: buffer, %reason: buffer, %active: i1) {
    %kind, %begin, %end, %next = func.call @output_next(%response, %cursor, %state, %phase) : (buffer, i64, i64, i32) -> (i64, i64, i64, i64)
    %length = scalar.subi %end, %begin : i64
    %span = func.call @text.range(%response, %begin, %length) : (buffer, i64, i64) -> (buffer)
    %is_content = scalar.cmpi eq, %kind, %one : i64
    %is_reason = scalar.cmpi eq, %kind, %two : i64
    %c = scf.select %is_content, %span, %empty : buffer
    %r = scf.select %is_reason, %span, %empty : buffer
    %next_content = func.call @text.join8(%content, %c, %empty, %empty, %empty, %empty, %empty, %empty) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)
    %next_reason = func.call @text.join8(%reason, %r, %empty, %empty, %empty, %empty, %empty, %empty) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)
    %advanced = scalar.cmpi ugt, %end, %cursor : i64
    scf.yield %end, %next, %next_content, %next_reason, %advanced : i64, i64, buffer, buffer, i1
  }
  %remaining = scalar.subi %size64, %cursor : i64
  %suffix = func.call @text.range(%response, %cursor, %remaining) : (buffer, i64, i64) -> (buffer)
  %tools_key = buffer.constant utf8("tools") : buffer
  %schemas, %schema_kind, %has_schemas = func.call @text.lookup(%request, %tools_key) : (buffer, buffer) -> (buffer, i64, i1)
  %calls = func.call @parse_tools(%schemas, %suffix, %zero) : (buffer, buffer, i64) -> (buffer)
  %cq = func.call @text.json_quote(%content) : (buffer) -> (buffer)
  %rq = func.call @text.json_quote(%reason) : (buffer) -> (buffer)
  %a = buffer.constant utf8("{\"content\":") : buffer
  %b = buffer.constant utf8(",\"reasoning\":") : buffer
  %c = buffer.constant utf8(",\"calls\":") : buffer
  %z = buffer.constant utf8("}") : buffer
  %result = func.call @text.join8(%a, %cq, %b, %rq, %c, %calls, %z, %empty) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)
  func.return %result : buffer
}
)";
  if (!CombineGeneratedTemplates({selector, adapters, output},
                                 output.entrypoint, out, &diagnostic)) {
    *error = diagnostic.message;
    return false;
  }
  out->original_source = source;
  out->response = response;
  out->frame_suffix = analysis.alternatives.front().frame_suffix;
  out->header = analysis.alternatives.front().assistant_header;
  const auto &tagged = analysis.alternatives.front().tools.tagged;
  if (!tagged.restore_header.empty()) {
    out->frame_suffix = tagged.final_suffix;
    out->additional_terminals = {tagged.intermediate_suffix};
  }
  out->native_tools =
      std::any_of(analysis.alternatives.begin(), analysis.alternatives.end(),
                  [](const auto &format) {
                    return format.tools.kind == TextToolKind::TaggedNamed ||
                           format.tools.kind == TextToolKind::TaggedKeyValue;
                  });
  return true;
}

// Couple the original compiled prompt bytes and the first output transition
// through the same actual request environment. The assertion is an independent
// source expectation; neither a rendered probe nor a profile supplies it.
bool CheckPromptPrefix(std::string_view source, std::string_view prefix,
                       OutputFixture *program, std::string *error,
                       bool exact = false) {
  GeneratedTemplate renderer, combined;
  Diagnostic diagnostic;
  if (!CompileTemplate(source, "output-prompt.jinja", &renderer, &diagnostic) ||
      !CombineGeneratedTemplates({renderer, *program}, "test.prompt_and_output",
                                 &combined, &diagnostic)) {
    *error = diagnostic.message;
    return false;
  }
  combined.source += "global.rodata.def @test.expected_prefix = bytes(\"" +
                     Hex(prefix) + "\")\n";
  if (combined.source.find("func.decl @text.at(") == std::string::npos)
    combined.source +=
        "func.decl @text.at(%text: buffer, %at: offset, %marker: buffer) -> (i1)\n";
  if (exact &&
      combined.source.find("func.decl @text.equal(") == std::string::npos)
    combined.source +=
        "func.decl @text.equal(%a: buffer, %b: buffer) -> (i1)\n";
  combined.source += R"(
func.def public @test.prompt_and_output(%request: buffer) -> (buffer) {
  %live = scalar.constant 0 : i32
  %env = func.call @text.request_environment(%request, %live) : (buffer, i32) -> (buffer)
  %prompt = func.call @jinja.evaluate(%env) : (buffer) -> (buffer)
  %prefix = global.load @test.expected_prefix : buffer
  %length = buffer.length %prompt
  %size = buffer.length %prefix
  %fits = index.cmp uge, %length, %size : offset
  func.call @text.output_check(%fits) : (i1)
  %at = index.sub %length, %size : offset
  %matches = func.call @text.at(%prompt, %at, %prefix) : (buffer, offset, buffer) -> (i1)
  func.call @text.output_check(%matches) : (i1)
)";
  if (exact)
    combined.source += R"(
  %exact = func.call @text.equal(%prompt, %prefix) : (buffer, buffer) -> (i1)
  func.call @text.output_check(%exact) : (i1)
)";
  combined.source += R"(
  %result = func.call @test.output_callbacks(%request) : (buffer) -> (buffer)
  func.return %result : buffer
}
)";
  static_cast<GeneratedTemplate &>(*program) = std::move(combined);
  program->prompt_suffix = prefix;
  program->exact_prompt = exact;
  return true;
}

std::string JsonQuote(std::string_view value) {
  constexpr char digits[] = "0123456789abcdef";
  std::string result = "\"";
  for (unsigned char c : value) {
    if (c == '\\' || c == '"')
      result += '\\';
    if (c < 32) {
      result += "\\u00";
      result += digits[c >> 4];
      result += digits[c & 15];
    } else
      result += static_cast<char>(c);
  }
  return result + '"';
}

struct NativeOutput {
  int exit;
  std::string output, error;
};

// A real production text-policy fixture, not replacement hook implementations.
// Its tiny GGUF declares the actual tokenizer pieces used by this custom
// source; native modules and the entire callback binding remain owned by pinned
// Serve.
struct NativeScratch {
  std::filesystem::path path;
  NativeScratch() = default;
  explicit NativeScratch(std::filesystem::path value)
      : path(std::move(value)) {}
  NativeScratch(const NativeScratch &) = delete;
  NativeScratch &operator=(const NativeScratch &) = delete;
  ~NativeScratch() {
    std::error_code ignored;
    if (!path.empty())
      std::filesystem::remove_all(path, ignored);
  }
};

struct PreparedNativeOutput : NativeScratch {
  std::string control, tokenizer, checker;
  std::string failure;
};

bool WriteNativeFile(const std::string &path, std::string_view value) {
  std::ofstream out(path, std::ios::binary);
  out.write(value.data(), value.size());
  out.close();
  return out.good();
}

bool PrepareNativeOutput(const OutputFixture &fixture, bool bytecode,
                         PreparedNativeOutput *prepared) {
  namespace fs = std::filesystem;
  const auto test_srcdir = Required("TEST_SRCDIR");
  const auto workspace = Required("TEST_WORKSPACE");
  const auto tmpdir = Required("TEST_TMPDIR");
  const auto checker = Required("LOOMIFY_TEXT_REQUEST_CHECK");
  if (test_srcdir.empty() || workspace.empty() || tmpdir.empty()) {
    prepared->failure = "Native fixture needs Bazel runfiles and scratch";
    return false;
  }
  const auto root = fs::path(test_srcdir) / workspace;
  if (checker.empty() || !fs::is_regular_file(checker)) {
    prepared->failure = "actual public text_request_check is required";
    return false;
  }
  std::string pattern = (fs::path(tmpdir) / "native-output-XXXXXX").string();
  std::vector<char> writable(pattern.begin(), pattern.end());
  writable.push_back(0);
  const char *created = ::mkdtemp(writable.data());
  if (!created) {
    prepared->failure = "cannot create output scratch";
    return false;
  }
  prepared->path = created;
  auto &scratch = *prepared;
  auto number = [](std::string &bytes, uint64_t value, int width) {
    for (int i = 0; i < width; ++i)
      bytes += static_cast<char>(value >> (i * 8));
  };
  auto string = [&](std::string &bytes, std::string_view value) {
    number(bytes, value.size(), 8);
    bytes += value;
  };
  std::vector<std::string> pieces{"a",
                                  "<|fixture_bos|>",
                                  "<|fixture_end|>",
                                  "<|fixture_message|>",
                                  fixture.frame_suffix,
                                  fixture.header};
  for (const auto &terminal : fixture.additional_terminals)
    if (std::find(pieces.begin(), pieces.end(), terminal) == pieces.end())
      pieces.push_back(terminal);
  std::string bytes = "GGUF";
  number(bytes, 3, 4);
  number(bytes, 0, 8);
  number(bytes, 7, 8);
  for (auto [key, value] : std::vector<std::pair<std::string, std::string>>{
           {"general.architecture", "llama"},
           {"tokenizer.ggml.model", "gpt2"},
           {"tokenizer.ggml.pre", "llama-bpe"}}) {
    string(bytes, key);
    number(bytes, 8, 4);
    string(bytes, value);
  }
  string(bytes, "tokenizer.ggml.tokens");
  number(bytes, 9, 4);
  number(bytes, 8, 4);
  number(bytes, pieces.size(), 8);
  for (const auto &piece : pieces)
    string(bytes, piece);
  string(bytes, "tokenizer.ggml.eos_token_id");
  number(bytes, 4, 4);
  number(bytes, 4, 4);
  string(bytes, "tokenizer.ggml.bos_token_id");
  number(bytes, 4, 4);
  number(bytes, 1, 4);
  string(bytes, "tokenizer.chat_template");
  number(bytes, 8, 4);
  string(bytes, fixture.original_source);
  while (bytes.size() % 32)
    bytes += '\0';
  std::unique_ptr<FILE, decltype(&std::fclose)> gguf(std::tmpfile(),
                                                     std::fclose);
  if (!gguf || std::setvbuf(gguf.get(), nullptr, _IONBF, 0) ||
      std::fwrite(bytes.data(), 1, bytes.size(), gguf.get()) != bytes.size()) {
    prepared->failure = "cannot create declared GGUF fixture";
    return false;
  }
  std::string tokenizer = R"({"version":"1.0","model":{"type":"BPE","vocab":{)";
  for (size_t i = 0; i < pieces.size(); ++i) {
    if (i)
      tokenizer += ',';
    tokenizer += JsonQuote(pieces[i]) + ':' + std::to_string(i);
  }
  tokenizer += R"(},"merges":[]},"added_tokens":[)";
  for (size_t i = 1; i < pieces.size(); ++i) {
    if (i != 1)
      tokenizer += ',';
    tokenizer +=
        "{\"id\":" + std::to_string(i) +
        ",\"content\":" + JsonQuote(pieces[i]) +
        R"(,"special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false})";
  }
  tokenizer += "]}";
  model::GgufCatalog catalog;
  model::TextMetadata metadata;
  std::string error;
  if (!model::ReadGgufCatalog(gguf.get(), &catalog, &error) ||
      !model::ReadTextMetadata(gguf.get(), catalog, &metadata, &error)) {
    prepared->failure = error;
    return false;
  }
  hrx::loomify_gguf::PreparedTextControl control;
  if (!hrx::loomify_gguf::PrepareGeneratedText(
          {"output-fixture", {}, fixture.original_source}, gguf.get(), metadata,
          {}, tokenizer, {root.string(), scratch.path.string(), bytecode},
          &control, &error)) {
    prepared->failure = error;
    return false;
  }
  auto compiler_ok = [&](loomc_status_t status) {
    const bool ok = loomc_status_is_ok(status);
    if (!ok) {
      const auto m = loomc_status_message(status);
      prepared->failure = std::string(m.data, m.size);
    }
    loomc_status_free(status);
    return ok;
  };
  struct Compiler {
    loomc_target_environment_t *target = nullptr;
    loomc_context_t *context = nullptr;
    loomc_workspace_t *workspace = nullptr;
    loomc_module_t *module = nullptr;
    loomc_source_t *source = nullptr;
    ~Compiler() {
      loomc_source_release(source);
      loomc_module_release(module);
      loomc_workspace_release(workspace);
      loomc_context_release(context);
      loomc_target_environment_release(target);
    }
  } compiler;
  if (!compiler_ok(loomc_target_environment_create_vm(loomc_allocator_system(),
                                                      &compiler.target)))
    return false;
  loomc_context_target_options_t target_options{};
  target_options.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target_options.target_environment = compiler.target;
  loomc_context_options_t options{};
  options.next = &target_options;
  if (!compiler_ok(loomc_context_create(&options, loomc_allocator_system(),
                                        &compiler.context)) ||
      !compiler_ok(loomc_workspace_create(nullptr, loomc_allocator_system(),
                                          &compiler.workspace)))
    return false;
  auto helpers = control.helper_requirements;
  for (const char *path :
       {"lib/text/common/identity.loom", "lib/serving/greedy.loom",
        "lib/serving/request_check.loom"})
    helpers.push_back(path);
  for (auto &path : helpers)
    path = (root / path).string();
  const std::string configuration =
      control.source +
      "\nglobal.rodata.def public @loomify.text.model_name = bytes(\"" +
      Hex("output-fixture") + "\")\n";
  const std::vector<const char *> roots{
      "model_name",     "chat_reasoning", "chat_image_limits",
      "chat_begin",     "chat_message",   "chat_end",
      "parse_tools",    "prepare_input",  "output_next",
      "complete_text",  "render_tool",    "request_defaults",
      "request_options"};
  if (!hrx::loomify_gguf::LinkConfiguredProducts(
          compiler.context, compiler.workspace, configuration, helpers, roots,
          false, &compiler.module, &error)) {
    prepared->failure = error;
    return false;
  }
  loomc_module_serialize_options_t serialize{};
  serialize.format =
      bytecode ? LOOMC_SOURCE_FORMAT_BYTECODE : LOOMC_SOURCE_FORMAT_TEXT;
  if (!compiler_ok(loomc_module_serialize_to_source(compiler.module, &serialize,
                                                    loomc_allocator_system(),
                                                    &compiler.source)))
    return false;
  const auto contents = loomc_source_contents(compiler.source);
  prepared->control = (scratch.path / "control.loom").string();
  prepared->tokenizer = (scratch.path / "tokenizer.json").string();
  if (!WriteNativeFile(prepared->control,
                       {reinterpret_cast<const char *>(contents.data),
                        contents.data_length}) ||
      !WriteNativeFile(prepared->tokenizer, tokenizer)) {
    prepared->failure = "cannot write native control or tokenizer";
    return false;
  }
  prepared->checker = checker;
  return true;
}

class NativeOutputCache : public ::testing::Environment {
public:
  const PreparedNativeOutput *Get(const OutputFixture &fixture, bool bytecode) {
    // The control program and tokenizer depend only on the source and the
    // ordered tokenizer pieces. Each invocation gets its own wire and scratch.
    auto [entry, inserted] = entries_.try_emplace(
        Key{fixture.original_source, fixture.frame_suffix, fixture.header,
            fixture.additional_terminals, bytecode});
    auto &prepared = entry->second;
    if (inserted && !PrepareNativeOutput(fixture, bytecode, &prepared) &&
        prepared.failure.empty())
      prepared.failure = "Native output preparation failed";
    if (!prepared.failure.empty()) {
      ADD_FAILURE() << prepared.failure;
      return nullptr;
    }
    return &prepared;
  }

  void TearDown() override { entries_.clear(); }

private:
  using Key = std::tuple<std::string, std::string, std::string,
                         std::vector<std::string>, bool>;
  std::map<Key, PreparedNativeOutput> entries_;
};

auto *const native_output_cache = [] {
  auto *cache = new NativeOutputCache;
  ::testing::AddGlobalTestEnvironment(cache);
  return cache;
}();

std::optional<NativeOutput> RunNativeOutput(const OutputFixture &fixture,
                                            std::string_view request,
                                            bool bytecode,
                                            int response_chunk_size = 0,
                                            bool truncated = false) {
  const auto *prepared = native_output_cache->Get(fixture, bytecode);
  if (!prepared)
    return std::nullopt;
  std::string pattern = (prepared->path / "run-XXXXXX").string();
  std::vector<char> writable(pattern.begin(), pattern.end());
  writable.push_back(0);
  const char *created = ::mkdtemp(writable.data());
  if (!created) {
    ADD_FAILURE() << "cannot create output run scratch";
    return std::nullopt;
  }
  NativeScratch scratch{created};
  auto read = [&](const char *name) {
    std::ifstream in(scratch.path / name, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
  };
  std::string body(request);
  const auto close = body.find_last_of('}');
  if (close == std::string::npos) {
    ADD_FAILURE() << "native output request must be an object";
    return std::nullopt;
  }
  body.insert(close, ",\"model\":\"output-fixture\"");
  const auto request_path = (scratch.path / "request.json").string();
  const auto response_path = (scratch.path / "response.txt").string();
  if (!WriteNativeFile(request_path, body) ||
      !WriteNativeFile(response_path, fixture.response)) {
    ADD_FAILURE() << "cannot write native request or response";
    return std::nullopt;
  }
  const std::vector<std::string> arguments{
      prepared->checker,
      "--control=" + prepared->control,
      "--tokenizer=" + prepared->tokenizer,
      "--request=" + request_path,
      "--response=" + response_path,
      "--response_chunk_size=" + std::to_string(response_chunk_size),
      std::string("--response_truncated=") + (truncated ? "true" : "false")};
  std::vector<char *> argv;
  for (const auto &argument : arguments)
    argv.push_back(const_cast<char *>(argument.c_str()));
  argv.push_back(nullptr);
  const pid_t pid = ::fork();
  if (pid < 0) {
    ADD_FAILURE() << "cannot start public checker";
    return std::nullopt;
  }
  if (!pid) {
    if (!std::freopen((scratch.path / "stdout").c_str(), "wb", stdout) ||
        !std::freopen((scratch.path / "stderr").c_str(), "wb", stderr))
      ::_exit(126);
    ::execv(prepared->checker.c_str(), argv.data());
    ::_exit(127);
  }
  int status = 0;
  while (::waitpid(pid, &status, 0) < 0)
    if (errno != EINTR) {
      ADD_FAILURE() << "waitpid failed";
      return std::nullopt;
    }
  if (!WIFEXITED(status) || WEXITSTATUS(status) == 126 ||
      WEXITSTATUS(status) == 127) {
    ADD_FAILURE() << "public checker could not run: " << status;
    return std::nullopt;
  }
  return NativeOutput{WEXITSTATUS(status), read("stdout"), read("stderr")};
}

std::string JsonString(iree_string_view_t object, const char *key) {
  iree_string_view_t value{};
  auto status = iree_json_try_lookup_object_value(
      object, iree_make_cstring_view(key), &value);
  EXPECT_TRUE(iree_status_is_ok(status));
  iree_status_ignore(status);
  EXPECT_NE(value.data, nullptr) << key;
  std::string text(value.size, '\0');
  iree_host_size_t size = 0;
  status = iree_json_unescape_string(value, text.size(), text.data(), &size);
  EXPECT_TRUE(iree_status_is_ok(status));
  iree_status_ignore(status);
  text.resize(size);
  return text;
}

void ExpectNativeReport(const OutputFixture &fixture,
                        const NativeOutput &result, std::string_view expected) {
  const auto view = [](std::string_view text) {
    return iree_make_string_view(text.data(), text.size());
  };
  const auto actual = view(result.output), wanted = view(expected);
  EXPECT_EQ(JsonString(actual, "content"), JsonString(wanted, "content"));
  EXPECT_EQ(JsonString(actual, "reasoning_content"),
            JsonString(wanted, "reasoning"));
  auto calls = [&](iree_string_view_t object, const char *key) {
    iree_string_view_t list{};
    auto status = iree_json_try_lookup_object_value(
        object, iree_make_cstring_view(key), &list);
    EXPECT_TRUE(iree_status_is_ok(status));
    iree_status_ignore(status);
    std::vector<iree_string_view_t> values;
    status = iree_json_enumerate_array_typed(
        list,
        [](void *data, iree_host_size_t, iree_json_value_type_t type,
           iree_string_view_t value) {
          if (type != IREE_JSON_VALUE_TYPE_OBJECT)
            return iree_make_status(IREE_STATUS_INVALID_ARGUMENT);
          static_cast<std::vector<iree_string_view_t> *>(data)->push_back(
              value);
          return iree_ok_status();
        },
        &values);
    EXPECT_TRUE(iree_status_is_ok(status));
    iree_status_ignore(status);
    std::vector<std::pair<std::string, std::string>> records;
    for (auto value : values) {
      EXPECT_EQ(JsonString(value, "type"), "function");
      iree_string_view_t function{};
      status = iree_json_try_lookup_object_value(value, IREE_SV("function"),
                                                 &function);
      EXPECT_TRUE(iree_status_is_ok(status));
      iree_status_ignore(status);
      records.emplace_back(JsonString(function, "name"),
                           JsonString(function, "arguments"));
    }
    return records;
  };
  // Native owns assigned IDs. These parser/source witnesses compare the
  // ordered function names and exact argument strings, not generated IDs.
  EXPECT_EQ(calls(actual, "tool_calls"), calls(wanted, "calls"));
  if (!fixture.prompt_suffix.empty()) {
    const auto prompt = JsonString(actual, "prompt");
    ASSERT_GE(prompt.size(), fixture.prompt_suffix.size());
    EXPECT_EQ(prompt.substr(prompt.size() - fixture.prompt_suffix.size()),
              fixture.prompt_suffix);
    if (fixture.exact_prompt)
      EXPECT_EQ(prompt, fixture.prompt_suffix);
  }
}

class OutputEmitterTest : public ::testing::TestWithParam<bool> {
protected:
  void InlineReasoningTransformsPreserveCanonicalReplay(int selected);
  void ActualTaggedSourcesLowerWithoutProfileConstants(
      int selected, bool explicit_json_defaults = false);
  void RemainingLiteralAndJsonSourcesUseActualSelectedChannels(int selected);
  void ActualSourcePrefixesAndResponseOpenersHaveDistinctStartup(int selected);
  void ActualJsonSourcesPreserveRepeatedCallsAndIncompleteTail(int selected);
  void ActualJsonMalformedCallsNeverPublishPartialResults(int selected);

  void Expect(const OutputFixture &fixture, std::string_view request,
              std::string_view expected, int chunk_size = 0) {
    if (!fixture.native_tools) {
      Expect(static_cast<const GeneratedTemplate &>(fixture), request,
             expected);
      return;
    }
    const auto result =
        RunNativeOutput(fixture, request, GetParam(), chunk_size);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result->exit, 0) << result->error;
    ExpectNativeReport(fixture, *result, expected);
  }

  void ExpectRejected(const OutputFixture &fixture, std::string_view request) {
    if (fixture.native_tools) {
      const auto result = RunNativeOutput(fixture, request, GetParam());
      ASSERT_TRUE(result.has_value());
      EXPECT_EQ(result->exit, 1) << result->error;
      EXPECT_TRUE(result->output.empty()) << result->output;
      EXPECT_FALSE(result->error.empty());
      return;
    }
    const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                       Required("TEST_WORKSPACE"))
                          .string();
    std::unique_ptr<PreparedTemplate> prepared;
    std::string error, result = "unchanged";
    ASSERT_TRUE(PreparedTemplate::Prepare(
        fixture, root, Required("TEST_TMPDIR"), GetParam(), &prepared, &error))
        << error;
    EXPECT_FALSE(prepared->Render(request, &result, &error));
    EXPECT_EQ(result, "unchanged");
  }

  void Expect(const GeneratedTemplate &product, std::string_view response,
              std::string_view expected) {
    std::unique_ptr<PreparedTemplate> prepared;
    std::string error;
    const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                       Required("TEST_WORKSPACE"))
                          .string();
    ASSERT_TRUE(PreparedTemplate::Prepare(
        product, root, Required("TEST_TMPDIR"), GetParam(), &prepared, &error))
        << error;
    Expect(*prepared, response, expected);
  }

  void Expect(PreparedTemplate &prepared, std::string_view response,
              std::string_view expected) {
    std::string error, result;
    ASSERT_TRUE(prepared.Render(response, &result, &error)) << error;
    EXPECT_EQ(result, expected);
  }
};

TEST_P(OutputEmitterTest, DisjointEnvelopeDialectsRunThroughNativeHooks) {
  const std::string request =
      R"({"messages":[{"role":"user","content":"Hi"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"x":{"type":"string"}}}}}]})";
  const std::string json =
      R"(<tool_call>{"name":"lookup","arguments":{"x":"世界 <tool_call> { literal }"}}</tool_call>)";
  const std::string xml =
      "<tool_call>\n<function=lookup>\n<parameter=x>\n世界 <tool_call> { literal }\n</parameter>\n</function>\n</tool_call>";
  const std::string record =
      R"({"type":"function","function":{"name":"lookup","arguments":"{\"x\":\"世界 <tool_call> { literal }\"}"}})";
  OutputFixture fixture;
  std::string error;
  ASSERT_TRUE(OutputProgram(kToolDialectsFixture, json, &fixture, &error))
      << error;
  fixture.response = "Answer";
  Expect(fixture, request, R"({"content":"Answer","reasoning":"","calls":[]})");
  for (const auto &wire : {json, xml}) {
    fixture.response = wire;
    const auto single =
        "{\"content\":\"\",\"reasoning\":\"\",\"calls\":[" + record + "]}";
    for (int chunk : {0, 1})
      Expect(fixture, request, single, chunk);
    fixture.response = wire + "\n" + wire;
    Expect(fixture, request,
           "{\"content\":\"\",\"reasoning\":\"\",\"calls\":[" + record + "," +
               record + "]}");
    fixture.response = "<think>R</think>A" + wire;
    Expect(fixture, request,
           "{\"content\":\"A\",\"reasoning\":\"R\",\"calls\":[" + record +
               "]}");
  }
  for (
      const auto &bad :
      {json + "\n" + xml, xml + "\n" + json,
       std::string(
           R"(<tool_call>{"name":"lookup","name":"bad","arguments":{}}</tool_call>)"),
       std::string("<tool_call><bogus/></tool_call>"),
       std::string("<tool_call>"),
       std::string(
           R"(<tool_call>{"name":"missing","arguments":{}}</tool_call>)")}) {
    fixture.response = bad;
    ExpectRejected(fixture, request);
  }
  // The native XML backend admits a parameterless unknown name. Preserve
  // this existing dialect contract; the JSON backend checks known names.
  std::string xml_only = kToolDialectsFixture;
  const std::string selection =
      "tool_call_format if tool_call_format is defined else 'xml'";
  xml_only.replace(xml_only.find(selection), selection.size(), "'xml'");
  OutputFixture legacy;
  ASSERT_TRUE(OutputProgram(
      xml_only, "<tool_call><function=missing></function></tool_call>", &legacy,
      &error))
      << error;
  const std::string legacy_result =
      R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"missing","arguments":"{}"}}]})";
  Expect(legacy, request, legacy_result);
  fixture.response = legacy.response;
  Expect(fixture, request, legacy_result);
  for (const auto &pending :
       {"<tool_call>", "<tool_call>\n<fun", "<tool_call>\n{"}) {
    fixture.response = pending;
    const auto limited = RunNativeOutput(fixture, request, GetParam(), 1, true);
    ASSERT_TRUE(limited.has_value());
    EXPECT_EQ(limited->exit, 0) << limited->error;
    EXPECT_NE(limited->output.find("\"tool_calls\":[]"), std::string::npos)
        << limited->output;
  }
}

TEST_P(OutputEmitterTest, JsonLikeValuesPreserveTypesAndRawBytes) {
  const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                     Required("TEST_WORKSPACE"))
                        .string();
  std::unique_ptr<PreparedTemplate> prepared;
  std::string error;
  ASSERT_TRUE(PreparedTemplate::Prepare(JsonLikeDecoder(), root,
                                        Required("TEST_TMPDIR"), GetParam(),
                                        &prepared, &error))
      << error;
  for (
      const auto &[wire, json] :
      std::vector<std::pair<std::string, std::string>>{
          {"{}", "{}"},
          // This wire also has a one-string preimage containing the unescaped
          // close/comma/key/open bytes. Lexical first-close means two entries.
          {"{a:~s~x~s~,b:~s~y~s~}", R"({"a":"x","b":"y"})"},
          {"{b:[true,~s~hello~s~],a:null}", R"({"b":[true,"hello"],"a":null})"},
          {"{z:{x:[],y:{}},a:[false,null,-0,1.2300,2E+03,~s~42~s~,~s~true~s~]}",
           R"({"z":{"x":[],"y":{}},"a":[false,null,-0,1.2300,2E+03,"42","true"]})"},
          {"{:~s~~s~, spaced key :\t42\n}",
           "{\"\":\"\",\" spaced key \":\t42\n}"},
          {"{é\\\":~s~雪\\n\n\"{[,]}>~s~}",
           "{\"é\\\\\\\"\":\"雪\\\\n\\n\\\"{[,]}>\"}"},
          {"{key:~s~literal ~s marker and true:null~s~}",
           R"({"key":"literal ~s marker and true:null"})"}}) {
    SCOPED_TRACE(wire);
    Expect(*prepared, wire, json);
  }
}

TEST_P(OutputEmitterTest, JsonLikeValuesLeaveCallerSuffixAtExactByteOffset) {
  // The multibyte prefix proves offsets are bytes. Distinct frames are inputs;
  // marker-like punctuation inside the raw payload does not end the object.
  Expect(JsonLikeDecoder(2, 10, "<q>", "</q>"), "é{k:<q>}[raw]</q>} trailing{",
         R"({"k":"}[raw]"})");
}

TEST_P(OutputEmitterTest, JsonLikeValuesRejectMalformedAndIncompleteInput) {
  const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                     Required("TEST_WORKSPACE"))
                        .string();
  std::unique_ptr<PreparedTemplate> prepared;
  std::string error;
  ASSERT_TRUE(PreparedTemplate::Prepare(JsonLikeDecoder(), root,
                                        Required("TEST_TMPDIR"), GetParam(),
                                        &prepared, &error))
      << error;
  for (const auto *wire : {"",
                           "[]",
                           " {a:1}",
                           "{",
                           "{a:1",
                           "{a:~s~open}",
                           "{a:1,a:2}",
                           "{a:[{x:1,x:2}]}",
                           "{a:1 b:2}",
                           "{a:1,}",
                           "{a:[1,]}",
                           "{a:[1 2]}",
                           "{a:[1}}",
                           "{a:{]}",
                           "{a:}",
                           "{a:01}",
                           "{a:True}",
                           "{a:1~s~x~s~}",
                           "{a:~s~x~s~1}",
                           "{a:~s~x~s~~s~y~s~}",
                           "{a:[1{}]}",
                           "{a:[true[]]}",
                           "{a:\"raw JSON string\"}",
                           "{a:/*comment*/1}",
                           "{a:NaN}",
                           "{a:1e}",
                           "{a:~s~first~s~tail~s~}"}) {
    SCOPED_TRACE(wire);
    std::string result = "unchanged";
    EXPECT_FALSE(prepared->Render(wire, &result, &error));
    EXPECT_EQ(result, "unchanged");
    EXPECT_FALSE(error.empty());
  }
  // A checked failure must not poison a subsequent invocation.
  Expect(*prepared, "{ok:true}", R"({"ok":true})");
}

TEST_P(OutputEmitterTest, JsonLikeValuesCheckBeginAndNonemptyFrames) {
  const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                     Required("TEST_WORKSPACE"))
                        .string();
  for (const auto &product :
       {JsonLikeDecoder(2), JsonLikeDecoder(3), JsonLikeDecoder(0, 0, "", "q"),
        JsonLikeDecoder(0, 0, "q", "")}) {
    std::unique_ptr<PreparedTemplate> prepared;
    std::string error, result = "unchanged";
    ASSERT_TRUE(PreparedTemplate::Prepare(
        product, root, Required("TEST_TMPDIR"), GetParam(), &prepared, &error))
        << error;
    EXPECT_FALSE(prepared->Render("{}", &result, &error));
    EXPECT_EQ(result, "unchanged");
    EXPECT_FALSE(error.empty());
  }
}

TEST_P(OutputEmitterTest, InklingOriginalMessageFramesRunPublicCallbacks) {
  const auto root = std::filesystem::path(Required("TEST_SRCDIR")) /
                    Required("TEST_WORKSPACE");
  std::ifstream file(root / "lib/text/inkling2/templates/53a9035f.jinja");
  ASSERT_TRUE(file.good());
  const std::string source((std::istreambuf_iterator<char>(file)), {});
  OutputFixture empty_history;
  std::string prepare_error;
  ASSERT_TRUE(OutputProgram(
      source, "<|message_model|><|content_text|>Hello é<|end_message|>",
      &empty_history, &prepare_error))
      << prepare_error;
  // The native chat transport requires a nonempty history before callbacks.
  const auto empty =
      RunNativeOutput(empty_history, R"({"messages":[]})", GetParam(), 1);
  ASSERT_TRUE(empty.has_value());
  EXPECT_EQ(empty->exit, 1);
  EXPECT_TRUE(empty->output.empty());
  EXPECT_NE(empty->error.find("must contain at least one message"),
            std::string::npos);
  for (
      const std::string response :
      {"<|message_model|><|content_text|>Hello é<|end_message|>",
       "<|message_model|><|content_text|>Hello é<|end_message|><|content_model_end_sampling|>",
       "<|message_model|><|content_thinking|>Think é<|end_message|>"
       "<|message_model|><|content_text|>Hello é<|end_message|>"}) {
    OutputFixture fixture;
    std::string error;
    ASSERT_TRUE(OutputProgram(source, response, &fixture, &error)) << error;
    for (const std::string request :
         {R"({"messages":[{"role":"user","content":"Hi"}]})",
          R"({"messages":[{"role":"system","content":"Be brief"}]})"}) {
      const auto result = RunNativeOutput(fixture, request, GetParam(), 1);
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result->exit, 0) << result->error;
      const auto report =
          iree_make_string_view(result->output.data(), result->output.size());
      EXPECT_EQ(JsonString(report, "content"), "Hello é");
      EXPECT_EQ(JsonString(report, "reasoning_content"),
                response.find("Think") == std::string::npos ? "" : "Think é");
    }
    // Empty histories remain supported by the generated callback buffer ABI.
    // Preserve the original content/reasoning expectations at that boundary.
    Expect(static_cast<const GeneratedTemplate &>(fixture),
           R"({"messages":[]})",
           response.find("Think") == std::string::npos
               ? R"({"content":"Hello é","reasoning":"","calls":[]})"
               : R"({"content":"Hello é","reasoning":"Think é","calls":[]})");
  }
}

TEST_P(OutputEmitterTest, InklingNamedJsonCallsUseOriginalNativeFormatter) {
  const auto root = std::filesystem::path(Required("TEST_SRCDIR")) /
                    Required("TEST_WORKSPACE");
  std::ifstream input(root / "lib/text/inkling2/templates/53a9035f.jinja");
  ASSERT_TRUE(input);
  const std::string source((std::istreambuf_iterator<char>(input)), {});
  const std::string prefix =
      "<|message_model|>lookup<|content_invoke_tool_json|>";
  const std::string suffix = "<|end_message|>";
  const std::string wire =
      prefix + R"({"name":"lookup","args":{"z":"é","a":1}})" + suffix;
  const std::string request =
      R"({"messages":[{"role":"user","content":"Hi"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"z":{"type":"string"},"a":{"type":"integer"}}}}}]})";
  OutputFixture fixture;
  std::string error;
  ASSERT_TRUE(OutputProgram(source, wire, &fixture, &error)) << error;
  fixture.native_tools = true;
  const std::string record =
      R"({"type":"function","function":{"name":"lookup","arguments":"{\"z\":\"é\",\"a\":1}"}})";
  const auto single =
      "{\"content\":\"\",\"reasoning\":\"\",\"calls\":[" + record + "]}";
  for (int chunk : {0, 1})
    Expect(fixture, request, single, chunk);
  fixture.response = wire + wire;
  Expect(fixture, request,
         "{\"content\":\"\",\"reasoning\":\"\",\"calls\":[" + record + "," +
             record + "]}");
  for (const auto &bad :
       {R"({"name":"different","args":{}})", R"({"name":"lookup","args":"{}"})",
        R"({"name":"lookup","args":[]})", R"({"name":"lookup","args":null})",
        R"({"name":"lookup","args":1})", R"({"name":"lookup"})"}) {
    fixture.response = prefix + bad + suffix;
    const auto rejected = RunNativeOutput(fixture, request, GetParam(), 1);
    ASSERT_TRUE(rejected.has_value());
    EXPECT_NE(rejected->exit, 0) << bad;
  }
}

TEST_P(OutputEmitterTest, PairedPipeFramesRunThroughPublicStreamCallbacks) {
  const std::string source =
      "{% for m in messages %}{% if m.role == 'assistant' %}{{ '<reply>' }}"
      "{% if m.reasoning_content %}"
      "{{ '<|trace>public\\n'+m.reasoning_content+'\\n<trace|>' }}{% endif %}"
      "{{ m.content }}{{ '</turn>' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<reply>' }}{% endif %}";
  OutputFixture fixture;
  std::string error;
  ASSERT_TRUE(
      OutputProgram(source, "<|trace>public\nR<trace|>A", &fixture, &error))
      << error;
  const auto result = RunNativeOutput(
      fixture, R"({"messages":[{"role":"user","content":"a"}]})", GetParam(),
      1);
  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->exit, 0) << result->error;
  const auto report =
      iree_make_string_view(result->output.data(), result->output.size());
  EXPECT_EQ(JsonString(report, "content"), "A");
  EXPECT_EQ(JsonString(report, "reasoning_content"), "R");
  EXPECT_EQ(JsonString(report, "checkpoint"),
            "<reply><|trace>public\nR\n<trace|>A</turn>");
}

TEST_P(OutputEmitterTest,
       JsonLikeOriginalSourceRunsPublicCallbacksAtEveryByte) {
  const std::string source =
      R"JINJA({%- macro format_argument(argument, escape_keys=True) -%}
    {%- if argument is none -%}
        {{- 'null' -}}
    {%- elif argument is string -%}
        {{- '~s~' + argument + '~s~' -}}
    {%- elif argument is boolean -%}
        {{- 'true' if argument else 'false' -}}
    {%- elif argument is mapping -%}
        {{- '{' -}}
        {%- set ns = namespace(found_first=false) -%}
        {%- for key, value in argument | dictsort -%}
            {%- if ns.found_first %},{% endif -%}
            {%- set ns.found_first = true -%}
            {%- if escape_keys -%}
                {{- '~s~' + key + '~s~' -}}
            {%- else -%}
                {{- key -}}
            {%- endif -%}
            :{{- format_argument(value, escape_keys=escape_keys) -}}
        {%- endfor -%}
        {{- '}' -}}
    {%- elif argument is sequence -%}
        {{- '[' -}}
        {%- for item in argument -%}
            {{- format_argument(item, escape_keys=escape_keys) -}}
            {%- if not loop.last %},{% endif -%}
        {%- endfor -%}
        {{- ']' -}}
    {%- else -%}
        {{- argument -}}
    {%- endif -%}
{%- endmacro -%})JINJA" +
      std::string(
          "{% for m in messages %}{% if m.role == 'assistant' %}"
          "{{ '<reply>' }}{% if m.content is string %}{{ m.content }}{% endif %}"
          "{% if m.tool_calls %}{% for c in m.tool_calls %}"
          "{{ '<call>run:'+c.function.name+'{' }}"
          "{% if c.function.arguments is mapping %}"
          "{% set state=namespace(first=true) %}"
          "{% for k,v in c.function.arguments|dictsort %}"
          "{% if not state.first %},{% endif %}{% set state.first=false %}"
          "{{ k }}:{{ format_argument(v,escape_keys=False) }}{% endfor %}"
          "{% elif c.function.arguments is string %}{{ c.function.arguments[1:-1] }}{% endif %}"
          "{{ '}<call/>' }}{% endfor %}{% endif %}{{ '</turn>' }}"
          "{% endif %}{% endfor %}"
          "{% if add_generation_prompt %}{{ '<reply>' }}{% endif %}");
  OutputFixture fixture;
  std::string error;
  ASSERT_TRUE(OutputProgram(
      source, "<call>run:lookup{b:[true,~s~42~s~,null],extra:{x:1}}<call/>",
      &fixture, &error))
      << error;
  const auto result = RunNativeOutput(
      fixture,
      R"({"messages":[{"role":"user","content":"a"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}]})",
      GetParam(), 1);
  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->exit, 0) << result->error;
  const auto report =
      iree_make_string_view(result->output.data(), result->output.size());
  EXPECT_EQ(JsonString(report, "prompt"), "<reply>");
  EXPECT_EQ(JsonString(report, "content"), "");
  EXPECT_EQ(
      JsonString(report, "checkpoint"),
      R"(<reply><call>run:lookup{"b":[true,"42",null],"extra":{"x":1}}<call/></turn>)");
  EXPECT_NE(result->output.find("lookup"), std::string::npos);
}

TEST_P(OutputEmitterTest,
       JsonLikePublicParserPreservesTypedCallsAndTransaction) {
  const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                     Required("TEST_WORKSPACE"))
                        .string();
  for (bool truncated : {false, true}) {
    std::unique_ptr<PreparedTemplate> prepared;
    std::string error;
    ASSERT_TRUE(PreparedTemplate::Prepare(JsonLikeParser(truncated), root,
                                          Required("TEST_TMPDIR"), GetParam(),
                                          &prepared, &error))
        << error;
    Expect(*prepared, " \n", "[]");
    Expect(
        *prepared,
        "<call>run:lookup{b:[true,~s~42~s~,{extra:null}],s:~s~}<call/>~s~}<call/>\n"
        "<call>run:lookup{}<call/>",
        R"([{"type":"function","function":{"name":"lookup","arguments":"{\"b\":[true,\"42\",{\"extra\":null}],\"s\":\"}<call/>\"}"}},{"type":"function","function":{"name":"lookup","arguments":"{}"}}])");
    for (const auto *wire :
         {"<call>run:unknown{}<call/>", "<call>run:lookup{a:1,a:2}<call/>",
          "<call>run:lookup{}", "<call>run:lookup{a:~s~unfinished",
          "<call>run:lookup{}<call/><call>run:lookup{a:1,}<call/>",
          "<call>run:lookup{}<call/>trailing",
          "<call>run:lookup{}<call/> <call>"}) {
      SCOPED_TRACE(wire);
      std::string result = "unchanged";
      EXPECT_FALSE(prepared->Render(wire, &result, &error));
      EXPECT_EQ(result, "unchanged");
      EXPECT_FALSE(error.empty());
    }
  }
}

TEST_P(OutputEmitterTest, CallNotationQuotedNestedValuesAndErrors) {
  const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                     Required("TEST_WORKSPACE"))
                        .string();
  const std::string schemas =
      R"([{"type":"function","function":{"name":"f","parameters":{"properties":{"s":{"type":"number"},"j":{},"b":{},"n":{},"v":{}} ,"required":["absent"]}}},{"function":{"name":"g"}}])";
  for (bool truncated : {false, true}) {
    std::unique_ptr<PreparedTemplate> prepared;
    std::string error;
    ASSERT_TRUE(PreparedTemplate::Prepare(
        CallNotationParser(schemas, truncated), root, Required("TEST_TMPDIR"),
        GetParam(), &prepared, &error))
        << error;
    Expect(*prepared, "", "[]");
    Expect(*prepared, " \n", "[]");
    Expect(*prepared, "<invoke>[]</invoke>", "[]");
    Expect(
        *prepared, "<invoke>[f(), g()]</invoke>",
        R"([{"type":"function","function":{"name":"f","arguments":"{}"}},{"type":"function","function":{"name":"g","arguments":"{}"}}])");
    Expect(
        *prepared,
        R"WIRE(<invoke>[f(s='a, (b) \' \\ \n\r]</invoke>', j={"x":[")",true,null]}, b=True, n=None, v=-2.5)]</invoke>)WIRE",
        R"JSON([{"type":"function","function":{"name":"f","arguments":"{\"s\":\"a, (b) ' \\\\ \\n\\r]</invoke>\",\"j\":{\"x\":[\")\",true,null]},\"b\":true,\"n\":null,\"v\":-2.5}"}}])JSON");
    std::unique_ptr<PreparedTemplate> alternate;
    ASSERT_TRUE(PreparedTemplate::Prepare(
        CallNotationParser(schemas, truncated, "; "), root,
        Required("TEST_TMPDIR"), GetParam(), &alternate, &error))
        << error;
    Expect(
        *alternate, "<invoke>[f(b=True; n=None); g()]</invoke>",
        R"([{"type":"function","function":{"name":"f","arguments":"{\"b\":true,\"n\":null}"}},{"type":"function","function":{"name":"g","arguments":"{}"}}])");
    std::unique_ptr<PreparedTemplate> literal_prefix;
    ASSERT_TRUE(PreparedTemplate::Prepare(
        CallNotationParser(schemas, truncated, ", ", "Dispatch[", "]End"), root,
        Required("TEST_TMPDIR"), GetParam(), &literal_prefix, &error))
        << error;
    Expect(*literal_prefix, "Dispatch[f()]End",
           R"([{"type":"function","function":{"name":"f","arguments":"{}"}}])");
    std::unique_ptr<PreparedTemplate> leading_space;
    ASSERT_TRUE(PreparedTemplate::Prepare(
        CallNotationParser(schemas, truncated, ", ", "\nDispatch[", "]End"),
        root, Required("TEST_TMPDIR"), GetParam(), &leading_space, &error))
        << error;
    Expect(*leading_space, "\nDispatch[f()]End",
           R"([{"type":"function","function":{"name":"f","arguments":"{}"}}])");
    for (const char *wire :
         {"<invoke>[unknown()]</invoke>", "<invoke>[f(extra=1)]</invoke>",
          "<invoke>[f(s='bad\\q')]</invoke>",
          "<invoke>[f(s='unfinished)]</invoke>",
          "<invoke>[f(j={\"x\":[1,]})]</invoke>",
          "<invoke>[f(b=true)]</invoke>",
          "<invoke>[f(b=True, b=False)]</invoke>", "<invoke>[f(), ]</invoke>",
          "<invoke>[f(b=True, )]</invoke>", "<invoke>[f()]",
          "<invoke>[f()]</invoke>tail"}) {
      SCOPED_TRACE(wire);
      std::string result = "unchanged";
      EXPECT_FALSE(prepared->Render(wire, &result, &error));
      EXPECT_EQ(result, "unchanged");
      EXPECT_FALSE(error.empty());
    }
  }
}

TEST_P(OutputEmitterTest,
       CallNotationUsesUniqueRequestedNamesWithoutIdentifierRules) {
  const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                     Required("TEST_WORKSPACE"))
                        .string();
  for (
      const auto &[schemas, wire, expected] :
      std::vector<std::tuple<std::string, std::string, std::string>>{
          {R"([{"function":{"name":"f(a=1), g"}}])",
           "<invoke>[f(a=1), g()]</invoke>",
           R"([{"type":"function","function":{"name":"f(a=1), g","arguments":"{}"}}])"},
          {R"([{"function":{"name":"測試(名>","parameters":{"properties":{"x=y, z>":{}}}}}])",
           "<invoke>[測試(名>(x=y, z>=True)]</invoke>",
           R"([{"type":"function","function":{"name":"測試(名>","arguments":"{\"x=y, z>\":true}"}}])"},
          {R"ROW([{"function":{"name":"f","parameters":{"properties":{")":{},"a":{}}}}}])ROW",
           R"ROW(<invoke>[f()=1, a=2)]</invoke>)ROW",
           R"ROW([{"type":"function","function":{"name":"f","arguments":"{\")\":1,\"a\":2}"}}])ROW"},
          {R"ROW([{"function":{"name":"f","parameters":{"properties":{")":{},"a":{}}}}}])ROW",
           R"ROW(<invoke>[f(a=2, )=1)]</invoke>)ROW",
           R"ROW([{"type":"function","function":{"name":"f","arguments":"{\"a\":2,\")\":1}"}}])ROW"},
          {R"ROW([{"function":{"name":"]</invoke>f"}},{"function":{"name":"g"}}])ROW",
           R"ROW(<invoke>[]</invoke>f(), g()]</invoke>)ROW",
           R"ROW([{"type":"function","function":{"name":"]</invoke>f","arguments":"{}"}},{"type":"function","function":{"name":"g","arguments":"{}"}}])ROW"},
          {R"ROW([{"function":{"name":"]</invoke>f"}},{"function":{"name":"g"}}])ROW",
           R"ROW(<invoke>[g(), ]</invoke>f()]</invoke>)ROW",
           R"ROW([{"type":"function","function":{"name":"g","arguments":"{}"}},{"type":"function","function":{"name":"]</invoke>f","arguments":"{}"}}])ROW"},
          {R"([{"function":{"name":"f"}},{"function":{"name":"f(a=1), g"}},{"function":{"name":"g"}}])",
           "<invoke>[f(a=1), g()]</invoke>", ""},
          {R"([{"function":{"name":"f","parameters":{"properties":{"x":{},"x=y, z":{}}}}}])",
           "<invoke>[f(x=y, z=1)]</invoke>", ""},
          {R"([{"function":{"name":"f"}},{"function":{"name":"f"}}])",
           "<invoke>[f()]</invoke>", ""}}) {
    SCOPED_TRACE(wire);
    std::unique_ptr<PreparedTemplate> prepared;
    std::string error;
    ASSERT_TRUE(PreparedTemplate::Prepare(CallNotationParser(schemas, false),
                                          root, Required("TEST_TMPDIR"),
                                          GetParam(), &prepared, &error))
        << error;
    if (!expected.empty()) {
      Expect(*prepared, wire, expected);
    } else {
      std::string result = "unchanged";
      EXPECT_FALSE(prepared->Render(wire, &result, &error));
      EXPECT_EQ(result, "unchanged");
      EXPECT_FALSE(error.empty());
    }
  }
}

TEST(OutputEmitterFacts, JsonLikeFixedHookComparesExactSourceFrames) {
  for (int change = 0; change < 7; ++change) {
    TextFormatAnalysis analysis;
    analysis.alternatives.emplace_back().tools = JsonLikeFormat();
    auto other = analysis.alternatives.front();
    switch (change) {
    case 0:
      other.tools.open += " ";
      break;
    case 1:
      other.tools.close += " ";
      break;
    case 2:
      other.tools.tagged.before_name += " ";
      break;
    case 3:
      other.tools.tagged.after_arguments += " ";
      break;
    case 4:
      other.tools.tagged.value_codec.string_open += " ";
      break;
    case 5:
      other.tools.tagged.value_codec.string_close += " ";
      break;
    case 6:
      other.tools.tagged.value_codec.trim = true;
      break;
    }
    analysis.alternatives.push_back(other);
    GeneratedTemplate output;
    output.source = "unchanged";
    Diagnostic diagnostic;
    EXPECT_FALSE(EmitOutputParser("incompatible-like.jinja", analysis, &output,
                                  &diagnostic));
    EXPECT_EQ(output.source, "unchanged");
    EXPECT_FALSE(diagnostic.message.empty());
  }
}

TEST(OutputEmitterFacts, JsonLikeNeedsFinalizedFramesBeforePublication) {
  TextFormatAnalysis analysis;
  analysis.alternatives.emplace_back().tools.kind =
      TextToolKind::JsonLikeMapping;
  GeneratedTemplate output;
  output.source = "unchanged";
  output.entrypoint = "sentinel";
  Diagnostic diagnostic;
  EXPECT_FALSE(EmitOutputParser("unfinished-json-like.jinja", analysis, &output,
                                &diagnostic));
  EXPECT_EQ(diagnostic.message,
            "output emission needs finalized JSON-like framing");
  EXPECT_EQ(output.source, "unchanged");
  EXPECT_EQ(output.entrypoint, "sentinel");
}

TEST(OutputEmitterFacts, RejectsMalformedJsonWireWithoutChangingOutput) {
  TextFormatAnalysis analysis;
  analysis.alternatives.emplace_back().tools.kind = TextToolKind::JsonEnvelope;
  GeneratedTemplate output;
  output.source = "preserved output";
  output.entrypoint = "preserved.entrypoint";
  Diagnostic diagnostic;
  for (int defect : {0, 1, 2}) {
    auto &tools = analysis.alternatives[0].tools;
    tools.kind = TextToolKind::JsonEnvelope;
    tools.json_argument_wire.reset();
    if (defect == 1) {
      tools.kind = TextToolKind::None;
      tools.json_argument_wire = TextJsonArgumentWire::RawJson;
    } else if (defect == 2) {
      tools.json_argument_wire = static_cast<TextJsonArgumentWire>(99);
    }
    EXPECT_FALSE(EmitOutputParser("malformed-facts.jinja", analysis, &output,
                                  &diagnostic));
    EXPECT_EQ(diagnostic.message,
              defect == 2 ? "invalid finalized JSON argument wire"
                          : "output emission needs finalized JSON wire facts");
    EXPECT_EQ(output.source, "preserved output");
    EXPECT_EQ(output.entrypoint, "preserved.entrypoint");
  }
}

TEST_P(OutputEmitterTest, BoundedMarkersUtf8AndTerminalToolSuffix) {
  Expect(Scanner("<reason>", "</reason>", "<invoke>", 0, 1, 0, 1, 7, 1),
         "Answer <inv", "Answer ");
  Expect(Scanner("<reason>", "</reason>", "<invoke>", 7, 1, 0, 0, 7, 1),
         "Answer <inv", "");
  Expect(Scanner("<reason>", "</reason>", "<invoke>", 7, 1, 0, 0, 7, 1),
         "Answer <invoke>{}", "");
  Expect(Scanner("", "", "", 0, 1, 0, 1, 1, 1), std::string("a\xe2\x82", 3),
         "a");
  Expect(Scanner("", "", "", 1, 1, 0, 0, 1, 1), std::string("a\xe2\x82", 3),
         "");
  Expect(Scanner("", "", "", 1, 1, 0, 1, 4, 1), "a\xe2\x82\xac",
         "\xe2\x82\xac");
  Expect(Scanner("", "", "", 1, 1, 1, 1, 3, 1), std::string("a\xe2\x82", 3),
         std::string("\xe2\x82", 2));
  Expect(Scanner("<reason>", "</reason>", "<invoke>", 0, 1, 1, 1, 4, 1), "<inv",
         "<inv");
}

TEST_P(OutputEmitterTest,
       CallNotationStreamingLeavesEveryToolByteForFinalParser) {
  const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                     Required("TEST_WORKSPACE"))
                        .string();
  std::unique_ptr<PreparedTemplate> scanner;
  std::string error;
  ASSERT_TRUE(PreparedTemplate::Prepare(RuntimeScanner("", "", "<invoke>["),
                                        root, Required("TEST_TMPDIR"),
                                        GetParam(), &scanner, &error))
      << error;
  const std::string wire =
      R"WIRE(<invoke>[f(s='escaped\'quote, ]</invoke>', j={"x":[")",1]})]</invoke>)WIRE";
  for (size_t size = 0; size <= wire.size(); ++size) {
    SCOPED_TRACE(size);
    Expect(*scanner, ScannerInput(0, 1, 0, 0, 0, 1, wire.substr(0, size)), "");
    if (size >= std::string("<invoke>[").size())
      Expect(*scanner, ScannerInput(0, 1, 1, 0, 0, 1, wire.substr(0, size)),
             "");
  }
}

TEST_P(OutputEmitterTest, OptionalOpenRequiresExplicitReasoningFrame) {
  Expect(Scanner("<reason>", "</reason>", "<invoke>", 0, 3, 0, 1, 5, 1),
         "plain", "plain");
  Expect(Scanner("<reason>", "</reason>", "<invoke>", 0, 3, 0, 1, 5, 1),
         "<reaX", "<reaX");
  Expect(Scanner("<reason>", "</reason>", "<invoke>", 0, 3, 1, 1, 4, 1), "<rea",
         "<rea");
  // An already-open reasoning prefix remains reasoning without a new marker.
  Expect(Scanner("<reason>", "</reason>", "<invoke>", 0, 2, 0, 2, 5, 2),
         "plain", "plain");
  Expect(Scanner("<reason>", "</reason>", "<invoke>", 0, 3, 0, 0, 0, 3), "<rea",
         "");
  Expect(Scanner("<reason>", "</reason>", "<invoke>", 0, 3, 0, 0, 8, 4),
         "<reason>\nbody", "<reason>");
  Expect(Scanner("<reason>", "</reason>", "<invoke>", 8, 4, 0, 0, 9, 260),
         "<reason>\nbody", "\n");
  Expect(Scanner("<reason>", "</reason>", "<invoke>", 9, 260, 0, 2, 13, 2),
         "<reason>\nbody", "body");
  Expect(Scanner("<reason>", "</reason>", "<invoke>", 0, 2, 0, 0, 9, 5),
         "</reason>\n\ntext", "</reason>");
  Expect(Scanner("<reason>", "</reason>", "<invoke>", 9, 5, 0, 0, 10, 261),
         "</reason>\n\ntext", "\n");
  Expect(Scanner("<reason>", "</reason>", "<invoke>", 10, 261, 0, 0, 11, 517),
         "</reason>\n\ntext", "\n");
  Expect(Scanner("<reason>", "</reason>", "<invoke>", 11, 517, 0, 1, 15, 1),
         "</reason>\n\ntext", "text");
  Expect(Scanner("<reason>", "</reason>", "<invoke>", 0, 261, 0, 1, 1, 1), "x",
         "x");
  // No-progress preserves framing progress and the generated format identity.
  Expect(Scanner("<reason>", "</reason>", "<invoke>", 0, 4294967557, 0, 0, 0,
                 4294967557),
         "<inv", "");
  // Both immutable completion flags survive advancement and no-progress.
  Expect(Scanner("", "", "", 0, 25, 0, 1, 5, 25), "plain", "plain");
  Expect(Scanner("<reason>", "</reason>", "<invoke>", 0, 4294967581, 0, 0, 0,
                 4294967581),
         "<inv", "");
}

TEST_P(OutputEmitterTest, EveryMarkerAndUtf8SplitPreservesCursorAndFinalTail) {
  std::string error;
  const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                     Required("TEST_WORKSPACE"))
                        .string();
  std::unique_ptr<PreparedTemplate> markers, utf8;
  ASSERT_TRUE(PreparedTemplate::Prepare(
      RuntimeScanner("<reason>", "</reason>", "<invoke>"), root,
      Required("TEST_TMPDIR"), GetParam(), &markers, &error))
      << error;
  ASSERT_TRUE(PreparedTemplate::Prepare(RuntimeScanner("", "", ""), root,
                                        Required("TEST_TMPDIR"), GetParam(),
                                        &utf8, &error))
      << error;
  auto scan = [&](bool marked, int64_t previous, int64_t state, int phase,
                  int64_t kind, int64_t end, int64_t next,
                  std::string_view response, std::string_view expected) {
    SCOPED_TRACE("phase=" + std::to_string(phase));
    Expect(marked ? *markers : *utf8,
           ScannerInput(previous, state, phase, kind, end, next, response),
           expected);
  };

  struct Marker {
    std::string_view bytes;
    int64_t initial, visible, final_state, complete_end, complete_state;
  };
  for (const auto &marker :
       {Marker{"<reason>", 3, 1, 1, 8, 4}, Marker{"</reason>", 2, 2, 2, 9, 5},
        Marker{"<invoke>", 1, 1, 1, 0, 1}}) {
    for (size_t size = 1; size < marker.bytes.size(); ++size) {
      SCOPED_TRACE(std::string(marker.bytes) +
                   " split=" + std::to_string(size));
      const auto prefix = marker.bytes.substr(0, size);
      scan(true, 0, marker.initial, 0, 0, 0, marker.initial, prefix, "");
      scan(true, 0, marker.initial, 1, marker.visible, size, marker.final_state,
           prefix, prefix);
    }
    // The growing buffer can now complete the held marker using the identical
    // cursor/state. A complete tool opener still belongs to parse_tools.
    scan(true, 0, marker.initial, 0, 0, marker.complete_end,
         marker.complete_state, marker.bytes,
         marker.bytes.substr(0, marker.complete_end));
  }
  for (std::string_view codepoint :
       {std::string_view("\xc3\xa9"), std::string_view("\xe2\x82\xac"),
        std::string_view("\xf0\x9f\x98\x80")}) {
    for (size_t size = 1; size < codepoint.size(); ++size) {
      SCOPED_TRACE("UTF8 width=" + std::to_string(codepoint.size()) +
                   " split=" + std::to_string(size));
      const auto tail = codepoint.substr(0, size);
      const std::string response = "a" + std::string(tail);
      scan(false, 1, 1, 0, 0, 1, 1, response, "");
      scan(false, 1, 1, 1, 1, response.size(), 1, response, tail);
    }
    scan(false, 1, 1, 0, 1, 1 + codepoint.size(), 1,
         "a" + std::string(codepoint), codepoint);
  }
}

TEST_P(OutputEmitterTest, MessageEntriesWaitAtomicallyAndPreserveState) {
  const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                     Required("TEST_WORKSPACE"))
                        .string();
  std::unique_ptr<PreparedTemplate> scanner;
  std::string error;
  ASSERT_TRUE(PreparedTemplate::Prepare(
      RuntimeScanner(" to=thought|", "{done}", " to=", "Header", " to=answer|"),
      root, Required("TEST_TMPDIR"), GetParam(), &scanner, &error))
      << error;
  constexpr int64_t facts = (int64_t{3} << 32) | 24;
  auto scan = [&](int64_t raw, int phase, int64_t kind, int64_t end,
                  int64_t next, std::string_view wire,
                  std::string_view visible) {
    Expect(*scanner,
           ScannerInput(0, facts | raw, phase, kind, end, facts | next, wire),
           visible);
  };
  struct Marker {
    const char *bytes;
    int64_t state, next;
  };
  for (const auto &m :
       {Marker{"Header", 7, 6}, Marker{" to=thought|", 6, 35},
        Marker{" to=answer|", 6, 1}, Marker{"{done}", 34, 39}}) {
    const std::string_view bytes(m.bytes);
    for (size_t n = 0; n < bytes.size(); ++n) {
      SCOPED_TRACE(std::string(bytes) + " prefix=" + std::to_string(n));
      scan(m.state, 0, 0, 0, m.state, bytes.substr(0, n), "");
      // Mandatory entry/header fragments cannot become empty payload at EOF.
      if (m.state == 6 || m.state == 7) {
        std::string result, diagnostic;
        EXPECT_FALSE(
            scanner->Render(ScannerInput(0, facts | m.state, 1, 0, 0,
                                         facts | m.state, bytes.substr(0, n)),
                            &result, &diagnostic));
      }
    }
    scan(m.state, 0, 0, bytes.size(), m.next, bytes, bytes);
  }
  scan(6, 0, 0, 0, 6, " to=lookup|payload", "");
  scan(1, 0, 1, 16, 1, " to=thought|data", " to=thought|data");
  for (const auto &wire : {" to=thought|", "wrong"}) {
    std::string result, diagnostic;
    EXPECT_FALSE(
        scanner->Render(ScannerInput(0, facts | 38, 1, 0, 0, facts | 38, wire),
                        &result, &diagnostic));
  }
}

constexpr std::string_view kMessageToolsSource =
    "{% for m in messages %}{% if m.role=='assistant' %}"
    "{% if m.reasoning_content %}Header to=thought|{{ m.reasoning_content }}{done}{% endif %}"
    "{% if m.tool_calls %}{% for c in m.tool_calls %}"
    "Header to={{ c.function.name }}|<calls><invoke name=\"{{ c.function.name }}\">"
    "{% for k,v in c.function.arguments.items() %}<arg name=\"{{ k }}\">{{ v | tojson }}</arg>{% endfor %}"
    "</invoke></calls>{% if loop.last %}{turn}{% else %}{next}{% endif %}"
    "{% endfor %}{% else %}Header to=answer|{{ m.content }}{turn}{% endif %}"
    "{% endif %}{% endfor %}{% if add_generation_prompt %}Header{% endif %}";

TEST_P(OutputEmitterTest, MessageToolNamesEndingsAndCompletionFollowSource) {
  struct Case {
    const char *wire, *reason, *content, *calls, *checkpoint;
  };
  for (
      const auto &row :
      {Case{" to=answer|plain", "", "plain", "[]",
            "Header to=answer|plain{turn}"},
       Case{
           " to=f|<calls><invoke name=\"f\"><arg name=\"b\">true</arg></invoke></calls>",
           "", "",
           R"([{"type":"function","function":{"name":"f","arguments":"{\"b\":true}"}}])",
           "Header to=f|<calls><invoke name=\"f\"><arg name=\"b\">true</arg></invoke></calls>{turn}"},
       Case{
           " to=thought|why{done}Header to=f|<calls><invoke name=\"f\"><arg name=\"b\">true</arg></invoke></calls>{next}Header to=g|<calls><invoke name=\"g\"><arg name=\"b\">\"yes\"</arg></invoke></calls>{turn}",
           "why", "",
           R"([{"type":"function","function":{"name":"f","arguments":"{\"b\":true}"}},{"type":"function","function":{"name":"g","arguments":"{\"b\":\"yes\"}"}}])",
           "Header to=thought|why{done}Header to=f|<calls><invoke name=\"f\"><arg name=\"b\">true</arg></invoke></calls>{next}Header to=g|<calls><invoke name=\"g\"><arg name=\"b\">\"yes\"</arg></invoke></calls>{turn}"}}) {
    SCOPED_TRACE(row.wire);
    OutputFixture fixture;
    std::string error;
    ASSERT_TRUE(OutputProgram(kMessageToolsSource, row.wire, &fixture, &error))
        << error;
    for (int chunk : {0, 1}) {
      const auto result =
          RunNativeOutput(fixture, kXmlRequest, GetParam(), chunk);
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result->exit, 0) << result->error;
      const auto report =
          iree_make_string_view(result->output.data(), result->output.size());
      EXPECT_EQ(JsonString(report, "content"), row.content);
      EXPECT_EQ(JsonString(report, "reasoning_content"), row.reason);
      EXPECT_EQ(JsonString(report, "checkpoint"), row.checkpoint);
      ExpectNativeReport(fixture, *result,
                         "{\"content\":" + JsonQuote(row.content) +
                             ",\"reasoning\":" + JsonQuote(row.reason) +
                             ",\"calls\":" + row.calls + "}");
    }
  }
  for (
      const char *wire :
      {" to=f|<calls><invoke name=\"g\"></invoke></calls>",
       " to=f|<calls><invoke name=\"f\"></invoke></calls>{next}",
       " to=f|<calls><invoke name=\"f\"></invoke></calls>{turn}Header to=g|<calls><invoke name=\"g\"></invoke></calls>",
       " to=f|<calls><invoke name=\"f\"></invoke></calls>junk"}) {
    OutputFixture fixture;
    std::string error;
    ASSERT_TRUE(OutputProgram(kMessageToolsSource, wire, &fixture, &error))
        << error;
    const auto result = RunNativeOutput(fixture, kXmlRequest, GetParam(), 1);
    ASSERT_TRUE(result.has_value());
    EXPECT_NE(result->exit, 0);
    EXPECT_TRUE(result->output.empty());
  }
  // Rejection is derived from renamed source recipients, only for requested
  // prospective calls. Ordinary noncolliding names remain admitted.
  for (const char *name : {"thought", "answer"}) {
    OutputFixture fixture;
    std::string error;
    ASSERT_TRUE(OutputProgram(kMessageToolsSource, " to=answer|plain", &fixture,
                              &error))
        << error;
    const std::string request =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":" +
        JsonQuote(name) +
        ",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]}";
    const auto result = RunNativeOutput(fixture, request, GetParam(), 1);
    ASSERT_TRUE(result.has_value());
    EXPECT_NE(result->exit, 0);
    EXPECT_TRUE(result->output.empty());
  }
}

TEST_P(OutputEmitterTest, MessageFinalLiteralCannotOmitMandatoryFraming) {
  auto source = std::string(kMessageToolsSource);
  const auto final_at = source.find("{% if loop.last %}{turn}");
  ASSERT_NE(final_at, std::string::npos);
  source.insert(final_at + std::string("{% if loop.last %}").size(),
                "required");
  constexpr std::string_view core =
      " to=f|<calls><invoke name=\"f\"><arg name=\"b\">true</arg></invoke></calls>";
  for (bool complete : {false, true}) {
    OutputFixture fixture;
    std::string error;
    const auto wire = std::string(core) + (complete ? "required{turn}" : "");
    ASSERT_TRUE(OutputProgram(source, wire, &fixture, &error)) << error;
    // The actual EOS piece is only {turn}, not the longer source suffix.
    fixture.frame_suffix = "{turn}";
    const auto result = RunNativeOutput(fixture, kXmlRequest, GetParam(), 1);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->exit, complete ? 0 : 1) << result->error;
    if (complete) {
      const auto report =
          iree_make_string_view(result->output.data(), result->output.size());
      EXPECT_EQ(JsonString(report, "checkpoint"), "Header" + wire);
    } else {
      EXPECT_TRUE(result->output.empty());
    }
  }
}

TEST_P(OutputEmitterTest, SeparateMessageFramesPreserveChannelsAndCheckpoint) {
  constexpr std::string_view source =
      "{% for m in messages %}{% if m.role=='assistant' %}"
      "{% if m.reasoning_content %}Header{ponder}{{ m.reasoning_content }}{done}{% endif %}"
      "Header{answer}{{ m.content }}{turn}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}Header{% endif %}";
  constexpr std::string_view request =
      R"({"messages":[{"role":"user","content":"a"}]})";
  struct Case {
    const char *wire, *content, *reason, *checkpoint;
  };
  for (const auto &row :
       {Case{"{answer}plain{ponder}literal", "plain{ponder}literal", "",
             "Header{answer}plain{ponder}literal{turn}"},
        Case{"{ponder}why{done}Header{answer}plain", "plain", "why",
             "Header{ponder}why{done}Header{answer}plain{turn}"}}) {
    SCOPED_TRACE(row.wire);
    OutputFixture fixture;
    std::string error;
    ASSERT_TRUE(OutputProgram(source, row.wire, &fixture, &error)) << error;
    for (int chunk : {0, 1, 2, 7}) {
      SCOPED_TRACE(chunk);
      const auto result = RunNativeOutput(fixture, request, GetParam(), chunk);
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result->exit, 0) << result->error;
      const auto report =
          iree_make_string_view(result->output.data(), result->output.size());
      EXPECT_EQ(JsonString(report, "prompt"), "Header");
      EXPECT_EQ(JsonString(report, "content"), row.content);
      EXPECT_EQ(JsonString(report, "reasoning_content"), row.reason);
      EXPECT_EQ(JsonString(report, "checkpoint"), row.checkpoint);
    }
  }
  for (const char *wire :
       {"{ponder}why{done}Header{ponder}again", "{answer",
        "{ponder}why{done}HeadeX{answer}x", "{ponder}{done}Header{answer}x"}) {
    SCOPED_TRACE(wire);
    OutputFixture fixture;
    std::string error;
    ASSERT_TRUE(OutputProgram(source, wire, &fixture, &error)) << error;
    const auto result = RunNativeOutput(fixture, request, GetParam(), 1);
    ASSERT_TRUE(result.has_value());
    EXPECT_NE(result->exit, 0);
    EXPECT_TRUE(result->output.empty());
    EXPECT_FALSE(result->error.empty());
  }
}

TEST_P(OutputEmitterTest, NeutralPrefixPreservesExplicitFramingAndCheckpoint) {
  // A neutral generation prefix must not invent reasoning around plain output.
  // The same source can still render explicitly framed assistant reasoning.
  constexpr std::string_view source =
      "{% for m in messages %}{% if m.role == 'assistant' %}{{ '<reply>' }}"
      "{% if m.reasoning_content %}{{ '<reason>' + m.reasoning_content + '</reason>' }}{% endif %}"
      "{{ m.content }}{{ '</reply>' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<reply>' }}{% endif %}";
  constexpr std::string_view request =
      R"({"messages":[{"role":"user","content":"a"}]})";
  struct Case {
    const char *response;
    const char *content;
    const char *reasoning;
    const char *checkpoint;
  };
  for (const auto &test : {Case{"plain", "plain", "", "<reply>plain</reply>"},
                           Case{"<reason>why</reason>plain", "plain", "why",
                                "<reply><reason>why</reason>plain</reply>"},
                           Case{"<reaX", "<reaX", "", "<reply><reaX</reply>"},
                           Case{"<rea", "<rea", "", "<reply><rea</reply>"}}) {
    SCOPED_TRACE(test.response);
    OutputFixture program;
    std::string error;
    ASSERT_TRUE(OutputProgram(source, test.response, &program, &error))
        << error;
    for (int chunk_size : {0, 1}) {
      SCOPED_TRACE(chunk_size);
      const auto result =
          RunNativeOutput(program, request, GetParam(), chunk_size);
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result->exit, 0) << result->error;
      const auto report =
          iree_make_string_view(result->output.data(), result->output.size());
      EXPECT_EQ(JsonString(report, "prompt"), "<reply>");
      EXPECT_EQ(JsonString(report, "content"), test.content);
      EXPECT_EQ(JsonString(report, "reasoning_content"), test.reasoning);
      EXPECT_EQ(JsonString(report, "checkpoint"), test.checkpoint);
    }
  }
}

void OutputEmitterTest::InlineReasoningTransformsPreserveCanonicalReplay(
    int selected) {
  int fixture_index = 0;
  for (bool macro_content : {false, true}) {
    if (fixture_index++ != selected)
      continue;
    SCOPED_TRACE(macro_content ? "macro content" : "direct content");
    const std::string source =
        std::string(
            macro_content
                ? "{% macro normalize(value) %}{{ value }}{% endmacro %}"
                : "") +
        "{% for m in messages %}{% if m.role == 'assistant' %}"
        "{% set content = " +
        (macro_content ? "normalize(m.content)" : "m.content") +
        " | trim %}{% set reason = '' %}"
        "{% if m.reasoning_content is string %}"
        "{% set reason = m.reasoning_content %}"
        "{% elif '</think>' in content %}"
        "{% set reason = content.split('</think>')[0].rstrip('\\n')"
        ".split('<think>')[-1].lstrip('\\n') %}"
        "{% set content = content.split('</think>')[-1].lstrip('\\n') %}"
        "{% endif %}"
        "{{ '<reply><think>' + reason + '</think>' + content + '</reply>' }}"
        "{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<reply><think>' }}"
        "{% if enable_thinking is defined and enable_thinking is false %}"
        "{{ '</think>' }}{% endif %}{% endif %}";
    struct Case {
      bool thinking;
      const char *response;
      const char *content;
      const char *reasoning;
      const char *checkpoint;
    };
    const Case cases[] = {
        {false, "<think>\nINLINE_WHY\n</think>\n\nINLINE_ANSWER",
         "<think>\nINLINE_WHY\n</think>\n\nINLINE_ANSWER", "",
         "<reply><think>INLINE_WHY</think>INLINE_ANSWER</reply>"},
        {false, "PLAIN_ANSWER", "PLAIN_ANSWER", "",
         "<reply><think></think>PLAIN_ANSWER</reply>"},
        {true, "EXPLICIT_WHY</think><think>BODY_LITERAL</think>FINAL_ANSWER",
         "<think>BODY_LITERAL</think>FINAL_ANSWER", "EXPLICIT_WHY",
         "<reply><think>EXPLICIT_WHY</think><think>BODY_LITERAL</think>FINAL_ANSWER</reply>"},
    };
    for (const auto &test : cases) {
      SCOPED_TRACE(test.response);
      OutputFixture program;
      std::string error;
      ASSERT_TRUE(OutputProgram(source, test.response, &program, &error))
          << error;
      const auto request =
          std::string(
              "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],") +
          "\"enable_thinking\":" + (test.thinking ? "true}" : "false}");
      const auto result = RunNativeOutput(program, request, GetParam(), 0);
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result->exit, 0) << result->error;
      const auto report =
          iree_make_string_view(result->output.data(), result->output.size());
      EXPECT_EQ(JsonString(report, "content"), test.content);
      EXPECT_EQ(JsonString(report, "reasoning_content"), test.reasoning);
      EXPECT_EQ(JsonString(report, "checkpoint"), test.checkpoint);
    }
  }
}

TEST_P(OutputEmitterTest, InlineReasoningDirectContent) {
  InlineReasoningTransformsPreserveCanonicalReplay(0);
}
TEST_P(OutputEmitterTest, InlineReasoningMacroContent) {
  InlineReasoningTransformsPreserveCanonicalReplay(1);
}

TEST_P(OutputEmitterTest, SourceDerivedJsonEnvelopeAndMemberNames) {
  constexpr std::string_view source =
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{{ '<turn>assistant:' }}{{ m.content }}"
      "{% if m.tool_calls %}{% for c in m.tool_calls %}"
      "{{ '<invoke>{\"operation\":' }}{{ c.function.name | tojson }}"
      "{{ ',\"inputs\":' }}{{ c.function.arguments if c.function.arguments is string else c.function.arguments | tojson }}"
      "{{ '}</invoke>' }}{% endfor %}{% endif %}"
      "{{ '</turn>' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<turn>assistant:' }}{% endif %}";
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "changed-wire.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(analysis.alternatives.empty());
  // Generation-prefix presence creates distinct request routes with the same
  // source-derived call grammar. Do not conflate routes with tool grammars.
  const auto &tools = analysis.alternatives[0].tools;
  ASSERT_EQ(tools.kind, TextToolKind::JsonEnvelope);
  EXPECT_EQ(tools.open, "<invoke>");
  EXPECT_EQ(tools.close, "</invoke>");
  EXPECT_EQ(tools.name_field, "operation");
  EXPECT_EQ(tools.arguments_field, "inputs");
  auto product = JsonParser(tools);
  std::unique_ptr<PreparedTemplate> prepared;
  std::string error, result = "unchanged";
  const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                     Required("TEST_WORKSPACE"))
                        .string();
  ASSERT_TRUE(PreparedTemplate::Prepare(product, root, Required("TEST_TMPDIR"),
                                        GetParam(), &prepared, &error))
      << error;
  Expect(
      *prepared,
      R"(<invoke>{"operation":"lookup","inputs":{"x":1.2500e+02,"s":"</invoke>"}}</invoke>)",
      R"([{"type":"function","function":{"name":"lookup","arguments":"{\"x\":1.2500e+02,\"s\":\"</invoke>\"}"}}])");
  Expect(
      *prepared,
      R"(<invoke>{"operation":"lookup","inputs":{"s":"a\"</invoke>b"}}</invoke>)",
      R"([{"type":"function","function":{"name":"lookup","arguments":"{\"s\":\"a\\\"</invoke>b\"}"}}])");
  Expect(*prepared, "<invoke>{", "[]");
  Expect(*prepared, "", "[]");
  Expect(
      *prepared,
      R"(<invoke>{"operation":"lookup","inputs":{}}</invoke><invoke>{"operation":"lookup","inputs":{"x":2}}</invoke>)",
      R"([{"type":"function","function":{"name":"lookup","arguments":"{}"}},{"type":"function","function":{"name":"lookup","arguments":"{\"x\":2}"}}])");
  Expect(
      *prepared, R"(<invoke>{"operation":"lookup","inputs":"{}"}</invoke>)",
      R"([{"type":"function","function":{"name":"lookup","arguments":"\"{}\""}}])");
  for (
      const auto *bad :
      {R"(<invoke>{"name":"lookup","arguments":{}}</invoke>)",
       R"(<invoke>{"operation":"unknown","inputs":{}}</invoke>)",
       R"(<invoke>{"operation":"lookup","inputs":{}}</invoke><invoke>{bad}</invoke>)",
       R"(<invoke>{"operation":"lookup","inputs":{"x":1,"x":2}}</invoke>)",
       R"(<invoke>{"operation":"lookup","inputs":not JSON}</invoke>)"}) {
    EXPECT_FALSE(prepared->Render(bad, &result, &error)) << bad;
    EXPECT_EQ(result, "unchanged");
  }
}

TEST(OutputEmitterFacts,
     ToolDialectUnionRejectsIncompatibleOrOverlappingFacts) {
  TextFormatAnalysis original;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(kToolDialectsFixture, "tool-dialects.jinja", {},
                                &original, &diagnostic))
      << diagnostic.message;
  for (bool overlapping : {false, true}) {
    auto analysis = original;
    bool changed = false;
    for (auto &format : analysis.alternatives) {
      if (format.tools.kind != TextToolKind::TaggedNamed)
        continue;
      changed = true;
      if (overlapping)
        format.tools.tagged.before_name = format.tools.open + "{";
      else
        format.tools.close = "</other>";
    }
    ASSERT_TRUE(changed);
    GeneratedTemplate output;
    output.source = "preserved";
    output.entrypoint = "preserved.entry";
    EXPECT_FALSE(EmitOutputParser("tool-dialects.jinja", analysis, &output,
                                  &diagnostic));
    EXPECT_EQ(output.source, "preserved");
    EXPECT_EQ(output.entrypoint, "preserved.entry");
  }
}

TEST(OutputEmitterFacts, RequestDependentParserNeedsUnavailableFixedHookInput) {
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(kConditionalSource, "request-grammar.jinja", {},
                                &analysis, &diagnostic))
      << diagnostic.message;
  OutputFixture program;
  program.source = "preserved output";
  program.entrypoint = "preserved.entrypoint";
  EXPECT_FALSE(EmitOutputParser("request-grammar.jinja", analysis, &program,
                                &diagnostic));
  EXPECT_NE(
      diagnostic.message.find("fixed a401 parse_tools has no request or state"),
      std::string::npos);
  EXPECT_EQ(diagnostic.source_name, "request-grammar.jinja");
  EXPECT_EQ(program.source, "preserved output");
  EXPECT_EQ(program.entrypoint, "preserved.entrypoint");
}

TEST_P(OutputEmitterTest,
       JsonArgumentCapturePreservesNativeStringPayloadExactly) {
  struct Fixture {
    const char *response;
    const char *expected;
  };
  const Fixture fixtures[] = {
      {R"(<invoke>{"name":"查找-name.点","arguments":"not JSON: </invoke>\n  "}</invoke>)",
       R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"查找-name.点","arguments":"not JSON: </invoke>\n  "}}]})"},
      {R"(<invoke>{"name":"查找-name.点","arguments":"{ \"x\" : 1.2500e+02 }"}</invoke>)",
       R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"查找-name.点","arguments":"{ \"x\" : 1.2500e+02 }"}}]})"},
      {R"(<invoke>{"name":"查找-name.点","arguments":""}</invoke>)",
       R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"查找-name.点","arguments":""}}]})"},
  };
  for (const auto &fixture : fixtures) {
    SCOPED_TRACE(fixture.response);
    OutputFixture program;
    std::string error;
    ASSERT_TRUE(
        OutputProgram(kFixedFieldsSource, fixture.response, &program, &error))
        << error;
    Expect(program, kUnicodeRequest, fixture.expected);
  }
}

TEST_P(OutputEmitterTest, StringElseJsonPreservesTheRawJsonFieldQuoteLevel) {
  std::string source(kFixedFieldsSource);
  const std::string original = "c.function.arguments | tojson";
  const std::string replacement =
      "c.function.arguments if c.function.arguments is string else c.function.arguments | tojson";
  size_t at = 0;
  while ((at = source.find(original, at)) != std::string::npos) {
    source.replace(at, original.size(), replacement);
    at += replacement.size();
  }
  OutputFixture object_program;
  std::string error;
  ASSERT_TRUE(OutputProgram(
      source,
      R"(<invoke>{"name":"查找-name.点","arguments":{"text":"hello"}}</invoke>)",
      &object_program, &error))
      << error;
  Expect(
      object_program, kUnicodeRequest,
      R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"查找-name.点","arguments":"{\"text\":\"hello\"}"}}]})");

  struct Fixture {
    const char *wire_argument;
    const char *field;
    const char *native_argument;
  };
  const Fixture fixtures[] = {
      {R"("5")", "5", R"("5")"},
      {R"("[1, 2]")", "[1, 2]", R"("[1,2]")"},
      {R"("1.2500e+02")", "1.2500e+02", R"("1.2500e+02")"},
      {R"("\"x\"")", R"("x")", R"("\"x\"")"},
      {R"("\"\\u0078\"")", R"("\u0078")", R"("\"\\u0078\"")"},
      {R"("\"{}\"")", R"("{}")", R"("\"{}\"")"},
      {R"("\"not JSON\"")", R"("not JSON")", R"("\"not JSON\"")"},
      {R"("\"\"")", R"("")", R"("\"\"")"},
      {R"("true")", "true", R"("true")"},
      {R"("null")", "null", R"("null")"},
  };
  const std::string request_begin =
      R"({"messages":[{"role":"user","content":"question"},{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"lookup","arguments":)";
  const std::string request_end =
      R"(}}]}],"enable_thinking":false,"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}]})";
  for (const auto &fixture : fixtures) {
    SCOPED_TRACE(fixture.field);
    const std::string response = "<invoke>{\"name\":\"lookup\",\"arguments\":" +
                                 std::string(fixture.field) + "}</invoke>";
    const std::string request =
        request_begin + fixture.wire_argument + request_end;
    OutputFixture program;
    ASSERT_TRUE(OutputProgram(source, response, &program, &error)) << error;
    // Native history's argument is STRING. The unmodified source emits that
    // STRING verbatim as a JSON field; its quotes are payload when applicable.
    const std::string prompt =
        "<turn>assistant:" + response + "</turn><turn>assistant:";
    ASSERT_TRUE(CheckPromptPrefix(source, prompt, &program, &error, true))
        << error;
    const std::string expected =
        R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"lookup","arguments":)" +
        std::string(fixture.native_argument) + "}}]}";
    Expect(program, request, expected);
  }

  // An unquoted opaque argument makes the actual raw source field malformed;
  // keep normal native JSON failure instead of inventing a fallback decoder.
  const std::string response =
      "<invoke>{\"name\":\"lookup\",\"arguments\":not JSON}</invoke>";
  OutputFixture invalid;
  ASSERT_TRUE(OutputProgram(source, response, &invalid, &error)) << error;
  ASSERT_TRUE(CheckPromptPrefix(
      source, "<turn>assistant:" + response + "</turn><turn>assistant:",
      &invalid, &error, true))
      << error;
  const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                     Required("TEST_WORKSPACE"))
                        .string();
  std::unique_ptr<PreparedTemplate> prepared;
  ASSERT_TRUE(PreparedTemplate::Prepare(invalid, root, Required("TEST_TMPDIR"),
                                        GetParam(), &prepared, &error))
      << error;
  std::string result = "unchanged";
  EXPECT_FALSE(prepared->Render(request_begin + R"("not JSON")" + request_end,
                                &result, &error));
  EXPECT_EQ(result, "unchanged");
}

TEST_P(OutputEmitterTest, ActualLlamaPlainJsonRemainsContentWithoutToolMode) {
  const auto root = std::filesystem::path(Required("TEST_SRCDIR")) /
                    Required("TEST_WORKSPACE");
  std::ifstream file(root / "lib/text/llama/templates/5816fce1.jinja");
  ASSERT_TRUE(file.good());
  const std::string source((std::istreambuf_iterator<char>(file)), {});
  TextFormatBindings bindings;
  bindings.strings["bos_token"] = "";
  OutputFixture program;
  std::string error;
  ASSERT_TRUE(OutputProgram(source, R"({"name":"lookup","parameters":{"x":1}})",
                            &program, &error, bindings))
      << error;
  std::unique_ptr<PreparedTemplate> prepared;
  ASSERT_TRUE(PreparedTemplate::Prepare(program, root.string(),
                                        Required("TEST_TMPDIR"), GetParam(),
                                        &prepared, &error))
      << error;
  constexpr std::string_view expected =
      R"({"content":"{\"name\":\"lookup\",\"parameters\":{\"x\":1}}","reasoning":"","calls":[]})";
  for (const auto *request :
       {R"({"messages":[{"role":"user","content":"question"}]})",
        R"({"messages":[{"role":"user","content":"question"}],"tools":null})",
        R"({"messages":[{"role":"user","content":"question"}],"tools":[]})"}) {
    std::string result;
    ASSERT_TRUE(prepared->Render(request, &result, &error)) << error;
    EXPECT_EQ(result, expected);
  }
  std::string result = "unchanged";
  EXPECT_FALSE(prepared->Render(
      R"({"messages":[{"role":"user","content":"question"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}]})",
      &result, &error));
  EXPECT_EQ(result, "unchanged");
  ASSERT_TRUE(
      prepared->Render(R"({"messages":[{"role":"user","content":"question"}]})",
                       &result, &error))
      << error;
  EXPECT_EQ(result, expected);
}

// Tagged callbacks execute through the actual pinned Serve checker, which owns
// its private tools module. Source-only fixtures use the production text
// producer.
std::string TaggedSource(bool named, std::string_view value) {
  return "{% for m in messages %}{% if m.role == 'assistant' %}"
         "{{ '<turn>assistant:' }}{{ m.content }}"
         "{% if m.tool_calls %}{% for c in m.tool_calls %}" +
         std::string(named ? "{{ '<run><action=' + c.function.name + '>' }}"
                           : "{{ '<run>' + c.function.name }}") +
         "{% for k,v in c.function.arguments.items() %}" +
         (named ? "{{ '<input=' + k + '>\\n' }}"
                : "{{ '<key>' + k + '</key><value>' }}") +
         std::string(value) +
         (named ? "{{ '\\n</input>' }}" : "{{ '</value>' }}") + "{% endfor %}" +
         (named ? "{{ '</action></run>' }}" : "{{ '</run>' }}") +
         "{% endfor %}{% endif %}{{ '</turn>' }}{% endif %}{% endfor %}"
         "{% if add_generation_prompt %}{{ '<turn>assistant:' }}{% endif %}";
}

TEST_P(OutputEmitterTest, TaggedNameTransformCannotReachOutputEmission) {
  auto source = TaggedSource(true, "{{ v }}");
  const auto name = source.find("c.function.name");
  ASSERT_NE(name, std::string::npos);
  source.replace(name, std::string("c.function.name").size(),
                 "(c.function.name | tojson)");
  OutputFixture program;
  program.source = "preserved output";
  program.entrypoint = "preserved.entrypoint";
  std::string error;
  EXPECT_FALSE(OutputProgram(source, "", &program, &error));
  EXPECT_EQ(error, "tagged names require a direct source capture");
  EXPECT_EQ(program.source, "preserved output");
  EXPECT_EQ(program.entrypoint, "preserved.entrypoint");
}

TEST_P(OutputEmitterTest,
       TaggedNamedSourceMutationsPreserveUnicodeAndScalarKinds) {
  const auto source = TaggedSource(
      true,
      "{{ v | tojson if v is mapping or (v is sequence and v is not string) else v | string }}");
  OutputFixture program;
  std::string error;
  ASSERT_TRUE(OutputProgram(
      source,
      "<run><action=查找-name.点><input=启用-flag.位>\nTrue\n</input>"
      "<input=空值>\nNone\n</input><input=text>\nNone\n</input>"
      "<input=lines>\n\nline\n\n</input>"
      "<input=opaque>\n</function><tool_call>\n</input></action></run>",
      &program, &error))
      << error;
  Expect(
      program, kUnicodeRequest,
      R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"查找-name.点","arguments":"{\"启用-flag.位\":true,\"空值\":null,\"text\":\"None\",\"lines\":\"\\nline\\n\",\"opaque\":\"</function><tool_call>\"}"}}]})");
}

TEST_P(OutputEmitterTest,
       TaggedKeyValueSourceMutationRepeatsAndEmptyArguments) {
  const auto source =
      TaggedSource(false, "{{ v if v is string else v | tojson }}");
  OutputFixture program;
  std::string error;
  ASSERT_TRUE(OutputProgram(
      source,
      "<run>查找-name.点<key>lines</key><value>\nline\n</value></run>"
      "<run>查找-name.点</run>",
      &program, &error))
      << error;
  Expect(
      program, kUnicodeRequest,
      R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"查找-name.点","arguments":"{\"lines\":\"\\nline\\n\"}"}},{"type":"function","function":{"name":"查找-name.点","arguments":"{}"}}]})");
}

TEST_P(OutputEmitterTest,
       CompactCanonicalLiteralsDoNotEnablePythonScalarRewrite) {
  const auto source = TaggedSource(
      true,
      "{% if v is string %}{{ v }}"
      "{% elif v is boolean %}{{ 'true' if v else 'false' }}"
      "{% elif v is none %}{{ 'null' }}"
      "{% elif v is mapping or (v is sequence and v is not string) %}{{ v | tojson }}"
      "{% else %}{{ v }}{% endif %}");
  OutputFixture program;
  std::string error;
  ASSERT_TRUE(OutputProgram(
      source,
      "<run><action=查找-name.点><input=启用-flag.位>\nTrue\n</input>"
      "<input=空值>\nNone\n</input></action></run>",
      &program, &error))
      << error;
  // Native XML represents these non-JSON bytes as strings. The source's
  // canonical literal codec must not rewrite them into Boolean/null values.
  Expect(
      program, kUnicodeRequest,
      R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"查找-name.点","arguments":"{\"启用-flag.位\":\"True\",\"空值\":\"None\"}"}}]})");
}

TEST_P(OutputEmitterTest,
       TaggedJsonCaptureDecodesOnlyQualifiedStringRepresentation) {
  const auto source = TaggedSource(true, "{{ v | tojson }}");
  OutputFixture program;
  std::string error;
  ASSERT_TRUE(OutputProgram(
      source,
      "<run><action=查找-name.点><input=text>\n\"literal\\ntext\"\n</input>"
      "<input=空值>\nnull\n</input></action></run>",
      &program, &error))
      << error;
  Expect(
      program, kUnicodeRequest,
      R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"查找-name.点","arguments":"{\"text\":\"literal\\ntext\",\"空值\":null}"}}]})");
}

TEST_P(OutputEmitterTest, TaggedMalformedSuffixNeverPublishesPartialCalls) {
  const auto source =
      TaggedSource(true, "{{ v if v is string else v | tojson }}");
  OutputFixture program;
  std::string error;
  ASSERT_TRUE(OutputProgram(source, "", &program, &error)) << error;
  ASSERT_TRUE(program.native_tools);
  for (
      const auto *response :
      {"<run><action=查找-name.点><input=text>missing</action></run>",
       "<run><action=查找-name.点></action></run><run><action=查找-name.点>",
       "<run><action=查找-name.点><input=text>\n</parameter>\n</input></action></run>",
       "<run><action=查找-name.点></action></run>late visible content"}) {
    SCOPED_TRACE(response);
    program.response = response;
    ExpectRejected(program, kUnicodeRequest);
  }
}

void OutputEmitterTest::ActualTaggedSourcesLowerWithoutProfileConstants(
    int selected, bool explicit_json_defaults) {
  int fixture_index = 0;
  const auto root = std::filesystem::path(Required("TEST_SRCDIR")) /
                    Required("TEST_WORKSPACE");
  for (
      const auto &[path, response] :
      {std::pair<const char *, const char *>{
           "lib/text/qwen35/templates/7f0e5290.jinja",
           "<tool_call><function=查找-name.点><parameter=空值>\nNone\n</parameter>"
           "<parameter=text>\nNone\n</parameter></function></tool_call>"},
       {"lib/text/qwen35/templates/c3cf9e34.jinja",
        "<tool_call><function=查找-name.点><parameter=lines>\n\nline\n\n</parameter></function></tool_call>"},
       {"lib/text/compact_chatml/templates/f45005c5.jinja",
        "<tool_call><function=查找-name.点><parameter=空值>\nnull\n</parameter></function></tool_call>"},
       {"lib/text/spark/templates/93d6aa90.jinja",
        "<tool_call>查找-name.点<arg_key>空值</arg_key><arg_value>null</arg_value></tool_call>"}}) {
    if (fixture_index++ != selected)
      continue;
    SCOPED_TRACE(path);
    std::ifstream file(root / path);
    ASSERT_TRUE(file.good()) << path;
    std::string source((std::istreambuf_iterator<char>(file)), {});
    if (explicit_json_defaults) {
      const std::string original = "| tojson";
      const std::string replacement = "| tojson(indent=none,separators=none)";
      size_t position = 0, count = 0;
      while ((position = source.find(original, position)) !=
             std::string::npos) {
        source.replace(position, original.size(), replacement);
        position += replacement.size();
        ++count;
      }
      ASSERT_GT(count, 0u);
    }
    OutputFixture program;
    std::string error;
    TextFormatBindings bindings;
    bindings.strings["bos_token"] = "";
    ASSERT_TRUE(OutputProgram(source, response, &program, &error, bindings))
        << error;
    const auto expected =
        std::string(path).find("7f0e5290") != std::string::npos
            ? R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"查找-name.点","arguments":"{\"空值\":null,\"text\":\"None\"}"}}]})"
        : std::string(path).find("c3cf9e34") != std::string::npos
            ? R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"查找-name.点","arguments":"{\"lines\":\"\\nline\\n\"}"}}]})"
            : R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"查找-name.点","arguments":"{\"空值\":null}"}}]})";
    if (explicit_json_defaults) {
      for (bool bytecode : {false, true}) {
        const auto result = RunNativeOutput(program, kUnicodeRequest, bytecode);
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result->exit, 0) << result->error;
        ExpectNativeReport(program, *result, expected);
      }
    } else {
      Expect(program, kUnicodeRequest, expected);
    }
  }
}

TEST_P(OutputEmitterTest, ActualTaggedQwen35_7f0e5290) {
  ActualTaggedSourcesLowerWithoutProfileConstants(0);
}
TEST_P(OutputEmitterTest, ActualTaggedQwen35_c3cf9e34) {
  ActualTaggedSourcesLowerWithoutProfileConstants(1);
}
TEST_P(OutputEmitterTest, ActualTaggedCompact_f45005c5) {
  ActualTaggedSourcesLowerWithoutProfileConstants(2);
}
TEST_P(OutputEmitterTest, ActualTaggedQwen35WithExplicitJsonDefaults) {
  ActualTaggedSourcesLowerWithoutProfileConstants(1, true);
}
TEST_P(OutputEmitterTest, ActualTaggedCompactWithExplicitJsonDefaults) {
  ActualTaggedSourcesLowerWithoutProfileConstants(2, true);
}
TEST_P(OutputEmitterTest, ActualTaggedSpark_93d6aa90) {
  ActualTaggedSourcesLowerWithoutProfileConstants(3);
}

void OutputEmitterTest::RemainingLiteralAndJsonSourcesUseActualSelectedChannels(
    int selected) {
  int fixture_index = 0;
  const auto root = std::filesystem::path(Required("TEST_SRCDIR")) /
                    Required("TEST_WORKSPACE");
  constexpr std::string_view plain_request =
      R"({"messages":[{"role":"user","content":"question"}]})";
  struct Fixture {
    const char *path;
    const char *response;
    std::string_view request;
    const char *expected;
    const char *prefix = nullptr;
  };
  const Fixture fixtures[] = {
      {"lib/text/plain_chatml/templates/58c1a1f0.jinja",
       "<think>literal</think><tool_call>literal</tool_call>", plain_request,
       R"({"content":"<think>literal</think><tool_call>literal</tool_call>","reasoning":"","calls":[]})"},
      {"lib/text/gemma/templates/7de1c58e.jinja",
       "<think>literal</think><tool_call>literal</tool_call>", plain_request,
       R"({"content":"<think>literal</think><tool_call>literal</tool_call>","reasoning":"","calls":[]})"},
      {"lib/text/qwen25/templates/cd8e9439.jinja",
       R"(answer<tool_call>{"name":"查找-name.点","arguments":{"text":"hello"}}</tool_call>)",
       kUnicodeRequest,
       R"({"content":"answer","reasoning":"","calls":[{"type":"function","function":{"name":"查找-name.点","arguments":"{\"text\":\"hello\"}"}}]})"},
      {"lib/text/qwen3/templates/5da44855.jinja",
       R"(answer<tool_call>{"name":"查找-name.点","arguments":{"text":"hello"}}</tool_call>)",
       kUnicodeRequest,
       R"({"content":"answer","reasoning":"","calls":[{"type":"function","function":{"name":"查找-name.点","arguments":"{\"text\":\"hello\"}"}}]})",
       "<|im_start|>assistant\n<think>\n\n</think>\n\n"},
  };
  for (const auto &fixture : fixtures) {
    if (fixture_index++ != selected)
      continue;
    SCOPED_TRACE(fixture.path);
    std::ifstream file(root / fixture.path);
    ASSERT_TRUE(file.good());
    const std::string source((std::istreambuf_iterator<char>(file)), {});
    OutputFixture program;
    std::string error;
    ASSERT_TRUE(OutputProgram(source, fixture.response, &program, &error))
        << error;
    if (fixture.prefix) {
      ASSERT_TRUE(CheckPromptPrefix(source, fixture.prefix, &program, &error))
          << error;
    }
    Expect(program, fixture.request, fixture.expected);
  }
}

TEST_P(OutputEmitterTest, ActualSelectedPlain_58c1a1f0) {
  RemainingLiteralAndJsonSourcesUseActualSelectedChannels(0);
}
TEST_P(OutputEmitterTest, ActualSelectedGemma_7de1c58e) {
  RemainingLiteralAndJsonSourcesUseActualSelectedChannels(1);
}
TEST_P(OutputEmitterTest, ActualSelectedQwen25_cd8e9439) {
  RemainingLiteralAndJsonSourcesUseActualSelectedChannels(2);
}
TEST_P(OutputEmitterTest, ActualSelectedQwen3_5da44855) {
  RemainingLiteralAndJsonSourcesUseActualSelectedChannels(3);
}

void OutputEmitterTest::
    ActualSourcePrefixesAndResponseOpenersHaveDistinctStartup(int selected) {
  int fixture_index = 0;
  const auto root = std::filesystem::path(Required("TEST_SRCDIR")) /
                    Required("TEST_WORKSPACE");
  std::ifstream file(root / "lib/text/qwen3/templates/5da44855.jinja");
  ASSERT_TRUE(file.good());
  const std::string source((std::istreambuf_iterator<char>(file)), {});
  std::string request(kUnicodeRequest);
  const std::string disabled = "\"enable_thinking\":false";
  const auto option = request.find(disabled);
  ASSERT_NE(option, std::string::npos);
  request.replace(option, disabled.size(), "\"enable_thinking\":true");
  // This actual source's thinking=true generation suffix is neutral. Only an
  // opening marker in the response establishes reasoning; a closing marker
  // cannot retroactively turn the preceding unframed bytes into reasoning.
  for (
      const auto &[response, expected] :
      {std::pair<const char *, const char *>{
           "<think>\nreason</think>\n\nanswer<tool_call>{\"name\":\"查找-name.点\",\"arguments\":{\"text\":\"hello\"}}</tool_call>",
           R"({"content":"answer","reasoning":"reason","calls":[{"type":"function","function":{"name":"查找-name.点","arguments":"{\"text\":\"hello\"}"}}]})"},
       {"reason</think>\n\nanswer<tool_call>{\"name\":\"查找-name.点\",\"arguments\":{\"text\":\"hello\"}}</tool_call>",
        R"({"content":"reason</think>\n\nanswer","reasoning":"","calls":[{"type":"function","function":{"name":"查找-name.点","arguments":"{\"text\":\"hello\"}"}}]})"}}) {
    if (fixture_index++ != selected)
      continue;
    SCOPED_TRACE(response);
    OutputFixture program;
    std::string error;
    ASSERT_TRUE(OutputProgram(source, response, &program, &error)) << error;
    ASSERT_TRUE(
        CheckPromptPrefix(source, "<|im_start|>assistant\n", &program, &error))
        << error;
    Expect(program, request, expected);
  }
  if (selected != 2)
    return;
  // A different actual source opens reasoning in its prompt. A close-only
  // response must still close that already-open frame and expose final text.
  std::ifstream opened_file(root / "lib/text/spark/templates/93d6aa90.jinja");
  ASSERT_TRUE(opened_file.good());
  const std::string opened_source((std::istreambuf_iterator<char>(opened_file)),
                                  {});
  OutputFixture opened_program;
  std::string error;
  ASSERT_TRUE(OutputProgram(opened_source, "reason</think>answer",
                            &opened_program, &error))
      << error;
  ASSERT_TRUE(CheckPromptPrefix(opened_source,
                                "<｜start▁of▁sentence｜><|Bot|><think>",
                                &opened_program, &error))
      << error;
  Expect(opened_program, request,
         R"({"content":"answer","reasoning":"reason","calls":[]})");
}

TEST_P(OutputEmitterTest, ActualStartupQwen3ExplicitOpen) {
  ActualSourcePrefixesAndResponseOpenersHaveDistinctStartup(0);
}
TEST_P(OutputEmitterTest, ActualStartupQwen3CloseOnly) {
  ActualSourcePrefixesAndResponseOpenersHaveDistinctStartup(1);
}
TEST_P(OutputEmitterTest, ActualStartupSparkPromptOpen) {
  ActualSourcePrefixesAndResponseOpenersHaveDistinctStartup(2);
}

void OutputEmitterTest::ActualJsonSourcesPreserveRepeatedCallsAndIncompleteTail(
    int selected) {
  int fixture_index = 0;
  const auto root = std::filesystem::path(Required("TEST_SRCDIR")) /
                    Required("TEST_WORKSPACE");
  constexpr std::string_view request =
      R"({"messages":[{"role":"user","content":"question"}],"enable_thinking":false,"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{}}}}]})";
  const std::string call =
      R"(<tool_call>{"name":"f","arguments":{"text":"é </tool_call>","nested":{"ok":true},"n":1}}</tool_call>)";
  const std::string record =
      R"({"type":"function","function":{"name":"f","arguments":"{\"text\":\"é </tool_call>\",\"nested\":{\"ok\":true},\"n\":1}"}})";
  for (const auto *path : {"lib/text/qwen25/templates/cd8e9439.jinja",
                           "lib/text/qwen3/templates/5da44855.jinja"}) {
    if (fixture_index++ != selected)
      continue;
    SCOPED_TRACE(path);
    std::ifstream file(root / path);
    ASSERT_TRUE(file.good());
    const std::string source((std::istreambuf_iterator<char>(file)), {});
    for (const auto &[response, calls] :
         {std::pair<std::string, std::string>{
              call + "\n" + call, "[" + record + "," + record + "]"},
          {"<tool_call>{\"name\":\"f\"", "[]"},
          {call + "\n<tool_call>{\"name\":\"f\"", "[" + record + "]"}}) {
      SCOPED_TRACE(response);
      OutputFixture program;
      std::string error;
      ASSERT_TRUE(OutputProgram(source, response, &program, &error)) << error;
      Expect(program, request,
             "{\"content\":\"\",\"reasoning\":\"\",\"calls\":" + calls + "}");
    }

    // Native history arguments is STRING. The two unmodified sources spell
    // that payload differently: Qwen25 tojson quotes it, Qwen3 emits it raw.
    constexpr std::string_view history =
        R"({"messages":[{"role":"user","content":"question"},{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"f","arguments":"[]"}}]}],"enable_thinking":false,"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{}}}}]})";
    const bool raw =
        std::string_view(path).find("qwen3/") != std::string_view::npos;
    const std::string response =
        raw ? "<tool_call>\n{\"name\": \"f\", \"arguments\": []}\n</tool_call>"
            : "<tool_call>\n{\"name\": \"f\", \"arguments\": \"[]\"}\n</tool_call>";
    OutputFixture program;
    std::string error;
    ASSERT_TRUE(OutputProgram(source, response, &program, &error)) << error;
    const std::string suffix = response +
                               "<|im_end|>\n<|im_start|>assistant\n" +
                               (raw ? "<think>\n\n</think>\n\n" : "");
    ASSERT_TRUE(CheckPromptPrefix(source, suffix, &program, &error)) << error;
    Expect(
        program, history,
        R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"f","arguments":"[]"}}]})");
  }
}

TEST_P(OutputEmitterTest, ActualJsonQwen25RepeatedCallsAndTail) {
  ActualJsonSourcesPreserveRepeatedCallsAndIncompleteTail(0);
}
TEST_P(OutputEmitterTest, ActualJsonQwen3RepeatedCallsAndTail) {
  ActualJsonSourcesPreserveRepeatedCallsAndIncompleteTail(1);
}

void OutputEmitterTest::ActualJsonMalformedCallsNeverPublishPartialResults(
    int selected) {
  int fixture_index = 0;
  const auto root = std::filesystem::path(Required("TEST_SRCDIR")) /
                    Required("TEST_WORKSPACE");
  constexpr std::string_view request =
      R"({"messages":[{"role":"user","content":"question"}],"enable_thinking":false,"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{}}}}]})";
  for (const auto *path : {"lib/text/qwen25/templates/cd8e9439.jinja",
                           "lib/text/qwen3/templates/5da44855.jinja"}) {
    if (fixture_index++ != selected)
      continue;
    SCOPED_TRACE(path);
    std::ifstream file(root / path);
    ASSERT_TRUE(file.good());
    const std::string source((std::istreambuf_iterator<char>(file)), {});
    for (
        const auto *response :
        {R"(<tool_call>{"name":"other","arguments":{}}</tool_call>)",
         R"(<tool_call>{"name":"f","name":"f","arguments":{}}</tool_call>)",
         R"(<tool_call>{"name":"f","arguments":[],}</tool_call>)",
         R"(<tool_call>{"name":"f","arguments":{"x":1,"x":2}}</tool_call>)",
         R"(<tool_call>{"name":"f","arguments":not JSON}</tool_call>)",
         R"(<tool_call>{"name":"f","arguments":{}}</tool_call><tool_call>{bad}</tool_call>)"}) {
      SCOPED_TRACE(response);
      OutputFixture program;
      std::string error, result = "unchanged";
      ASSERT_TRUE(OutputProgram(source, response, &program, &error)) << error;
      std::unique_ptr<PreparedTemplate> prepared;
      ASSERT_TRUE(PreparedTemplate::Prepare(program, root.string(),
                                            Required("TEST_TMPDIR"), GetParam(),
                                            &prepared, &error))
          << error;
      EXPECT_FALSE(prepared->Render(request, &result, &error));
      EXPECT_EQ(result, "unchanged");
    }
  }
}

TEST_P(OutputEmitterTest, ActualJsonQwen25MalformedCalls) {
  ActualJsonMalformedCallsNeverPublishPartialResults(0);
}
TEST_P(OutputEmitterTest, ActualJsonQwen3MalformedCalls) {
  ActualJsonMalformedCallsNeverPublishPartialResults(1);
}

const std::string kCdataRequest = [] {
  std::string request(kXmlRequest);
  const std::string properties = "\"properties\":";
  for (size_t at = 0;
       (at = request.find(properties, at)) != std::string::npos;) {
    request.insert(at, "\"additionalProperties\":false,");
    at += std::string("\"additionalProperties\":false,").size() +
          properties.size();
  }
  return request;
}();

std::string ConditionalCdataSource(bool content_only_route = false) {
  return "{% for m in messages %}{% if m.role == 'assistant' %}"
         "{{ '<turn>assistant:' }}{{ m.content }}"
         "{% if m.tool_calls" +
         std::string(content_only_route ? " and not has_tool_sep" : "") +
         " %}{% for c in m.tool_calls %}"
         "{{ '<function name=\"' ~ c.function.name ~ '\">' }}"
         "{% for key,value in c.function.arguments.items() %}"
         "{{ '<param name=\"' ~ key ~ '\">' }}"
         "{% if value is string and ('<' in value or '&' in value or '\\n' in value) %}"
         "{{ '<![CDATA[' + value + ']]>' }}{% else %}{{ value }}{% endif %}"
         "{{ '</param>' }}{% endfor %}{{ '</function>' }}"
         "{% endfor %}{% endif %}{{ '</turn>' }}{% endif %}{% endfor %}"
         "{% if add_generation_prompt %}{{ '<turn>assistant:' }}{% endif %}";
}
TEST_P(OutputEmitterTest, ConditionalCdataKeepsSourcePayloadAndRawScalars) {
  struct Case {
    const char *wire;
    const char *arguments;
  };
  OutputFixture program;
  std::string error;
  ASSERT_TRUE(OutputProgram(ConditionalCdataSource(), "", &program, &error))
      << error;
  ASSERT_TRUE(program.native_tools);
  for (const Case &row :
       {Case{"<param name=\"s\">plain</param>", R"({"s":"plain"})"},
        Case{"<param name=\"s\"></param>", R"({"s":""})"},
        Case{"<param name=\"s\">]]></param>", R"({"s":"]]>"})"},
        Case{"<param name=\"s\"><![CDATA[<tag>&\n</param>]]></param>",
             R"({"s":"<tag>&\n</param>"})"},
        Case{"<param name=\"s\"><![CDATA[<![CDATA[payload]]></param>",
             R"({"s":"<![CDATA[payload"})"},
        Case{"<param name=\"b\">True</param>", R"({"b":true})"}}) {
    SCOPED_TRACE(row.wire);
    program.response =
        std::string("<function name=\"f\">") + row.wire + "</function>";
    const auto expected =
        std::string(
            "{\"content\":\"\",\"reasoning\":\"\",\"calls\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":") +
        JsonQuote(row.arguments) + "}}]}";
    Expect(program, kCdataRequest, expected);
  }
}
TEST_P(OutputEmitterTest,
       ConditionalCdataContentOnlyRouteConsumesLiteralCalls) {
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(ConditionalCdataSource(true),
                                "content-route.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  const auto no_tools = std::find_if(
      analysis.alternatives.begin(), analysis.alternatives.end(),
      [](const auto &f) { return f.tools.kind == TextToolKind::None; });
  ASSERT_NE(no_tools, analysis.alternatives.end());
  ASSERT_EQ(no_tools->startup_mode, TextStartupMode::Content);
  GeneratedTemplate output;
  ASSERT_TRUE(
      EmitOutputParser("content-route.jinja", analysis, &output, &diagnostic))
      << diagnostic.message;
  const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                     Required("TEST_WORKSPACE"))
                        .string();
  std::unique_ptr<PreparedTemplate> scanner;
  std::string error;
  ASSERT_TRUE(PreparedTemplate::Prepare(
      RuntimeScanner(no_tools->reasoning_open, no_tools->reasoning_close,
                     no_tools->tools.open),
      root, Required("TEST_TMPDIR"), GetParam(), &scanner, &error))
      << error;
  const std::string response =
      "text<function name=\"f\"><param name=\"s\"><![CDATA[<tag>&]]></param></function>";
  for (size_t split = 1; split <= response.size(); ++split) {
    SCOPED_TRACE(split);
    const auto prefix = response.substr(0, split);
    Expect(*scanner, ScannerInput(0, 1, 0, 1, split, 1, prefix), prefix);
    if (split < response.size())
      Expect(*scanner,
             ScannerInput(split, 1, 1, 1, response.size(), 1, response),
             response.substr(split));
  }
  Expect(*scanner,
         ScannerInput(response.size(), 1, 1, 0, response.size(), 1, response),
         "");
  std::reverse(analysis.alternatives.begin(), analysis.alternatives.end());
  ASSERT_TRUE(
      EmitOutputParser("content-route.jinja", analysis, &output, &diagnostic))
      << diagnostic.message;
}
TEST_P(OutputEmitterTest, ConditionalCdataSharedParserAcceptsEmptySuffix) {
  OutputFixture program;
  std::string error;
  ASSERT_TRUE(OutputProgram(ConditionalCdataSource(), "", &program, &error))
      << error;
  Expect(program, kCdataRequest, R"({"content":"","reasoning":"","calls":[]})");
}
TEST_P(OutputEmitterTest, ConditionalCdataRetainsRequestedNameAndKeyBytes) {
  OutputFixture program;
  std::string error;
  ASSERT_TRUE(OutputProgram(ConditionalCdataSource(), "", &program, &error))
      << error;
  ASSERT_TRUE(program.native_tools);
  for (const std::string name :
       {std::string("bad key"), std::string("café"),
        std::string("quote\"inside"), std::string(129, 'x')}) {
    SCOPED_TRACE(name);
    const auto request =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"question\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":" +
        JsonQuote(name) +
        ",\"parameters\":{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{" +
        JsonQuote(name) + ":{\"type\":\"string\"}}}}}]}";
    const auto response = "<function name=\"" + name + "\"><param name=\"" +
                          name + "\"><![CDATA[<value>&]]></param></function>";
    const auto arguments = "{" + JsonQuote(name) + ":\"<value>&\"}";
    const auto expected =
        "{\"content\":\"\",\"reasoning\":\"\",\"calls\":[{\"type\":\"function\",\"function\":{\"name\":" +
        JsonQuote(name) + ",\"arguments\":" + JsonQuote(arguments) + "}}]}";
    program.response = response;
    Expect(program, request, expected);
  }
}
TEST(OutputEmitterContract, EmptyRoutesCannotHideDifferentNonemptyGrammars) {
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(ConditionalCdataSource(true),
                                "route-contract.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  const auto grammar =
      std::find_if(analysis.alternatives.begin(), analysis.alternatives.end(),
                   [](const auto &format) {
                     return format.tools.kind != TextToolKind::None;
                   });
  ASSERT_NE(grammar, analysis.alternatives.end());
  auto different = *grammar;
  different.tools.tagged.after_name += "different";
  analysis.alternatives.push_back(std::move(different));
  GeneratedTemplate output;
  EXPECT_FALSE(
      EmitOutputParser("route-contract.jinja", analysis, &output, &diagnostic));
  EXPECT_NE(diagnostic.message.find("different tagged boundaries"),
            std::string::npos);
}
TEST_P(OutputEmitterTest, ConditionalCdataRejectsMalformedAndCollidingFrames) {
  OutputFixture program;
  std::string error;
  ASSERT_TRUE(OutputProgram(ConditionalCdataSource(), "", &program, &error))
      << error;
  ASSERT_TRUE(program.native_tools);
  for (const char *value : {"<![CDATA[plain]]>", "<![CDATA[<value]]>tail",
                            "<![CDATA[<value", "<![CDATA[</parameter>]]>"}) {
    SCOPED_TRACE(value);
    const auto response =
        std::string("<function name=\"f\"><param name=\"s\">") + value +
        "</param></function>";
    program.response = response;
    ExpectRejected(program, kCdataRequest);
  }
}

TEST_P(OutputEmitterTest, ConditionalCdataStreamsSafeRepeatedCalls) {
  constexpr std::string_view response =
      "<function name=\"g\"><param name=\"b\">plain</param></function>"
      "<function name=\"f\"><param name=\"b\">True</param>"
      "<param name=\"s\"><![CDATA[<x>&]]></param></function>";
  OutputFixture program;
  std::string error;
  ASSERT_TRUE(
      OutputProgram(ConditionalCdataSource(), response, &program, &error))
      << error;
  ASSERT_TRUE(program.native_tools);
  // Visit every prefix byte-by-byte in one chat, and exercise direct
  // completion and fresh first chunks inside both CDATA delimiters.
  const int cdata_open = static_cast<int>(response.find("<![CDATA["));
  const int cdata_close = static_cast<int>(response.find("]]>"));
  for (const int chunk : {0, 1, 2, 3, 7, 17, 64, cdata_open + 4,
                          cdata_close + 1, static_cast<int>(response.size())}) {
    SCOPED_TRACE(chunk);
    Expect(
        program, kCdataRequest,
        R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"g","arguments":"{\"b\":\"plain\"}"}},{"type":"function","function":{"name":"f","arguments":"{\"b\":true,\"s\":\"<x>&\"}"}}]})",
        chunk);
  }
}

TEST_P(OutputEmitterTest,
       ConditionalCdataRejectsAmbiguousAndUnsupportedValues) {
  auto request = kCdataRequest;
  const auto properties = request.find("\"properties\":{");
  ASSERT_NE(properties, std::string::npos);
  request.insert(properties + std::string("\"properties\":{").size(),
                 "\"t\":{\"type\":\"string\"},");
  OutputFixture program;
  std::string error;
  ASSERT_TRUE(OutputProgram(ConditionalCdataSource(), "", &program, &error))
      << error;
  ASSERT_TRUE(program.native_tools);
  for (
      const std::string response :
      {// Exact original-template collision: one long string or two strings.
       std::string(
           "<function name=\"f\"><param name=\"s\"><![CDATA[<a]]></param><param name=\"t\"><![CDATA[<b]]></param></function>"),
       std::string(
           "<function name=\"f\"><param name=\"s\"><![CDATA[<a]]></param></function><function name=\"g\"><param name=\"b\">]]></param></function>"),
       std::string(
           "<function name=\"f\"><param name=\"s\"><![CDATA[<a]]></param><param name=\"b\">True</param></function>"),
       std::string(
           "<function name=\"f\"><param name=\"s\"><raw></param></function>"),
       std::string(
           "<function name=\"f\"><param name=\"obj\">{'x': True}</param></function>"),
       std::string(
           "<function name=\"f\"><param name=\"arr\">[True]</param></function>"),
       std::string(
           "<function name=\"f\"><param name=\"unknown\">x</param></function>")}) {
    SCOPED_TRACE(response);
    program.response = response;
    ExpectRejected(program, request);
  }
}

TEST_P(OutputEmitterTest, ConditionalCdataRequiresClosedDelimiterSafeSchema) {
  const std::string response =
      "<function name=\"f\"><param name=\"s\">x</param></function>";
  OutputFixture program;
  std::string error;
  ASSERT_TRUE(
      OutputProgram(ConditionalCdataSource(), response, &program, &error))
      << error;
  ExpectRejected(program, kXmlRequest);
  for (bool function : {false, true}) {
    auto request = kCdataRequest;
    const std::string original = function ? "\"name\":\"g\"" : "\"arr\":";
    const std::string replacement =
        function ? "\"name\":\"g\\\">forged\"" : "\"arr\\\">forged\":";
    const auto at = request.find(original);
    ASSERT_NE(at, std::string::npos);
    request.replace(at, original.size(), replacement);
    ExpectRejected(program, request);
  }
}

TEST_P(OutputEmitterTest,
       ConditionalCdataRejectsIncompleteOrMalformedToolTail) {
  const std::string prefix =
      "<function name=\"f\"><param name=\"s\"><![CDATA[<x>&]]></param></function>";
  OutputFixture program;
  std::string error;
  ASSERT_TRUE(OutputProgram(ConditionalCdataSource(), "", &program, &error))
      << error;
  ASSERT_TRUE(program.native_tools);
  for (const std::string suffix :
       {"<function name=\"f\"><param name=\"s\"><![CDATA[<x",
        "<function name=\"f\"><param name=\"s\">x</param>",
        "<function name=\"f\"><param name=\"s\">x</param>garbage</function>"}) {
    program.response = prefix + suffix;
    ExpectRejected(program, kCdataRequest);
  }
}

TEST_P(OutputEmitterTest, ConditionalCdataRejectsUnknownAndIncompleteFollowup) {
  const std::string prefix =
      "<function name=\"f\"><param name=\"s\">plain</param></function>";
  OutputFixture program;
  std::string error;
  ASSERT_TRUE(OutputProgram(ConditionalCdataSource(), "", &program, &error))
      << error;
  ASSERT_TRUE(program.native_tools);
  for (
      const std::string response :
      {std::string("<function name=\"unknown\"></function>"),
       std::string(
           "<function name=\"f\"><param name=\"s\">a</param><param name=\"s\">b</param></function>"),
       prefix + "<function name=\"f\"><param name=\"s\"><![CDATA[<x",
       prefix + "<function name=\"f\"><param name=\"s\">x</param>",
       prefix +
           "<function name=\"f\"><param name=\"s\">x</param>garbage</function>"}) {
    SCOPED_TRACE(response);
    program.response = response;
    ExpectRejected(program, kCdataRequest);
  }
}
struct XmlResponse {
  const char *wire;
  const char *expected;
};

void CheckActualXml(std::string_view wire, std::string_view request,
                    const char *expected) {
  struct Setup {
    OutputFixture program;
    std::string error;
    bool ready = false;
  };
  static const auto setup = [] {
    Setup result;
    const auto root = std::filesystem::path(Required("TEST_SRCDIR")) /
                      Required("TEST_WORKSPACE");
    std::ifstream file(root / "lib/text/qwen35/templates/7f0e5290.jinja");
    if (!file.good()) {
      result.error = "cannot read the Qwen XML fixture";
      return result;
    }
    const std::string source((std::istreambuf_iterator<char>(file)), {});
    result.ready = OutputProgram(source, "", &result.program, &result.error);
    return result;
  }();
  ASSERT_TRUE(setup.ready) << setup.error;
  ASSERT_TRUE(setup.program.native_tools);
  auto program = setup.program;
  program.response = wire;
  const auto result = RunNativeOutput(program, request, true);
  ASSERT_TRUE(result.has_value());
  if (expected) {
    ASSERT_EQ(result->exit, 0) << result->error;
    ExpectNativeReport(program, *result, expected);
  } else {
    EXPECT_EQ(result->exit, 1) << result->error;
    EXPECT_TRUE(result->output.empty()) << result->output;
    EXPECT_FALSE(result->error.empty());
  }
}

struct XmlToolCall {
  const char *wire;
  const char *expected_call;
};

void CheckActualXmlCalls(const XmlToolCall *begin, const XmlToolCall *end) {
  std::string response;
  std::string expected = R"({"content":"","reasoning":"","calls":[)";
  for (auto row = begin; row != end; ++row) {
    if (row != begin) {
      response += '\n';
      expected += ',';
    }
    response += row->wire;
    expected += row->expected_call;
  }
  expected += "]}";
  CheckActualXml(response, kXmlRequest, expected.c_str());
}

TEST(ActualXmlResponses, MixedSchemasPreserveExactValues) {
  // The native parser looks up the schema for each call. The shared
  // completion checks the complete ordered list of independent records.
  constexpr XmlToolCall calls[] = {
      {"<tool_call><function=f><parameter=b>\ntrue\n</parameter></function></tool_call>",
       R"({"type":"function","function":{"name":"f","arguments":"{\"b\":true}"}})"},
      {"<tool_call><function=f><parameter=b>\nFalse\n</parameter><parameter=c>\nTrue\n</parameter></function></tool_call>",
       R"({"type":"function","function":{"name":"f","arguments":"{\"b\":false,\"c\":true}"}})"},
      {"<tool_call><function=g><parameter=b>\nTrue\n</parameter></function></tool_call>",
       R"({"type":"function","function":{"name":"g","arguments":"{\"b\":\"True\"}"}})"},
      {"<tool_call><function=f><parameter=b>\nTrue\n</parameter>"
       "<parameter=s>\nTrue\n</parameter>"
       "<parameter=obj>\n{\"nested\":true,\"word\":\"False\"}\n</parameter>"
       "<parameter=arr>\n[true,\"True\"]\n</parameter></function></tool_call>",
       R"({"type":"function","function":{"name":"f","arguments":"{\"b\":true,\"s\":\"True\",\"obj\":{\"nested\":true,\"word\":\"False\"},\"arr\":[true,\"True\"]}"}})"},
      {"<tool_call><function=f><parameter=b>\nTrue\n</parameter>"
       "<parameter=s>\n<parameter=b>True\n</parameter></function></tool_call>",
       R"({"type":"function","function":{"name":"f","arguments":"{\"b\":true,\"s\":\"<parameter=b>True\"}"}})"},
  };
  CheckActualXmlCalls(std::begin(calls), std::end(calls));
}

// The native XML codec uses schema hints to choose a representation. These
// are parser records, not permission/schema validation for executing a call.
// They replace incorrect EXPECT_FALSEs in the legacy normalizer ledger.
TEST(ActualXmlResponses, SchemaHintsDoNotValidateExecution) {
  constexpr XmlToolCall calls[] = {
      {"<tool_call><function=f><parameter=unknown>\nTrue\n</parameter></function></tool_call>",
       R"({"type":"function","function":{"name":"f","arguments":"{\"unknown\":\"True\"}"}})"},
      {"<tool_call><function=f><parameter=b>\nTRUE\n</parameter></function></tool_call>",
       R"({"type":"function","function":{"name":"f","arguments":"{\"b\":\"TRUE\"}"}})"},
      {"<tool_call><function=f><parameter=b>\n\"True\"\n</parameter></function></tool_call>",
       R"({"type":"function","function":{"name":"f","arguments":"{\"b\":\"True\"}"}})"},
      {"<tool_call><function=f><parameter=b>\ntrue\n</parameter>"
       "<parameter=obj>\n{\"b\":True}\n</parameter></function></tool_call>",
       R"({"type":"function","function":{"name":"f","arguments":"{\"b\":true,\"obj\":\"{\\\"b\\\":True}\"}"}})"},
      {"<tool_call><function=f><parameter=b>\nTrue\n</parameter>"
       "<parameter=b>\nFalse\n</parameter></function></tool_call>",
       R"({"type":"function","function":{"name":"f","arguments":"{\"b\":true,\"b\":false}"}})"},
      {"<tool_call><function=f><parameter=s>\nTrue\n</parameter></function></tool_call>",
       R"({"type":"function","function":{"name":"f","arguments":"{\"s\":\"True\"}"}})"},
  };
  CheckActualXmlCalls(std::begin(calls), std::end(calls));
}

TEST(ActualXmlResponses, PreservesStandaloneFramingAndUnknownSchema) {
  constexpr XmlResponse fixtures[] = {
      {"<tool_call><function=f><parameter=b>\nTrue\n</parameter></function></tool_call>",
       R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"f","arguments":"{\"b\":true}"}}]})"},
      {"<tool_call><function=f><parameter=b>\nTrue\n</parameter></function></tool_call>\n"
       "<tool_call><function=g><parameter=b>\nTrue\n</parameter></function></tool_call>",
       R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"f","arguments":"{\"b\":true}"}},{"type":"function","function":{"name":"g","arguments":"{\"b\":\"True\"}"}}]})"},
      {" \r\n<tool_call> \t<function=f>\r\n<parameter=b>\r\n \tTrue \r\n</parameter>\r\n</function> \r\n</tool_call>\t ",
       R"({"content":" \r\n","reasoning":"","calls":[{"type":"function","function":{"name":"f","arguments":"{\"b\":true}"}}]})"},
      {"<tool_call><function=unknown><parameter=b>\nTrue\n</parameter></function></tool_call>",
       R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"unknown","arguments":"{\"b\":\"True\"}"}}]})"},
  };
  for (const auto &fixture : fixtures) {
    SCOPED_TRACE(fixture.wire);
    CheckActualXml(fixture.wire, kXmlRequest, fixture.expected);
  }
}

constexpr std::string_view kXmlDefaultResponse =
    "<tool_call><function=f><parameter=b>\nTrue\n</parameter></function></tool_call>";

TEST(ActualXmlRequests, OmissionDefaults) {
  // Native omission defaults include null tools. With no schema hints the
  // argument remains opaque; admission does not invent execution validation.
  for (
      const auto *request :
      {R"({"messages":[{"role":"user","content":"question"}],"enable_thinking":false})",
       R"({"messages":[{"role":"user","content":"question"}],"enable_thinking":false,"tools":[]})",
       R"({"messages":[{"role":"user","content":"question"}],"enable_thinking":false,"tools":null})"}) {
    SCOPED_TRACE(request);
    CheckActualXml(
        kXmlDefaultResponse, request,
        R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"f","arguments":"{\"b\":\"True\"}"}}]})");
  }
}

TEST(ActualXmlRequests, InvalidDefaults) {
  // Wrong types and duplicate fields still reject at the native boundary,
  // including duplicates whose first value receives a null omission default.
  for (
      const auto *request :
      {R"({"messages":[{"role":"user","content":"question"}],"enable_thinking":false,"tools":{}})",
       R"({"messages":[{"role":"user","content":"question"}],"enable_thinking":false,"tools":false})",
       R"({"messages":[{"role":"user","content":"question"}],"enable_thinking":false,"tools":null,"tools":[]})"}) {
    SCOPED_TRACE(request);
    CheckActualXml(kXmlDefaultResponse, request, nullptr);
  }
}

TEST(ActualXmlResponses, NamesUseNativeBytesWithoutAsciiOrLengthBans) {
  // Each unusual name is the only registered tool and the first emitted call.
  for (const std::string &name :
       {std::string("bad key"), std::string("café"), std::string(129, 'x')}) {
    SCOPED_TRACE(name);
    const std::string request =
        R"({"messages":[{"role":"user","content":"question"}],"enable_thinking":false,"tools":[{"type":"function","function":{"name":)" +
        JsonQuote(name) + R"(,"parameters":{"type":"object","properties":{)" +
        JsonQuote(name) + R"(:{"type":"boolean"}}}}}]})";
    const std::string response = "<tool_call><function=" + name +
                                 "><parameter=" + name +
                                 ">\nTrue\n</parameter></function></tool_call>";
    const std::string expected =
        R"({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":)" +
        JsonQuote(name) + R"(,"arguments":)" +
        JsonQuote("{" + JsonQuote(name) + ":true}") + "}}]}";
    CheckActualXml(response, request, expected.c_str());
  }
}

TEST_P(OutputEmitterTest, ActualXmlMalformedClosuresNeverPublishPartialCalls) {
  const auto root = std::filesystem::path(Required("TEST_SRCDIR")) /
                    Required("TEST_WORKSPACE");
  std::ifstream file(root / "lib/text/qwen35/templates/7f0e5290.jinja");
  ASSERT_TRUE(file.good());
  const std::string source((std::istreambuf_iterator<char>(file)), {});
  OutputFixture program;
  std::string error;
  ASSERT_TRUE(OutputProgram(source, "", &program, &error)) << error;
  ASSERT_TRUE(program.native_tools);
  for (
      const auto *response :
      {"<tool_call><function=f><parameter=b>True</parameter></function>",
       "<tool_call><function=f><parameter=b>True</parameter><parameter=c>False</function></tool_call>",
       "<tool_call><function=f><parameter=b>True</parameter></function></tool_call>trailing",
       "<tool_call><function=f><parameter=b>True</parameter></function></tool_call>"
       "<tool_call><function=f><parameter=b>False"}) {
    SCOPED_TRACE(response);
    program.response = response;
    ExpectRejected(program, kXmlRequest);
  }
}

TEST(OutputEmitterParity, SourceAndBytecodeEquivalence) {
  OutputFixture callback;
  std::string error;
  ASSERT_TRUE(OutputProgram(
      kFixedFieldsSource,
      R"(<invoke>{"name":"查找-name.点","arguments":{"text":"hello"}}</invoke>)",
      &callback, &error))
      << error;
  ASSERT_FALSE(callback.native_tools);
  OutputFixture native;
  ASSERT_TRUE(OutputProgram(
      kMessageToolsSource,
      R"( to=f|<calls><invoke name="f"><arg name="b">true</arg></invoke></calls>)",
      &native, &error))
      << error;
  ASSERT_TRUE(native.native_tools);

  const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                     Required("TEST_WORKSPACE"))
                        .string();
  for (const bool bytecode : {false, true}) {
    SCOPED_TRACE(bytecode);
    std::unique_ptr<PreparedTemplate> prepared;
    ASSERT_TRUE(PreparedTemplate::Prepare(
        callback, root, Required("TEST_TMPDIR"), bytecode, &prepared, &error))
        << error;
    std::string rendered;
    ASSERT_TRUE(prepared->Render(kUnicodeRequest, &rendered, &error)) << error;
    EXPECT_EQ(
        rendered,
        R"JSON({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"查找-name.点","arguments":"{\"text\":\"hello\"}"}}]})JSON");
    const auto result = RunNativeOutput(native, kXmlRequest, bytecode, 1);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result->exit, 0) << result->error;
    ExpectNativeReport(
        native, *result,
        R"JSON({"content":"","reasoning":"","calls":[{"type":"function","function":{"name":"f","arguments":"{\"b\":true}"}}]})JSON");
    EXPECT_EQ(JsonString(iree_make_string_view(result->output.data(),
                                               result->output.size()),
                         "checkpoint"),
              "Header" + native.response + "{turn}");
  }
}

INSTANTIATE_TEST_SUITE_P(Bytecode, OutputEmitterTest, ::testing::Values(true));
} // namespace
} // namespace hrx::text::serve::testing
