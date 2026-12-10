// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
// Test-only native SDK consumer. Generated code, its real helper closure and
// serialized SOURCE/bytecode all execute here; Jinja itself runs independently.
#include "lib/jinja/compiler.h"
#include "lib/jinja/loom_builder.h"
#include "lib/jinja/loom_builder.h"
#include "lib/jinja/parser.h"
#include "lib/jinja/native/template_runner.h"
#include "iree/base/internal/json.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "iree/tokenizer/tokenizer.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <regex>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace hrx::jinja::testing {
namespace {
iree_string_view_t View(std::string_view value) {
  return iree_make_string_view(value.data(), value.size());
}
std::string Copy(iree_string_view_t value) {
  return value.size ? std::string(value.data, value.size) : std::string{};
}
std::string StatusText(iree_status_t status) {
  char text[4096] = {};
  iree_host_size_t length = 0;
  iree_status_format(status, sizeof(text), text, &length);
  iree_status_ignore(status);
  return text;
}
bool Ok(iree_status_t status) {
  if (iree_status_is_ok(status))
    return true;
  ADD_FAILURE() << StatusText(status);
  return false;
}
bool Read(const std::filesystem::path &path, std::string *out) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    ADD_FAILURE() << "cannot read " << path;
    return false;
  }
  out->assign(std::istreambuf_iterator<char>(input), {});
  return !input.bad();
}
std::string RequiredEnv(const char *name) {
  const char *value = std::getenv(name);
  if (!value || !*value) {
    ADD_FAILURE() << "required explicit fixture: " << name;
    return {};
  }
  return value;
}
bool Field(iree_string_view_t object, const char *key,
           iree_string_view_t *out) {
  return Ok(iree_json_try_lookup_object_value(
      object, iree_make_cstring_view(key), out));
}
bool StringField(iree_string_view_t object, const char *key, std::string *out) {
  iree_string_view_t raw{};
  if (!Field(object, key, &raw) || !raw.data)
    return false;
  out->resize(raw.size);
  iree_host_size_t size = 0;
  if (!Ok(iree_json_unescape_string(raw, out->size(), out->data(), &size)))
    return false;
  out->resize(size);
  return true;
}
iree_status_t CollectRows(void *data, iree_host_size_t,
                          iree_json_value_type_t type, iree_string_view_t row) {
  if (type != IREE_JSON_VALUE_TYPE_OBJECT)
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "row must be an object");
  static_cast<std::vector<iree_string_view_t> *>(data)->push_back(row);
  return iree_ok_status();
}
iree_status_t CollectToken(void *data, iree_host_size_t,
                           iree_string_view_t value) {
  int64_t token = -1;
  IREE_RETURN_IF_ERROR(iree_json_parse_int64(value, &token));
  if (token < 0 || token > std::numeric_limits<int32_t>::max())
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE);
  static_cast<std::vector<int32_t> *>(data)->push_back(
      static_cast<int32_t>(token));
  return iree_ok_status();
}

bool MaskFloat(std::string *text, iree_string_view_t metadata, double *value,
               std::string *actual_spelling = nullptr) {
  std::string prefix, suffix;
  if (!StringField(metadata, "prefix", &prefix) ||
      !StringField(metadata, "suffix", &suffix) || prefix.empty() ||
      suffix.empty())
    return false;
  auto start = text->find(prefix);
  if (start == std::string::npos ||
      text->find(prefix, start + prefix.size()) != std::string::npos)
    return false;
  start += prefix.size();
  const auto end = text->find(suffix, start);
  if (end == std::string::npos)
    return false;
  const auto spelling = text->substr(start, end - start);
  if (!Ok(iree_json_parse_double(View(spelling), value)) ||
      !std::isfinite(*value))
    return false;
  if (actual_spelling)
    *actual_spelling = spelling;
  text->replace(start, end - start, "[deferred floating spelling]");
  return true;
}

std::string Hex(std::string_view value) {
  constexpr char digits[] = "0123456789abcdef";
  std::string result;
  for (unsigned char byte : value) {
    result += digits[byte >> 4];
    result += digits[byte & 15];
  }
  return result;
}

bool RecordDeferred(iree_string_view_t row, bool bytecode,
                    std::string_view actual, const std::vector<int32_t> &ids) {
  iree_string_view_t id{};
  if (!Field(row, "id", &id) || !id.data)
    return false;
  // The ID is copied as its original escaped JSON string, never interpolated.
  std::ofstream output(RequiredEnv("LOOMIFY_JINJA_DEFERRED_OUTPUT"),
                       std::ios::app);
  output << "{\"id\":\"" << Copy(id) << "\",\"form\":\""
         << (bytecode ? "bytecode" : "source") << "\",\"actual_text_hex\":\""
         << Hex(actual) << "\",\"token_ids\":[";
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i)
      output << ',';
    output << ids[i];
  }
  output << "]}\n";
  return static_cast<bool>(output);
}

class Evaluator {
public:
  bool Init(std::string_view text, bool bytecode, size_t) {
    GeneratedTemplate generated;
    Diagnostic diagnostic;
    if (!CompileTemplate(text, "oracle-template.jinja", &generated,
                         &diagnostic)) {
      ADD_FAILURE() << diagnostic.source_name << ':' << diagnostic.line << ':'
                    << diagnostic.column << ": " << diagnostic.message;
      return false;
    }
    return InitProduct(generated, bytecode);
  }
  bool InitProduct(const GeneratedTemplate &generated, bool bytecode) {
    const auto runfiles = std::filesystem::path(RequiredEnv("TEST_SRCDIR")) /
                          RequiredEnv("TEST_WORKSPACE");
    std::string error;
    if (!PreparedTemplate::Prepare(generated, runfiles.string(),
                                   RequiredEnv("TEST_TMPDIR"), bytecode,
                                   &prepared_, &error)) {
      ADD_FAILURE() << error;
      return false;
    }
    return true;
  }
  iree_status_t Evaluate(std::string_view environment, std::string *out) {
    std::string error;
    int32_t native_status_code = 0;
    if (prepared_->Render(environment, out, &error, &native_status_code))
      return iree_ok_status();
    return iree_make_status(static_cast<iree_status_code_t>(native_status_code),
                            "%s", error.c_str());
  }

private:
  std::unique_ptr<PreparedTemplate> prepared_;
};

void CheckReferences(bool bytecode, bool capability_only) {
  std::string references, tokenizer_json, manifest;
  ASSERT_TRUE(Read(RequiredEnv("LOOMIFY_JINJA_REFERENCE"), &references));
  ASSERT_TRUE(Read(RequiredEnv("LOOMIFY_JINJA_TOKENIZER"), &tokenizer_json));
  ASSERT_TRUE(Read(RequiredEnv("LOOMIFY_JINJA_MANIFEST"), &manifest));
  auto expected_count = [&](const char *key, uint64_t *value) {
    iree_string_view_t raw{};
    return Field(View(manifest), key, &raw) && raw.data &&
           Ok(iree_json_parse_uint64(raw, value));
  };
  uint64_t expected_rows = 0, expected_positive = 0, expected_negative = 0,
           expected_unsupported = 0, expected_deferred = 0;
  ASSERT_TRUE(expected_count("rows", &expected_rows));
  ASSERT_TRUE(expected_count("exact_rows", &expected_positive));
  ASSERT_TRUE(expected_count("error_rows", &expected_negative));
  ASSERT_TRUE(expected_count("native_unsupported_rows", &expected_unsupported));
  ASSERT_TRUE(expected_count("deferred_float_rows", &expected_deferred));
  ASSERT_GT(expected_rows, 0u);
  ASSERT_EQ(expected_rows, expected_positive + expected_negative +
                               expected_unsupported + expected_deferred);
  std::vector<iree_string_view_t> rows;
  ASSERT_TRUE(Ok(
      iree_json_enumerate_array_typed(View(references), CollectRows, &rows)));
  ASSERT_EQ(rows.size(), expected_rows);
  iree_tokenizer_t *raw_tokenizer = nullptr;
  ASSERT_TRUE(Ok(iree_tokenizer_from_huggingface_json(
      View(tokenizer_json), iree_allocator_system(), &raw_tokenizer)));
  std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> tokenizer(
      raw_tokenizer, iree_tokenizer_free);
  std::map<std::string, std::unique_ptr<Evaluator>> evaluators;
  size_t positive = 0, negative = 0, unsupported = 0, deferred = 0,
         attempted = 0;
  for (auto row : rows) {
    iree_string_view_t capability{};
    ASSERT_TRUE(Field(row, "native_unsupported", &capability));
    if ((capability.data != nullptr) != capability_only)
      continue;
    ++attempted;
    // Fatal assertions stop only this row. A materialization or execution
    // failure must not prevent the remaining independent cases being attempted.
    const auto check_row = [&]() {
      std::string id, source;
      ASSERT_TRUE(StringField(row, "id", &id));
      SCOPED_TRACE(id);
      ASSERT_TRUE(StringField(row, "source", &source));
      auto &evaluator = evaluators[source];
      if (!evaluator) {
        auto candidate = std::make_unique<Evaluator>();
        ASSERT_TRUE(candidate->Init(source, bytecode, evaluators.size()));
        evaluator = std::move(candidate);
      }
      iree_string_view_t environment{}, error{}, native_error{};
      ASSERT_TRUE(Field(row, "environment", &environment));
      ASSERT_TRUE(Field(row, "error_contains", &error));
      ASSERT_TRUE(Field(row, "native_error_contains", &native_error));
      ASSERT_NE(environment.data, nullptr);
      iree_string_view_t raw_environment{};
      ASSERT_TRUE(Field(row, "environment_source", &raw_environment));
      std::string environment_text = Copy(environment);
      if (raw_environment.data)
        ASSERT_TRUE(StringField(row, "environment_source", &environment_text));
      std::string actual;
      auto status = evaluator->Evaluate(environment_text, &actual);
      if (capability.data) {
        const auto code = iree_status_code(status);
        const auto message = StatusText(status);
        ASSERT_EQ(code, IREE_STATUS_INVALID_ARGUMENT) << message;
        ++unsupported;
        if (native_error.data) {
          std::string required;
          ASSERT_TRUE(StringField(row, "native_error_contains", &required));
          EXPECT_NE(message.find(required), std::string::npos) << message;
        }
        return;
      }
      if (error.data) {
        ASSERT_FALSE(iree_status_is_ok(status));
        const auto message = StatusText(status);
        ++negative;
        // A source raise_exception message is oracle metadata, not a per-model
        // test-ID switch. Undefined/type diagnostic wrappers may differ.
        if (native_error.data) {
          std::string required;
          ASSERT_TRUE(StringField(row, "native_error_contains", &required));
          EXPECT_NE(message.find(required), std::string::npos) << message;
        }
        return;
      }
      ASSERT_TRUE(Ok(status));
      std::string expected;
      ASSERT_TRUE(StringField(row, "text", &expected));
      iree_string_view_t float_metadata{};
      ASSERT_TRUE(Field(row, "deferred_float", &float_metadata));
      if (float_metadata.data) {
        ++deferred;
        std::string masked_actual = actual, masked_expected = expected;
        double a = 0, e = 0;
        std::string spelling;
        ASSERT_TRUE(MaskFloat(&masked_actual, float_metadata, &a, &spelling));
        ASSERT_TRUE(MaskFloat(&masked_expected, float_metadata, &e));
        EXPECT_EQ(masked_actual, masked_expected);
        iree_string_view_t adjacent{};
        ASSERT_TRUE(Field(float_metadata, "adjacent", &adjacent));
        if (adjacent.data) {
          std::string direction;
          ASSERT_TRUE(StringField(float_metadata, "adjacent", &direction));
          ASSERT_TRUE(direction == "down" || direction == "up");
          const double toward = std::numeric_limits<double>::infinity();
          e = std::nextafter(e, direction == "down" ? -toward : toward);
          std::string expected_native;
          ASSERT_TRUE(
              StringField(float_metadata, "expected_native", &expected_native));
          EXPECT_EQ(spelling, expected_native);
        }
        EXPECT_EQ(a, e);
        EXPECT_EQ(std::signbit(a), std::signbit(e));
      } else {
        ++positive;
        EXPECT_EQ(actual, expected);
      }
      iree_string_view_t ids{};
      ASSERT_TRUE(Field(row, "token_ids", &ids));
      std::vector<int32_t> expected_ids, actual_ids(actual.size() + 16);
      ASSERT_TRUE(
          Ok(iree_json_enumerate_array(ids, CollectToken, &expected_ids)));
      iree_host_size_t count = 0;
      ASSERT_TRUE(Ok(iree_tokenizer_encode(
          tokenizer.get(), View(actual), IREE_TOKENIZER_ENCODE_FLAG_NONE,
          iree_tokenizer_make_token_output(actual_ids.data(), nullptr, nullptr,
                                           actual_ids.size()),
          iree_allocator_system(), &count)));
      actual_ids.resize(count);
      if (!float_metadata.data || actual == expected)
        EXPECT_EQ(actual_ids, expected_ids);
      if (float_metadata.data)
        ASSERT_TRUE(RecordDeferred(row, bytecode, actual, actual_ids));
    };
    check_row();
  }
  EXPECT_EQ(attempted, capability_only ? expected_unsupported
                                       : expected_positive + expected_negative +
                                             expected_deferred);
  EXPECT_EQ(positive, capability_only ? 0u : expected_positive);
  EXPECT_EQ(negative, capability_only ? 0u : expected_negative);
  EXPECT_EQ(unsupported, capability_only ? expected_unsupported : 0u);
  EXPECT_EQ(deferred, capability_only ? 0u : expected_deferred);
}
class JinjaExecutionTest : public ::testing::TestWithParam<bool> {};
TEST_P(JinjaExecutionTest, FloatingSourceAndEffortValues) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "{{ 1.00 }}|{{ -0.0 }}|{{ 1e-5 }}|{{ 1e16 }}|{{ 1e15 }}|"
      "{{ true|float }}|{{ false|float }}|{% set x=0.7 %}{{ -x }}|"
      "{{ value|float }}|{{ value < 0.99 }}|{{ value >= 0.0 }}",
      GetParam(), 0));
  std::string output;
  auto status = evaluator.Evaluate("{\"value\":0.7}", &output);
  ASSERT_TRUE(iree_status_is_ok(status)) << StatusText(status);
  EXPECT_EQ(
      output,
      "1.0|-0.0|1e-05|1e+16|1000000000000000.0|1.0|0.0|-0.7|0.7|True|True");
  for (const char *input : {"{\"value\":{}}", "{\"value\":9007199254740993}"}) {
    output = "preserved";
    status = evaluator.Evaluate(input, &output);
    EXPECT_FALSE(iree_status_is_ok(status));
    iree_status_ignore(status);
    EXPECT_EQ(output, "preserved");
  }
}
TEST_P(JinjaExecutionTest, NativeIntegerValuesFeedFloatingOperations) {
  Evaluator evaluator;
  ASSERT_TRUE(
      evaluator.Init("{{ 7|float }}|{{ (2+3)|float }}|{{ 3<4.5 }}|{{ 4.5>=3 }}|"
                     "{% set f=(2+3)|float %}{{ -f }}",
                     GetParam(), 0));
  std::string output;
  const auto status = evaluator.Evaluate("{}", &output);
  ASSERT_TRUE(iree_status_is_ok(status)) << StatusText(status);
  EXPECT_EQ(output, "7.0|5.0|True|True|-5.0");
}

TEST_P(JinjaExecutionTest, SortedJsonPreservesNestedChildrenAndUnicodeKeys) {
  Evaluator evaluator;
  ASSERT_TRUE(
      evaluator.Init("{{ value|tojson(sort_keys=true,separators=(',',':')) }}|"
                     "{{ value|tojson(sort_keys=false,separators=(',',':')) }}",
                     GetParam(), 0));
  std::string output;
  auto status = evaluator.Evaluate(
      R"({"value":{"z":[{"b":2,"a":1},3],"aa":0,"a":{"\u00e9":4,"Z":3,"":2,"a":1}}})",
      &output);
  ASSERT_TRUE(iree_status_is_ok(status)) << StatusText(status);
  EXPECT_EQ(
      output,
      "{\"a\":{\"\":2,\"Z\":3,\"a\":1,\"é\":4},\"aa\":0,\"z\":[{\"a\":1,\"b\":2},3]}|"
      "{\"z\":[{\"b\":2,\"a\":1},3],\"aa\":0,\"a\":{\"é\":4,\"Z\":3,\"\":2,\"a\":1}}");
}
TEST_P(JinjaExecutionTest, SortedJsonCopiesCompleteStringMembers) {
  Evaluator evaluator;
  ASSERT_TRUE(
      evaluator.Init("{{ value|tojson(sort_keys=true,separators=(',',':')) }}",
                     GetParam(), 0));
  std::string output;
  auto status = evaluator.Evaluate(
      R"({"value":[{"z":"","a":"quotes\" and braces {}","nested":{"z":"é","a":"first"}},{},true]})",
      &output);
  ASSERT_TRUE(iree_status_is_ok(status)) << StatusText(status);
  EXPECT_EQ(
      output,
      R"([{"a":"quotes\" and braces {}","nested":{"a":"first","z":"é"},"z":""},{},true])");
}
TEST_P(JinjaExecutionTest, JsonDefaultOptionsKeepSelectedFormatting) {
  Evaluator evaluator;
  ASSERT_TRUE(
      evaluator.Init("{{ value|tojson(False, None) }}|"
                     "{{ value|tojson(indent=none,separators=none) }}|"
                     "{{ value|tojson(indent=none,separators=(',',':')) }}|"
                     "{{ value|tojson(indent=2,separators=none) }}",
                     GetParam(), 0));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(
      R"({"value":{"escaped\"name":[1,true,null,"é"]}})", &output)));
  EXPECT_EQ(
      output,
      "{\"escaped\\\"name\": [1, true, null, \"é\"]}|"
      "{\"escaped\\\"name\": [1, true, null, \"é\"]}|"
      "{\"escaped\\\"name\":[1,true,null,\"é\"]}|"
      "{\n  \"escaped\\\"name\": [\n    1,\n    true,\n    null,\n    \"é\"\n  ]\n}");
}
TEST_P(JinjaExecutionTest, CaseSensitiveDictsortRetainsDefaultOrder) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "{% for k,v in value|dictsort(case_sensitive=true) %}{{ k }}{% endfor %}|"
      "{% for k,v in value|dictsort(case_sensitive=false) %}{{ k }}{% endfor %}|"
      "{% for k,v in value|dictsort %}{{ k }}{% endfor %}",
      GetParam(), 0));
  std::string output;
  auto status =
      evaluator.Evaluate(R"({"value":{"b":1,"a":2,"Z":3,"A":4}})", &output);
  ASSERT_TRUE(iree_status_is_ok(status)) << StatusText(status);
  EXPECT_EQ(output, "AZab|aAbZ|aAbZ");
}
TEST_P(JinjaExecutionTest, CommentAndRawWhitespaceMatchesJinja) {
  const std::pair<std::string_view, std::string_view> cases[] = {
      {"hello {# c #}\n  {% if true %}x{% endif %}", "hello x"},
      {"hello {# c #}\n  {%- if true %}x{% endif %}", "hello x"},
      {"X\n  {% raw %}\n  {{foo}}\n  {% endraw %}\nY", "X\n\n  {{foo}}\nY"},
      {"X \n {%- raw -%}\n {{ invalid[ }} \n {%- endraw -%}\n Y",
       "X{{ invalid[ }}Y"},
      {"{% raw %}{{ x }}{% endraw +%}\nY", "{{ x }}\nY"},
  };
  for (const auto &[source, expected] : cases) {
    SCOPED_TRACE(source);
    Evaluator evaluator;
    ASSERT_TRUE(evaluator.Init(source, GetParam(), 0));
    std::string output;
    ASSERT_TRUE(Ok(evaluator.Evaluate("{}", &output)));
    EXPECT_EQ(output, expected);
  }
}

TEST_P(JinjaExecutionTest, LongFlatElifChainReachesFinalArm) {
  std::string source = "{% if selector == 0 %}0";
  for (int n = 1; n < 70; ++n) {
    const auto value = std::to_string(n);
    source += "{% elif selector == " + value + " %}" + value;
  }
  source += "{% else %}fallback{% endif %}";
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(source, GetParam(), 0));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"selector":69})", &output)));
  EXPECT_EQ(output, "69");
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"selector":70})", &output)));
  EXPECT_EQ(output, "fallback");
}

TEST(JinjaCompilerTest, FloatingDiagnosticPointsToOriginalBytes) {
  const std::string source = u8"first\r\né\r{{ -1e999 }}";
  GeneratedTemplate output;
  Diagnostic diagnostic;
  ASSERT_FALSE(CompileTemplate(source, "float.jinja", &output, &diagnostic));
  EXPECT_EQ(diagnostic.message, "floating literal must be finite binary64");
  EXPECT_EQ(diagnostic.offset, source.find("1e999"));
  EXPECT_EQ(diagnostic.line, 3u);
  EXPECT_EQ(diagnostic.column, 5u);
}

TEST(JinjaCompilerTest, RejectsMalformedFloatingAndDuplicateSortOptions) {
  for (const char *source :
       {"{{1e999}}", "{{1.}}", "{{1e+}}",
        "{{value|tojson(sort_keys=true,sort_keys=false)}}",
        "{{value|tojson(indent=none,indent=2)}}",
        "{{value|tojson(False,None,indent=2)}}",
        "{{value|tojson(separators=none,separators=(',',':'))}}"}) {
    GeneratedTemplate output;
    Diagnostic diagnostic;
    EXPECT_FALSE(
        CompileTemplate(source, "numeric.jinja", &output, &diagnostic));
  }
}
TEST_P(JinjaExecutionTest, IndependentOriginalTemplateAndSemanticCases) {
  CheckReferences(GetParam(), false);
}
TEST_P(JinjaExecutionTest, RejectsExplicitUnsupportedCapabilities) {
  CheckReferences(GetParam(), true);
}
TEST_P(JinjaExecutionTest, RecursiveResourceFailurePreservesOutputAndReuse) {
  // These intentionally unbounded calls exercise the checked VM frame boundary,
  // not the Python oracle. The outer native test process supplies supervision.
  for (
      const char *source : {
          "{% macro recur() %}prefix{% if explode %}{{ recur() }}{% else %}ok{% endif %}{% endmacro %}{{ recur() }}",
          "{% macro recur(value=recur() if explode else 'ok') %}[{{ value }}]{% endmacro %}{{ recur() }}",
      }) {
    SCOPED_TRACE(source);
    Evaluator evaluator;
    ASSERT_TRUE(evaluator.Init(source, GetParam(), 0));
    std::string output = "preserved sentinel";
    const auto status = evaluator.Evaluate("{\"explode\":true}", &output);
    EXPECT_EQ(iree_status_code(status), IREE_STATUS_RESOURCE_EXHAUSTED)
        << StatusText(iree_status_clone(status));
    iree_status_ignore(status);
    EXPECT_EQ(output, "preserved sentinel");
    ASSERT_TRUE(Ok(evaluator.Evaluate("{\"explode\":false}", &output)));
    EXPECT_EQ(output, std::string(source).find("prefix") != std::string::npos
                          ? "prefixok"
                          : "[ok]");
  }
}
TEST_P(JinjaExecutionTest, RangeBoundsPreserveOutputAndReuse) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "{% for value in range(start,stop,step) %}{{ value }};{% else %}empty{% endfor %}",
      GetParam(), 0));
  for (
      const char *environment : {
          "{\"start\":0,\"stop\":2147483648,\"step\":1}",
          "{\"start\":-9223372036854775808,\"stop\":9223372036854775807,\"step\":1}",
          "{\"start\":9223372036854775807,\"stop\":-9223372036854775808,\"step\":-1}",
          "{\"start\":0,\"stop\":0,\"step\":0}",
          "{\"start\":2,\"stop\":0,\"step\":0}",
          "{\"start\":9223372036854775808,\"stop\":0,\"step\":1}",
          "{\"start\":-9223372036854775809,\"stop\":0,\"step\":1}",
      }) {
    SCOPED_TRACE(environment);
    std::string output = "preserved sentinel";
    const auto status = evaluator.Evaluate(environment, &output);
    EXPECT_FALSE(iree_status_is_ok(status));
    iree_status_ignore(status);
    EXPECT_EQ(output, "preserved sentinel");
    ASSERT_TRUE(Ok(evaluator.Evaluate(
        "{\"start\":2,\"stop\":-1,\"step\":-1,\"range\":\"ignored environment key\"}",
        &output)));
    EXPECT_EQ(output, "2;1;0;");
  }
}
TEST_P(JinjaExecutionTest, BatchedOutputKeepsForcedFlushAndUnicodeBytes) {
  const std::string source =
      "a{{ x }}b{{ x }}c{{ x }}d{{ x }}e{{ x }}f{{ x }}g{{ x }}h{{ x }}i";
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      CompileTemplate(source, "batch-output.jinja", &generated, &diagnostic))
      << diagnostic.message;
  const std::regex batch(R"(func.call @jinja.buf_append8\()");
  EXPECT_EQ(std::distance(std::sregex_iterator(generated.source.begin(),
                                               generated.source.end(), batch),
                          std::sregex_iterator()),
            3);
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
  for (const auto &value : std::vector<std::pair<std::string, std::string>>{
           {R"({"x":"λ\"\\"})", "λ\"\\"}, {R"({"x":""})", ""}}) {
    std::string output, expected;
    for (char c = 'a'; c <= 'i'; ++c) {
      expected += c;
      if (c != 'i')
        expected += value.second;
    }
    ASSERT_TRUE(Ok(evaluator.Evaluate(value.first, &output)));
    EXPECT_EQ(output, expected);
  }
}

TEST_P(JinjaExecutionTest,
       BatchedOutputTransfersCaptureGenerationAndNamespaces) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "{% set ns=namespace(value='N') %}A{{ x }}"
      "{% generation %}B{{ x }}{% set capture %}C{{ x }}"
      "{% generation %}D{{ x }}{% endgeneration %}E{% set ns.value='M' %}"
      "{% endset %}F{{ capture }}G{% endgeneration %}H{{ x }}"
      "{% if flag %}I{% set inside %}J{{ x }}K{% endset %}{{ inside }}"
      "{% else %}L{{ x }}{% endif %}|{{ ns.value }}"
      "{% macro m() %}m{{ x }}n{{ x }}o{% endmacro %}{{ m() }}",
      GetParam(), 0));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"x":"!","flag":true})", &output)));
  EXPECT_EQ(output, "A!B!FC!D!EGH!IJ!K|Mm!n!o");
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"x":"","flag":false})", &output)));
  EXPECT_EQ(output, "ABFCDEGHL|Mmno");
}

TEST_P(JinjaExecutionTest, BatchedLoopElseAndLaterErrorsKeepOutputAndReuse) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "A{{ x }}{% for item in items if item %}B{{ item }}C{{ x }}"
      "{% else %}D{{ x }}E{% endfor %}F{{ x }}"
      "{{ raise_exception('later failure') if fail else 'ok' }}",
      GetParam(), 0));
  std::string output = "sentinel";
  auto status =
      evaluator.Evaluate(R"({"x":"!","items":[1,2],"fail":true})", &output);
  EXPECT_FALSE(iree_status_is_ok(status));
  EXPECT_NE(StatusText(iree_status_clone(status)).find("later failure"),
            std::string::npos);
  iree_status_ignore(status);
  EXPECT_EQ(output, "sentinel");
  ASSERT_TRUE(
      Ok(evaluator.Evaluate(R"({"x":"!","items":[],"fail":false})", &output)));
  EXPECT_EQ(output, "A!D!EF!ok");
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"x":"!","items":[0,1,2],"fail":false})",
                                    &output)));
  EXPECT_EQ(output, "A!B1C!B2C!F!ok");
}

TEST(JinjaCompilerTest, LiteralCollectionsUseCanonicalWireBytesInRodata) {
  const std::string source =
      R"jinja({{ [none, true, false, -0, -0.0, 1e3, -9223372036854775809,)jinja"
      R"jinja( {'key': ('é<&/\"', '\b\t\n\v\f\r\x00')}]|length }})jinja";
  const std::string expected =
      R"json([null, true, false, 0, -0.0, 1000.0, -9223372036854775809, )json"
      R"json({"key": ["é<&/\"", "\b\t\n\u000b\f\r\u0000"]}])json";
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(source, "literal-collection.jinja", &generated,
                              &diagnostic))
      << diagnostic.message;
  EXPECT_TRUE(std::any_of(
      generated.literals.begin(), generated.literals.end(),
      [&](const auto &literal) { return literal.bytes == expected; }));
  for (const char *helper :
       {"@jinja.tojson(", "@jinja.join(", "@jinja.buf_append8("})
    EXPECT_EQ(generated.source.find(helper), std::string::npos);
  EXPECT_FALSE(CompileTemplate("{{ ([('x',)] + [])|length }}",
                               "literal-collection.jinja", &generated,
                               &diagnostic));
  EXPECT_NE(diagnostic.message.find("tuple-derived addition"),
            std::string::npos);
}

TEST(JinjaCompilerTest, TupleMembershipAndAdjacentOutputUseDirectHelpers) {
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate("a{{ 'b' }}c", "coalesced-output.jinja",
                              &generated, &diagnostic))
      << diagnostic.message;
  EXPECT_TRUE(
      std::any_of(generated.literals.begin(), generated.literals.end(),
                  [](const auto &literal) { return literal.bytes == "abc"; }));
  EXPECT_NE(generated.source.find("func.call @jinja.buf_append("),
            std::string::npos);
  EXPECT_EQ(generated.source.find("func.call @jinja.buf_append8("),
            std::string::npos);

  ASSERT_TRUE(CompileTemplate("{{ value in ('left', 'right') }}",
                              "tuple-membership.jinja", &generated,
                              &diagnostic))
      << diagnostic.message;
  EXPECT_NE(generated.source.find("func.call @text.equal("), std::string::npos);
  EXPECT_EQ(generated.source.find("func.call @jinja.contains("),
            std::string::npos);
}

TEST_P(JinjaExecutionTest, ReadOnlyNativeNamespaceFieldRemainsUnboxed) {
  constexpr std::string_view source =
      "{% set state=namespace(value=seed-1) %}{% for i in range(count) %}"
      "{% if state.value > 0 %}x{% endif %}{% endfor %}";
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(source, "read-only-native-field.jinja",
                              &generated, &diagnostic))
      << diagnostic.message;
  EXPECT_EQ(generated.source.find("func.call @jinja.integer("),
            std::string::npos);
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
  std::string result;
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"seed":3,"count":2})", &result)));
  EXPECT_EQ(result, "xx");
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"seed":0,"count":2})", &result)));
  EXPECT_EQ(result, "");
}

TEST_P(JinjaExecutionTest, LoopTargetShadowKeepsNamespaceAliasWrites) {
  Evaluator evaluator;
  ASSERT_TRUE(
      evaluator.Init("{% set outer=namespace(value=seed-1) %}"
                     "{% set writable=namespace(value=0) %}"
                     "{% for outer in range(count) %}{% set alias=writable %}"
                     "{% set alias.value=alias.value+1 %}{% endfor %}"
                     "{{ writable.value }}|{{ outer.value }}",
                     GetParam(), 0));
  std::string result;
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"seed":3,"count":2})", &result)));
  EXPECT_EQ(result, "2|2");
}

TEST_P(JinjaExecutionTest, BranchKeepsNativeIntegerAndPredicateValues) {
  constexpr std::string_view source =
      "{% if flag %}{% set count=left|length %}"
      "{% set enabled=key in ('yes','again') %}"
      "{% else %}{% set count=right|length %}"
      "{% set enabled=key in ('on','again') %}{% endif %}"
      "{% if enabled and count > 0 %}accepted{% endif %}";
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      CompileTemplate(source, "native-branch.jinja", &generated, &diagnostic))
      << diagnostic.message;
  EXPECT_EQ(generated.source.find("func.call @jinja.integer("),
            std::string::npos);
  EXPECT_NE(generated.source.find(", i64, i1) {"), std::string::npos);
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
  std::string result;
  ASSERT_TRUE(Ok(evaluator.Evaluate(
      R"({"flag":true,"left":[1],"right":[],"key":"yes"})", &result)));
  EXPECT_EQ(result, "accepted");
  ASSERT_TRUE(Ok(evaluator.Evaluate(
      R"({"flag":false,"left":[1],"right":[],"key":"on"})", &result)));
  EXPECT_EQ(result, "");
}

TEST_P(JinjaExecutionTest, Utf8StripKeepsRawHelperBehavior) {
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      CompileTemplate("{{ value.lstrip('é界') }}|{{ value.rstrip('é界') }}",
                      "utf8-strip.jinja", &generated, &diagnostic))
      << diagnostic.message;
  EXPECT_NE(generated.source.find("func.call @jinja.strip_utf8("),
            std::string::npos);
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
  std::string result;
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"value":"é界🌍界é"})", &result)));
  EXPECT_EQ(result, "🌍界é|é界🌍");

  GeneratedTemplate raw;
  raw.entrypoint = "raw_strip";
  raw.helper_requirements = {"lib/text/common/strings.loom",
                             "lib/text/common/json.loom",
                             "lib/text/common/jinja.loom"};
  raw.source = R"loom(
func.decl @jinja.strip(%value: buffer, %kind: i64, %chars: buffer, %chars_kind: i64, %left: i1, %right: i1) -> (buffer, i64)
func.def public @raw_strip(%value: buffer) -> (buffer) {
  %string = scalar.constant 0 : i64
  %none = scalar.constant 6 : i64
  %empty = buffer.constant utf8("") : buffer
  %false = scalar.constant false : i1
  %true = scalar.constant true : i1
  %stripped, %kind = func.call @jinja.strip(%value, %string, %empty, %none, %false, %true) : (buffer, i64, buffer, i64, i1, i1) -> (buffer, i64)
  func.return %stripped : buffer
}
)loom";
  Evaluator raw_evaluator;
  ASSERT_TRUE(raw_evaluator.InitProduct(raw, GetParam()));
  const std::string malformed("a\xC2 ", 3);
  ASSERT_TRUE(Ok(raw_evaluator.Evaluate(malformed, &result)));
  EXPECT_EQ(result, malformed);
}

TEST_P(JinjaExecutionTest, DynamicCollectionsKeepExactLengthAndRecovery) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      R"jinja({{ [first, {'inner': middle}, last]|tojson }})jinja", GetParam(),
      0));
  std::string output = "sentinel";
  const auto status = evaluator.Evaluate(R"({"first":"ok","last":3})", &output);
  EXPECT_FALSE(iree_status_is_ok(status));
  iree_status_ignore(status);
  EXPECT_EQ(output, "sentinel");
  const std::string large(514, 'p');
  ASSERT_TRUE(Ok(evaluator.Evaluate(
      R"({"first":")" + large + R"(","middle":"é\n","last":-0.0})", &output)));
  EXPECT_EQ(output, R"([")" + large + R"(", {"inner": "é\n"}, -0.0])");
}

TEST_P(JinjaExecutionTest,
       ProductionConcatExtentChecksLimitBeforeLaterFailure) {
  GeneratedTemplate generated;
  generated.entrypoint = "extent_boundary";
  generated.helper_requirements = {"lib/text/common/strings.loom",
                                   "lib/text/common/json.loom",
                                   "lib/text/common/jinja.loom"};
  generated.source = R"loom(
func.decl @jinja.concat_extent(%prior: i64, %next: i64) -> (i64)
func.decl @jinja.integer(%value: i64) -> (buffer)
func.decl @jinja.truth(%data: buffer, %kind: i64) -> (i1)
func.decl @jinja.get(%data: buffer, %kind: i64, %key: buffer) -> (buffer, i64)
func.decl import("input") @require(%valid: i32, %message: buffer)
global.rodata.def @key = utf8("overflow")
global.rodata.def @later = utf8("later failure")
func.def public @extent_boundary(%environment: buffer) -> (buffer) {
  %max = scalar.constant 9223372036854775807 : i64
  %one = scalar.constant 1 : i64
  %two = scalar.constant 2 : i64
  %key = global.load @key : buffer
  %data, %kind = func.call @jinja.get(%environment, %two, %key) : (buffer, i64, buffer) -> (buffer, i64)
  %overflow = func.call @jinja.truth(%data, %kind) : (buffer, i64) -> (i1)
  %prior = scalar.subi %max, %one : i64
  %next = scf.select %overflow, %two, %one : i64
  %total = func.call @jinja.concat_extent(%prior, %next) : (i64, i64) -> (i64)
  scf.if %overflow {
    %later = global.load @later : buffer
    %false = scalar.constant 0 : i32
    func.call @require(%false, %later) : (i32, buffer)
  }
  %result = func.call @jinja.integer(%total) : (i64) -> (buffer)
  func.return %result : buffer
}
)loom";
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
  std::string output = "sentinel";
  auto status = evaluator.Evaluate(R"({"overflow":true})", &output);
  EXPECT_FALSE(iree_status_is_ok(status));
  EXPECT_EQ(StatusText(iree_status_clone(status)).find("later failure"),
            std::string::npos);
  iree_status_ignore(status);
  EXPECT_EQ(output, "sentinel");
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"overflow":false})", &output)));
  EXPECT_EQ(output, "9223372036854775807");
}

TEST_P(JinjaExecutionTest, RangeCountAcceptsExactNativeExtentWithoutIteration) {
  // Exercise the actual helper at its boundary without constructing or walking
  // two billion rows. Ordinary range rows exercise it through compiler
  // lowering.
  GeneratedTemplate generated;
  generated.entrypoint = "range_count_boundary";
  generated.helper_requirements = {"lib/text/common/strings.loom",
                                   "lib/text/common/json.loom",
                                   "lib/text/common/jinja.loom"};
  generated.source = R"loom(
func.decl @jinja.range_count(%start: i64, %stop: i64, %step: i64) -> (i64)
func.decl @jinja.integer(%value: i64) -> (buffer)
func.def public @range_count_boundary(%environment: buffer) -> (buffer) {
  %zero = scalar.constant 0 : i64
  %one = scalar.constant 1 : i64
  %limit = scalar.constant 2147483647 : i64
  %count = func.call @jinja.range_count(%zero, %limit, %one) : (i64, i64, i64) -> (i64)
  %result = func.call @jinja.integer(%count) : (i64) -> (buffer)
  func.return %result : buffer
}
)loom";
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate("{}", &output)));
  EXPECT_EQ(output, "2147483647");
}
INSTANTIATE_TEST_SUITE_P(SerializedForms, JinjaExecutionTest,
                         ::testing::Values(false, true));

TEST(JinjaCompilerTest, ProvenProducerTagsReachJsonConsumersDirectly) {
  struct Case {
    const char *expression;
    const char *helper;
    int tag;
  };
  for (const auto &item :
       std::vector<Case>{{"value.split(',')", "split", 3},
                         {"value|trim", "trim", 0},
                         {"value.strip()", "strip_utf8", 0},
                         {"value.replace('a','b')", "replace", 0},
                         {"value|replace('a','b')", "replace", 0},
                         {"value|join(',')", "join_values", 0},
                         {"(value|string)[1:]", "slice", 0},
                         {"(value|string)[::-1]", "slice_checked", 0},
                         {"(value|string|list)[1:]", "slice", 3},
                         {"[0] + [1]", "add_value", 3},
                         {"'prefix' + other", "add_value", 0}}) {
    SCOPED_TRACE(item.expression);
    GeneratedTemplate generated;
    Diagnostic diagnostic;
    ASSERT_TRUE(
        CompileTemplate("{{ (" + std::string(item.expression) + ")|tojson }}",
                        "known-result.jinja", &generated, &diagnostic))
        << diagnostic.message;
    const std::regex call(
        "(%[A-Za-z_0-9.$]+), (%[A-Za-z_0-9.$]+) = func.call @jinja\\." +
        std::string(item.helper) + "\\(");
    std::smatch match;
    ASSERT_TRUE(std::regex_search(generated.source, match, call));
    const auto returned_data = match[1].str();
    const auto returned_kind = match[2].str();
    size_t uses = 0;
    const std::regex token(R"(%[A-Za-z_0-9.$]+)");
    for (auto it = std::sregex_iterator(generated.source.begin(),
                                        generated.source.end(), token);
         it != std::sregex_iterator(); ++it)
      uses += it->str() == returned_kind;
    EXPECT_EQ(uses, 1u) << "helper tag must only occur in its retained call";
    const auto consumer = generated.source.find("func.call @jinja.tojson(" +
                                                returned_data + ", ");
    ASSERT_NE(consumer, std::string::npos);
    const auto arguments = generated.source.substr(consumer);
    ASSERT_TRUE(std::regex_search(
        arguments, match,
        std::regex(
            R"(^func.call @jinja\.tojson\([^,]+, (%[A-Za-z_0-9.$]+),)")));
    EXPECT_NE(generated.source.find(match[1].str() + " = scalar.constant " +
                                    std::to_string(item.tag) + " : i64"),
              std::string::npos);
  }
}

TEST_P(JinjaExecutionTest, KnownResultKindsRetainHelperChecksAndRecovery) {
  struct Case {
    const char *expression;
    const char *valid;
    const char *expected;
    const char *invalid;
  };
  for (const auto &item : std::vector<Case>{
           {"value.split(separator)", R"({"value":"a,b","separator":","})",
            R"(["a", "b"])", R"({"value":"a,b","separator":""})"},
           {"value|trim", R"({"value":23})", R"("23")", R"({"value":{}})"},
           {"value.strip()", R"({"value":" a "})", R"("a")", R"({"value":23})"},
           {"value.replace('a','b')", R"({"value":"a"})", R"("b")",
            R"({"value":23})"},
           {"value|replace('a','b',count=limit)", R"({"value":"aa","limit":1})",
            R"("ba")", R"({"value":"aa","limit":9223372036854775808})"},
           {"value|list", R"({"value":"ab"})", R"(["a", "b"])",
            R"({"value":1})"},
           {"value|map('upper')|list", R"({"value":["a","b"]})",
            R"(["A", "B"])", R"({"value":[{}]})"},
           {"value|reject('equalto','x')|list", R"({"value":["a","x"]})",
            R"(["a"])", R"({"value":1})"},
           {"value|reject('equalto','x')|join(',')",
            R"({"value":["a","x","b"]})", R"("a,b")", R"({"value":1})"},
           {"value|join(',')", R"({"value":["a","b"]})", R"("a,b")",
            R"({"value":1})"},
           {"value|sort(attribute='type')", R"({"value":[{"type":"a"}]})",
            R"([{"type": "a"}])", R"({"value":[{"type":null},{"type":1}]})"},
           {"strftime_now('%Y')",
            R"({"__loomify_strftime_now":{"format":"%Y","result":"2026"}})",
            R"("2026")",
            R"({"__loomify_strftime_now":{"format":"%Y","result":2026}})"},
           {"9223372036854775807 + (value == 1)", R"({"value":0})",
            "9223372036854775807", R"({"value":1})"}}) {
    SCOPED_TRACE(item.expression);
    Evaluator evaluator;
    ASSERT_TRUE(evaluator.Init(
        "{{ (" + std::string(item.expression) + ")|tojson }}", GetParam(), 0));
    std::string output = "preserved sentinel";
    auto status = evaluator.Evaluate(item.invalid, &output);
    EXPECT_FALSE(iree_status_is_ok(status));
    iree_status_ignore(status);
    EXPECT_EQ(output, "preserved sentinel");
    ASSERT_TRUE(Ok(evaluator.Evaluate(item.valid, &output)));
    EXPECT_EQ(output, item.expected);
  }
}

TEST_P(JinjaExecutionTest, KnownResultKindsPreserveTupleAndDynamicTags) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "{{ ('a','b')[::-1]|tojson }}|{{ ('a','b')[1:]|list|tojson }}|"
      "{{ (true,1)|min|tojson }}|{{ value|default('fallback')|tojson }}",
      GetParam(), 0));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"value":1.25})", &output)));
  EXPECT_EQ(output, R"(["b", "a"]|["b"]|true|1.25)");
  for (const char *expression :
       {"(('a','b')[1:]|list)+[]", "(('a','b')|sort(attribute='type'))+[]"}) {
    GeneratedTemplate generated;
    Diagnostic diagnostic;
    EXPECT_FALSE(
        CompileTemplate("{{ (" + std::string(expression) + ")|tojson }}",
                        "tuple-kind.jinja", &generated, &diagnostic));
    EXPECT_NE(diagnostic.message.find("tuple-derived addition"),
              std::string::npos);
  }
}

TEST_P(JinjaExecutionTest, KnownResultKindsKeepDynamicAndScopedSemantics) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "{% macro typed(x) %}{{ x.split(',')|tojson }}{% endmacro %}"
      "{% set ns=namespace(value=[]) %}"
      "{% if choose %}{% set ns.value=value.split(',') %}"
      "{% else %}{% set ns.value=value|list %}{% endif %}"
      "{% set text %}{{ typed('c,d') }}{% endset %}"
      "{{ ns.value|tojson }}|{{ text }}|"
      "{{ (value.split(',')[index])|default(none)|tojson }}|"
      "{{ (value.split(',')|min)|tojson if reduce else 'lazy' }}|"
      "{{ (flag and value or false)|tojson }}",
      GetParam(), 0));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(
      R"({"choose":true,"value":"a,b","index":10,"reduce":false,"flag":true})",
      &output)));
  EXPECT_EQ(output, R"(["a", "b"]|["c", "d"]|null|lazy|"a,b")");
  ASSERT_TRUE(Ok(evaluator.Evaluate(
      R"({"choose":false,"value":"ab","index":0,"reduce":false,"flag":false})",
      &output)));
  EXPECT_EQ(output, R"(["a", "b"]|["c", "d"]|"ab"|lazy|false)");
  // Result publication must not remove a helper call merely because its tag is
  // unused, or evaluate a lazy branch's arguments early.
  Evaluator order;
  ASSERT_TRUE(order.Init(
      "{{ value.split(raise_exception('argument first'))|length if run else 7 }}",
      GetParam(), 0));
  ASSERT_TRUE(Ok(order.Evaluate(R"({"run":false,"value":1})", &output)));
  EXPECT_EQ(output, "7");
  output = "preserved sentinel";
  const auto status = order.Evaluate(R"({"run":true,"value":1})", &output);
  EXPECT_FALSE(iree_status_is_ok(status));
  EXPECT_NE(StatusText(iree_status_clone(status)).find("argument first"),
            std::string::npos);
  iree_status_ignore(status);
  EXPECT_EQ(output, "preserved sentinel");
}

TEST(JinjaCompilerTest, NativeScalarConsumersAvoidTextRoundtrip) {
  GeneratedTemplate output;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate("{% set number = ((values|length - 1) + 2) - 1 %}"
                              "{% if not (number > 4) %}yes{% endif %}",
                              "native-scalars.jinja", &output, &diagnostic))
      << diagnostic.message;
  for (const char *helper : {"@jinja.integer(", "@jinja.truth("})
    EXPECT_EQ(output.source.find(helper), std::string::npos) << helper;
  EXPECT_NE(output.source.find("@jinja.add_integer("), std::string::npos);
  ASSERT_TRUE(CompileTemplate("{{ (values|length - 1) + 2 }}",
                              "native-output.jinja", &output, &diagnostic))
      << diagnostic.message;
  EXPECT_NE(output.source.find("func.call @jinja.integer("), std::string::npos);
  ASSERT_TRUE(CompileTemplate("{{ value - 1 }}", "dynamic-number.jinja",
                              &output, &diagnostic))
      << diagnostic.message;
  EXPECT_NE(output.source.find("func.call @jinja.binary_number("),
            std::string::npos);
}

TEST(JinjaCompilerTest, SpecializesKnownScalarsAndSmallStringMembership) {
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(
      "{{ (role|trim)|default('missing') == 'user' }}|"
      "{{ (role|string if flag else 'user') == 'user' }}|"
      "{{ role in ['user','assistant'] }}|{{ (needle|string) in (text|string) }}|"
      "{{ (flag is true) == (other is false) }}|"
      "{{ (role|string)|default('fallback', true) is string }}",
      "specialized-scalars.jinja", &generated, &diagnostic))
      << diagnostic.message;
  EXPECT_NE(generated.source.find("func.call @text.equal("), std::string::npos);
  EXPECT_NE(generated.source.find("func.call @jinja.string_contains("),
            std::string::npos);
  for (const char *helper :
       {"@jinja.equal(", "@jinja.contains(", "@jinja.default("})
    EXPECT_EQ(generated.source.find(helper), std::string::npos) << helper;
}

TEST(JinjaCompilerTest, FoldsConstantsAndElidesValidatedDeadOperations) {
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(
      "{% if ('a' + 'b' == 'ab') and (3 + 1 > 2) %}"
      "{{ true }}{{ -8 % 3 }}{{ '' in '' }}{{ True == 1 }}{{ False == 0.0 }}"
      "{% else %}{{ raise_exception('unreachable') }}{% endif %}"
      "{{ 'ok' if true else raise_exception('unreachable') }}",
      "constant-folding.jinja", &generated, &diagnostic))
      << diagnostic.message;
  EXPECT_FALSE(std::regex_search(generated.source,
                                 std::regex("scf.select [^\n]+ : i64")));
  for (const char *operation :
       {"scf.if ", "func.call @jinja.equal(", "func.call @jinja.add_integer(",
        "func.call @jinja.remainder(", "func.call @text.equal("})
    EXPECT_EQ(generated.source.find(operation), std::string::npos) << operation;
  for (const auto &literal : generated.literals)
    EXPECT_NE(literal.bytes, "unreachable");
  for (const auto *source : {
           "{% if false %}{{ unknown_call() }}{% endif %}",
           "{{ 'chosen' if true else unknown_call() }}",
           "{% macro unused() %}{{ unknown_call() }}{% endmacro %}ok",
       }) {
    const auto previous = generated.source;
    EXPECT_FALSE(
        CompileTemplate(source, "reject-dead.jinja", &generated, &diagnostic));
    EXPECT_EQ(generated.source, previous);
    EXPECT_NE(diagnostic.message.find("unknown_call"), std::string::npos);
  }
}

TEST(JinjaCompilerTest, EmitsOnlyTheReachableMacroGraph) {
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(
      "{% macro unused() %}{{ x|sort(attribute='type')|tojson }}{% endmacro %}"
      "{% if false %}{{ values|map('upper')|join }}{{ left * right }}{% endif %}"
      "{% macro leaf() %}used{% endmacro %}"
      "{% macro entry() %}{{ leaf() }}"
      "{% if false %}{{ unused() }}{% endif %}{% endmacro %}"
      "{{ entry() }}",
      "reachable-macros.jinja", &generated, &diagnostic))
      << diagnostic.message;
  EXPECT_NE(generated.source.find("func.def @jinja.macro.leaf("),
            std::string::npos);
  EXPECT_NE(generated.source.find("func.def @jinja.macro.entry("),
            std::string::npos);
  EXPECT_EQ(generated.source.find("@jinja.macro.unused("), std::string::npos);
  EXPECT_EQ(generated.source.find("@jinja.sort("), std::string::npos);
  EXPECT_EQ(generated.helper_requirements.size(), 3u);
}

TEST(JinjaCompilerTest, HoistsRequireOperandsAndReusesDominatingIntegerBoxes) {
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(
      "{% set n = values|length - 1 %}{{ n|tojson }}{{ n|tojson }}"
      "{% if flag %}{{ n|tojson }}{% else %}{{ n|tojson }}{% endif %}",
      "dominating-operands.jinja", &generated, &diagnostic))
      << diagnostic.message;
  for (const char *operation :
       {R"(func.call @jinja\.integer\()", "scalar.constant 1 : i32",
        "scalar.constant 0 : i32"}) {
    const std::regex pattern(operation);
    EXPECT_EQ(
        std::distance(std::sregex_iterator(generated.source.begin(),
                                           generated.source.end(), pattern),
                      std::sregex_iterator()),
        1)
        << operation;
  }

  ASSERT_TRUE(CompileTemplate(
      "{% set n = values|length - 1 %}"
      "{% if flag %}{{ n|tojson }}{% else %}{{ n|tojson }}{% endif %}"
      "{{ n|tojson }}",
      "sibling-operands.jinja", &generated, &diagnostic))
      << diagnostic.message;
  const std::regex box(R"(func.call @jinja\.integer\()");
  EXPECT_EQ(std::distance(std::sregex_iterator(generated.source.begin(),
                                               generated.source.end(), box),
                          std::sregex_iterator()),
            3);
}

TEST_P(JinjaExecutionTest, SpecializedScalarsKeepResultAndValidationSemantics) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "{{ (role|trim)|default('x') == 'user' }}|"
      "{{ role in ['user','assistant'] }}|{{ missing in [''] }}|"
      "{{ needle in [''] }}|{{ '' in '' }}|{{ True == 1 }}|{{ False == 0.0 }}|"
      "{% if '' or None or (3 - 3) %}bad{% else %}{{ 'a' ~ 'b' }}{% endif %}|"
      "{{ 'x' if true else raise_exception('unreachable') }}",
      GetParam(), 0));
  std::string output;
  ASSERT_TRUE(
      Ok(evaluator.Evaluate(R"({"role":"user","needle":false})", &output)));
  EXPECT_EQ(output, "True|True|False|False|True|True|True|ab|x");
  ASSERT_TRUE(
      Ok(evaluator.Evaluate(R"({"role":" user ","needle":""})", &output)));
  EXPECT_EQ(output, "True|False|False|True|True|True|True|ab|x");

  for (const auto *source : {
           "{{ 'known'|default(raise_exception('eager fallback')) }}",
           "{{ 'known'|default('fallback', raise_exception('eager option')) }}",
           "{{ 9223372036854775807 + 1 }}",
           "{{ 1 % 0 }}",
       }) {
    SCOPED_TRACE(source);
    Evaluator rejected;
    ASSERT_TRUE(rejected.Init(source, GetParam(), 0));
    output = "sentinel";
    EXPECT_NE(
        StatusText(rejected.Evaluate("{}", &output)).find("INVALID_ARGUMENT"),
        std::string::npos);
    EXPECT_EQ(output, "sentinel");
  }
}

TEST_P(JinjaExecutionTest, ItemsPairsParseOncePerRowAndPreserveStorage) {
  const std::string source =
      "{% for k,v in data.items() %}{{ k }}={{ v|tojson }};"
      "{% if loop.previtem is defined %}from {{ loop.previtem[0] }};{% endif %}"
      "{% if loop.nextitem is defined %}to {{ loop.nextitem[0] }};{% endif %}"
      "{% endfor %}|"
      "{% for k,v in data|dictsort if k != 'z' %}{{ k }}={{ v|tojson }};{% endfor %}|"
      "{% for k,v in missing|items %}bad{% else %}empty{% endfor %}";
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      CompileTemplate(source, "items-pairs.jinja", &generated, &diagnostic))
      << diagnostic.message;
  const std::regex unpack(R"(func.call @jinja\.next_member\()");
  EXPECT_EQ(std::distance(std::sregex_iterator(generated.source.begin(),
                                               generated.source.end(), unpack),
                          std::sregex_iterator()),
            3);
  // The environment and each materialized outer array are parsed once.
  // next_member owns the single row parse.
  const std::regex parse(R"(func.call @members\()");
  EXPECT_EQ(std::distance(std::sregex_iterator(generated.source.begin(),
                                               generated.source.end(), parse),
                          std::sregex_iterator()),
            4);
  EXPECT_EQ(generated.source.find("func.call @jinja.iteration("),
            std::string::npos);
  EXPECT_EQ(generated.source.find("func.call @jinja.length("),
            std::string::npos);
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(
      R"({"data":{"z":{"n":2},"a":[1.0, false]}})", &output)));
  EXPECT_EQ(output,
            R"(z={"n": 2};to a;a=[1.0, false];from z;|a=[1.0, false];|empty)");
}

TEST_P(JinjaExecutionTest, NativeScalarsPreserveFormattingAndRegionScopes) {
  const std::vector<std::pair<std::string, std::string>> cases = {
      {"{{ -9223372036854775808 }}|{{ 9223372036854775807 }}|{{ 0 }}|{{ (1 + 2)|tojson }}|{{ [1 + 2, false]|tojson }}",
       "-9223372036854775808|9223372036854775807|0|3|[3, false]"},
      {"{% set x=3-1 %}{% if flag %}{% set x=x+1 %}{% else %}{% set x=x-1 %}{% endif %}{{ x }}",
       "3"},
      {"{% set x=3-1 %}{% if not flag %}{% set x=x+1 %}{% else %}{% set x=x-1 %}{% endif %}{{ x }}",
       "1"},
      {"{% set n=namespace(x=1+1) %}{% if flag %}{% set n.x=n.x+1 %}{% else %}{% set n.x=0 %}{% endif %}{% for i in range(3) %}{% set n.x=n.x+i %}{% endfor %}{{ n.x }}",
       "6"},
      {"{% set n=namespace(x=1+1) %}{% if not flag %}{% set n.x=n.x+1 %}{% else %}{% set n.x=0 %}{% endif %}{% for i in range(3) %}{% set n.x=n.x+i %}{% endfor %}{{ n.x }}",
       "3"},
      {"{% macro f(x=1+2) %}{{ x-1 }}{% endmacro %}{{ f(4+1) }}|{{ f() }}",
       "4|2"},
      {"{% set x=1+2 %}{% macro f() %}{{ x-1 }}{% endmacro %}{{ f() }}", "2"},
      {"{% set x=1+2 %}{{ (x-1) if flag else raise_exception('bad') }}|{{ x-2 if not flag else x+1 }}",
       "2|4"},
      {"{% for i in range(1+1, 4+1) %}{% if loop.first %}first:{% endif %}{{ i-1 }};{% endfor %}",
       "first:1;2;3;"},
      {"{% for i in range(true) %}x{% endfor %}", "x"},
      {"{{ huge }}|{{ floating }}|{% if false %}{{ 9223372036854775807+1 }}{% else %}lazy{% endif %}",
       "9223372036854775808|1.5|lazy"},
      {"{% set x=1+2 %}{{ x|string }}|{{ x|tojson }}|{{ {'x':x}|tojson }}|{{ x ~ ':' ~ true }}",
       "3|3|{\"x\": 3}|3:True"},
  };
  for (const auto &[source, expected] : cases) {
    SCOPED_TRACE(source);
    Evaluator evaluator;
    ASSERT_TRUE(evaluator.Init(source, GetParam(), 0));
    std::string output;
    ASSERT_TRUE(Ok(evaluator.Evaluate(
        "{\"flag\":true,\"huge\":9223372036854775808,\"floating\":1.5}",
        &output)));
    EXPECT_EQ(output, expected);
  }
}

TEST_P(JinjaExecutionTest, NativeScalarsRetainCheckedFailures) {
  for (const char *source : {
           "{% set unused=9223372036854775807+1 %}ok",
           "{{ -(-9223372036854775808) }}",
           "{{ -9223372036854775808-1 }}",
           "{{ 9223372036854775808-1 }}",
           "{{ value-1 }}",
           "{{ value + 1.0 }}",
           "{% for i in range(floating) %}x{% endfor %}",
           "{% for i in range(9223372036854775808) %}x{% endfor %}",
       }) {
    SCOPED_TRACE(source);
    Evaluator evaluator;
    ASSERT_TRUE(evaluator.Init(source, GetParam(), 0));
    std::string output = "preserved";
    const auto status = evaluator.Evaluate(
        "{\"value\":9223372036854775808,\"floating\":1.5}", &output);
    EXPECT_FALSE(iree_status_is_ok(status));
    iree_status_ignore(status);
    EXPECT_EQ(output, "preserved");
  }
}

TEST_P(JinjaExecutionTest, RecursiveNamespaceEffectsKeepCallableBoundaries) {
  struct Case {
    const char *macros;
    const char *expected;
    bool mutual;
  };
  for (const auto &test :
       {Case{"{% macro left(n) %}{% set ns.n=ns.n+1 %}"
             "{% if n %}{{ left(n-1) }}{% endif %}{{ ns.n }}{% endmacro %}",
             "22;2", false},
        Case{"{% macro left(n) %}{% set ns.n=ns.n+1 %}"
             "{% if n %}{{ right(n-1) }}{% endif %}{{ ns.n }}{% endmacro %}"
             "{% macro right(n) %}{{ left(n) }}{% endmacro %}",
             "22;2", true},
        Case{"{% macro left(n=right()) %}{% set ns.n=ns.n+1 %}"
             "{{ n }}{% endmacro %}"
             "{% macro right() %}{{ left(0) }}{% endmacro %}",
             "1;1", true}}) {
    const std::string source = "{% set ns=namespace(n=0) %}" +
                               std::string(test.macros) +
                               "{{ left(1) }};{{ ns.n }}";
    SCOPED_TRACE(source);
    GeneratedTemplate generated;
    Diagnostic diagnostic;
    ASSERT_TRUE(CompileTemplate(source, "recursive-effects.jinja", &generated,
                                &diagnostic))
        << diagnostic.message;
    EXPECT_NE(generated.source.find("func.def @jinja.macro.left("),
              std::string::npos);
    if (test.mutual)
      EXPECT_NE(generated.source.find("func.def @jinja.macro.right("),
                std::string::npos);
    Evaluator evaluator;
    ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
    std::string output;
    ASSERT_TRUE(Ok(evaluator.Evaluate("{}", &output)));
    EXPECT_EQ(output, test.expected);
  }
}

TEST_P(JinjaExecutionTest, NamespaceFieldsKeepUnrelatedMacroSignaturesFixed) {
  std::pair<size_t, size_t> expected{6, 4};
  for (const char *unrelated : {"other=namespace(extra='O')",
                                "other=namespace(extra='O',more=1,noise=2)"}) {
    const auto source =
        "{% set target=namespace(value='T') %}{% set " +
        std::string(unrelated) +
        " %}"
        "{% macro update() %}{% set target.value=target.value~'!' %}"
        "{{ target.value }}{% endmacro %}"
        "{% macro local() %}{% set target=namespace(shadow='S') %}"
        "{% set target.localonly='!' %}{{ target.shadow }}{{ target.localonly }}"
        "{% endmacro %}"
        "{{ update() }}|{{ target.value }}|{{ other.extra }}|{{ local() }}";
    GeneratedTemplate generated;
    Diagnostic diagnostic;
    ASSERT_TRUE(CompileTemplate(source, "namespace-fields.jinja", &generated,
                                &diagnostic))
        << diagnostic.message;
    const auto start =
        generated.source.find("func.def inline @jinja.macro.update(");
    ASSERT_NE(start, std::string::npos);
    const auto header = generated.source.substr(
        start, generated.source.find('\n', start) - start);
    const auto split = header.find(") -> (");
    ASSERT_NE(split, std::string::npos);
    const std::pair<size_t, size_t> counts{
        std::count(header.begin(), header.begin() + split, ':'),
        1 + std::count(header.begin() + split + 6, header.end(), ',')};
    EXPECT_EQ(counts, expected) << header;
    Evaluator evaluator;
    ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
    std::string output;
    ASSERT_TRUE(Ok(evaluator.Evaluate("{}", &output)));
    EXPECT_EQ(output, "T!|T!|O|S!");
  }
}

TEST_P(JinjaExecutionTest,
       NamespaceFieldsIncludeLateAliasWritesAndEmptyObjects) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "{% set left=namespace() %}{% set right=namespace(other='R') %}"
      "{% set a=left %}{% set b=a %}"
      "{% if choose %}{% set alias=b %}{% else %}{% set alias=left %}{% endif %}"
      "{% if choose %}{% set alias.added='A' %}"
      "{% else %}{% set a.added='B' %}{% endif %}"
      "{% for value in values %}{% if value %}{% set b.late='L' %}{% endif %}"
      "{% endfor %}"
      "{{ left.added }}|{{ alias.added }}|{{ left.late|default('missing') }}|"
      "{{ right.added|default('missing') }}|{{ right.other }}",
      GetParam(), 0));
  std::string output;
  ASSERT_TRUE(Ok(
      evaluator.Evaluate(R"({"choose":true,"values":[false,true]})", &output)));
  EXPECT_EQ(output, "A|A|L|missing|R");
  ASSERT_TRUE(
      Ok(evaluator.Evaluate(R"({"choose":false,"values":[]})", &output)));
  EXPECT_EQ(output, "B|B|missing|missing|R");
  Evaluator empty;
  ASSERT_TRUE(empty.Init(
      "{% set state=namespace() %}{% set other=namespace(extra='O') %}"
      "{% if flag %}{{ state.missing|default('yes') }}"
      "{% else %}{{ other.extra }}{% endif %}",
      GetParam(), 0));
  ASSERT_TRUE(Ok(empty.Evaluate(R"({"flag":true})", &output)));
  EXPECT_EQ(output, "yes");
}

TEST_P(JinjaExecutionTest, FilteredLoopCollectsPreboundNamespaceFields) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "{% for row in rows if row %}"
      "{% if ns is defined %}{% set ns.late='x' %}{% endif %}"
      "{% set ns=namespace(other='ok') %}"
      "{{ ns.other }}:{{ ns.late|default('missing') }};{% endfor %}",
      GetParam(), 0));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"rows":[true,false,true]})", &output)));
  EXPECT_EQ(output, "ok:missing;ok:missing;");
}

TEST_P(JinjaExecutionTest,
       NamespaceFieldsKeepMacroShadowingDefaultsAndRecursion) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "{% set ns=namespace(module='M') %}{% set alias=ns %}"
      "{% macro touch() %}{% set copy=alias %}"
      "{% set copy.late=copy.late|default('')~'x' %}{% endmacro %}"
      "{% macro update(n,seed=touch()) %}"
      "{% if n > 0 %}{{ update(n-1,'provided') }}"
      "{% else %}{{ alias.late }}{% endif %}{% endmacro %}"
      "{% macro local(n) %}{% set ns=namespace(local='L') %}"
      "{% set copy=ns %}{% if n %}{% set copy.added='N' %}{% endif %}"
      "{{ ns.local }}:{{ ns.added|default('missing') }}:"
      "{{ ns.module|default('missing') }}{% endmacro %}"
      "{{ update(2) }}|{{ alias.late }}|{{ local(1) }}|"
      "{{ ns.module }}|{{ ns.local|default('missing') }}",
      GetParam(), 0));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate("{}", &output)));
  EXPECT_EQ(output, "x|x|L:N:missing|M|missing");
}

TEST_P(JinjaExecutionTest, NamespaceFieldsKeepConditionalPresenceFallback) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "{% set other=namespace(extra='unrelated') %}"
      "{% for value in values %}"
      "{% if value %}{% set state=namespace(own='new') %}{% endif %}"
      "{{ state.own|default('missing') }}:"
      "{{ state.extra|default('missing') }};{% endfor %}",
      GetParam(), 0));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(
      R"({"values":[true,false],"state":{"own":"external","extra":"E"}})",
      &output)));
  EXPECT_EQ(output, "new:missing;external:E;");
  ASSERT_TRUE(Ok(evaluator.Evaluate(
      R"({"values":[false,true],"state":{"own":"external","extra":"E"}})",
      &output)));
  EXPECT_EQ(output, "external:E;new:missing;");
}

TEST(LoomModuleBuilderTest, RawRelocationPreservesOpaqueSpansAndTokenBounds) {
  const auto relocate = [](std::string_view raw) {
    internal::LoomModuleBuilder destination, incoming;
    destination.InternLiteral("ordinary", "renamed");
    destination.InternLiteral("accented", "utf8");
    incoming.InternLiteral("ordinary", "item");
    incoming.InternLiteral("accented", "itemé");
    incoming.AppendRaw(raw);
    destination.Merge(incoming);
    EXPECT_TRUE(destination.Error().empty()) << destination.Error();
    const auto whole = destination.Source();
    const auto body = whole.find('\n', whole.find('\n') + 1) + 1;
    return whole.substr(body);
  };
  for (const std::string opaque :
       {"\"@item\\", "'@item\\", "// @item", "/* @item", "/* @item *"}) {
    SCOPED_TRACE(opaque);
    EXPECT_EQ(relocate("@item " + opaque), "@renamed " + opaque + "\n");
  }
  EXPECT_EQ(relocate("@item // @item\n@item"), "@renamed // @item\n@renamed\n");
  EXPECT_EQ(relocate("/* @item */@item"), "/* @item */@renamed\n");
  EXPECT_EQ(relocate("@itemé @itemé.field @item$tail"),
            "@utf8 @itemé.field @item$tail\n");
}

TEST_P(JinjaExecutionTest, CollectionDelimitersKeepEmptyValuesAndSliceOrigins) {
  for (
      const auto &[source, expected] :
      std::vector<std::pair<std::string, std::string>>{
          {"{{ ['', 'a', ''][0:3]|join('|') }}", "|a|"},
          {"{{ ',a,'.split(',')|join('|') }}", "|a|"},
          {"{{ {'':'x','b':'y'}|join('|') }}", "|b"},
          {"{% for k,v in {'':'x','b':'y'}.items() %}{{ k }}={{ v }};{% endfor %}",
           "=x;b=y;"},
          {"{{ ['z','','a'][1:3]|join('|') }}", "|a"},
          {"{{ ['', 'a', ''][::-1]|join('|') }}", "|a|"},
          {u8"{{ 'éx'|list|join('|') }}", u8"é|x"}}) {
    SCOPED_TRACE(source);
    GeneratedTemplate generated;
    Diagnostic diagnostic;
    ASSERT_TRUE(CompileTemplate(source, "delimiter-values.jinja", &generated,
                                &diagnostic))
        << diagnostic.message;
    Evaluator evaluator;
    ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
    std::string output;
    ASSERT_TRUE(Ok(evaluator.Evaluate("{}", &output)));
    EXPECT_EQ(output, expected);
  }
}

TEST(LoomModuleBuilderTest, NestedLoopAliasesReachShapesAndAssumptions) {
  using internal::ForRegion;
  internal::FunctionBuilder function({"test"});
  const auto incoming = function.AddArgument("incoming", "index");
  const auto limit = function.AddArgument("limit", "index");
  const auto zero = function.NewValue(), one = function.NewValue();
  function.Prelude().Emit(zero + " = index.constant 0 : index");
  function.Prelude().Emit(one + " = index.constant 1 : index");
  ForRegion outer;
  outer.index = function.NewValue();
  outer.begin = zero;
  outer.end = limit;
  outer.step = one;
  const auto alias = function.NewValue();
  outer.arguments.push_back({alias, incoming, "index", false});
  ForRegion inner;
  inner.index = function.NewValue();
  inner.begin = zero;
  inner.end = limit;
  inner.step = one;
  const auto nested_alias = function.NewValue();
  inner.arguments.push_back({nested_alias, alias, "index", false});
  const auto bounded = function.NewValue(), shape = function.NewValue();
  inner.body.Emit(bounded + " = index.assume " + nested_alias + " [range(" +
                  nested_alias + ", 0, 7)] : index");
  inner.body.Emit(shape + " = shape.make " + nested_alias + " : index");
  inner.body.Emit("scf.yield");
  outer.body.Emit(std::move(inner));
  outer.body.Emit("scf.yield");
  function.Body().Emit(std::move(outer));
  function.Body().Emit("func.return");
  std::string source;
  function.Write(source);
  EXPECT_NE(source.find("index.assume %incoming [range(%incoming, 0, 7)]"),
            std::string::npos);
  EXPECT_NE(source.find("shape.make %incoming : index"), std::string::npos);
  EXPECT_EQ(source.find("%j3"), std::string::npos);
  EXPECT_EQ(source.find("%j5"), std::string::npos);
  EXPECT_LT(source.find("index.constant 0"), source.find("scf.for"));
}

TEST_P(JinjaExecutionTest, ProvenBooleanValueAndLocalJoinsKeepNativeTruth) {
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      CompileTemplate("{% set a = (left == 1) if pick == 0 else (right == 2) %}"
                      "{% if a %}T{% else %}F{% endif %}|"
                      "{% if pick == 0 %}{% set b = left == 1 %}"
                      "{% else %}{% set b = right == 2 %}{% endif %}"
                      "{% if b %}T{% else %}F{% endif %}",
                      "boolean-joins.jinja", &generated, &diagnostic))
      << diagnostic.message;
  EXPECT_EQ(generated.source.find("@jinja.truth("), std::string::npos);
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
  for (const auto &[environment, expected] :
       std::vector<std::pair<std::string, std::string>>{
           {R"({"pick":0,"left":1,"right":0})", "T|T"},
           {R"({"pick":1,"left":0,"right":2})", "T|T"},
           {R"({"pick":0,"left":0,"right":2})", "F|F"}}) {
    std::string output;
    ASSERT_TRUE(Ok(evaluator.Evaluate(environment, &output)));
    EXPECT_EQ(output, expected);
  }
}

TEST_P(JinjaExecutionTest, MixedBooleanJoinsRetainGenericTruth) {
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      CompileTemplate("{% set value = (left == 1) if pick == 0 else fallback %}"
                      "{% if value %}T{% else %}F{% endif %}",
                      "mixed-boolean-join.jinja", &generated, &diagnostic))
      << diagnostic.message;
  EXPECT_NE(generated.source.find("@jinja.truth("), std::string::npos);
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
  for (const auto &[environment, expected] :
       std::vector<std::pair<std::string, std::string>>{
           {R"({"pick":0,"left":1})", "T"},
           {R"({"pick":1})", "F"},
           {R"({"pick":1,"fallback":""})", "F"},
           {R"({"pick":1,"fallback":[]})", "F"},
           {R"({"pick":1,"fallback":0.0})", "F"},
           {R"({"pick":1,"fallback":0.5})", "T"},
           {R"({"pick":1,"fallback":9223372036854775808})", "T"}}) {
    std::string output;
    ASSERT_TRUE(Ok(evaluator.Evaluate(environment, &output)));
    EXPECT_EQ(output, expected);
  }
}

TEST_P(JinjaExecutionTest, BooleanJoinKeepsLazyMacroAndOverflowEffects) {
  for (
      const auto &source : std::vector<std::string>{
          "{% set ns=namespace(n=0) %}"
          "{% macro mark(value='yes') %}{% set ns.n=ns.n+1 %}{{ value }}{% endmacro %}"
          "{% set joined = (mark() == 'yes') if pick == 0 "
          "else (raise_exception('selected failure') == '') %}"
          "{% if joined %}{{ ns.n }}{% endif %}",
          "{% set joined = true if pick == 0 "
          "else ((9223372036854775807 + 1) == 0) %}"
          "{% if joined %}1{% endif %}"}) {
    Evaluator evaluator;
    ASSERT_TRUE(evaluator.Init(source, GetParam(), 0));
    std::string output;
    ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"pick":0})", &output)));
    EXPECT_EQ(output, "1");
    output = "preserved";
    const auto status = evaluator.Evaluate(R"({"pick":1})", &output);
    EXPECT_FALSE(iree_status_is_ok(status));
    iree_status_ignore(status);
    EXPECT_EQ(output, "preserved");
    ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"pick":0})", &output)));
    EXPECT_EQ(output, "1");
  }
}

TEST_P(JinjaExecutionTest, ReadOnlyLoopOmitsAllNamespaceTransport) {
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(
      "{% set state=namespace(value=7) %}{% for i in range(count) %}"
      "{{ state.value }}{% endfor %}|{{ state.value }}",
      "read-loop.jinja", &generated, &diagnostic))
      << diagnostic.message;
  std::smatch match;
  ASSERT_TRUE(
      std::regex_search(generated.source, match,
                        std::regex(R"(= scf.for [^\n]* -> \(([^)]*)\))")));
  EXPECT_EQ(match[1].str(), "buffer, offset");
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"count":2})", &output)));
  EXPECT_EQ(output, "77|7");
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"count":0})", &output)));
  EXPECT_EQ(output, "|7");
}

TEST_P(JinjaExecutionTest, LoopCarriesTransitiveAliasDefaultMacroWrites) {
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(
      "{% set state=namespace(value=1) %}{% set alias=state %}"
      "{% set idle=namespace(value='I') %}"
      "{% macro bump() %}{% set alias.value=alias.value+1 %}{% endmacro %}"
      "{% macro wrapper(seed=bump()) %}{{ seed }}{% endmacro %}"
      "{% for i in range(count) %}{{ wrapper() }}{% endfor %}"
      "{{ state.value }}|{{ idle.value }}",
      "write-loop.jinja", &generated, &diagnostic))
      << diagnostic.message;
  std::smatch match;
  ASSERT_TRUE(
      std::regex_search(generated.source, match,
                        std::regex(R"(= scf.for [^\n]* -> \(([^)]*)\))")));
  EXPECT_EQ(match[1].str(), "buffer, offset, i1, buffer, i64");
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"count":3})", &output)));
  EXPECT_EQ(output, "4|I");
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"count":0})", &output)));
  EXPECT_EQ(output, "1|I");
}

TEST_P(JinjaExecutionTest, NestedLoopsRebindReadOnlyStateAndKeepFilterElse) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "{% set state=namespace(value=7) %}"
      "{% for row in rows if row %}"
      "{% for value in row if value %}{{ state.value }}:{{ value }};"
      "{% else %}inner={{ state.value }};{% endfor %}"
      "{% else %}outer={{ state.value }};{% endfor %}"
      "{{ state.value }}",
      GetParam(), 0));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"rows":[[],[0],[1,2]]})", &output)));
  EXPECT_EQ(output, "inner=7;7:1;7:2;7");
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"rows":[[]]})", &output)));
  EXPECT_EQ(output, "outer=7;7");
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"rows":[]})", &output)));
  EXPECT_EQ(output, "outer=7;7");
}

TEST_P(JinjaExecutionTest, PrunedLoopStillValidatesAndRecoversAfterFailure) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init("{% set idle=namespace(n=9223372036854775807) %}"
                             "{% for a,b in pairs %}{{ idle.n }};{% endfor %}"
                             "{{ idle.n }}",
                             GetParam(), 0));
  std::string output = "preserved sentinel";
  auto status = evaluator.Evaluate(R"({"pairs":[[1]]})", &output);
  EXPECT_FALSE(iree_status_is_ok(status));
  iree_status_ignore(status);
  EXPECT_EQ(output, "preserved sentinel");
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"pairs":[[1,2]]})", &output)));
  EXPECT_EQ(output, "9223372036854775807;9223372036854775807");
}

TEST_P(JinjaExecutionTest, CompoundConditionsKeepNativePredicates) {
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(
      "{% if (a and not b) or (c if pick else d) %}T{% else %}F{% endif %}",
      "native-condition.jinja", &generated, &diagnostic))
      << diagnostic.message;
  const std::regex region(R"(= scf.if [^\n]* -> \(([^)]*)\))");
  size_t predicates = 0;
  for (auto it = std::sregex_iterator(generated.source.begin(),
                                      generated.source.end(), region);
       it != std::sregex_iterator(); ++it) {
    if ((*it)[1].str() == "i1")
      ++predicates;
    EXPECT_NE((*it)[1].str(), "buffer, i64");
  }
  EXPECT_EQ(predicates, 3);
  const std::regex truth(R"(func.call @jinja.truth\()");
  EXPECT_EQ(std::distance(std::sregex_iterator(generated.source.begin(),
                                               generated.source.end(), truth),
                          std::sregex_iterator()),
            5);
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(
      R"({"a":true,"b":false,"pick":false,"d":false})", &output)));
  EXPECT_EQ(output, "T");
  ASSERT_TRUE(
      Ok(evaluator.Evaluate(R"({"a":false,"pick":true,"c":[]})", &output)));
  EXPECT_EQ(output, "F");
}

TEST_P(JinjaExecutionTest,
       TruthContextPreservesFalsyValuesAndReturnedOperands) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "{% if value and true %}T{% else %}F{% endif %}|"
      "{% if not (value if choose else absent) %}N{% endif %}|"
      "{{ (value or 'fallback') | tojson }}|{{ (value and 'rhs') | tojson }}",
      GetParam(), 0));
  for (const char *value : {"null", "false", "0", "\"\"", "[]", "{}"}) {
    SCOPED_TRACE(value);
    std::string output;
    ASSERT_TRUE(Ok(evaluator.Evaluate(
        std::string("{\"choose\":true,\"value\":") + value + "}", &output)));
    EXPECT_EQ(output, std::string("F|N|\"fallback\"|") + value);
  }
  std::string output;
  ASSERT_TRUE(
      Ok(evaluator.Evaluate(R"({"choose":true,"value":[1]})", &output)));
  EXPECT_EQ(output, "T||[1]|\"rhs\"");
  Evaluator missing;
  ASSERT_TRUE(
      missing.Init("{% if absent and true %}T{% else %}F{% endif %}|"
                   "{% if not (value if choose else absent) %}N{% endif %}",
                   GetParam(), 0));
  ASSERT_TRUE(Ok(missing.Evaluate(R"({"choose":false})", &output)));
  EXPECT_EQ(output, "F|N");
}

TEST_P(JinjaExecutionTest,
       NativeConditionsMergeLazyTransitiveNamespaceEffects) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "{% set state=namespace(value=1) %}{% set alias=state %}"
      "{% macro bump() %}{% set alias.value=alias.value+1 %}E{% endmacro %}"
      "{% macro wrapper(seed=bump()) %}{{ seed }}{% endmacro %}"
      "{% if run and not (not wrapper()) %}T{% else %}F{% endif %}|"
      "{% if (wrapper() if choose else false) or false %}C{% endif %}|"
      "{{ state.value }}|"
      "{% for item in items if item and (run or false) %}{{ item }}"
      "{% else %}empty{% endfor %}|{{ item | default('outer') }}",
      GetParam(), 0));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(
      R"({"run":true,"choose":true,"items":[0,1,2]})", &output)));
  EXPECT_EQ(output, "T|C|3|12|outer");
  ASSERT_TRUE(Ok(evaluator.Evaluate(
      R"({"run":false,"choose":false,"items":[0,1,2]})", &output)));
  EXPECT_EQ(output, "F||1|empty|outer");
}

TEST_P(JinjaExecutionTest, NativeConditionsPreserveLazyErrorsAndOutputReuse) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "{% if (left and raise_exception('first')) or "
      "(right and raise_exception('second')) %}T{% else %}F{% endif %}",
      GetParam(), 0));
  std::string output;
  ASSERT_TRUE(
      Ok(evaluator.Evaluate(R"({"left":false,"right":false})", &output)));
  EXPECT_EQ(output, "F");
  output = "preserved sentinel";
  auto status = evaluator.Evaluate(R"({"left":true,"right":true})", &output);
  EXPECT_FALSE(iree_status_is_ok(status));
  EXPECT_NE(StatusText(iree_status_clone(status)).find("first"),
            std::string::npos);
  iree_status_ignore(status);
  EXPECT_EQ(output, "preserved sentinel");
  ASSERT_TRUE(
      Ok(evaluator.Evaluate(R"({"left":false,"right":false})", &output)));
  EXPECT_EQ(output, "F");
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  EXPECT_FALSE(CompileTemplate("{% if false and unsupported() %}T{% endif %}",
                               "untaken.jinja", &generated, &diagnostic));
}

TEST_P(JinjaExecutionTest, PureOperandsHaveOneDominatingDefinitionPerFunction) {
  const std::string source =
      "{% macro first(value='é') %}{% if choose %}{{ value }}{{ 1 }}"
      "{% else %}{% for item in items %}{{ value }}{{ 1 }}"
      "{% else %}{{ value }}{{ 1 }}{% endfor %}{% endif %}{% endmacro %}"
      "{% macro second(value='é') %}{% set capture %}{{ value }}{{ 1 }}"
      "{% endset %}{{ capture }}{% endmacro %}"
      "{{ first() }}|{{ second() }}|{{ true | tojson }}|"
      "{{ false | tojson }}|{{ 0 }}|{{ 1.0 }}|{{ -0.0 }}";
  GeneratedTemplate generated, again;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      CompileTemplate(source, "operands.jinja", &generated, &diagnostic))
      << diagnostic.message;
  ASSERT_TRUE(CompileTemplate(source, "operands.jinja", &again, &diagnostic));
  EXPECT_EQ(generated.source, again.source);
  const std::regex function(R"(func\.def[^\n]*\{\n([\s\S]*?)\n\})");
  const std::regex operand(
      R"(^([ ]*)%j[0-9]+ = (scalar\.constant[^\n]* : i(?:64|1)|global\.load @[^\n]*))",
      std::regex::multiline);
  size_t functions = 0;
  for (auto it = std::sregex_iterator(generated.source.begin(),
                                      generated.source.end(), function);
       it != std::sregex_iterator(); ++it) {
    ++functions;
    const auto body = (*it)[1].str();
    std::map<std::string, int> definitions;
    size_t operands = 0;
    for (auto op = std::sregex_iterator(body.begin(), body.end(), operand);
         op != std::sregex_iterator(); ++op) {
      EXPECT_EQ((*op)[1].str(), "  ");
      EXPECT_EQ(++definitions[(*op)[2].str()], 1);
      EXPECT_LT(static_cast<size_t>((*op).position()), body.find("func.call"));
      ++operands;
    }
    EXPECT_GT(operands, 0u);
    // Equal literal operands in different macro functions still have their
    // own entry definitions, checked by SOURCE/BC validation below.
    EXPECT_NE(body.find("scalar.constant 0 : i64"), std::string::npos);
  }
  EXPECT_EQ(functions, 3u);
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
  std::string output;
  for (const char *environment :
       {R"({"choose":true,"items":[]})", R"({"choose":false,"items":[]})"}) {
    ASSERT_TRUE(Ok(evaluator.Evaluate(environment, &output)));
    EXPECT_EQ(output, "é1|é1|true|false|0|1.0|-0.0");
  }
  ASSERT_TRUE(
      Ok(evaluator.Evaluate(R"({"choose":false,"items":[1,2]})", &output)));
  EXPECT_EQ(output, "é1é1|é1|true|false|0|1.0|-0.0");
}

TEST_P(JinjaExecutionTest, PureLazyRegionOmitsUnchangedNamespaceTransport) {
  const std::string source = "{% set state=namespace(value=7) %}"
                             "{{ 'yes' if flag else 'no' }}|{{ state.value }}";
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      CompileTemplate(source, "pure-region.jinja", &generated, &diagnostic))
      << diagnostic.message;
  const std::regex region(R"(= scf.if [^\n]* -> \(([^)]*)\))");
  auto it = std::sregex_iterator(generated.source.begin(),
                                 generated.source.end(), region);
  ASSERT_NE(it, std::sregex_iterator());
  EXPECT_EQ((*it)[1].str(), "buffer, i64");
  EXPECT_EQ(++it, std::sregex_iterator());
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"flag":true})", &output)));
  EXPECT_EQ(output, "yes|7");
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"flag":false})", &output)));
  EXPECT_EQ(output, "no|7");
}

TEST_P(JinjaExecutionTest, StatementRegionCarriesOnlyChangedNamespaceIdentity) {
  const std::string source = "{% set left=namespace(value='L') %}"
                             "{% set right=namespace(value='R') %}"
                             "{% if flag %}{% set left.value='T' %}{% endif %}"
                             "{{ left.value }}|{{ right.value }}";
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      CompileTemplate(source, "changed-region.jinja", &generated, &diagnostic))
      << diagnostic.message;
  std::smatch match;
  ASSERT_TRUE(
      std::regex_search(generated.source, match,
                        std::regex(R"(= scf.if [^\n]* -> \(([^)]*)\))")));
  // Text output plus only left's presence/data/kind; right stays incoming SSA.
  EXPECT_EQ(match[1].str(), "buffer, offset, i1, buffer, i64");
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"flag":true})", &output)));
  EXPECT_EQ(output, "T|R");
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"flag":false})", &output)));
  EXPECT_EQ(output, "L|R");
}

TEST_P(JinjaExecutionTest, LazyRegionPreservesTransitiveDefaultMacroEffects) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "{% set state=namespace(value=1) %}{% set alias=state %}"
      "{% set idle=namespace(other='I') %}"
      "{% macro bump() %}{% set alias.value=alias.value+1 %}E{% endmacro %}"
      "{% macro wrapper(seed=bump()) %}{{ seed }}{% endmacro %}"
      "{% set chosen=run and wrapper() or 'skip' %}"
      "{{ chosen }}|{{ state.value }}|{{ idle.other }}",
      GetParam(), 0));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"run":true})", &output)));
  EXPECT_EQ(output, "E|2|I");
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"run":false})", &output)));
  EXPECT_EQ(output, "skip|1|I");
  Evaluator failure;
  ASSERT_TRUE(
      failure.Init("{% set state=namespace(value=1) %}{% set alias=state %}"
                   "{% macro boom() %}{% set alias.value=2 %}"
                   "{{ raise_exception('lazy failure') }}{% endmacro %}"
                   "{{ boom() if run else state.value }}",
                   GetParam(), 0));
  output = "preserved sentinel";
  auto status = failure.Evaluate(R"({"run":true})", &output);
  EXPECT_FALSE(iree_status_is_ok(status));
  EXPECT_NE(StatusText(iree_status_clone(status)).find("lazy failure"),
            std::string::npos);
  iree_status_ignore(status);
  EXPECT_EQ(output, "preserved sentinel");
  ASSERT_TRUE(Ok(failure.Evaluate(R"({"run":false})", &output)));
  EXPECT_EQ(output, "1");
}

TEST_P(JinjaExecutionTest, RegionYieldsMaterializeNativeValuesInsideTheirArms) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init("{% set idle=namespace(n=9223372036854775807) %}"
                             "{% if flag %}{% set local=1+2 %}"
                             "{% else %}{% set local=4 %}{% endif %}"
                             "{{ idle.n }}|{{ local }}|{{ 5 if flag else 6 }}",
                             GetParam(), 0));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"flag":true})", &output)));
  EXPECT_EQ(output, "9223372036854775807|3|5");
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"flag":false})", &output)));
  EXPECT_EQ(output, "9223372036854775807|4|6");
}

NamedInputs ProjectedTestInputs() {
  return {{{"content", InputParameterType::Buffer},
           {"reasoning", InputParameterType::Buffer},
           {"formatted_tools", InputParameterType::Buffer}},
          {{"formatted", InputValueKind::String, 2, {}}},
          ProjectedRecord{
              "assistant",
              {{"content", 0, ProjectedFieldKind::NullableString, 2},
               {"reasoning_content", 1, ProjectedFieldKind::OptionalString, {}},
               {"tool_calls", 2, ProjectedFieldKind::OptionalString, {}}}}};
}

TEST_P(JinjaExecutionTest, CompletionOperandsPreserveSyntheticFieldKinds) {
  const std::string source =
      "{{ assistant.content is none }}|{{ assistant.content is string }}|"
      "{{ assistant.reasoning_content is defined }}|"
      "{{ assistant.tool_calls is defined }}|{{ assistant.role is defined }}|"
      "{{ assistant.other is defined }}|{{ formatted }}|{{ formatted is string }}|"
      "{{ assistant['content'] }}|{{ assistant.reasoning_content|default('ABSENT') }}|"
      "{{ assistant.tool_calls|default('ABSENT') }}|{{ external }}";
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic));
  const auto workers = ProjectedTestInputs();
  GeneratedTemplate direct, generic;
  ASSERT_TRUE(CompileTemplateRenderer(source, "completion.jinja", ast, &direct,
                                      &diagnostic, "_direct", &workers));
  ASSERT_TRUE(CompileTemplateRenderer(source, "completion.jinja", ast, &generic,
                                      &diagnostic, "_generic"));
  ASSERT_EQ(direct.native_input_bindings,
            (std::vector<std::string>{"assistant", "formatted"}));
  EXPECT_TRUE(generic.native_input_bindings.empty());
  EXPECT_EQ(direct.source.find("utf8(\"assistant\")"), std::string::npos);
  for (
      const auto &row : std::vector<std::array<std::string, 4>>{
          {"", "", "", R"({"content":""})"},
          {"", "", "TOOL", R"({"content":null,"tool_calls":"TOOL"})"},
          {"hello", "why", "",
           R"({"content":"hello","reasoning_content":"why"})"},
          {"hello", "why", "TOOL",
           R"({"content":"hello","reasoning_content":"why","tool_calls":"TOOL"})"},
          {"x\"y", "line\nbreak", "",
           R"({"content":"x\"y","reasoning_content":"line\nbreak"})"}}) {
    GeneratedTemplate wrapper;
    wrapper.entrypoint = "test.completion";
    for (size_t i = 0; i < 3; ++i)
      wrapper.source += internal::LoomModuleBuilder::LiteralDeclaration(
          {{"test.value" + std::to_string(i)}, row[i]});
    wrapper.source +=
        "func.def public @test.completion(%env: buffer) -> (buffer) {\n";
    for (size_t i = 0; i < 3; ++i)
      wrapper.source += "  %v" + std::to_string(i) +
                        " = global.load @test.value" + std::to_string(i) +
                        " : buffer\n";
    wrapper.source +=
        "  %result = func.call @" + direct.entrypoint +
        "(%env, %v0, %v1, %v2) : (buffer, buffer, buffer, buffer) -> (buffer)\n  func.return %result : buffer\n}\n";
    GeneratedTemplate combined;
    ASSERT_TRUE(CombineGeneratedTemplates({direct, wrapper}, wrapper.entrypoint,
                                          &combined, &diagnostic));
    EXPECT_TRUE(combined.native_input_bindings.empty());
    GeneratedTemplate selected, nested;
    ASSERT_TRUE(CombineGeneratedTemplates({direct, wrapper}, direct.entrypoint,
                                          &selected, &diagnostic));
    ASSERT_TRUE(CombineGeneratedTemplates({selected}, direct.entrypoint,
                                          &nested, &diagnostic));
    EXPECT_EQ(nested.native_input_bindings, direct.native_input_bindings);
    Evaluator fast, old;
    ASSERT_TRUE(fast.InitProduct(combined, GetParam()));
    ASSERT_TRUE(old.InitProduct(generic, GetParam()));
    std::string a, b;
    const std::string base = R"({"external":"GLOBAL","formatted":")" + row[2] +
                             "\",\"assistant\":" + row[3] + "}";
    ASSERT_TRUE(Ok(fast.Evaluate(base, &a)));
    ASSERT_TRUE(Ok(old.Evaluate(base, &b)));
    EXPECT_EQ(a, b);
  }
}

TEST(JinjaCompletionOperands, EscapesAndRebindingsRetainEnvironmentAbi) {
  const auto workers = ProjectedTestInputs();
  for (
      const std::string source :
      {"{{ assistant }}", "{% set alias=assistant %}{{ alias.content }}",
       "{% set assistant=other %}{{ assistant.content }}",
       "{% set formatted=other %}{{ formatted }}",
       "{% for assistant in messages %}{{ assistant.content }}{% endfor %}",
       "{% for key,assistant in pairs %}{{ assistant.content }}{% endfor %}",
       "{% for assistant,key in pairs %}{{ assistant.content }}{% endfor %}",
       "{% for key,formatted in pairs %}{{ formatted }}{% endfor %}",
       "{% for formatted,key in pairs %}{{ formatted }}{% endfor %}",
       "{% for field in assistant %}{{ field }}{% endfor %}",
       "{{ assistant|tojson }}", "{{ assistant[key] }}",
       "{% macro m() %}{{ assistant.content }}{% endmacro %}{{ m() }}",
       "{% macro m(x=assistant.content) %}{{ x }}{% endmacro %}{{ m() }}",
       "{% macro m() %}{{ formatted }}{% endmacro %}{{ m() }}",
       "{% macro a() %}{{ assistant.content }}{% endmacro %}{% macro b() %}{{ a() }}{% endmacro %}{{ b() }}"}) {
    SCOPED_TRACE(source);
    Template ast;
    Diagnostic diagnostic;
    GeneratedTemplate product, generic;
    ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic));
    ASSERT_TRUE(CompileTemplateRenderer(source, "fallback.jinja", ast, &generic,
                                        &diagnostic));
    ASSERT_TRUE(CompileTemplateRenderer(source, "fallback.jinja", ast, &product,
                                        &diagnostic, "", &workers))
        << diagnostic.message;
    EXPECT_TRUE(product.native_input_bindings.empty());
    EXPECT_EQ(product.source, generic.source);
    EXPECT_EQ(product.external_bindings, generic.external_bindings);
    EXPECT_EQ(product.protected_bindings, generic.protected_bindings);
    EXPECT_NE(product.source.find("(%environment: buffer) -> (buffer)"),
              std::string::npos);
  }
}

GeneratedTemplate MacroRecipe(std::string_view source, std::string_view suffix,
                              const Template *slice = nullptr) {
  Template ast;
  Diagnostic diagnostic;
  GeneratedTemplate generated;
  if (!slice) {
    EXPECT_TRUE(ParseTemplate(source, &ast, &diagnostic)) << diagnostic.message;
    slice = &ast;
  }
  EXPECT_TRUE(CompileTemplateRenderer(source, "macro-fragment.jinja", *slice,
                                      &generated, &diagnostic, suffix))
      << diagnostic.message;
  return generated;
}

TEST_P(JinjaExecutionTest, OwnedNamespaceIdsDoNotDependOnOffsets) {
  const std::string source =
      "{% set a = namespace(value='a') %}"
      "{% set b = namespace(value='b') %}"
      "{% for item in values if item %}"
      "{% set local = namespace(value=item) %}"
      "{{ local.value }}{% endfor %}{{ a.value }}{{ b.value }}";
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic));
  ASSERT_EQ(ast.body[2].kind, Node::Kind::For);
  ast.body[0].offset = ast.body[1].offset = ast.body[2].body[0].offset = 0;
  GeneratedTemplate product;
  ASSERT_TRUE(CompileTemplateRenderer(source, "synthetic-namespaces.jinja", ast,
                                      &product, &diagnostic))
      << diagnostic.message;
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(product, GetParam()));
  std::string result;
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"values":["x","", "y"]})", &result)));
  EXPECT_EQ(result, "xyab");
}

TEST_P(JinjaExecutionTest, OwnedPositionalCallsNeedNoKeywordSlots) {
  const std::string source = "{% macro echo(value) %}{{ value }}{% endmacro %}"
                             "{{ echo('j') }}{{ 'xa'|replace('x','') }}";
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic));
  ast.body[1].expression.keywords.clear();
  ast.body[2].expression.keywords.clear();
  GeneratedTemplate product;
  ASSERT_TRUE(CompileTemplateRenderer(source, "synthetic-calls.jinja", ast,
                                      &product, &diagnostic))
      << diagnostic.message;
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(product, GetParam()));
  std::string result;
  ASSERT_TRUE(Ok(evaluator.Evaluate("{}", &result)));
  EXPECT_EQ(result, "ja");
}

TEST(JinjaCompilerTest, OwnedNamespaceRequiresNamedArguments) {
  const std::string source = "{% set ns = namespace(value=1) %}{{ ns.value }}";
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic));
  ast.body[0].expression.keywords.clear();
  GeneratedTemplate product{"kept", "root", {}};
  EXPECT_FALSE(CompileTemplateRenderer(source, "synthetic-namespaces.jinja",
                                       ast, &product, &diagnostic));
  EXPECT_EQ(diagnostic.message, "namespace constructors require named fields");
  EXPECT_EQ(product.source, "kept");
}

TEST(JinjaCompilerTest, MacroValidationPreservesFirstDiagnostic) {
  const auto *source =
      "{% macro early(loop) %}{% endmacro %}"
      "{% macro later() %}{% endmacro %}{% macro later() %}{% endmacro %}";
  GeneratedTemplate output;
  Diagnostic diagnostic;
  EXPECT_FALSE(
      CompileTemplate(source, "macro-errors.jinja", &output, &diagnostic));
  EXPECT_EQ(diagnostic.message, "reserved macro parameter: loop");
}

TEST(JinjaCompilerTest, MacroSlotIdentitySurvivesUnrelatedNamespaceOmission) {
  const std::string source =
      "{% set unused = namespace(irrelevant=1) %}"
      "{% set captured = namespace(value='shared') %}"
      "{% macro show() %}{{ captured.value }}{% endmacro %}{{ show() }}";
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic));
  const auto full = MacroRecipe(source, "_full", &ast);
  ast.body.erase(ast.body.begin());
  const auto sliced = MacroRecipe(source, "_sliced", &ast);
  ASSERT_EQ(full.macro_fragments.size(), 1u);
  ASSERT_EQ(sliced.macro_fragments.size(), 1u);
  EXPECT_EQ(full.macro_fragments[0].identity,
            sliced.macro_fragments[0].identity);
  GeneratedTemplate combined;
  ASSERT_TRUE(CombineGeneratedTemplates({full, sliced}, sliced.entrypoint,
                                        &combined, &diagnostic))
      << diagnostic.message;
  EXPECT_EQ(combined.macro_fragments.size(), 1u);
}

TEST(JinjaCompilerTest, NamedInputsRequireDistinctDataOperands) {
  const std::string source =
      "{% macro show() %}{{ a }}{% endmacro %}{{ show() }}";
  Diagnostic diagnostic;
  Template ast;
  ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic));
  const NamedInputs inputs{{{"buffer", InputParameterType::Buffer}},
                           {{"a", InputValueKind::String, 0, {}},
                            {"b", InputValueKind::String, 0, {}}},
                           {}};
  GeneratedTemplate product{"kept", "root", {}};
  EXPECT_FALSE(CompileTemplateRenderer(source, "named-inputs.jinja", ast,
                                       &product, &diagnostic, {}, &inputs));
  EXPECT_EQ(diagnostic.message, "invalid named input binding: b");
  EXPECT_EQ(product.source, "kept");
}

TEST_P(JinjaExecutionTest, RelocationSharesLiteralsAcrossMacroPools) {
  const auto entry = MacroRecipe(
      "shared{% macro show() %}shared{% endmacro %}{{ show() }}", "_one");
  auto renamed = entry;
  Diagnostic diagnostic;
  ASSERT_TRUE(internal::SuffixGeneratedTemplate(renamed, "_route", &diagnostic))
      << diagnostic.message;
  EXPECT_EQ(renamed.entrypoint, entry.entrypoint + "_route");
  const auto other = MacroRecipe(
      "{% macro different() %}shared{% endmacro %}{{ different() }}", "_two");
  GeneratedTemplate combined;
  ASSERT_TRUE(CombineGeneratedTemplates(
      {entry, renamed, other}, renamed.entrypoint, &combined, &diagnostic))
      << diagnostic.message;
  ASSERT_EQ(combined.macro_fragments.size(), 2u);
  const std::string literal = "bytes(\"736861726564\")";
  const auto first = combined.source.find(literal);
  ASSERT_NE(first, std::string::npos);
  EXPECT_EQ(combined.source.find(literal, first + 1), std::string::npos);
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(combined, GetParam()));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate("{}", &output)));
  EXPECT_EQ(output, "sharedshared");
}

TEST_P(JinjaExecutionTest, OwnedEntryLiteralRecordsDescribeStandaloneProducts) {
  for (const char *suffix : {"_a", "_b"}) {
    auto product = MacroRecipe("shared", suffix);
    const auto found = std::find_if(
        product.literals.begin(), product.literals.end(),
        [](const auto &literal) { return literal.bytes == "shared"; });
    ASSERT_NE(found, product.literals.end());
    const auto expected = internal::LoomModuleBuilder::LiteralDeclaration(
        {{found->symbol}, found->bytes});
    EXPECT_EQ(found->declaration, expected);
    EXPECT_NE(product.source.find(expected), std::string::npos);
    Evaluator evaluator;
    ASSERT_TRUE(evaluator.InitProduct(product, GetParam()));
    std::string output;
    ASSERT_TRUE(Ok(evaluator.Evaluate("{}", &output)));
    EXPECT_EQ(output, "shared");
  }
}

GeneratedTemplate JoinMacroProducts(const std::vector<GeneratedTemplate> &parts,
                                    const std::vector<std::string> &entries) {
  GeneratedTemplate wrapper;
  wrapper.entrypoint = "test.shared_macros";
  wrapper.source =
      "func.decl @jinja.join(%a: buffer, %b: buffer) -> (buffer)\n"
      "func.def public @test.shared_macros(%environment: buffer) -> (buffer) {\n";
  for (size_t i = 0; i < entries.size(); ++i) {
    wrapper.source += "  %part" + std::to_string(i) + " = func.call @" +
                      entries[i] + "(%environment) : (buffer) -> (buffer)\n";
    if (i)
      wrapper.source +=
          "  %joined" + std::to_string(i) + " = func.call @jinja.join(%" +
          (i == 1 ? "part0" : "joined" + std::to_string(i - 1)) + ", %part" +
          std::to_string(i) + ") : (buffer, buffer) -> (buffer)\n";
  }
  wrapper.source += "  func.return %joined" +
                    std::to_string(entries.size() - 1) + " : buffer\n}\n";
  auto products = parts;
  products.push_back(wrapper);
  GeneratedTemplate result;
  Diagnostic diagnostic;
  EXPECT_TRUE(CombineGeneratedTemplates(products, wrapper.entrypoint, &result,
                                        &diagnostic))
      << diagnostic.message;
  return result;
}

size_t LiteralRecords(const GeneratedTemplate &product,
                      std::string_view bytes) {
  return std::count_if(
      product.literals.begin(), product.literals.end(),
      [&](const auto &literal) { return literal.bytes == bytes; });
}

TEST_P(JinjaExecutionTest, EntryLiteralsShareAcrossDirectAndNestedProducts) {
  auto a = MacroRecipe("shared", "_a");
  auto b = MacroRecipe("shared", "_b");
  auto c = MacroRecipe("shared", "_c");
  const std::vector<std::string> entries{a.entrypoint, b.entrypoint,
                                         c.entrypoint};
  auto direct = JoinMacroProducts({a, b, c}, entries);
  GeneratedTemplate ab;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      CombineGeneratedTemplates({a, b}, a.entrypoint, &ab, &diagnostic));
  auto nested = JoinMacroProducts({ab, c}, entries);
  EXPECT_EQ(direct.source, nested.source);
  EXPECT_EQ(LiteralRecords(direct, "shared"), 1u);
  EXPECT_EQ(LiteralRecords(nested, "shared"), 1u);
  EXPECT_EQ(LiteralRecords(nested, ""), 1u);
  for (const auto *product : {&direct, &nested}) {
    Evaluator evaluator;
    ASSERT_TRUE(evaluator.InitProduct(*product, GetParam()));
    std::string output;
    ASSERT_TRUE(Ok(evaluator.Evaluate("{}", &output)));
    EXPECT_EQ(output, "sharedsharedshared");
  }
}

TEST_P(JinjaExecutionTest, LiteralSharingKeepsUnequalBinaryAndEmptyValues) {
  const std::string bytes("A\0\xff\xc3\xa9", 5), other("A\0\xff\xc3\xa8", 5);
  // Source parsing still requires UTF-8. Exercise the owned AST literal-byte
  // emitter directly so this test also covers arbitrary binary rodata.
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate("placeholder", &ast, &diagnostic));
  ast.body.front().text = bytes;
  auto a = MacroRecipe("placeholder", "_a", &ast);
  auto b = MacroRecipe("placeholder", "_b", &ast);
  ast.body.front().text = other;
  auto c = MacroRecipe("placeholder", "_c", &ast);
  auto combined =
      JoinMacroProducts({a, b, c}, {a.entrypoint, b.entrypoint, c.entrypoint});
  EXPECT_EQ(LiteralRecords(combined, bytes), 1u);
  EXPECT_EQ(LiteralRecords(combined, other), 1u);
  EXPECT_EQ(LiteralRecords(combined, ""), 1u);
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(combined, GetParam()));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate("{}", &output)));
  EXPECT_EQ(output, bytes + bytes + other);
}

TEST_P(JinjaExecutionTest, InvalidOwnedLiteralRetainsEarlyJsonValidation) {
  const std::string source =
      "{% set unused = ['placeholder'] %}{{ raise_exception('later failure') }}";
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic));
  auto &value = ast.body.front().expression.args.front();
  const auto check = [&] {
    const auto generated = MacroRecipe(source, "_invalid", &ast);
    EXPECT_NE(generated.source.find("@jinja.tojson("), std::string::npos);
    Evaluator evaluator;
    ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
    std::string output = "sentinel";
    auto status = evaluator.Evaluate("{}", &output);
    EXPECT_FALSE(iree_status_is_ok(status));
    EXPECT_EQ(StatusText(status).find("later failure"), std::string::npos);
    EXPECT_EQ(output, "sentinel");
  };
  value.text.assign(1, static_cast<char>(0xff));
  check();
  value.kind = Expr::Kind::Integer;
  value.text = "invalid";
  check();
}

TEST_P(JinjaExecutionTest, LiteralSharingExcludesWrappersAndQuotedLookalikes) {
  auto a = MacroRecipe("shared", "_a");
  auto b = MacroRecipe("shared", "_b");
  auto literal =
      *std::find_if(b.literals.begin(), b.literals.end(),
                    [](const auto &v) { return v.bytes == "shared"; });
  const auto native = literal.symbol + "_native";
  b.source +=
      "\n// @" + literal.symbol + " @" + native + "\n// " + literal.declaration;
  b.source +=
      internal::LoomModuleBuilder::LiteralDeclaration({{native}, "shared"});
  b.source += "func.def @test.literal_text(%unused: buffer) -> (buffer) {\n"
              "  %text = buffer.constant utf8(\"@" +
              literal.symbol +
              "\") : buffer\n  func.return %text : buffer\n}\n";
  b.source +=
      "global.rodata.def @test.aligned = align(8) bytes(\"736861726564\")\n";
  auto combined = JoinMacroProducts(
      {a, b}, {a.entrypoint, b.entrypoint, "test.literal_text"});
  EXPECT_EQ(LiteralRecords(combined, "shared"), 1u);
  EXPECT_NE(combined.source.find("// @" + literal.symbol + " @" + native),
            std::string::npos);
  EXPECT_NE(combined.source.find("// " + literal.declaration),
            std::string::npos);
  EXPECT_NE(combined.source.find("global.rodata.def @" + native + " ="),
            std::string::npos);
  EXPECT_NE(combined.source.find("global.rodata.def @test.aligned = align(8)"),
            std::string::npos);
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(combined, GetParam()));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate("{}", &output)));
  EXPECT_EQ(output, "sharedshared@" + literal.symbol);
}

TEST_P(JinjaExecutionTest, EntryLiteralSharingKeepsCanonicalMacroOwnership) {
  const std::string source =
      "{% macro show() %}shared{% endmacro %}shared{{ show() }}";
  auto a = MacroRecipe(source, "_a");
  auto b = MacroRecipe(source, "_b");
  auto combined = JoinMacroProducts({a, b}, {a.entrypoint, b.entrypoint});
  ASSERT_EQ(combined.macro_fragments.size(), 1u);
  EXPECT_EQ(combined.macro_fragments[0].source, a.macro_fragments[0].source);
  EXPECT_EQ(combined.macro_fragments[0].identity,
            a.macro_fragments[0].identity);
  EXPECT_EQ(LiteralRecords(combined, "shared"), 1u);
  EXPECT_NE(combined.macro_fragments[0].source.find("736861726564"),
            std::string::npos);
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(combined, GetParam()));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate("{}", &output)));
  EXPECT_EQ(output, "sharedsharedsharedshared");
}

TEST(LoomModuleBuilderTest, MergeKeepsOneCompatibleLiteralAndDeclaration) {
  internal::LoomModuleBuilder first, second;
  first.InternLiteral("shared", "one");
  second.InternLiteral("shared", "one");
  first.Declare({"helper"}, {{"buffer"}, {"buffer"}});
  second.Declare({"helper"}, {{"buffer"}, {"buffer"}});
  first.Merge(second);
  EXPECT_TRUE(first.Error().empty()) << first.Error();
  ASSERT_EQ(first.Literals().size(), 1u);
  EXPECT_EQ(first.Source(), "global.rodata.def @one = bytes(\"736861726564\")\n"
                            "func.decl @helper(%a0: buffer) -> (buffer)\n");

  internal::LoomModuleBuilder different;
  different.InternLiteral("other", "one");
  first.Merge(different);
  EXPECT_NE(first.Error().find("literal"), std::string::npos);
}

TEST(LoomModuleBuilderTest, RawImportedDeclarationsNeedAnArgumentList) {
  internal::LoomModuleBuilder module;
  module.AppendRaw("func.decl import(\"json\") @missing_arguments\n");
  EXPECT_NE(module.Error().find("invalid compiler-generated helper"),
            std::string::npos);
}

TEST(LoomModuleBuilderTest, MergeRelocatesDuplicatesWithinIncomingGroup) {
  const auto macro_body = [] {
    internal::LoomModuleBuilder module;
    internal::FunctionBuilder function({"canonical.show"});
    function.SetResults({"buffer"});
    const auto arg = function.AddArgument("env", "buffer");
    function.Body().Emit("func.return " + arg + " : buffer");
    module.Define(std::move(function));
    return module;
  };
  internal::LoomModuleBuilder imported;
  imported.DefineMacros("canonical.", "first.", "captures", macro_body());
  imported.DefineMacros("canonical.", "second.", "captures", macro_body());
  imported.AppendRaw(
      "func.def @caller(%env: buffer) -> (buffer) {\n"
      "  %value = func.call @second.show(%env) : (buffer) -> (buffer)\n"
      "  func.return %value : buffer\n"
      "}\n");
  internal::LoomModuleBuilder merged;
  merged.Merge(imported);
  EXPECT_TRUE(merged.Error().empty()) << merged.Error();
  EXPECT_EQ(merged.MacroGroups().size(), 1u);
  EXPECT_NE(merged.Source().find("func.call @first.show"), std::string::npos);
  EXPECT_EQ(merged.Source().find("@second.show"), std::string::npos);
}

TEST(JinjaCompilerTest, InvalidLiteralRecordsDoNotPublishComposition) {
  const auto valid = MacroRecipe("shared", "_a");
  for (int mode = 0; mode < 8; ++mode) {
    SCOPED_TRACE(mode);
    auto part = valid;
    auto &literal = part.literals.front();
    const auto at = part.source.find(literal.declaration);
    ASSERT_NE(at, std::string::npos);
    if (mode == 0)
      literal.bytes += "stale";
    if (mode == 1)
      literal.symbol += "stale";
    if (mode == 2)
      literal.declaration += " ";
    if (mode == 3)
      part.source.erase(at, literal.declaration.size());
    if (mode == 4)
      part.source += literal.declaration;
    if (mode == 5)
      part.source.replace(at, literal.declaration.size(),
                          "/*\n" + literal.declaration + "*/\n");
    if (mode == 6) {
      literal.symbol = "bad symbol";
      part.source.erase(at, literal.declaration.size());
      literal.declaration.clear();
      literal.declaration = internal::LoomModuleBuilder::LiteralDeclaration(
          {{literal.symbol}, literal.bytes});
      part.source += literal.declaration;
    }
    if (mode == 7)
      part.source += "  " + literal.declaration;
    GeneratedTemplate out{"preserved", "root", {}};
    out.literals.push_back({"sentinel", "bytes", "declaration"});
    Diagnostic diagnostic;
    EXPECT_FALSE(
        CombineGeneratedTemplates({part}, part.entrypoint, &out, &diagnostic));
    EXPECT_EQ(out.source, "preserved");
    EXPECT_EQ(out.entrypoint, "root");
    ASSERT_EQ(out.literals.size(), 1u);
    EXPECT_EQ(out.literals.front().symbol, "sentinel");
    EXPECT_FALSE(diagnostic.message.empty());
  }
  GeneratedTemplate out{"preserved", "root", {}};
  Diagnostic diagnostic;
  auto macro =
      MacroRecipe("{% macro show() %}shared{% endmacro %}{{ show() }}", "_m");
  bool overlap = false;
  for (const auto &symbol : macro.macro_fragments.front().symbols) {
    GeneratedLiteral literal{
        macro.macro_fragments.front().prefix + symbol, "shared", {}};
    literal.declaration = internal::LoomModuleBuilder::LiteralDeclaration(
        {{literal.symbol}, literal.bytes});
    if (macro.source.find(literal.declaration) != std::string::npos) {
      macro.literals.push_back(literal);
      overlap = true;
      break;
    }
  }
  ASSERT_TRUE(overlap);
  EXPECT_FALSE(
      CombineGeneratedTemplates({macro}, macro.entrypoint, &out, &diagnostic));
  EXPECT_EQ(out.source, "preserved");
}

TEST_P(JinjaExecutionTest,
       EquivalentClosedMacroGroupsShareAcrossNestedProducts) {
  const std::string source =
      "{% set state=namespace(value=0) %}"
      "{% macro bump(suffix='é') %}{% set state.value=state.value+1 %}"
      "{{ suffix }}:{{ state.value }};{% endmacro %}"
      "{% macro render(n=1) %}{% if n > 0 %}{{ bump() }}"
      "{{ render(n-1) }}{% endif %}{% endmacro %}{{ render(2) }}";
  auto first = MacroRecipe(source, "_a");
  auto second = MacroRecipe(source, "_b");
  auto third = MacroRecipe(source, "_c");
  ASSERT_EQ(first.macro_fragments.size(), 1u);
  ASSERT_EQ(second.macro_fragments.size(), 1u);
  EXPECT_EQ(first.macro_fragments[0].source, second.macro_fragments[0].source);
  second.source += R"(
// @jinja.recipe_b.macro.render must not change in comments either.
func.def @test.macro_symbol_text(%unused: buffer) -> (buffer) {
  %text = buffer.constant utf8("@jinja.recipe_b.macro.render") : buffer
  func.return %text : buffer
}
)";
  GeneratedTemplate pair;
  Diagnostic diagnostic;
  ASSERT_TRUE(CombineGeneratedTemplates({first, second}, first.entrypoint,
                                        &pair, &diagnostic))
      << diagnostic.message;
  ASSERT_EQ(pair.macro_fragments.size(), 1u);
  auto combined = JoinMacroProducts(
      {pair, third}, {first.entrypoint, second.entrypoint, third.entrypoint,
                      "test.macro_symbol_text"});
  ASSERT_EQ(combined.macro_fragments.size(), 1u);
  EXPECT_NE(combined.source.find("func.def @jinja.recipe_a.macro.render("),
            std::string::npos);
  EXPECT_EQ(combined.source.find("func.def @jinja.recipe_b.macro.render("),
            std::string::npos);
  EXPECT_EQ(combined.source.find("func.def @jinja.recipe_c.macro.render("),
            std::string::npos);
  EXPECT_NE(combined.source.find(R"(utf8("@jinja.recipe_b.macro.render"))"),
            std::string::npos);
  EXPECT_NE(
      combined.source.find("// @jinja.recipe_b.macro.render must not change"),
      std::string::npos);
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(combined, GetParam()));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate("{}", &output)));
  EXPECT_EQ(output, "é:1;é:2;é:1;é:2;é:1;é:2;@jinja.recipe_b.macro.render");
}

TEST_P(JinjaExecutionTest, OperandFramesPreserveCanonicalMacroComposition) {
  const std::string source =
      "{% set state=namespace(value=0) %}"
      "{% macro bump() %}{% set state.value=state.value+1 %}é{% endmacro %}"
      "{% macro show(value=bump()) %}{{ value }}{{ 1 }}{% endmacro %}"
      "{% if choose %}{{ show() }}{% else %}{{ show('é') }}{% endif %}"
      "|{{ state.value }}";
  auto first = MacroRecipe(source, "_a");
  auto second = MacroRecipe(source, "_b");
  ASSERT_EQ(first.macro_fragments.size(), 1u);
  ASSERT_EQ(second.macro_fragments.size(), 1u);
  EXPECT_EQ(first.macro_fragments[0].source, second.macro_fragments[0].source);
  auto combined =
      JoinMacroProducts({first, second}, {first.entrypoint, second.entrypoint});
  ASSERT_EQ(combined.macro_fragments.size(), 1u);
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(combined, GetParam()));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"choose":true})", &output)));
  EXPECT_EQ(output, "é1|1é1|1");
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"choose":false})", &output)));
  EXPECT_EQ(output, "é1|0é1|0");
}

TEST_P(JinjaExecutionTest,
       NestedLookupResultsStayWithinCanonicalMacroFunctions) {
  const std::string source =
      "{% macro first(obj) %}{{ obj.value }}:{{ obj.value }}{% endmacro %}"
      "{% macro second(obj) %}{{ obj.value }}:{{ obj.value }}{% endmacro %}"
      "{{ first(data) }};{{ second(data) }};";
  auto first = MacroRecipe(source, "_a");
  auto second = MacroRecipe(source, "_b");
  ASSERT_EQ(first.macro_fragments.size(), 1u);
  ASSERT_EQ(second.macro_fragments.size(), 1u);
  EXPECT_EQ(first.macro_fragments[0].source, second.macro_fragments[0].source);
  const auto &fragment = first.macro_fragments[0].source;
  const std::string call = "func.call @jinja.get_cached(";
  size_t count = 0, offset = 0;
  while ((offset = fragment.find(call, offset)) != std::string::npos) {
    ++count;
    offset += call.size();
  }
  EXPECT_EQ(count, 2u);
  auto combined =
      JoinMacroProducts({first, second}, {first.entrypoint, second.entrypoint});
  ASSERT_EQ(combined.macro_fragments.size(), 1u);
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(combined, GetParam()));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"data":{"value":"v"}})", &output)));
  EXPECT_EQ(output, "v:v;v:v;v:v;v:v;");
}

TEST_P(JinjaExecutionTest, MacroSharingIgnoresOuterSourceAndOffsets) {
  auto first = MacroRecipe(
      "{% set captured='A' %}{% macro show() %}{{ captured }}{% endmacro %}"
      "first={{ show() }}",
      "_a");
  auto second = MacroRecipe(
      "{% set captured='B' %}{% set unused='outside the macro' %}"
      "{% macro show() %}{{captured}}{% endmacro %}second={{ show() }}",
      "_b");
  ASSERT_EQ(first.macro_fragments.size(), 1u);
  ASSERT_EQ(second.macro_fragments.size(), 1u);
  EXPECT_EQ(first.macro_fragments.front().identity,
            second.macro_fragments.front().identity);
  auto combined =
      JoinMacroProducts({first, second}, {first.entrypoint, second.entrypoint});
  ASSERT_EQ(combined.macro_fragments.size(), 1u);
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(combined, GetParam()));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate("{}", &output)));
  EXPECT_EQ(output, "first=Asecond=B");
}

TEST_P(JinjaExecutionTest, MacroSharingKeepsDifferentCaptureContractsSeparate) {
  auto first = MacroRecipe(
      "{% set captured='A' %}{% macro show() %}{{ captured }}{% endmacro %}"
      "{{ show() }}",
      "_a");
  auto second = MacroRecipe(
      "{% set other='B' %}{% macro show() %}{{ other }}{% endmacro %}"
      "{{ show() }}",
      "_b");
  ASSERT_EQ(first.macro_fragments.size(), 1u);
  ASSERT_EQ(second.macro_fragments.size(), 1u);
  // Generic lowered parameter use alone does not prove lexical equivalence.
  EXPECT_EQ(first.macro_fragments[0].source, second.macro_fragments[0].source);
  EXPECT_NE(first.macro_fragments[0].identity,
            second.macro_fragments[0].identity);
  auto combined =
      JoinMacroProducts({first, second}, {first.entrypoint, second.entrypoint});
  ASSERT_EQ(combined.macro_fragments.size(), 2u);
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(combined, GetParam()));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate("{}", &output)));
  EXPECT_EQ(output, "AB");
}

TEST_P(JinjaExecutionTest, MacroSharingComparesActualDerivedBodyAndLiterals) {
  const std::string source = "{% macro show() %}A{% endmacro %}{{ show() }}";
  auto first = MacroRecipe(source, "_a");
  Template changed;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &changed, &diagnostic));
  changed.body[0].body[0].text = "B";
  auto second = MacroRecipe(source, "_b", &changed);
  ASSERT_EQ(first.macro_fragments.size(), 1u);
  ASSERT_EQ(second.macro_fragments.size(), 1u);
  EXPECT_EQ(first.macro_fragments[0].identity,
            second.macro_fragments[0].identity);
  EXPECT_NE(first.macro_fragments[0].source, second.macro_fragments[0].source);
  auto combined =
      JoinMacroProducts({first, second}, {first.entrypoint, second.entrypoint});
  ASSERT_EQ(combined.macro_fragments.size(), 2u);
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(combined, GetParam()));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate("{}", &output)));
  EXPECT_EQ(output, "AB");
}

TEST(JinjaCompilerTest, MacroSharingRejectsStaleMetadataWithoutPublishing) {
  auto generated =
      MacroRecipe("{% macro show() %}A{% endmacro %}{{ show() }}", "_a");
  const auto at = generated.source.find("func.def @jinja.recipe_a.macro.show(");
  ASSERT_NE(at, std::string::npos);
  generated.source.erase(at, 1);
  GeneratedTemplate output;
  output.source = "preserved";
  Diagnostic diagnostic;
  EXPECT_FALSE(CombineGeneratedTemplates({generated}, generated.entrypoint,
                                         &output, &diagnostic));
  EXPECT_EQ(output.source, "preserved");
  EXPECT_NE(diagnostic.message.find("macro fragment source"),
            std::string::npos);
}

TEST(JinjaCompilerTest, CompilesUnicodeCaseFilters) {
  for (const char *filter : {"lower", "upper"}) {
    SCOPED_TRACE(filter);
    GeneratedTemplate output;
    Diagnostic diagnostic;
    ASSERT_TRUE(CompileTemplate("{{ value|" + std::string(filter) + " }}",
                                "unicode-case.jinja", &output, &diagnostic))
        << diagnostic.message;
    EXPECT_NE(output.source.find("@jinja." + std::string(filter)),
              std::string::npos);
    EXPECT_NE(std::find(output.helper_requirements.begin(),
                        output.helper_requirements.end(),
                        "lib/text/common/unicode_case.loom"),
              output.helper_requirements.end());
  }
}

TEST(JinjaCompilerTest, RejectsUnicodeCaseTestsAndArguments) {
  for (const char *source :
       {"{{ value is lower }}", "{{ value is upper }}", "{{ value|lower(1) }}",
        "{{ value|upper(1) }}", "{{ value|lower(unknown=1) }}",
        "{{ value|upper(unknown=1) }}"}) {
    SCOPED_TRACE(source);
    GeneratedTemplate output{"preserved", "entry", {"helper"}};
    Diagnostic diagnostic;
    EXPECT_FALSE(CompileTemplate(source, "unicode-case-negative.jinja", &output,
                                 &diagnostic));
    EXPECT_EQ(output.source, "preserved");
    EXPECT_EQ(output.entrypoint, "entry");
    EXPECT_EQ(output.helper_requirements, std::vector<std::string>{"helper"});
    EXPECT_EQ(diagnostic.source_name, "unicode-case-negative.jinja");
    EXPECT_FALSE(diagnostic.message.empty());
    EXPECT_GT(diagnostic.offset, 0u);
    EXPECT_GE(diagnostic.line, 1u);
    EXPECT_GE(diagnostic.column, 1u);
  }
}

TEST_P(JinjaExecutionTest, UnicodeCaseValidatesRawUtf8AndRecovers) {
  const auto runfiles = std::filesystem::path(RequiredEnv("TEST_SRCDIR")) /
                        RequiredEnv("TEST_WORKSPACE");
  for (const char *filter : {"lower", "upper"}) {
    SCOPED_TRACE(filter);
    GeneratedTemplate generated;
    generated.entrypoint = "unicode_case_raw";
    generated.helper_requirements = {
        "lib/text/common/strings.loom", "lib/text/common/json.loom",
        "lib/text/common/jinja.loom", "lib/text/common/unicode_case_data.loom",
        "lib/text/common/unicode_case.loom"};
    generated.source =
        "func.decl @jinja." + std::string(filter) +
        "(%value: buffer, %kind: i64) -> (buffer)\n"
        "func.def public @unicode_case_raw(%value: buffer) -> (buffer) {\n"
        "  %string_kind = scalar.constant 0 : i64\n"
        "  %result = func.call @jinja." +
        filter +
        "(%value, %string_kind) : (buffer, i64) -> (buffer)\n"
        "  func.return %result : buffer\n"
        "}\n";
    std::unique_ptr<PreparedTemplate> prepared;
    std::string error;
    ASSERT_TRUE(PreparedTemplate::Prepare(generated, runfiles.string(),
                                          RequiredEnv("TEST_TMPDIR"),
                                          GetParam(), &prepared, &error))
        << error;
    const bool upper = std::string_view(filter) == "upper";
    const std::string boundaries =
        u8"\u0080\u07ff\u0800\ud7ff\ue000\uffff\U00010000\U0010ffff";
    const std::vector<std::pair<std::string, std::string>> valid = {
        {"", ""},
        {std::string("A\0Z", 3),
         upper ? std::string("A\0Z", 3) : std::string("a\0z", 3)},
        {boundaries, boundaries},
        {u8"ßİﬃ", upper ? u8"SSİFFI" : u8"ßi\u0307ﬃ"},
    };
    for (const auto &[input, expected] : valid) {
      SCOPED_TRACE(Hex(input));
      std::string output = "preserved";
      int32_t code = -1;
      ASSERT_TRUE(prepared->Render(input, &output, &error, &code)) << error;
      EXPECT_EQ(code, IREE_STATUS_OK);
      EXPECT_EQ(output, expected);
    }
    // Render clones its argument with read-only access. These bytes bypass
    // JSON entirely and exercise the helper's own transport boundary.
    for (const std::string input : {
             std::string("\xc2", 1),
             std::string("\xe2\x82", 2),
             std::string("\xf0\x90\x80", 3),
             std::string("\xc0\x80", 2),
             std::string("\xe0\x80\xaf", 3),
             std::string("\xf0\x80\x80\xaf", 4),
             std::string("\x80", 1),
             std::string("\xe2\x28\xa1", 3),
             std::string("\xed\xa0\x80", 3),
             std::string("\xf4\x90\x80\x80", 4),
             std::string("\xf5\x80\x80\x80", 4),
         }) {
      SCOPED_TRACE(Hex(input));
      std::string output = "preserved";
      int32_t code = IREE_STATUS_OK;
      EXPECT_FALSE(prepared->Render(input, &output, &error, &code));
      EXPECT_EQ(code, IREE_STATUS_INVALID_ARGUMENT) << error;
      EXPECT_EQ(output, "preserved");
      EXPECT_FALSE(error.empty());
      ASSERT_TRUE(prepared->Render("aZ", &output, &error, &code)) << error;
      EXPECT_EQ(code, IREE_STATUS_OK);
      EXPECT_EQ(output, upper ? "AZ" : "az");
    }
  }
}

TEST_P(JinjaExecutionTest, UnicodeNativeBaseAndDeltaImportAnchors) {
  GeneratedTemplate generated;
  generated.entrypoint = "unicode_import_anchors";
  generated.helper_requirements = {
      "lib/text/common/strings.loom", "lib/text/common/json.loom",
      "lib/text/common/jinja.loom", "lib/text/common/unicode_case_data.loom"};
  generated.source = R"loom(
func.decl import("string", "codepoint.to_upper") @anchor.upper(%codepoint: i32) -> (i32, i32, i32, i32)
func.decl import("string", "codepoint.to_lower") @anchor.lower(%codepoint: i32) -> (i32, i32, i32)
func.decl @jinja.case_override(%codepoint: i32, %upper: i1) -> (i32, i32, i32, i32)
func.decl @jinja.case_cased(%codepoint: i32) -> (i1)
func.decl @jinja.case_ignorable(%codepoint: i32) -> (i1)
func.decl @jinja.check(%valid: i1)
global.rodata.def @anchor.ok = bytes("6f6b")
func.def @anchor.equal(%actual: i32, %expected: i32) {
  %same = scalar.cmpi eq, %actual, %expected : i32
  func.call @jinja.check(%same) : (i1)
  func.return
}
func.def public @unicode_import_anchors(%unused: buffer) -> (buffer) {
  %zero = scalar.constant 0 : i32
  %one = scalar.constant 1 : i32
  %two = scalar.constant 2 : i32
  %false = scalar.constant false : i1
  %true = scalar.constant true : i1
  %sharp_s = scalar.constant 223 : i32
  %capital_s = scalar.constant 83 : i32
  %sharp_count, %sharp_first, %sharp_second, %sharp_third = func.call @anchor.upper(%sharp_s) : (i32) -> (i32, i32, i32, i32)
  func.call @anchor.equal(%sharp_count, %two) : (i32, i32)
  func.call @anchor.equal(%sharp_first, %capital_s) : (i32, i32)
  func.call @anchor.equal(%sharp_second, %capital_s) : (i32, i32)
  %dotted_i = scalar.constant 304 : i32
  %small_i = scalar.constant 105 : i32
  %dot = scalar.constant 775 : i32
  %dotted_count, %dotted_first, %dotted_second = func.call @anchor.lower(%dotted_i) : (i32) -> (i32, i32, i32)
  func.call @anchor.equal(%dotted_count, %two) : (i32, i32)
  func.call @anchor.equal(%dotted_first, %small_i) : (i32, i32)
  func.call @anchor.equal(%dotted_second, %dot) : (i32, i32)
  %new_upper = scalar.constant 7305 : i32
  %new_lower = scalar.constant 7306 : i32
  %native_lower_count, %native_lower_first, %native_lower_second = func.call @anchor.lower(%new_upper) : (i32) -> (i32, i32, i32)
  func.call @anchor.equal(%native_lower_count, %one) : (i32, i32)
  func.call @anchor.equal(%native_lower_first, %new_upper) : (i32, i32)
  %native_upper_count, %native_upper_first, %native_upper_second, %native_upper_third = func.call @anchor.upper(%new_lower) : (i32) -> (i32, i32, i32, i32)
  func.call @anchor.equal(%native_upper_count, %one) : (i32, i32)
  func.call @anchor.equal(%native_upper_first, %new_lower) : (i32, i32)
  %delta_lower_count, %delta_lower_first, %delta_lower_second, %delta_lower_third = func.call @jinja.case_override(%new_upper, %false) : (i32, i1) -> (i32, i32, i32, i32)
  func.call @anchor.equal(%delta_lower_count, %one) : (i32, i32)
  func.call @anchor.equal(%delta_lower_first, %new_lower) : (i32, i32)
  %delta_upper_count, %delta_upper_first, %delta_upper_second, %delta_upper_third = func.call @jinja.case_override(%new_lower, %true) : (i32, i1) -> (i32, i32, i32, i32)
  func.call @anchor.equal(%delta_upper_count, %one) : (i32, i32)
  func.call @anchor.equal(%delta_upper_first, %new_upper) : (i32, i32)
  %unchanged_count, %unchanged_first, %unchanged_second, %unchanged_third = func.call @jinja.case_override(%sharp_s, %true) : (i32, i1) -> (i32, i32, i32, i32)
  func.call @anchor.equal(%unchanged_count, %zero) : (i32, i32)
  %overlap = scalar.constant 837 : i32
  %overlap_cased = func.call @jinja.case_cased(%overlap) : (i32) -> (i1)
  %overlap_ignorable = func.call @jinja.case_ignorable(%overlap) : (i32) -> (i1)
  func.call @jinja.check(%overlap_cased) : (i1)
  func.call @jinja.check(%overlap_ignorable) : (i1)
  %sigma = scalar.constant 931 : i32
  %sigma_cased = func.call @jinja.case_cased(%sigma) : (i32) -> (i1)
  %sigma_ignorable = func.call @jinja.case_ignorable(%sigma) : (i32) -> (i1)
  %not_ignorable = scalar.cmpi eq, %sigma_ignorable, %false : i1
  func.call @jinja.check(%sigma_cased) : (i1)
  func.call @jinja.check(%not_ignorable) : (i1)
  %new_upper_cased = func.call @jinja.case_cased(%new_upper) : (i32) -> (i1)
  func.call @jinja.check(%new_upper_cased) : (i1)
  %result = global.load @anchor.ok : buffer
  func.return %result : buffer
}
)loom";
  const auto runfiles = std::filesystem::path(RequiredEnv("TEST_SRCDIR")) /
                        RequiredEnv("TEST_WORKSPACE");
  std::unique_ptr<PreparedTemplate> prepared;
  std::string error;
  ASSERT_TRUE(PreparedTemplate::Prepare(generated, runfiles.string(),
                                        RequiredEnv("TEST_TMPDIR"), GetParam(),
                                        &prepared, &error))
      << error;
  std::string output;
  ASSERT_TRUE(prepared->Render("", &output, &error)) << error;
  EXPECT_EQ(output, "ok");
}

TEST(JinjaCompilerTest, CompilesSelectedOrderedConsumers) {
  for (
      const char *source :
      {"{% set ordered=values|sort(attribute='type') %}{{ ordered|tojson }}",
       "{{ values|sort|tojson }}",
       "{{ values|sort(attribute='other')|tojson }}",
       "{{ values|sort(attribute='type',reverse=true)|tojson }}",
       "{{ values|sort(false,false,'type')|tojson }}",
       "{{ values|map('upper')|join }}",
       "{{ values|map('lower')|list|tojson }}",
       "{{ values|map(attribute='upper')|list|tojson }}",
       "{{ values|select('mapping')|list|tojson }}", "{{ values|reject|join }}",
       "{% for key,value in mapping|dictsort %}{{ key }}{{ value|tojson }}{% endfor %}",
       "{% set mapped=values|map('upper')|list %}{{ mapped|tojson }}"}) {
    SCOPED_TRACE(source);
    GeneratedTemplate output;
    Diagnostic diagnostic;
    EXPECT_TRUE(
        CompileTemplate(source, "collections.jinja", &output, &diagnostic))
        << diagnostic.message;
    const bool needs_collections =
        std::string_view(source) != "{{ values|reject|join }}" &&
        std::string_view(source) !=
            "{{ values|select('mapping')|list|tojson }}";
    const auto helper = std::find(output.helper_requirements.begin(),
                                  output.helper_requirements.end(),
                                  "lib/text/common/unicode_collections.loom");
    EXPECT_EQ(helper != output.helper_requirements.end(), needs_collections);
  }
}

TEST(JinjaCompilerTest, RejectsUnselectedCollectionOptionsAndIteratorValues) {
  for (
      const char *source :
      {"{{ values|sort(1,0,none,7) }}",
       "{{ values|sort(attribute=key) }}",
       "{{ mapping|dictsort }}",
       "{{ mapping|dictsort|tojson }}",
       "{% set pairs=mapping|dictsort %}{% for pair in pairs %}x{% endfor %}",
       "{% for key,value in mapping|dictsort(true) %}x{% endfor %}",
       "{% for pair in mapping|dictsort %}{{ (pair+[1])|tojson }}{% endfor %}",
       "{% macro f(x) %}{{ x|tojson }}{% endmacro %}{% for pair in mapping|dictsort %}{{ f(pair) }}{% endfor %}",
       "{% for key,value in mapping|dictsort %}{% if not loop.first %}{{ (loop.previtem+[1])|tojson }}{% endif %}{% endfor %}",
       "{{ values|map('upper') }}",
       "{{ values|map('upper')|tojson }}",
       "{% set iterator=values|map('upper') %}{{ iterator|list|tojson }}",
       "{% if values|map('upper') %}x{% endif %}",
       "{{ values|map(name)|list|tojson }}",
       "{{ values|select(name)|list|tojson }}",
       "{{ values|select('truthy')|list|tojson }}",
       "{{ values|reject('equalto')|join }}",
       "{{ values|sort(reverse=true,reverse=false) }}",
       "{{ values|sort(unknown=false) }}",
       "{% set found=values|select('string') %}{{ found|list|tojson }}",
       "{{ values|reject('none') }}",
       "{{ values|map('upper',1)|list|tojson }}",
       "{{ values|map('upper')|list(1)|tojson }}"}) {
    SCOPED_TRACE(source);
    GeneratedTemplate output{"preserved", "entry", {"helper"}};
    Diagnostic diagnostic;
    EXPECT_FALSE(CompileTemplate(source, "collections-negative.jinja", &output,
                                 &diagnostic));
    EXPECT_EQ(output.source, "preserved");
    EXPECT_EQ(output.entrypoint, "entry");
    EXPECT_EQ(output.helper_requirements, std::vector<std::string>{"helper"});
    EXPECT_EQ(diagnostic.source_name, "collections-negative.jinja");
    EXPECT_FALSE(diagnostic.message.empty());
    EXPECT_GE(diagnostic.line, 1u);
    EXPECT_GE(diagnostic.column, 1u);
  }
}

TEST(JinjaCompilerTest, RejectsObservedConditionalCollectorIdentity) {
  const std::string pair =
      "{% if xml %}{% set ns=namespace(s='X') %}{{ ns.s }}{% endif %}"
      "{% if python %}{% set ns=namespace(s='P') %}{{ ns.s }}{% endif %}";
  for (const auto &source : {
           pair + "{{ ns.s }}",
           "{% set ns=namespace(s='outer') %}" + pair + "{{ ns is defined }}",
           "{% set ns=namespace(s='outer') %}{% set alias=ns %}" + pair,
           std::string("{% if xml %}{% set ns=namespace(s='X') %}"
                       "{% else %}{{ ns.s }}{% endif %}") +
               pair,
           std::string("{% set ns=namespace(s='outer') %}"
                       "{% if xml %}{% set ns=namespace(s=ns.s) %}"
                       "{{ ns.s }}{% endif %}") +
               pair,
           "{% set ns=namespace(s='outer') %}"
           "{% macro read() %}{{ ns.s }}{% endmacro %}" +
               pair + "{{ read() }}",
           "{% set ns=namespace(s='outer') %}"
           "{% macro read(value=ns.s) %}{{ value }}{% endmacro %}" +
               pair + "{{ read('explicit') }}",
           "{% macro read() %}{{ ns.s }}{% endmacro %}"
           "{% if xml %}{% set ns=namespace(s='X') %}{{ read() }}{% endif %}" +
               pair,
           std::string("{% if xml %}{% set ns=namespace(s='X') %}"
                       "{% for key,ns in [('k',{'s':'row'})] %}{{ ns.s }}"
                       "{% endfor %}{% endif %}") +
               pair,
       }) {
    SCOPED_TRACE(source);
    GeneratedTemplate output;
    output.source = "preserved";
    Diagnostic diagnostic;
    EXPECT_FALSE(
        CompileTemplate(source, "observed-region.jinja", &output, &diagnostic));
    EXPECT_EQ(output.source, "preserved");
    EXPECT_NE(diagnostic.message.find("namespace"), std::string::npos);
    EXPECT_GT(diagnostic.offset, 0u);
  }
}

TEST(JinjaCompilerTest, RejectsUnprovedMacroNamespaceShadowing) {
  for (
      const char *body : {
          "{% if flag %}{% set ns=namespace(value='local') %}{% endif %}{{ ns.value }}",
          "{{ ns.value }}{% if flag %}{% set ns=namespace(value='local') %}{% endif %}",
          "{% if flag %}{% set ns=namespace(value='local') %}{% else %}{{ ns.value }}{% endif %}",
          "{% if flag %}{% set ns=namespace(value='local') %}{% set alias=ns %}{% endif %}{% set alias.value='escaped' %}",
          "{% if flag %}{% set ns=namespace(value='one') %}{% else %}{% set ns=namespace(value='two') %}{% endif %}{{ ns.value }}",
          "{% if flag %}{% set ns=namespace(value=ns.value) %}{{ ns.value }}{% endif %}",
          "{% for item in [1] %}{% set ns=namespace(value=item) %}{% endfor %}{% if flag %}{% set ns=namespace(value='other') %}{% endif %}{{ ns.value }}",
      }) {
    const std::string source =
        "{% set ns=namespace(value='outer') %}{% macro render() %}" +
        std::string(body) + "{% endmacro %}{{ render() }}";
    SCOPED_TRACE(source);
    GeneratedTemplate output;
    output.source = "preserved";
    Diagnostic diagnostic;
    EXPECT_FALSE(CompileTemplate(source, "shadow.jinja", &output, &diagnostic));
    EXPECT_EQ(output.source, "preserved");
    EXPECT_NE(diagnostic.message.find("ambiguous identity"), std::string::npos);
    EXPECT_GT(diagnostic.offset, 0u);
  }
}

TEST(JinjaCompilerTest, RejectsMalformedOwnedComparisonChains) {
  constexpr std::string_view source = "{{ a < b < c }}";
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic));
  auto &chain = ast.body.front().expression;
  GeneratedTemplate output;
  output.source = "preserved";
  chain.comparison_operators[1] = "is";
  EXPECT_FALSE(CompileTemplateRenderer(source, "invalid-chain.jinja", ast,
                                       &output, &diagnostic));
  EXPECT_EQ(output.source, "preserved");
  EXPECT_EQ(diagnostic.message, "malformed chained comparison");
  chain.comparison_operators.pop_back();
  EXPECT_FALSE(CompileTemplateRenderer(source, "invalid-chain.jinja", ast,
                                       &output, &diagnostic));
  EXPECT_EQ(output.source, "preserved");
  EXPECT_EQ(diagnostic.message, "malformed chained comparison");
}

TEST(JinjaCompilerTest, BoundsInliningAcrossDynamicCollectionMacros) {
  const std::string leaf = "{% macro leaf(x) %}{{ x }}{% endmacro %}";
  const std::string collection = "{% set packed=[x] %}{{ packed|length }}";
  const std::string fanout =
      "{% macro branch(x) %}{{ leaf(x ~ 'l') }}{{ leaf(x ~ 'r') }}{% endmacro %}"
      "{% macro root(x) %}{{ branch(x ~ 'l') }}{{ branch(x ~ 'r') }}{% endmacro %}";
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(leaf + fanout + collection + "{{ root(x) }}",
                              "macro-layout.jinja", &generated, &diagnostic))
      << diagnostic.message;
  EXPECT_NE(generated.source.find("func.def inline @jinja.macro.leaf("),
            std::string::npos);
  EXPECT_EQ(generated.source.find("func.def inline @jinja.macro.branch("),
            std::string::npos);
  EXPECT_EQ(generated.source.find("func.def inline @jinja.macro.root("),
            std::string::npos);

  std::string many_calls = leaf + collection;
  for (size_t i = 0; i < 17; ++i)
    many_calls += "{{ leaf(x ~ '" + std::to_string(i) + "') }}";
  ASSERT_TRUE(CompileTemplate(many_calls, "macro-multiplicity.jinja",
                              &generated, &diagnostic))
      << diagnostic.message;
  EXPECT_EQ(generated.source.find("func.def inline @jinja.macro.leaf("),
            std::string::npos);
}

TEST(JinjaCompilerTest, RejectsUnsupportedSyntaxAndPreservesOutput) {
  for (
      const char *source :
      {"{% include 'external' %}",
       "{{ unknown_call() }}",
       "{% if false %}{{ unknown_call() }}{% endif %}",
       "{{ 3 < 2 < unknown_call() }}",
       "{{ value is eq(other=1) }}",
       "{{ value is divisibleby(unknown=3) }}",
       "{{ value is in(unknown=[1]) }}",
       "{{ 001 }}",
       "{% macro f(x) %}{{ x }}{% endmacro %}{{ f(1, 2) }}",
       "{% macro f(x) %}{{ x }}{% endmacro %}{{ f(unknown=1) }}",
       "{{ value.items()|tojson }}",
       "{{ value.keys() }}",
       "{{ value.values()|tojson }}",
       "{{ value.keys()[0] }}",
       "{% set view=value.values() %}{{ view|list }}",
       "{{ value.keys(0)|join }}",
       "{% for k,v in {'x': value.items()}|items %}{{ v|tojson }}{% endfor %}",
       "{{ ((1,2)+[3])|tojson }}",
       "{% if flag %}{% set value=(1,2) %}{% else %}{% set value=[1,2] %}{% endif %}{{ (value+[3])|tojson }}",
       "{% macro append(value) %}{{ (value+[3])|tojson }}{% endmacro %}{{ append((1,2)) }}",
       "{% set state=namespace(value=(1,2)) %}{{ state.value|length }}",
       "{{ value|list(1) }}",
       "{{ value|join(',',1) }}",
       "{{ value|join(attribute='x') }}",
       "{{ value|join(unknown='x') }}",
       "{{ values|min(attribute=dynamic_key) }}",
       "{{ min(values) }}",
       "{% generation unexpected %}x{% endgeneration %}",
       "{% for pair in value.items() %}{{ (pair+[1])|tojson }}{% endfor %}",
       "{% set state = namespace(value=0) %}{{ [state]|tojson }}",
       "{{ value.split(',', 1) }}",
       "{{ value.split(unknown=',') }}",
       "{{ value.replace('a') }}",
       "{{ value.replace(old='a', new='b') }}",
       "{{ value|replace('a') }}",
       "{{ value|replace('a','b',new='c') }}",
       "{{ value|replace('a','b',unknown=1) }}",
       "{{ value|reject('equalto',1)|join(',',1) }}",
       "{{ value|reject('equalto',1)|join(attribute='x') }}",
       "{{ value|reject('equalto',1)|list(1) }}",
       "{{ value|reject('equalto',value=1)|list }}",
       "{{ values|first(1) }}",
       "{{ ((rows|map(attribute='missing', default=(1,2))|select|first) + [3])|tojson }}",
       "{{ missing|default('x', true, 'extra') }}",
       "{{ missing|default(unknown='x') }}",
       "{{ value.get('x', 'fallback', 'extra') }}",
       "{% set state = namespace('positional') %}",
       "{% set state = namespace(value=1, value=2) %}",
       "{{ raise_exception(unexpected='x') }}",
       "{{ strftime_now(unexpected='%d %b %Y') }}",
       "{{ value|tojson(unsupported=4) }}",
       "{{ value|tojson(ensure_ascii=True) }}",
       "{{ value|tojson(ensure_ascii=0) }}",
       "{{ value|tojson(ensure_ascii='false') }}",
       "{{ value|tojson(ensure_ascii=flag) }}",
       "{{ value|tojson(indent=width) }}",
       "{{ value|tojson(indent='  ') }}",
       "{{ value|tojson(indent=0) }}",
       "{{ value|tojson(indent=True) }}",
       "{{ value|tojson(2) }}",
       "{{ value|tojson(4) }}",
       "{{ value|tojson(2, indent=2) }}",
       "{{ value|tojson(2, 4) }}",
       "{{ value|tojson(False, 2, indent=2) }}",
       "{{ value|tojson(False, 2, 4) }}",
       "{{ value|tojson(indent=2, separators=(',', ':')) }}",
       "{{ value|tojson(separators=(',', ':'), indent=4) }}",
       "{{ value|tojson(separators=(',', '-'), ensure_ascii=False) }}",
       "{{ value|tojson(ensure_ascii=False, unsupported=2) }}",
       "{% if flag %}missing end",
       "{{ 'unterminated }}"}) {
    SCOPED_TRACE(source);
    GeneratedTemplate output{"sentinel", "entry", {"helper"}};
    Diagnostic diagnostic;
    EXPECT_FALSE(
        CompileTemplate(source, "negative.jinja", &output, &diagnostic));
    EXPECT_EQ(output.source, "sentinel");
    EXPECT_EQ(output.entrypoint, "entry");
    EXPECT_EQ(output.helper_requirements, std::vector<std::string>{"helper"});
    EXPECT_EQ(diagnostic.source_name, "negative.jinja");
    EXPECT_FALSE(diagnostic.message.empty());
    EXPECT_GE(diagnostic.line, 1u);
    EXPECT_GE(diagnostic.column, 1u);
    EXPECT_LE(diagnostic.offset, std::string_view(source).size());
  }
}
TEST(JinjaCompilerTest, RejectIteratorValuesRemainUnsupported) {
  for (const char *source :
       {"{{ values|reject('equalto',1) }}",
        "{% set result=values|reject('equalto',1) %}{{ result|list }}",
        "{% if values|reject('equalto',1) %}yes{% endif %}",
        "{{ values|unique }}", "{{ values|unique|length }}",
        "{% set result=values|unique %}{{ result|list }}",
        "{{ values|reject('equalto',1)|tojson }}"}) {
    SCOPED_TRACE(source);
    GeneratedTemplate output;
    Diagnostic diagnostic;
    EXPECT_FALSE(CompileTemplate(source, "reject.jinja", &output, &diagnostic));
    const bool unique =
        std::string_view(source).find("|unique") != std::string_view::npos;
    EXPECT_EQ(
        diagnostic.message,
        std::string(unique ? "unique" : "reject") +
            " iterator requires an immediate join or explicit list consumer");
    EXPECT_EQ(diagnostic.source_name, "reject.jinja");
    EXPECT_GT(diagnostic.offset, 0u);
  }
}
TEST(JinjaCompilerTest, DefaultRejectsAmbiguousBindings) {
  for (const auto *source : {"{{ value|default('a',true,'excess') }}",
                             "{{ value|d('a',default_value='b') }}",
                             "{{ value|default('a',true,boolean=false) }}",
                             "{{ value|default(unknown='a') }}",
                             "{{ value|default(boolean=true,boolean=false) }}",
                             "{{ value|default(boolean=true,'a') }}"}) {
    SCOPED_TRACE(source);
    GeneratedTemplate output{"sentinel", "entry", {"helper"}};
    Diagnostic diagnostic;
    EXPECT_FALSE(
        CompileTemplate(source, "default-binding.jinja", &output, &diagnostic));
    EXPECT_EQ(output.source, "sentinel");
    EXPECT_EQ(diagnostic.source_name, "default-binding.jinja");
    EXPECT_FALSE(diagnostic.message.empty());
    EXPECT_GT(diagnostic.offset, 0u);
  }
}
TEST(JinjaCompilerTest, RangeValuesAndShadowingRemainUnsupported) {
  for (const char *source : {
           "{{ range }}",
           "{{ range(3)|list|tojson }}",
           "{% set values=range(3) %}{% for x in values %}{{ x }}{% endfor %}",
           "{% set alias=range %}{{ alias(3) }}",
           "{% for x in range(3)|list %}{{ x }}{% endfor %}",
           "{% for x in range() %}{{ x }}{% endfor %}",
           "{% for x in range(1,2,3,4) %}{{ x }}{% endfor %}",
           "{% for x in range(stop=3) %}{{ x }}{% endfor %}",
           "{% set range=3 %}",
           "{% set range %}x{% endset %}",
           "{% macro range() %}x{% endmacro %}",
           "{% macro f(range) %}{{ range }}{% endmacro %}",
           "{% for range in [1] %}x{% endfor %}",
       }) {
    SCOPED_TRACE(source);
    GeneratedTemplate generated;
    generated.source = "preserved";
    Diagnostic diagnostic;
    EXPECT_FALSE(CompileTemplate(source, "range-negative.jinja", &generated,
                                 &diagnostic));
    EXPECT_EQ(generated.source, "preserved");
    EXPECT_FALSE(diagnostic.message.empty());
  }
}
TEST(JinjaCompilerTest, ImmediateRangeDoesNotCaptureBuiltinOrMaterializeList) {
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(
      "{% macro rows(stop) %}{% for x in range(stop) %}{{ x }}{% endfor %}{% endmacro %}{{ rows(count) }}",
      "range-bindings.jinja", &generated, &diagnostic));
  EXPECT_EQ(generated.external_bindings, std::vector<std::string>{"count"});
  EXPECT_TRUE(generated.protected_bindings.empty());
  EXPECT_NE(generated.source.find("@jinja.range_count"), std::string::npos);
  EXPECT_NE(generated.source.find("@jinja.range_at"), std::string::npos);
  EXPECT_EQ(generated.source.find("@jinja.iteration"), std::string::npos);
}
TEST(JinjaCompilerTest, ProvenListLoopAcquiresMembersBeforeTraversal) {
  for (const char *source :
       {"{% for x in [1,2] %}{{ x }}{% endfor %}",
        "{% for x in value.split(',') %}{{ x }}{% endfor %}",
        "{% for x in values|list %}{{ x }}{% endfor %}"}) {
    SCOPED_TRACE(source);
    GeneratedTemplate generated;
    Diagnostic diagnostic;
    ASSERT_TRUE(
        CompileTemplate(source, "list-loop.jinja", &generated, &diagnostic))
        << diagnostic.message;
    // The entrypoint first validates its environment object. The list table
    // is the only additional native members call and precedes row traversal.
    const auto environment = generated.source.find("func.call @members(");
    ASSERT_NE(environment, std::string::npos);
    const auto acquire =
        generated.source.find("func.call @members(", environment + 1);
    ASSERT_NE(acquire, std::string::npos);
    EXPECT_EQ(generated.source.find("func.call @members(", acquire + 1),
              std::string::npos);
    EXPECT_LT(acquire, generated.source.find(" = scf.for "));
    EXPECT_NE(generated.source.find("func.call @jinja.member("),
              std::string::npos);
    for (const char *generic :
         {"jinja.iteration", "jinja.length", "jinja.index"})
      EXPECT_EQ(
          generated.source.find("func.call @" + std::string(generic) + "("),
          std::string::npos);
  }
  for (const char *input : {"values", "messages", "tools", "'é界'"}) {
    SCOPED_TRACE(input);
    GeneratedTemplate generated;
    Diagnostic diagnostic;
    ASSERT_TRUE(CompileTemplate("{% for x in " + std::string(input) +
                                    " %}{{ x }}{% endfor %}",
                                "dynamic-loop.jinja", &generated, &diagnostic));
    const auto environment = generated.source.find("func.call @members(");
    ASSERT_NE(environment, std::string::npos);
    const auto list_table =
        generated.source.find("func.call @members(", environment + 1);
    const auto traversal = generated.source.find(" = scf.for ");
    ASSERT_NE(traversal, std::string::npos);
    if (std::string_view(input).front() == '\'') {
      EXPECT_EQ(list_table, std::string::npos);
      EXPECT_NE(generated.source.find("func.call @jinja.string_length("),
                std::string::npos);
    } else {
      ASSERT_NE(list_table, std::string::npos);
      EXPECT_LT(list_table, traversal);
      EXPECT_EQ(generated.source.find("func.call @members(", list_table + 1),
                std::string::npos);
      const auto member = generated.source.find("func.call @jinja.member(");
      ASSERT_NE(member, std::string::npos);
      EXPECT_GT(member, traversal);
    }
    EXPECT_NE(generated.source.find("func.call @jinja.string_at("),
              std::string::npos);
    EXPECT_EQ(generated.source.find("func.call @jinja.index("),
              std::string::npos);
  }
}

TEST_P(JinjaExecutionTest, ProvenListLoopsPreserveRowsMetadataAndScopes) {
  const std::vector<std::pair<std::string, std::string>> cases = {
      {"{% for x in [1,'é',none,true,{'x':2}] %}[{{ x|tojson }}]{% endfor %}",
       "[1][\"é\"][null][true][{\"x\": 2}]"},
      {"{% for x in 'é,界'.split(',') %}{{ loop.index }}/{{ loop.length }}:"
       "{{ loop.previtem|default('-') }}{{ x }}{{ loop.nextitem|default('-') }};"
       "{% endfor %}",
       "1/2:-é界;2/2:é界-;"},
      {"{% for x in [1,2,3][1:]+[4] %}{{ x }}{% endfor %}", "234"},
      {"{% set ns=namespace(n=0) %}{% for x in [0,1,2] if x %}"
       "{% set ns.n=ns.n+x %}{{ x }}{% else %}empty{% endfor %};{{ ns.n }}",
       "12;3"},
      {"{% for x in [0,0] if x %}bad{% else %}empty{% endfor %}", "empty"},
      {"{% for x in [] %}bad{% else %}empty{% endfor %}", "empty"},
      {"{% set values=[1,2] %}{% for x in values %}{% set values=[9] %}"
       "{{ x }}{% endfor %}{{ values|tojson }}",
       "12[1, 2]"},
      {"{% for x in [1,2] %}{% for y in [3,4] %}{{ x }}{{ y }};"
       "{% endfor %}{% endfor %}",
       "13;14;23;24;"},
      {"{% for key,value in [('a',1),('b',2)] %}{{ key }}{{ value }}"
       "{% endfor %}",
       "a1b2"},
      {"{% for key,value in {'z':1,'é':2}.items() %}{{ key }}{{ value }}"
       "{% endfor %}",
       "z1é2"},
      {"{% for x in 'aé界' %}{{ x }};{% endfor %}", "a;é;界;"},
      {"{% for x in range(2,-1,-1) %}{{ x }}{% endfor %}", "210"},
  };
  for (const auto &[source, expected] : cases) {
    SCOPED_TRACE(source);
    Evaluator evaluator;
    ASSERT_TRUE(evaluator.Init(source, GetParam(), 0));
    std::string result;
    ASSERT_TRUE(Ok(evaluator.Evaluate("{}", &result)));
    EXPECT_EQ(result, expected);
  }
}

TEST_P(JinjaExecutionTest, ProvenListProducerErrorsPreserveOutputAndRecover) {
  for (const auto &[source, invalid, valid, expected] : std::vector<
           std::tuple<std::string, std::string, std::string, std::string>>{
           {"{% for x in value.split(',') %}{{ x }}{% endfor %}",
            R"({"value":3})", R"({"value":"é,界"})", "é界"},
           {"{% for x in [1]+value %}{{ x }}{% endfor %}", R"({"value":{}})",
            R"({"value":[2]})", "12"},
           {"{% for a,b in [[1,2,3]] %}{{ a }}{{ b }}{% endfor %}", "{}", "",
            ""}}) {
    SCOPED_TRACE(source);
    Evaluator evaluator;
    ASSERT_TRUE(evaluator.Init(source, GetParam(), 0));
    std::string result = "preserved";
    auto status = evaluator.Evaluate(invalid, &result);
    EXPECT_FALSE(iree_status_is_ok(status));
    iree_status_ignore(status);
    EXPECT_EQ(result, "preserved");
    if (!valid.empty()) {
      ASSERT_TRUE(Ok(evaluator.Evaluate(valid, &result)));
      EXPECT_EQ(result, expected);
    }
  }
}

size_t NestedLookupCalls(std::string_view source) {
  constexpr std::string_view call = "func.call @jinja.get_cached(";
  size_t count = 0, offset = 0;
  while ((offset = source.find(call, offset)) != std::string_view::npos) {
    ++count;
    offset += call.size();
  }
  return count;
}

TEST(JinjaCompilerTest, NestedLookupReuseRespectsRegionsAndLoopFrames) {
  for (const auto &[source, expected] :
       std::vector<std::pair<std::string, size_t>>{
           {"{% set m=data %}{{ m.profile.name }}{{ m.profile.name }}", 2},
           {"{% set m=data %}{% if flag %}{{ m.value }}{% else %}"
            "{{ m.value }}{% endif %}{{ m.value }}",
            3},
           {"{% set m=data %}{% set value=m.value %}{% if flag %}"
            "{{ m.value }}{% else %}{{ m.value }}{% endif %}{{ m.value }}",
            1},
           {"{% set m=data %}{{ m.value }}{% for i in items %}"
            "{{ m.value }}{{ m.value }}{% endfor %}{{ m.value }}",
            1},
           {"{% set m=data %}{% for i in items %}{{ m.value }}{{ m.value }}"
            "{% endfor %}{{ m.value }}",
            2},
           {"{% set m=data %}{{ m.value }}{% set m=other %}{{ m.value }}",
            2}}) {
    SCOPED_TRACE(source);
    GeneratedTemplate generated, again;
    Diagnostic diagnostic;
    ASSERT_TRUE(CompileTemplate(source, "nested-lookups.jinja", &generated,
                                &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(
        CompileTemplate(source, "nested-lookups.jinja", &again, &diagnostic));
    EXPECT_EQ(generated.source, again.source);
    EXPECT_EQ(NestedLookupCalls(generated.source), expected);
    EXPECT_NE(
        generated.source.find("func.call @jinja.get_members(%environment,"),
        std::string::npos);
  }
}

TEST_P(JinjaExecutionTest, NestedReuseKeepsDecodedBytesKindsAndNumberLexemes) {
  const std::string fields =
      R"("item":1,"\u0069tem":"é\n\"\\\u0000","number":-0.00e+09,"null_value":null,"false_value":false)";
  const std::string environment = "{\"nested\":{" + fields + "}}";
  const std::string source =
      "{% set m=nested %}{{ m.item|tojson }};{{ m.item|tojson }};"
      "{{ m.number|tojson }};{{ m.number|tojson }};"
      "{{ m.null_value is none }};{{ m.null_value is none }};"
      "{{ m.false_value }};{{ m.false_value }};"
      "{{ m.absent|default('M') }};{{ m.absent is undefined }}";
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      CompileTemplate(source, "nested-bytes.jinja", &generated, &diagnostic))
      << diagnostic.message;
  EXPECT_EQ(NestedLookupCalls(generated.source), 5u);
  EXPECT_EQ(generated.external_bindings, std::vector<std::string>{"nested"});
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(environment, &output)));
  EXPECT_EQ(
      output,
      R"("é\n\"\\\u0000";"é\n\"\\\u0000";-0.00e+09;-0.00e+09;True;True;False;False;M;True)");
  for (const char *bad : {"{", "[]", "null", R"({"nested":)"}) {
    output = "preserved";
    auto status = evaluator.Evaluate(bad, &output);
    EXPECT_FALSE(iree_status_is_ok(status));
    iree_status_ignore(status);
    EXPECT_EQ(output, "preserved");
  }
  ASSERT_TRUE(Ok(evaluator.Evaluate(environment, &output)));
  EXPECT_NE(output.find("-0.00e+09;-0.00e+09"), std::string::npos);
}

TEST_P(JinjaExecutionTest, NestedReuseKeepsSiblingScopesAndIterationValues) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "{% set m=data %}{% if flag %}{{ m.value }}{% else %}{{ m.value }}"
      "{% endif %}|{% for m in rows %}{{ m.value }}{{ m.value }}"
      "{% else %}empty{% endfor %}|{{ m.value }}",
      GetParam(), 0));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(
      R"({"flag":true,"data":{"value":"outer"},"rows":[{"value":"a"},{"value":"b"}]})",
      &output)));
  EXPECT_EQ(output, "outer|aabb|outer");
  ASSERT_TRUE(Ok(evaluator.Evaluate(
      R"({"flag":false,"data":{"value":"outer"},"rows":[]})", &output)));
  EXPECT_EQ(output, "outer|empty|outer");
  Evaluator guarded;
  ASSERT_TRUE(guarded.Init(
      "{% set m=data %}{% if run %}{{ m.value }}{{ m.value }}{% endif %}ok",
      GetParam(), 0));
  ASSERT_TRUE(Ok(guarded.Evaluate(R"({"run":false})", &output)));
  EXPECT_EQ(output, "ok");
}

TEST_P(JinjaExecutionTest, NestedReuseKeepsNamespaceRebindingAndLazyFailures) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "{% set box=namespace(item=left) %}"
      "{% macro swap(seed=right) %}{% set box.item=seed %}E{% endmacro %}"
      "{% set m=left %}{{ m.value }}|{% set m=right %}{{ m.value }}|"
      "{{ box.item.value }}|{{ swap() }}|{{ box.item.value }}",
      GetParam(), 0));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(
      R"({"left":{"value":"a"},"right":{"value":"b"}})", &output)));
  EXPECT_EQ(output, "a|b|a|E|b");
  Evaluator ordered;
  ASSERT_TRUE(ordered.Init(
      "{% set m=data %}{% set first=m.value %}{% if fail %}"
      "{{ raise_exception('ordered failure') }}{% endif %}{{ m.value }}",
      GetParam(), 0));
  output = "preserved";
  auto status =
      ordered.Evaluate(R"({"data":{"value":"v"},"fail":true})", &output);
  EXPECT_FALSE(iree_status_is_ok(status));
  EXPECT_NE(StatusText(iree_status_clone(status)).find("ordered failure"),
            std::string::npos);
  iree_status_ignore(status);
  EXPECT_EQ(output, "preserved");
  ASSERT_TRUE(
      Ok(ordered.Evaluate(R"({"data":{"value":"v"},"fail":false})", &output)));
  EXPECT_EQ(output, "v");
}

TEST(JinjaCompilerTest, ReusesDominatingMemberTablesAndEnvironmentLookups) {
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(
      "{{ messages is defined }}{{ messages is defined }}"
      "{{ nested.value }}{{ nested.other }}{{ 'flag' in nested }}"
      "{% macro read(arg=outside) %}{{ arg.value }}{{ arg.other }}"
      "{{ external }}{{ external }}{% endmacro %}"
      "{{ read(nested) }}",
      "parsed-root.jinja", &generated, &diagnostic))
      << diagnostic.message;
  const auto root = generated.source.find("func.def public @jinja.evaluate(");
  ASSERT_NE(root, std::string::npos);
  const auto end = generated.source.find("\n}", root);
  ASSERT_NE(end, std::string::npos);
  const auto entry = generated.source.substr(root, end - root);
  const auto parse = entry.find("func.call @members(");
  ASSERT_NE(parse, std::string::npos);
  const auto nested_parse = entry.find("func.call @members(", parse + 1);
  ASSERT_NE(nested_parse, std::string::npos);
  EXPECT_EQ(entry.find("func.call @members(", nested_parse + 1),
            std::string::npos);
  const auto lookup = entry.find("func.call @jinja.get_members(%environment,");
  ASSERT_NE(lookup, std::string::npos);
  const auto second =
      entry.find("func.call @jinja.get_members(%environment,", lookup + 1);
  ASSERT_NE(second, std::string::npos);
  EXPECT_EQ(
      entry.find("func.call @jinja.get_members(%environment,", second + 1),
      std::string::npos);
  EXPECT_EQ(NestedLookupCalls(entry), 2u);
  EXPECT_NE(entry.find("func.call @jinja.contains_members("),
            std::string::npos);

  const auto macros = generated.source.substr(end + 2);
  EXPECT_NE(macros.find("func.call @jinja.get_members(%environment,"),
            std::string::npos);
  const auto environment_parse =
      macros.find("func.call @members(%environment)");
  ASSERT_NE(environment_parse, std::string::npos);
  EXPECT_EQ(
      macros.find("func.call @members(%environment)", environment_parse + 1),
      std::string::npos);
  const auto parameter_parse =
      macros.find("func.call @members(", environment_parse + 1);
  ASSERT_NE(parameter_parse, std::string::npos);
  EXPECT_EQ(macros.find("func.call @members(", parameter_parse + 1),
            std::string::npos);
  EXPECT_EQ(NestedLookupCalls(macros), 2u);
}

TEST_P(JinjaExecutionTest, DynamicLoopRowsPreserveSequenceAndNeighbors) {
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(
      "{% for row in values %}{{ loop.index }}/{{ loop.length }}:"
      "{{ loop.previtem|default('-') }}{{ row }}"
      "{{ loop.nextitem|default('-') }};"
      "{% else %}empty{% endfor %}",
      GetParam(), 0));
  for (const auto &[environment, expected] :
       std::vector<std::pair<std::string, std::string>>{
           {R"({"values":["é","𐍈","界"]})", "1/3:-é𐍈;2/3:é𐍈界;3/3:𐍈界-;"},
           {R"({"values":"é𐍈界"})", "1/3:-é𐍈;2/3:é𐍈界;3/3:𐍈界-;"},
           {R"({"values":{"é":1,"界":2}})", "1/2:-é界;2/2:é界-;"},
           {R"({"values":[]})", "empty"},
           {R"({"values":""})", "empty"},
           {"{}", "empty"}}) {
    SCOPED_TRACE(environment);
    std::string output;
    ASSERT_TRUE(Ok(evaluator.Evaluate(environment, &output)));
    EXPECT_EQ(output, expected);
  }
  std::string output = "preserved";
  const auto status = evaluator.Evaluate(R"({"values":null})", &output);
  EXPECT_FALSE(iree_status_is_ok(status));
  iree_status_ignore(status);
  EXPECT_EQ(output, "preserved");
}

TEST_P(JinjaExecutionTest, TextLookupSpansKeepRawAndDecodedContracts) {
  GeneratedTemplate generated;
  generated.entrypoint = "lookup_boundary";
  generated.helper_requirements = {"lib/text/common/strings.loom",
                                   "lib/text/common/json.loom",
                                   "lib/text/common/jinja.loom"};
  generated.source = R"loom(
func.decl @text.lookup(%json: buffer, %key: buffer) -> (buffer, i64, i1)
func.decl @text.string(%json: buffer, %key: buffer) -> (buffer, i1)
func.decl @jinja.join(%a: buffer, %b: buffer) -> (buffer)
global.rodata.def @lookup.key = utf8("value")
global.rodata.def @lookup.separator = utf8("|")
func.def public @lookup_boundary(%environment: buffer) -> (buffer) {
  %key = global.load @lookup.key : buffer
  %delimiter = global.load @lookup.separator : buffer
  %raw, %type, %found = func.call @text.lookup(%environment, %key) : (buffer, buffer) -> (buffer, i64, i1)
  %decoded, %present = func.call @text.string(%environment, %key) : (buffer, buffer) -> (buffer, i1)
  %prefix = func.call @jinja.join(%raw, %delimiter) : (buffer, buffer) -> (buffer)
  %output = func.call @jinja.join(%prefix, %decoded) : (buffer, buffer) -> (buffer)
  func.return %output : buffer
}
)loom";
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.InitProduct(generated, GetParam()));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(
      R"json({"value":"bad","\u0076alue":"é\n\"\\\u0000","unrelated":false})json",
      &output)));
  EXPECT_EQ(output, R"(é\n\"\\\u0000|)" + std::string("é\n\"\\\0", 6));

  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"value":false})", &output)));
  EXPECT_EQ(output, "false|");
  ASSERT_TRUE(Ok(evaluator.Evaluate(R"({"other":"\uD800"})", &output)));
  EXPECT_EQ(output, "|");
  output = "preserved";
  auto status =
      evaluator.Evaluate(R"({"\uD800":0,"value":"ok","\uDC00":1})", &output);
  EXPECT_FALSE(iree_status_is_ok(status));
  EXPECT_NE(StatusText(iree_status_clone(status)).find("high surrogate"),
            std::string::npos);
  iree_status_ignore(status);
  EXPECT_EQ(output, "preserved");
}

TEST_P(JinjaExecutionTest, LookupBoundaryAdmissionAndDecodedBytes) {
  Evaluator root, generic;
  ASSERT_TRUE(root.Init("{{ value|tojson }}|{{ value is undefined }}|"
                        "{{ missing is undefined }}",
                        GetParam(), 0));
  ASSERT_TRUE(
      generic.Init("{{ box.value|tojson }}|{{ box.value is undefined }}|"
                   "{{ box.missing is undefined }}",
                   GetParam(), 0));
  for (const auto &[json_value, expected] :
       std::vector<std::pair<std::string, std::string>>{
           {R"("")", R"(""|False|True)"},
           {R"("é\n\"\\\u0000")", R"("é\n\"\\\u0000"|False|True)"},
           {"null", "null|False|True"},
           {"false", "false|False|True"},
           {"17", "17|False|True"}}) {
    const auto fields = "\"value\":" + json_value;
    const auto environment = "{" + fields + ",\"box\":{" + fields + "}}";
    std::string direct, nested;
    ASSERT_TRUE(Ok(root.Evaluate(environment, &direct)));
    ASSERT_TRUE(Ok(generic.Evaluate(environment, &nested)));
    EXPECT_EQ(direct, expected);
    EXPECT_EQ(nested, expected);
  }
  Evaluator admission;
  ASSERT_TRUE(admission.Init("{{ box.value is undefined }}|"
                             "{{ box.value|default('absent') }}",
                             GetParam(), 0));
  for (const char *box : {"{}", "[]", "null", "false", "7", R"("text")"}) {
    std::string output;
    ASSERT_TRUE(
        Ok(admission.Evaluate("{\"box\":" + std::string(box) + "}", &output)));
    EXPECT_EQ(output, "True|absent");
  }
  std::string output = "preserved";
  const auto status = admission.Evaluate("{}", &output);
  EXPECT_FALSE(iree_status_is_ok(status));
  iree_status_ignore(status);
  EXPECT_EQ(output, "preserved");
  ASSERT_TRUE(Ok(admission.Evaluate(R"({"box":{"value":null}})", &output)));
  EXPECT_EQ(output, "False|None");
  ASSERT_TRUE(Ok(admission.Evaluate(R"({"box":{"value":"ok"}})", &output)));
  EXPECT_EQ(output, "False|ok");
}

TEST_P(JinjaExecutionTest, LookupBoundaryKeepsRecursiveDefaultsAndErrorOrder) {
  Evaluator recursive;
  ASSERT_TRUE(recursive.Init(
      "{% set ns=namespace(n=0) %}"
      "{% macro choose(arg=data.value) %}{% set ns.n=ns.n+1 %}"
      "{% if arg is undefined %}{{ raise_exception('missing default') }}"
      "{% else %}{{ arg }}{% endif %}{% endmacro %}"
      "{% macro walk(depth) %}{% if depth > 0 %}{{ walk(depth-1) }}{% endif %}"
      "{{ choose() }}{% endmacro %}{{ walk(2) }}|{{ ns.n }}",
      GetParam(), 0));
  std::string output;
  ASSERT_TRUE(Ok(recursive.Evaluate(R"({"data":{"value":"é\n"}})", &output)));
  EXPECT_EQ(output, "é\né\né\n|3");
  output = "preserved";
  auto status = recursive.Evaluate(R"({"data":{}})", &output);
  EXPECT_FALSE(iree_status_is_ok(status));
  EXPECT_NE(StatusText(iree_status_clone(status)).find("missing default"),
            std::string::npos);
  iree_status_ignore(status);
  EXPECT_EQ(output, "preserved");
  ASSERT_TRUE(Ok(recursive.Evaluate(R"({"data":{"value":"ok"}})", &output)));
  EXPECT_EQ(output, "okokok|3");
  for (const auto &[source, first] : std::vector<std::pair<std::string, bool>>{
           {"{{ missing.value }}{{ raise_exception('later marker') }}", false},
           {"{{ raise_exception('first marker') }}{{ missing.value }}",
            true}}) {
    Evaluator ordered;
    ASSERT_TRUE(ordered.Init(source, GetParam(), 0));
    output = "preserved";
    status = ordered.Evaluate("{}", &output);
    EXPECT_FALSE(iree_status_is_ok(status));
    const auto message = StatusText(iree_status_clone(status));
    if (first)
      EXPECT_NE(message.find("first marker"), std::string::npos);
    else
      EXPECT_EQ(message.find("later marker"), std::string::npos);
    iree_status_ignore(status);
    EXPECT_EQ(output, "preserved");
  }
}

TEST_P(JinjaExecutionTest, ParsedRootMatchesGenericLookupBytesAndMissingKinds) {
  const std::string fields =
      R"("item":1,"\u0069tem":"é\n\"\\\u0000","number":-0.00e+09,"null_value":null,"false_value":false)";
  const std::string environment =
      "{" + fields + ",\"nested\":{" + fields + "}}";
  const std::string generic_source =
      "{{ nested.item|tojson }};{{ nested.item|tojson }};"
      "{{ nested.number|tojson }};{{ nested.null_value is none }};"
      "{{ nested.false_value }};{{ nested.absent is undefined }}";
  const std::string root_source =
      "{{ item|tojson }};{{ item|tojson }};{{ number|tojson }};"
      "{{ null_value is none }};{{ false_value }};{{ absent is undefined }}";
  Evaluator root, generic;
  ASSERT_TRUE(root.Init(root_source, GetParam(), 0));
  ASSERT_TRUE(generic.Init(generic_source, GetParam(), 0));
  std::string actual, expected;
  ASSERT_TRUE(Ok(root.Evaluate(environment, &actual)));
  ASSERT_TRUE(Ok(generic.Evaluate(environment, &expected)));
  EXPECT_EQ(actual, expected);
  EXPECT_EQ(actual,
            R"("é\n\"\\\u0000";"é\n\"\\\u0000";-0.00e+09;True;False;True)");
  for (const char *bad : {"[]", "null", "{", "42"}) {
    std::string preserved = "preserved";
    auto status = root.Evaluate(bad, &preserved);
    EXPECT_FALSE(iree_status_is_ok(status));
    iree_status_ignore(status);
    EXPECT_EQ(preserved, "preserved");
  }
  ASSERT_TRUE(Ok(root.Evaluate(environment, &actual)));
  EXPECT_EQ(actual, expected);
}

TEST_P(JinjaExecutionTest, ParsedRootKeepsMacroFallbackRebindingAndLazyErrors) {
  constexpr std::string_view source =
      "{% macro read(arg=outside) %}{{ arg.value }}{{ external }}{% endmacro %}"
      "{{ read(nested) }};{{ read() }};{% set nested={'value':'local'} %}"
      "{{ read(nested) }};{% if fail %}{{ missing.value }}{% else %}"
      "{{ external }}{{ external }}{% endif %}";
  Evaluator evaluator;
  ASSERT_TRUE(evaluator.Init(source, GetParam(), 0));
  std::string output;
  ASSERT_TRUE(Ok(evaluator.Evaluate(
      R"({"outside":{"value":"default"},"nested":{"value":"root"},"external":"!","fail":false})",
      &output)));
  EXPECT_EQ(output, "root!;default!;local!;!!");
  output = "preserved";
  auto status = evaluator.Evaluate(
      R"({"outside":{"value":"default"},"nested":{"value":"root"},"external":"!","fail":true})",
      &output);
  EXPECT_FALSE(iree_status_is_ok(status));
  iree_status_ignore(status);
  EXPECT_EQ(output, "preserved");
}

TEST(JinjaCompilerTest, SourceLocationUsesOriginalTemplateBytes) {
  GeneratedTemplate output;
  Diagnostic diagnostic;
  EXPECT_FALSE(CompileTemplate("literal\n{{ unknown_call() }}",
                               "location.jinja", &output, &diagnostic));
  EXPECT_EQ(diagnostic.source_name, "location.jinja");
  EXPECT_EQ(diagnostic.line, 2u);
  EXPECT_GT(diagnostic.column, 1u);
}

TEST(JinjaCompilerTest, FirstClassFilteredLoopsAndMalformedCapturesDiagnose) {
  for (
      const auto *source :
      {"{% for x in values if x %}{% set alias=loop %}{{ alias.index }}{% endfor %}",
       "{% macro read(value) %}{{ value.index }}{% endmacro %}{% for x in values if x %}{{ read(loop) }}{% endfor %}",
       "{% for x in values if x %}{{ loop.cycle('a','b') }}{% endfor %}",
       "{% set captured %}missing endset",
       "{% set state.field %}text{% endset %}",
       "{% set captured|trim %}text{% endset %}",
       "{% set loop %}text{% endset %}",
       "{% for x in values if %}{{ x }}{% endfor %}"}) {
    SCOPED_TRACE(source);
    GeneratedTemplate output;
    Diagnostic diagnostic;
    EXPECT_FALSE(
        CompileTemplate(source, "syntax-negative.jinja", &output, &diagnostic));
    EXPECT_EQ(diagnostic.source_name, "syntax-negative.jinja");
    EXPECT_FALSE(diagnostic.message.empty());
  }
}

TEST(JinjaCompilerTest, MalformedLocationUsesOriginalBytesAndKeepsProduct) {
  // Six bytes before line 2, then two UTF-8 bytes and one standalone CR.
  const std::string source = u8"head\r\né\r{{";
  GeneratedTemplate output{"sentinel", "entry", {"helper"}};
  Diagnostic diagnostic{"old message", "old source", 999, 99, 99};
  EXPECT_FALSE(
      CompileTemplate(source, "malformed.jinja", &output, &diagnostic));
  EXPECT_EQ(output.source, "sentinel");
  EXPECT_EQ(output.entrypoint, "entry");
  EXPECT_EQ(output.helper_requirements, std::vector<std::string>{"helper"});
  EXPECT_EQ(diagnostic.message, "unterminated template tag");
  EXPECT_EQ(diagnostic.source_name, "malformed.jinja");
  EXPECT_EQ(diagnostic.offset, 9u);
  EXPECT_EQ(diagnostic.line, 3u);
  EXPECT_EQ(diagnostic.column, 1u);
  EXPECT_FALSE(CompileTemplate(source, "null.jinja", nullptr, &diagnostic));
  EXPECT_EQ(diagnostic.message,
            "chat template compilation needs an output slot");
  EXPECT_EQ(diagnostic.source_name, "null.jinja");
  EXPECT_EQ(diagnostic.offset, 0u);
  EXPECT_EQ(diagnostic.line, 1u);
  EXPECT_EQ(diagnostic.column, 1u);
  EXPECT_FALSE(CompileTemplate(source, "malformed.jinja", &output, nullptr));
  ASSERT_TRUE(
      CompileTemplate("{{ value }}", "valid.jinja", &output, &diagnostic));
  EXPECT_TRUE(diagnostic.message.empty());
  EXPECT_TRUE(diagnostic.source_name.empty());
  EXPECT_EQ(diagnostic.offset, 0u);
  EXPECT_EQ(diagnostic.line, 1u);
  EXPECT_EQ(diagnostic.column, 1u);
}

TEST(JinjaCompilerTest, DiagnosticLocatorClampsAndCanBeAppliedRepeatedly) {
  const std::string source = u8"a\r\né\r";
  Diagnostic diagnostic{"preserved", "old source", 999, 99, 99};
  for (int repeat = 0; repeat < 2; ++repeat) {
    LocateDiagnostic(source, "original.jinja", &diagnostic);
    EXPECT_EQ(diagnostic.message, "preserved");
    EXPECT_EQ(diagnostic.source_name, "original.jinja");
    EXPECT_EQ(diagnostic.offset, 6u);
    EXPECT_EQ(diagnostic.line, 3u);
    EXPECT_EQ(diagnostic.column, 1u);
  }
  LocateDiagnostic(source, "original.jinja", nullptr);
}

TEST(JinjaTemplateDefaultTest, ReadsActualEffortSources) {
  const auto runfiles = std::filesystem::path(RequiredEnv("TEST_SRCDIR")) /
                        RequiredEnv("TEST_WORKSPACE");
  for (const auto &[path, expected] :
       std::vector<std::pair<std::string, std::string>>{
           {"lib/text/testing/fixtures/chat_templates/qwen35/c3cf9e34.jinja",
            "xhigh"},
           {"lib/text/testing/fixtures/chat_templates/spark/93d6aa90.jinja",
            "high"}}) {
    SCOPED_TRACE(path);
    std::string source, value = "unchanged";
    ASSERT_TRUE(Read(runfiles / path, &source));
    Diagnostic diagnostic;
    ASSERT_TRUE(ReadTemplateStringDefault(source, path, "reasoning_effort",
                                          &value, &diagnostic))
        << diagnostic.message;
    EXPECT_EQ(value, expected);
    EXPECT_TRUE(diagnostic.message.empty());
  }
}

TEST(JinjaTemplateDefaultTest, ReadsLiteralFormsAndIgnoresDestinationName) {
  for (
      const auto &[source, expected] :
      std::vector<std::pair<std::string, std::string>>{
          {"{% set renamed = reasoning_effort|default('low') %}", "low"},
          {"{# comment #}{{ reasoning_effort | d(default_value=\"high\") }}",
           "high"},
          {"{{ reasoning_effort|default('caf\\u00e9') }}", u8"café"},
          {"{{ reasoning_effort|default('low',true) }}", "low"},
          {"{{ reasoning_effort|d(boolean=false,default_value='high') }}",
           "high"},
          {"{{ reasoning_effort|default(default_value='low',boolean=selector()) }}",
           "low"},
          {"{{ reasoning_effort|default('low') }}{{ reasoning_effort|d('low') }}",
           "low"}}) {
    SCOPED_TRACE(source);
    std::string value = "sentinel";
    Diagnostic diagnostic{"old diagnostic", "old source"};
    ASSERT_TRUE(ReadTemplateStringDefault(
        source, "default.jinja", "reasoning_effort", &value, &diagnostic))
        << diagnostic.message;
    EXPECT_EQ(value, expected);
    EXPECT_TRUE(diagnostic.message.empty());
  }
}

TEST(JinjaTemplateDefaultTest, RejectsUnavailableFactsAndPreservesOutput) {
  for (
      const char *source :
      {"plain", "{{ reasoning_effort|default(fallback) }}",
       "{{ reasoning_effort|default('low') }}{{ reasoning_effort|default('high') }}",
       "{% set reasoning_effort='local' %}{{ reasoning_effort|default('low') }}",
       "{% for reasoning_effort in values %}{{ reasoning_effort|default('low') }}{% endfor %}",
       "{% macro show(reasoning_effort) %}{{ reasoning_effort|default('low') }}{% endmacro %}",
       "{% macro reasoning_effort() %}x{% endmacro %}{{ reasoning_effort|default('low') }}",
       "{{ reasoning_effort|default(boolean=true) }}",
       "{{ reasoning_effort|default('low',default_value='low') }}",
       "{{ reasoning_effort|default('low',true,false) }}",
       "{{ reasoning_effort|default(unknown='low') }}",
       "{{ reasoning_effort|default(['low']) }}",
       "{{ reasoning_effort|default('unterminated) }}"}) {
    SCOPED_TRACE(source);
    std::string value = "sentinel";
    Diagnostic diagnostic;
    EXPECT_FALSE(ReadTemplateStringDefault(source, "default-negative.jinja",
                                           "reasoning_effort", &value,
                                           &diagnostic));
    EXPECT_EQ(value, "sentinel");
    EXPECT_EQ(diagnostic.source_name, "default-negative.jinja");
    EXPECT_FALSE(diagnostic.message.empty());
    EXPECT_GE(diagnostic.line, 1u);
    EXPECT_GE(diagnostic.column, 1u);
    EXPECT_LE(diagnostic.offset, std::string_view(source).size());
  }
}

TEST(JinjaTemplateDefaultTest, MissingDeclarationLocatesPredicateUse) {
  const std::string source =
      "header\r{% for x in things if flag %}x{% endfor %}";
  std::string value = "preserved";
  Diagnostic diagnostic;
  EXPECT_FALSE(ReadTemplateStringDefault(source, "default.jinja", "flag",
                                         &value, &diagnostic));
  EXPECT_EQ(value, "preserved");
  EXPECT_EQ(diagnostic.offset, source.find("flag"));
  EXPECT_EQ(diagnostic.line, 2u);
}

TEST(JinjaTemplateDefaultTest, RejectsNullOutputAndReportsOriginalLocation) {
  Diagnostic diagnostic;
  EXPECT_FALSE(ReadTemplateStringDefault(
      "{{ reasoning_effort|default('low') }}", "null.jinja", "reasoning_effort",
      nullptr, &diagnostic));
  EXPECT_FALSE(diagnostic.message.empty());
  std::string value = "sentinel";
  EXPECT_FALSE(ReadTemplateStringDefault(
      "literal\n{{ reasoning_effort|default(other) }}", "location.jinja",
      "reasoning_effort", &value, &diagnostic));
  EXPECT_EQ(value, "sentinel");
  EXPECT_EQ(diagnostic.source_name, "location.jinja");
  EXPECT_EQ(diagnostic.line, 2u);
  EXPECT_GT(diagnostic.column, 1u);
}
} // namespace
} // namespace hrx::jinja::testing
