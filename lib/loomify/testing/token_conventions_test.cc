// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/token_conventions.h"
#include "lib/loomify/chat_policy.h"
#include "lib/text/serve/template_analysis.h"
#include <cstdlib>
#include <filesystem>
#include "lib/loomify/token_policy.h"
#include "lib/loomify/tokenizer_materialization.h"
#include "tools/model/text_metadata.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "iree/tokenizer/tokenizer.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <memory>
#include <string>
#include <vector>
namespace hrx::loomify_gguf {
namespace {
void N(std::string &b, uint64_t n, int width) {
  for (int i = 0; i < width; ++i)
    b += char(n >> (i * 8));
}
void Str(std::string &b, const std::string &s) {
  N(b, s.size(), 8);
  b += s;
}
struct Fixture {
  std::unique_ptr<FILE, decltype(&fclose)> file{std::tmpfile(), fclose};
  model::TextMetadata text;
  std::string error;
  Fixture(const std::vector<std::string> &pieces, std::string pre = "",
          std::vector<int32_t> types = {}, int eos = -1) {
    std::string b = "GGUF";
    N(b, 3, 4);
    N(b, 0, 8);
    N(b, 2 + !pre.empty() + !types.empty() + (eos >= 0), 8);
    Str(b, "general.architecture");
    N(b, 8, 4);
    Str(b, "llama");
    Str(b, "tokenizer.ggml.tokens");
    N(b, 9, 4);
    N(b, 8, 4);
    N(b, pieces.size(), 8);
    for (auto &p : pieces)
      Str(b, p);
    if (!pre.empty()) {
      Str(b, "tokenizer.ggml.pre");
      N(b, 8, 4);
      Str(b, pre);
    }
    if (!types.empty()) {
      Str(b, "tokenizer.ggml.token_type");
      N(b, 9, 4);
      N(b, 5, 4);
      N(b, types.size(), 8);
      for (auto t : types)
        N(b, uint32_t(t), 4);
    }
    if (eos >= 0) {
      Str(b, "tokenizer.ggml.eos_token_id");
      N(b, 4, 4);
      N(b, eos, 4);
    }
    while (b.size() % 32)
      b += '\0';
    fwrite(b.data(), 1, b.size(), file.get());
    fflush(file.get());
    rewind(file.get());
    model::GgufCatalog catalog;
    EXPECT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
    EXPECT_TRUE(model::ReadTextMetadata(file.get(), catalog, &text, &error))
        << error;
  }
  bool Resolve(TokenConventions *c) {
    return ResolveTokenConventions(file.get(), text, c, &error);
  }
};
bool Has(const std::vector<TokenIdentity> &v, int32_t id) {
  return std::any_of(v.begin(), v.end(), [&](auto &t) { return t.id == id; });
}
const TokenRepair *Repair(const TokenConventions &c, int32_t id) {
  for (auto &r : c.repairs)
    if (r.token.id == id)
      return &r;
  return nullptr;
}
TEST(TokenConventions, MessageFramesRemainVisibleAndTerminalStillStops) {
  Fixture f({"a", "<|message_model|>", "<|content_thinking|>",
             "<|content_text|>", "<|end_message|>",
             "<|content_invoke_tool_json|>", "<|content_model_end_sampling|>",
             "unused-control"},
            "", {1, 3, 3, 3, 3, 3, 3, 5}, 6);
  TokenConventions c;
  ASSERT_TRUE(f.Resolve(&c)) << f.error;
  for (int i = 1; i <= 5; ++i) {
    ASSERT_NE(Repair(c, i), nullptr);
    EXPECT_FALSE(Repair(c, i)->special);
    EXPECT_FALSE(Has(c.stops, i));
  }
  EXPECT_TRUE(Has(c.stops, 6));
  ASSERT_NE(Repair(c, 7), nullptr);
  EXPECT_TRUE(Repair(c, 7)->special);
  for (const bool unused : {false, true}) {
    Fixture conflict(
        {"a", "<|message_model|>", "<|content_model_end_sampling|>"}, "",
        {1, unused ? 5 : 3, 3}, unused ? 2 : 1);
    EXPECT_FALSE(conflict.Resolve(&c));
  }
}

TEST(TokenMaterialization, MessageFrameRepairPreservesIdsAndSkipSpecialDecode) {
  const std::vector<std::string> pieces{"a",
                                        "<|message_model|>",
                                        "<|content_thinking|>",
                                        "<|content_text|>",
                                        "<|end_message|>",
                                        "<|content_model_end_sampling|>",
                                        "unused-control"};
  Fixture f(pieces, "", {1, 3, 3, 3, 3, 3, 5}, 5);
  TokenConventions c;
  ASSERT_TRUE(f.Resolve(&c)) << f.error;
  std::string original = R"({"version":"1.0","model":{"type":"BPE","vocab":{)";
  for (size_t i = 0; i < pieces.size(); ++i) {
    if (i)
      original += ',';
    original += '"' + pieces[i] + "\":" + std::to_string(i);
  }
  original += R"(},"merges":[]},"added_tokens":[)";
  for (size_t i = 1; i < pieces.size(); ++i) {
    if (i > 1)
      original += ',';
    original +=
        "{\"id\":" + std::to_string(i) + ",\"content\":\"" + pieces[i] +
        R"(","special":true,"normalized":false,"lstrip":false,"rstrip":false,"single_word":false})";
  }
  original += "]}";
  std::string derived;
  ASSERT_TRUE(MaterializeTokenizer(original, c, &derived, &f.error)) << f.error;
  ASSERT_FALSE(derived.empty());
  std::vector<int32_t> expected;
  for (const auto &json : {original, derived}) {
    iree_tokenizer_t *raw = nullptr;
    ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_from_huggingface_json(
        iree_make_cstring_view(json.c_str()), iree_allocator_system(), &raw)));
    std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> tokenizer(
        raw, iree_tokenizer_free);
    int32_t encoded[64];
    iree_host_size_t count = 0;
    const char *text =
        "a<|message_model|><|content_thinking|>a<|end_message|><|message_model|><|content_text|>a<|end_message|>";
    ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_encode(
        raw, iree_make_cstring_view(text), 0,
        iree_tokenizer_make_token_output(encoded, nullptr, nullptr, 64),
        iree_allocator_system(), &count)));
    const std::vector<int32_t> ids(encoded, encoded + count);
    if (expected.empty())
      expected = ids;
    else
      EXPECT_EQ(ids, expected);
    if (json == derived) {
      for (int32_t frame = 1; frame <= 4; ++frame) {
        const int32_t decode_ids[]{frame, 5, 6};
        char bytes[256];
        iree_host_size_t size = 0;
        ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_decode(
            raw, iree_tokenizer_make_token_id_list(decode_ids, 3),
            IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS,
            iree_make_mutable_string_view(bytes, sizeof(bytes)),
            iree_allocator_system(), &size)));
        EXPECT_EQ(std::string(bytes, size), pieces[frame]);
      }
    }
  }
}

TEST(TokenConventions, FlintUsesActualIdsAndDoesNotStopAtDeveloperOrThinking) {
  for (const auto &pre : {"flint", "qwen2"}) {
    Fixture f({"a", "<|developer|>", "<|observation|>", "<think>", "<|user|>",
               "<|end_of_text|>"},
              pre, {}, 5);
    TokenConventions c;
    ASSERT_TRUE(f.Resolve(&c)) << f.error;
    EXPECT_TRUE(Has(c.stops, 5));
    EXPECT_EQ(Has(c.stops, 2), pre == std::string("flint"));
    EXPECT_EQ(Has(c.stops, 4), pre == std::string("flint"));
    EXPECT_FALSE(Has(c.stops, 1));
    EXPECT_FALSE(Has(c.stops, 3));
  }
}
TEST(TokenConventions, AllKnownEndSpellingsAreExactMatches) {
  const std::vector<std::string> names = {"<|eot_id|>",
                                          "<|eot|>",
                                          "<|im_end|>",
                                          "<|end|>",
                                          "<|return|>",
                                          "<|call|>",
                                          "<|flush|>",
                                          "<|calls|>",
                                          "<end_of_turn>",
                                          "<|endoftext|>",
                                          "</s>",
                                          "<|eom_id|>",
                                          "<EOT>",
                                          "_<EOT>",
                                          "[EOT]",
                                          "[EOS]",
                                          "<|end_of_text|>",
                                          "<end_of_utterance>",
                                          "<eos>",
                                          "<turn|>",
                                          "<|tool_response>",
                                          u8"<｜end▁of▁sentence｜>",
                                          "[e~[",
                                          "<|ifm|im_end|>"};
  for (const auto &name : names) {
    Fixture f({"a", name, "prefix" + name});
    TokenConventions c;
    ASSERT_TRUE(f.Resolve(&c)) << name << f.error;
    EXPECT_TRUE(Has(c.stops, 1)) << name;
    EXPECT_FALSE(Has(c.stops, 2)) << name;
  }
}
TEST(TokenConventions, FillInMiddleRolesAreNotAllStops) {
  for (const auto &name :
       {"<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>", u8"<｜fim▁begin｜>",
        "<PRE>", u8"▁<PRE>", "<|code_prefix|>", "<|prefix|>",
        "<|plamo:fim_prefix|>"}) {
    Fixture f({"a", name});
    TokenConventions c;
    ASSERT_TRUE(f.Resolve(&c)) << f.error;
    EXPECT_EQ(c.roles.at("tokenizer.ggml.fim_pre_token_id").id, 1);
    EXPECT_FALSE(Has(c.stops, 1));
  }
  Fixture f({"a", "<|fim_suffix|>", "<|fim_middle|>", "<|fim_pad|>",
             "<|fim_repo|>", "<|file_sep|>"});
  TokenConventions c;
  ASSERT_TRUE(f.Resolve(&c)) << f.error;
  EXPECT_FALSE(Has(c.stops, 1));
  EXPECT_FALSE(Has(c.stops, 2));
  for (int id : {3, 4, 5})
    EXPECT_TRUE(Has(c.stops, id));
}
TEST(TokenConventions, RemainingFimAliasesResolveRolesAndStopSemantics) {
  const std::vector<std::pair<std::string, std::vector<std::string>>> groups = {
      {"fim_suf",
       {"<|fim_suffix|>", "<fim-suffix>", "<fim_suffix>", u8"<｜fim▁hole｜>",
        "<SUF>", u8"▁<SUF>", "<|code_suffix|>", "<|suffix|>",
        "<|plamo:fim_suffix|>"}},
      {"fim_mid",
       {"<|fim_middle|>", "<fim-middle>", "<fim_middle>", u8"<｜fim▁end｜>",
        "<MID>", u8"▁<MID>", "<|code_middle|>", "<|middle|>",
        "<|plamo:fim_middle|>"}},
      {"fim_pad", {"<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"}},
      {"fim_rep",
       {"<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>"}},
      {"fim_sep", {"<|file_sep|>", "<|plamo:file_separator|>"}},
  };
  for (const auto &[role, aliases] : groups)
    for (const auto &alias : aliases) {
      Fixture f({"ordinary", alias});
      TokenConventions c;
      ASSERT_TRUE(f.Resolve(&c)) << alias << f.error;
      EXPECT_EQ(c.roles.at("tokenizer.ggml." + role + "_token_id").id, 1);
      EXPECT_EQ(Has(c.stops, 1),
                role == "fim_pad" || role == "fim_rep" || role == "fim_sep");
    }
}
TEST(TokenConventions, ClassificationVisitorRestoresPositionOnCallbackFailure) {
  Fixture f({"a", "unused"}, "", {1, 3});
  ASSERT_TRUE(f.text.token_types);
  ASSERT_EQ(fseek(f.file.get(), 1, SEEK_SET), 0);
  const auto before = ftell(f.file.get());
  size_t seen = 0;
  EXPECT_TRUE(model::VisitGgufInt32Array(
      f.file.get(), *f.text.token_types,
      [&](uint64_t id, int32_t value, std::string *) {
        EXPECT_EQ(value, id ? 3 : 1);
        ++seen;
        return true;
      },
      &f.error));
  EXPECT_EQ(seen, 2u);
  EXPECT_EQ(ftell(f.file.get()), before);
  EXPECT_FALSE(model::VisitGgufInt32Array(
      f.file.get(), *f.text.token_types,
      [](uint64_t, int32_t, std::string *e) {
        *e = "visitor-error";
        return false;
      },
      &f.error));
  EXPECT_EQ(ftell(f.file.get()), before);
  EXPECT_NE(f.error.find("visitor-error"), std::string::npos);
}
TEST(TokenConventions, ClassificationUnsignedArrayIsNotSilentlyAccepted) {
  Fixture f({"a", "unused"}, "", {1, 3});
  ASSERT_TRUE(f.text.token_types);
  auto position = f.text.token_types->begin() - 12;
  ASSERT_EQ(fseek(f.file.get(), position, SEEK_SET), 0);
  const unsigned char unsigned_type[4] = {4, 0, 0, 0};
  ASSERT_EQ(fwrite(unsigned_type, 1, 4, f.file.get()), 4u);
  fflush(f.file.get());
  rewind(f.file.get());
  model::GgufCatalog catalog;
  model::TextMetadata text;
  ASSERT_TRUE(model::ReadGgufCatalog(f.file.get(), &catalog, &f.error))
      << f.error;
  ASSERT_TRUE(model::ReadTextMetadata(f.file.get(), catalog, &text, &f.error))
      << f.error;
  ASSERT_FALSE(text.token_type_issues.empty());
  TokenConventions c;
  EXPECT_FALSE(ResolveTokenConventions(f.file.get(), text, &c, &f.error));
}
TEST(TokenConventions, AmbiguousMissingRolesFailWithoutChangingOutput) {
  Fixture f({"a", "<PRE>", "<|fim_prefix|>"});
  TokenConventions c;
  c.rules = {"prior"};
  EXPECT_FALSE(f.Resolve(&c));
  EXPECT_NE(f.error.find("ambiguous"), std::string::npos);
  EXPECT_EQ(c.rules, std::vector<std::string>{"prior"});
}
TEST(TokenConventions, UnusedRequiresActualSourceClassification) {
  Fixture f({"unused-text", "unused-control", "reserved", "[UNK]"}, "",
            {1, 3, 5, 2});
  TokenConventions c;
  ASSERT_TRUE(f.Resolve(&c)) << f.error;
  EXPECT_EQ(Repair(c, 0), nullptr);
  ASSERT_NE(Repair(c, 1), nullptr);
  EXPECT_TRUE(Repair(c, 1)->unused);
  ASSERT_NE(Repair(c, 2), nullptr);
  EXPECT_TRUE(Repair(c, 2)->unused);
  EXPECT_FALSE(Has(c.stops, 1));
  Fixture absent({"unused-control"});
  ASSERT_TRUE(absent.Resolve(&c));
  EXPECT_TRUE(c.repairs.empty());
}
TEST(TokenConventions, ClassificationErrorsAreBoundedAndTransactional) {
  for (auto types : {std::vector<int32_t>{1}, std::vector<int32_t>{1, 3, 4},
                     std::vector<int32_t>{1, 99}}) {
    Fixture f({"a", "unused"}, "", types);
    TokenConventions c;
    c.rules = {"prior"};
    auto saved = ftell(f.file.get());
    EXPECT_FALSE(f.Resolve(&c));
    EXPECT_EQ(ftell(f.file.get()), saved);
    EXPECT_EQ(c.rules, std::vector<std::string>{"prior"});
  }
}
TEST(TokenConventions, NegativeRulesRunAfterDeclaredStops) {
  for (const auto &third : {"<|return|>", "<|flush|>"}) {
    Fixture f({"a", "<|end|>", "<|call|>", third}, "", {}, 1);
    TokenConventions c;
    ASSERT_TRUE(f.Resolve(&c)) << f.error;
    EXPECT_FALSE(Has(c.stops, 1));
    EXPECT_TRUE(Has(c.removed_stops, 1));
    ASSERT_NE(Repair(c, 1), nullptr);
    EXPECT_FALSE(Repair(c, 1)->special);
  }
  Fixture ordinary({"a", "<|end|>"}, "", {}, 1);
  TokenConventions c;
  ASSERT_TRUE(ordinary.Resolve(&c));
  EXPECT_TRUE(Has(c.stops, 1));
}
TEST(TokenConventions, OrdinarySentenceAndVisibleProtocolMarkers) {
  for (const auto &marker :
       {"<|tool_response>", "<|plamo:eos|>", "<rfl:parameter name=\""}) {
    Fixture f({"a", "</s>", marker}, "", {},
              std::string(marker) == "<|plamo:eos|>" ? 2 : 1);
    TokenConventions c;
    ASSERT_TRUE(f.Resolve(&c)) << f.error;
    EXPECT_FALSE(Has(c.stops, 1));
    ASSERT_NE(Repair(c, 1), nullptr);
    EXPECT_FALSE(Repair(c, 1)->special);
  }
  Fixture ordinary_plamo({"a", "</s>", "<|plamo:eos|>"}, "", {}, 1);
  TokenConventions ordinary;
  ASSERT_TRUE(ordinary_plamo.Resolve(&ordinary));
  EXPECT_TRUE(Has(ordinary.stops, 1));
  for (const auto &marker :
       {"<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"}) {
    Fixture f({"a", marker});
    TokenConventions c;
    ASSERT_TRUE(f.Resolve(&c));
    ASSERT_NE(Repair(c, 1), nullptr);
    EXPECT_FALSE(Repair(c, 1)->special);
    EXPECT_FALSE(Has(c.stops, 1));
  }
}
const char json[] =
    R"({"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"<|message|>":1,"<|user|>":2,"unused-control":3},"merges":[]},"added_tokens":[{"id":1,"content":"<|message|>","special":true,"normalized":false,"lstrip":false,"rstrip":false,"single_word":false}]})";
TEST(TokenMaterialization,
     SerializedOrdinaryJsonControlsActualEncodingAndDecode) {
  Fixture f({"a", "<|message|>", "<|user|>", "unused-control"}, "flint",
            {1, 3, 3, 3});
  TokenConventions c;
  ASSERT_TRUE(f.Resolve(&c)) << f.error;
  std::string out;
  ASSERT_TRUE(MaterializeTokenizer(json, c, &out, &f.error)) << f.error;
  ASSERT_FALSE(out.empty());
  std::string twice;
  ASSERT_TRUE(MaterializeTokenizer(out, c, &twice, &f.error)) << f.error;
  EXPECT_TRUE(twice.empty());
  iree_tokenizer_t *raw = nullptr;
  auto status = iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(out.c_str()), iree_allocator_system(), &raw);
  ASSERT_TRUE(iree_status_is_ok(status));
  std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> tok(
      raw, iree_tokenizer_free);
  int32_t encoded[4] = {};
  iree_host_size_t count = 0;
  status = iree_tokenizer_encode(
      raw, IREE_SV("<|message|>"), 0,
      iree_tokenizer_make_token_output(encoded, nullptr, nullptr, 4),
      iree_allocator_system(), &count);
  ASSERT_TRUE(iree_status_is_ok(status));
  ASSERT_EQ(count, 1u);
  EXPECT_EQ(encoded[0], 1);
  int32_t ids[] = {1, 2, 3, 0};
  char bytes[128] = {};
  iree_host_size_t size = 0;
  status =
      iree_tokenizer_decode(raw, iree_tokenizer_make_token_id_list(ids, 4),
                            IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS,
                            iree_make_mutable_string_view(bytes, sizeof(bytes)),
                            iree_allocator_system(), &size);
  ASSERT_TRUE(iree_status_is_ok(status));
  EXPECT_EQ(std::string(bytes, size), "<|message|> a");
}
TEST(TokenMaterialization, XmlAttributeFramingSurvivesSkipSpecialDecode) {
  const std::vector<std::string> pieces = {"a",           "</s>",   "<function",
                                           "</function>", "<param", "</param>"};
  Fixture f(pieces, "", {1, 3, 3, 3, 3, 3}, 1);
  TokenConventions conventions;
  ASSERT_TRUE(f.Resolve(&conventions)) << f.error;
  ASSERT_TRUE(Has(conventions.stops, 1));
  for (int id = 2; id != 6; ++id) {
    ASSERT_NE(Repair(conventions, id), nullptr);
    EXPECT_FALSE(Repair(conventions, id)->special);
    EXPECT_FALSE(Has(conventions.stops, id));
  }
  std::string original = R"({"version":"1.0","model":{"type":"BPE","vocab":{)";
  for (size_t id = 0; id < pieces.size(); ++id) {
    if (id)
      original += ',';
    original += '"' + pieces[id] + "\":" + std::to_string(id);
  }
  original += R"(},"merges":[]},"added_tokens":[)";
  for (size_t id = 1; id < pieces.size(); ++id) {
    if (id != 1)
      original += ',';
    original +=
        "{\"id\":" + std::to_string(id) + ",\"content\":\"" + pieces[id] +
        "\",\"special\":true,\"normalized\":false,\"lstrip\":false,\"rstrip\":false,\"single_word\":false}";
  }
  original += "]}";
  std::string derived;
  ASSERT_TRUE(MaterializeTokenizer(original, conventions, &derived, &f.error))
      << f.error;
  ASSERT_FALSE(derived.empty());
  iree_tokenizer_t *raw = nullptr;
  auto status = iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(derived.c_str()), iree_allocator_system(), &raw);
  ASSERT_TRUE(iree_status_is_ok(status));
  std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> tokenizer(
      raw, iree_tokenizer_free);
  for (int32_t id = 1; id != 6; ++id) {
    char buffer[128] = {};
    iree_host_size_t length = 0;
    status = iree_tokenizer_decode(
        raw, iree_tokenizer_make_token_id_list(&id, 1),
        IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS,
        iree_make_mutable_string_view(buffer, sizeof(buffer)),
        iree_allocator_system(), &length);
    ASSERT_TRUE(iree_status_is_ok(status));
    EXPECT_EQ(std::string(buffer, length), id == 1 ? "" : pieces[id]);
  }
}
TEST(TokenMaterialization, IdentityNormalizationPreservesAddedTokenMatching) {
  for (const std::string root :
       {"", "\"normalizer\":null,",
        R"("normalizer":{"type":"Sequence","normalizers":[ ]},)"}) {
    SCOPED_TRACE(root);
    Fixture f({"a", "<|message|>", "<|user|>", "unused-control"}, "flint",
              {1, 3, 3, 3});
    TokenConventions c;
    ASSERT_TRUE(f.Resolve(&c)) << f.error;
    ASSERT_NE(Repair(c, 1), nullptr);
    c.repairs = {*Repair(c, 1)};
    std::string original = json;
    original.insert(1, root);
    const auto normalized = original.find("\"normalized\":false");
    ASSERT_NE(normalized, std::string::npos);
    original.replace(normalized, std::string("\"normalized\":false").size(),
                     "\"normalized\":true");
    std::string derived;
    ASSERT_TRUE(MaterializeTokenizer(original, c, &derived, &f.error))
        << f.error;
    std::string expected = original;
    expected.replace(expected.find("\"special\":true"),
                     std::string("\"special\":true").size(),
                     "\"special\":false");
    EXPECT_EQ(derived, expected);
    std::vector<int32_t> baseline;
    for (const auto &source : {original, derived}) {
      iree_tokenizer_t *raw = nullptr;
      auto status = iree_tokenizer_from_huggingface_json(
          iree_make_cstring_view(source.c_str()), iree_allocator_system(),
          &raw);
      ASSERT_TRUE(iree_status_is_ok(status));
      std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> tok(
          raw, iree_tokenizer_free);
      int32_t encoded[32] = {};
      iree_host_size_t count = 0;
      status = iree_tokenizer_encode(
          raw, IREE_SV("a<|message|>a<|message|>"), 0,
          iree_tokenizer_make_token_output(encoded, nullptr, nullptr, 32),
          iree_allocator_system(), &count);
      ASSERT_TRUE(iree_status_is_ok(status));
      std::vector<int32_t> ids(encoded, encoded + count);
      EXPECT_EQ(ids, (std::vector<int32_t>{0, 1, 0, 1}));
      if (baseline.empty())
        baseline = ids;
      else
        EXPECT_EQ(ids, baseline);
    }
    std::string twice = "prior";
    ASSERT_TRUE(MaterializeTokenizer(derived, c, &twice, &f.error)) << f.error;
    EXPECT_TRUE(twice.empty());
  }
}
TEST(TokenMaterialization, CompatibilityDecompositionThenComposition) {
  const std::string original =
      R"({"normalizer":{"type":"NFKC"},"model":{"type":"BPE","vocab":{"Å":0,"f":1,"i":2},"merges":[]}})";
  std::string derived, error;
  ASSERT_TRUE(MaterializeTokenizer(original, {}, &derived, &error)) << error;
  ASSERT_FALSE(derived.empty());
  std::string repeated = "prior";
  ASSERT_TRUE(MaterializeTokenizer(derived, {}, &repeated, &error)) << error;
  EXPECT_TRUE(repeated.empty());
  iree_tokenizer_t *raw = nullptr;
  ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(derived.c_str()), iree_allocator_system(), &raw)));
  std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> tokenizer(
      raw, iree_tokenizer_free);
  for (const char *value : {u8"Ａ\u030Aﬁ", u8"Åfi"}) {
    int32_t ids[16] = {};
    iree_host_size_t count = 0;
    ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_encode(
        raw, iree_make_cstring_view(value), 0,
        iree_tokenizer_make_token_output(ids, nullptr, nullptr, 16),
        iree_allocator_system(), &count)));
    EXPECT_EQ(std::vector<int32_t>(ids, ids + count),
              (std::vector<int32_t>{0, 1, 2}));
  }
}

TEST(TokenMaterialization, NormalizedAddedTokensStillRejectRealNormalizers) {
  for (const std::string normalizer :
       {R"({"type":"Lowercase"})",
        R"({"type":"Sequence","normalizers":[{"type":"Lowercase"}]})"}) {
    SCOPED_TRACE(normalizer);
    Fixture f({"a", "<|message|>", "<|user|>", "unused-control"}, "flint",
              {1, 3, 3, 3});
    TokenConventions c;
    ASSERT_TRUE(f.Resolve(&c)) << f.error;
    std::string original = json;
    original.insert(1, "\"normalizer\":" + normalizer + ",");
    const auto at = original.find("\"normalized\":false");
    original.replace(at, std::string("\"normalized\":false").size(),
                     "\"normalized\":true");
    std::string out = "prior";
    EXPECT_FALSE(MaterializeTokenizer(original, c, &out, &f.error));
    EXPECT_EQ(out, "prior");
    EXPECT_NE(f.error.find("exact unnormalized"), std::string::npos);
  }
}
TEST(TokenMaterialization, IdentityNormalizationDoesNotPermitBoundaryFlags) {
  for (const std::string flag : {"lstrip", "rstrip", "single_word"}) {
    SCOPED_TRACE(flag);
    Fixture f({"a", "<|message|>", "<|user|>", "unused-control"}, "flint",
              {1, 3, 3, 3});
    TokenConventions c;
    ASSERT_TRUE(f.Resolve(&c)) << f.error;
    std::string original = json;
    original.insert(1, "\"normalizer\":null,");
    const std::string field = "\"" + flag + "\":";
    original.replace(original.find(field + "false"), field.size() + 5,
                     field + "true");
    std::string out = "prior";
    EXPECT_FALSE(MaterializeTokenizer(original, c, &out, &f.error));
    EXPECT_EQ(out, "prior");
  }
}
TEST(TokenMaterialization, AbsentUnusedModelPaddingDoesNotInventVocabulary) {
  Fixture f({"a", "<|message|>", "<|user|>", "unused-control", "unused-tail"},
            "flint", {1, 3, 3, 3, 5});
  TokenConventions c;
  ASSERT_TRUE(f.Resolve(&c)) << f.error;
  std::string out;
  ASSERT_TRUE(MaterializeTokenizer(json, c, &out, &f.error)) << f.error;
  EXPECT_EQ(out.find("unused-tail"), std::string::npos);
  ASSERT_NE(Repair(c, 4), nullptr);
  EXPECT_TRUE(Repair(c, 4)->unused);
  auto bad = c;
  bad.repairs.back().token = {0, "unused-tail"};
  std::string prior = "prior";
  EXPECT_FALSE(MaterializeTokenizer(json, bad, &prior, &f.error));
  EXPECT_EQ(prior, "prior");
}
TEST(TokenMaterialization, IdentityAndMatchingMismatchLeaveOutputAlone) {
  Fixture f({"a", "<|message|>", "<|user|>"}, "flint");
  TokenConventions c;
  ASSERT_TRUE(f.Resolve(&c));
  c.repairs[0].token.id = 77;
  std::string out = "prior";
  EXPECT_FALSE(MaterializeTokenizer(json, c, &out, &f.error));
  EXPECT_EQ(out, "prior");
}
TEST(TokenConventions, CanonicalSourceExclusionKeepsRawIdentityAndReplacement) {
  Fixture f({"a", "<|end|>", "<|call|>", "<|return|>"}, "", {}, 1);
  std::optional<PublicationTokenFacts> publication;
  ASSERT_TRUE(DerivePublicationTokenFacts(f.file.get(), "mistral3", f.text,
                                          &publication, &f.error))
      << f.error;
  ASSERT_TRUE(publication);
  ASSERT_EQ(publication->raw_stops.size(), 1u);
  EXPECT_EQ(publication->raw_stops.front().id, 1);
  EXPECT_EQ(publication->raw_stops.front().piece, "<|end|>");
  EXPECT_EQ(publication->terminal_index, 0u);
  ASSERT_EQ(publication->effective_stops.size(), 2u);
  EXPECT_EQ(publication->effective_stops[0].id, 2);
  EXPECT_EQ(publication->effective_stops[1].id, 3);
  ASSERT_TRUE(publication->canonical_terminal);
  EXPECT_EQ(publication->canonical_terminal->id, 3);
  EXPECT_TRUE(publication->configuration_source.empty());
  EXPECT_NE(publication->effective_source.find(
                "@loomify.publication.stop_count = 2 : index"),
            std::string::npos);
  EXPECT_NE(publication->effective_source.find(
                "@loomify.publication.stop_0 = 2 : i32"),
            std::string::npos);
}
TEST(TokenMaterialization, VisibleSourceClosureDoesNotBecomeRuntimeTerminal) {
  Fixture f({"a", "<|end|>", "<|call|>", "<|return|>", "<|endoftext|>"}, "", {},
            3);
  TokenConventions c;
  ASSERT_TRUE(f.Resolve(&c)) << f.error;
  std::string json =
      R"({"model":{"type":"BPE","vocab":{"a":0,"<|end|>":1,"<|call|>":2,"<|return|>":3,"<|endoftext|>":4},"merges":[]},"added_tokens":[)";
  for (int i = 1; i < 5; ++i) {
    if (i > 1)
      json += ',';
    const std::vector<std::string> pieces = {"a", "<|end|>", "<|call|>",
                                             "<|return|>", "<|endoftext|>"};
    json +=
        "{\"id\":" + std::to_string(i) + ",\"content\":\"" + pieces[i] +
        "\",\"special\":true,\"normalized\":false,\"lstrip\":false,\"rstrip\":false,\"single_word\":false}";
  }
  json += "]}";
  std::string derived;
  ASSERT_TRUE(MaterializeTokenizer(json, c, &derived, &f.error)) << f.error;
  std::optional<PublicationTokenFacts> publication;
  ASSERT_TRUE(DerivePublicationTokenFacts(f.file.get(), "gpt-oss", f.text,
                                          &publication, &f.error))
      << f.error;
  PreparedTokenBindings prepared;
  ASSERT_TRUE(PrepareTokenBindings({}, f.text, derived, &prepared, &f.error,
                                   {{1, "<|end|>"}}))
      << f.error;
  BoundTokenPolicy bound;
  ASSERT_TRUE(FinalizeTokenPolicy(f.file.get(), prepared, f.text, publication,
                                  {"<|end|>"}, {}, &bound, &f.error))
      << f.error;
  EXPECT_EQ(bound.terminal.id, 3);
  EXPECT_FALSE(bound.common_frame_terminal);
  EXPECT_FALSE(Has(publication->effective_stops, 1));
  EXPECT_EQ(publication->raw_stops[publication->terminal_index].id, 3);
  TokenIdentity host_terminal;
  ASSERT_TRUE(ResolveCanonicalTerminal(c.stops, {1, "<|end|>"}, &host_terminal,
                                       &f.error));
  EXPECT_EQ(host_terminal.id, 3);
  PreparedTextControl control;
  ChatTemplateSelection selected;
  selected.source_key = "tokenizer.chat_template";
  selected.source_text =
      "{% for message in messages %}{{ '<|start|>' + message['role'] + '<|message|>' + message['content'] + '<|end|>' }}{% endfor %}{% if add_generation_prompt %}{{ '<|start|>assistant<|message|>' }}{% endif %}";
  ASSERT_TRUE(PrepareGeneratedText(
      selected, f.file.get(), f.text, std::nullopt, json,
      {std::string(std::getenv("TEST_SRCDIR")) + "/_main",
       std::filesystem::temp_directory_path().string(), false},
      &control, &f.error))
      << f.error;
  EXPECT_NE(control.publication_source.find("terminal_id = 3 : i32"),
            std::string::npos);
  EXPECT_NE(
      control.token_conventions_json.find("\"canonical_terminal\":{\"id\":3,"),
      std::string::npos);
}
} // namespace
} // namespace hrx::loomify_gguf
