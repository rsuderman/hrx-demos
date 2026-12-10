// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/token_policy.h"
#include "lib/loomify/token_conventions.h"
#include "lib/loomify/tokenizer_materialization.h"
#include "tools/model/text_metadata.h"
#include "gtest/gtest.h"
#include <cstdlib>
#include <cstddef>
#include <vector>
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "iree/tokenizer/tokenizer.h"
#include "iree/tokenizer/vocab/vocab.h"
#include <fstream>
#include <iterator>
#include <memory>
namespace hrx::loomify_gguf {
namespace {
TEST(TokenPolicyRealAssets,
     IdentityNormalizedConventionRepairsPreserveEncoding) {
  const char *asset = std::getenv("LOOMIFY_TEST_NORMALIZED_GGUF");
  const char *json_path = std::getenv("LOOMIFY_TEST_NORMALIZED_TOKENIZER");
  if (!asset && !json_path)
    GTEST_SKIP()
        << "optional normalized-token GGUF/tokenizer fixture not supplied";
  ASSERT_TRUE(asset && json_path)
      << "explicit immutable GGUF/tokenizer required";
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(asset, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file);
  ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
  model::GgufCatalog catalog;
  model::TextMetadata text;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
  ASSERT_TRUE(model::ReadTextMetadata(file.get(), catalog, &text, &error))
      << error;
  TokenConventions conventions;
  ASSERT_TRUE(ResolveTokenConventions(file.get(), text, &conventions, &error))
      << error;
  std::ifstream stream(json_path, std::ios::binary);
  ASSERT_TRUE(stream);
  const std::string original{std::istreambuf_iterator<char>(stream),
                             std::istreambuf_iterator<char>()};
  ASSERT_FALSE(stream.bad());
  std::string derived;
  ASSERT_TRUE(MaterializeTokenizer(original, conventions, &derived, &error))
      << error;
  const std::string materialized = derived.empty() ? original : derived;
  std::string repeated;
  ASSERT_TRUE(
      MaterializeTokenizer(materialized, conventions, &repeated, &error))
      << error;
  EXPECT_TRUE(repeated.empty());
  iree_tokenizer_t *before = nullptr, *after = nullptr;
  auto status = iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(original.c_str()), iree_allocator_system(),
      &before);
  ASSERT_TRUE(iree_status_is_ok(status));
  std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)>
      before_owner(before, iree_tokenizer_free);
  status = iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(materialized.c_str()), iree_allocator_system(),
      &after);
  ASSERT_TRUE(iree_status_is_ok(status));
  std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> after_owner(
      after, iree_tokenizer_free);
  ASSERT_FALSE(conventions.repairs.empty());
  for (const auto &repair : conventions.repairs) {
    const std::string probe = "Hello " + repair.token.piece + " world";
    SCOPED_TRACE(repair.token.piece);
    std::vector<int32_t> expected;
    for (auto *tokenizer : {before, after}) {
      int32_t ids[1024] = {};
      iree_host_size_t count = 0;
      status = iree_tokenizer_encode(
          tokenizer, iree_make_cstring_view(probe.c_str()), 0,
          iree_tokenizer_make_token_output(ids, nullptr, nullptr, 1024),
          iree_allocator_system(), &count);
      ASSERT_TRUE(iree_status_is_ok(status));
      std::vector<int32_t> actual(ids, ids + count);
      ASSERT_FALSE(actual.empty());
      if (expected.empty())
        expected = actual;
      else
        EXPECT_EQ(actual, expected);
    }
  }
}
TEST(TokenPolicyRealAssets, BindsActualLlamaAndQwenTokenizers) {
  for (bool llama : {true, false}) {
    const char *asset =
        std::getenv(llama ? "LOOMIFY_TEST_GGUF" : "LOOMIFY_TEST_QWEN_GGUF");
    const char *json_path = std::getenv(llama ? "LOOMIFY_TEST_LLAMA_TOKENIZER"
                                              : "LOOMIFY_TEST_QWEN_TOKENIZER");
    ASSERT_TRUE(asset && json_path)
        << "explicit immutable GGUF/tokenizer paths required";
    std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(asset, "rb"),
                                                       std::fclose);
    ASSERT_TRUE(file);
    ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
    model::GgufCatalog catalog;
    model::TextMetadata text;
    std::string error;
    ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
    ASSERT_TRUE(model::ReadTextMetadata(file.get(), catalog, &text, &error))
        << error;
    std::ifstream stream(json_path, std::ios::binary);
    ASSERT_TRUE(stream);
    std::string json{std::istreambuf_iterator<char>(stream),
                     std::istreambuf_iterator<char>()};
    ASSERT_FALSE(stream.bad());
    ASSERT_FALSE(json.empty());
    const std::string family = llama ? "llama" : "qwen35";
    std::optional<PublicationTokenFacts> publication;
    ASSERT_TRUE(DerivePublicationTokenFacts(file.get(), family, text,
                                            &publication, &error))
        << error;
    EXPECT_EQ(publication.has_value(), llama);
    BoundTokenPolicy bound;
    const std::vector<std::string> markers =
        llama ? std::vector<std::string>{"<|begin_of_text|>",
                                         "<|start_header_id|>",
                                         "<|end_header_id|>", "<|eot_id|>"}
              : std::vector<std::string>{"<|im_start|>", "<|im_end|>"};
    TokenConventions bound_conventions;
    ASSERT_TRUE(
        ResolveTokenConventions(file.get(), text, &bound_conventions, &error))
        << error;
    std::string bound_derived;
    ASSERT_TRUE(
        MaterializeTokenizer(json, bound_conventions, &bound_derived, &error))
        << error;
    if (!bound_derived.empty())
      json = std::move(bound_derived);
    PreparedTokenBindings prepared;
    ASSERT_TRUE(PrepareTokenBindings(llama
                                         ? std::vector<std::string>{"bos_token"}
                                         : std::vector<std::string>{},
                                     text, json, &prepared, &error))
        << error;
    EXPECT_EQ(prepared.facts().tokenizer_model, "gpt2");
    EXPECT_EQ(prepared.facts().pre_tokenizer, llama ? "llama-bpe" : "qwen35");
    ASSERT_TRUE(FinalizeTokenPolicy(file.get(), prepared, text, publication,
                                    {llama ? "<|eot_id|>" : "<|im_end|>\n"},
                                    markers, &bound, &error))
        << error;
    EXPECT_EQ(prepared.globals().count("bos_token"), llama ? 1u : 0u);
    EXPECT_EQ(bound.terminal.piece, llama ? "<|eot_id|>" : "<|im_end|>");
    EXPECT_EQ(bound.encode_flags, 0u);
    if (llama) {
      EXPECT_EQ(bound.terminal.id, 128009);
      EXPECT_EQ(publication->raw_stops[0].id, 128001);
      EXPECT_EQ(publication->raw_stops[1].id, 128008);
    } else {
      EXPECT_EQ(bound.terminal.id, 248046);
      EXPECT_EQ(bound.roles.at("tokenizer.ggml.padding_token_id").id, 248055);
    }
  }
}
TEST(TokenPolicyRealAssets, BindsActualGemmaSourceStopsAndNativeTokenizer) {
  const char *asset = std::getenv("LOOMIFY_TEST_GEMMA_GGUF");
  const char *json_path = std::getenv("LOOMIFY_TEST_GEMMA_TOKENIZER");
  ASSERT_TRUE(asset && json_path)
      << "explicit immutable Gemma GGUF/tokenizer required";
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(asset, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file);
  ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
  model::GgufCatalog catalog;
  model::TextMetadata text;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
  ASSERT_TRUE(model::ReadTextMetadata(file.get(), catalog, &text, &error))
      << error;
  std::ifstream stream(json_path, std::ios::binary);
  ASSERT_TRUE(stream);
  std::string json{std::istreambuf_iterator<char>(stream),
                   std::istreambuf_iterator<char>()};
  ASSERT_FALSE(stream.bad());
  ASSERT_FALSE(json.empty());
  std::optional<PublicationTokenFacts> publication;
  ASSERT_TRUE(DerivePublicationTokenFacts(file.get(), "gemma3", text,
                                          &publication, &error))
      << error;
  ASSERT_TRUE(publication);
  ASSERT_EQ(publication->raw_stops.size(), 2u);
  EXPECT_EQ(publication->raw_stops[0].id, 1);
  EXPECT_EQ(publication->raw_stops[0].piece, "<eos>");
  EXPECT_EQ(publication->raw_stops[1].id, 106);
  EXPECT_EQ(publication->raw_stops[1].piece, "<end_of_turn>");
  EXPECT_EQ(publication->terminal_index, 1u);
  BoundTokenPolicy bound;
  TokenConventions bound_conventions;
  ASSERT_TRUE(
      ResolveTokenConventions(file.get(), text, &bound_conventions, &error))
      << error;
  std::string bound_derived;
  ASSERT_TRUE(
      MaterializeTokenizer(json, bound_conventions, &bound_derived, &error))
      << error;
  if (!bound_derived.empty())
    json = std::move(bound_derived);
  PreparedTokenBindings prepared;
  ASSERT_TRUE(
      PrepareTokenBindings({"bos_token"}, text, json, &prepared, &error))
      << error;
  EXPECT_EQ(prepared.facts().tokenizer_model, "llama");
  EXPECT_EQ(prepared.facts().pre_tokenizer, "default");
  ASSERT_TRUE(FinalizeTokenPolicy(
      file.get(), prepared, text, publication, {"<end_of_turn>\n"},
      {"<start_of_turn>", "<end_of_turn>"}, &bound, &error))
      << error;
  EXPECT_EQ(bound.terminal.id, 106);
  EXPECT_EQ(prepared.globals().at("bos_token"), "<bos>");
  EXPECT_EQ(bound.terminal.id, 106);
  EXPECT_EQ(bound.encode_flags, 0u);
  EXPECT_EQ(bound.roles.at("tokenizer.ggml.bos_token_id").id, 2);
  EXPECT_EQ(bound.roles.at("tokenizer.ggml.padding_token_id").id, 0);
  EXPECT_EQ(bound.roles.at("tokenizer.ggml.unknown_token_id").id, 3);
  EXPECT_EQ(bound.text_source.find("@loomify.tokens.bos_marker"),
            std::string::npos);
  // JSON contains added media ID262144 outside model vocabulary: it is not a
  // consumed ordinary-text marker or raw-stop identity and must not block
  // binding.
}
TEST(TokenPolicyRealAssets, BindsActualQwenSourceStopsWithoutBosInsertion) {
  for (bool qwen2 : {false, true}) {
    const char *asset = std::getenv(qwen2 ? "LOOMIFY_TEST_QWEN2_GGUF"
                                          : "LOOMIFY_TEST_QWEN3_GGUF");
    const char *json_path = std::getenv(qwen2 ? "LOOMIFY_TEST_QWEN2_TOKENIZER"
                                              : "LOOMIFY_TEST_QWEN3_TOKENIZER");
    ASSERT_TRUE(asset && json_path)
        << "explicit immutable Qwen3 GGUF/tokenizer required";
    std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(asset, "rb"),
                                                       std::fclose);
    ASSERT_TRUE(file);
    ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
    model::GgufCatalog catalog;
    model::TextMetadata text;
    std::string error;
    ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
    ASSERT_TRUE(model::ReadTextMetadata(file.get(), catalog, &text, &error))
        << error;
    std::ifstream stream(json_path, std::ios::binary);
    ASSERT_TRUE(stream);
    std::string json{std::istreambuf_iterator<char>(stream),
                     std::istreambuf_iterator<char>()};
    std::optional<PublicationTokenFacts> publication;
    ASSERT_TRUE(DerivePublicationTokenFacts(
        file.get(), qwen2 ? "qwen2" : "qwen3", text, &publication, &error))
        << error;
    ASSERT_TRUE(publication);
    ASSERT_EQ(publication->raw_stops.size(), 2u);
    EXPECT_EQ(publication->raw_stops[0].id, 151643);
    EXPECT_EQ(publication->raw_stops[1].id, 151645);
    EXPECT_EQ(publication->terminal_index, 1u);
    BoundTokenPolicy bound;
    TokenConventions conventions;
    ASSERT_TRUE(ResolveTokenConventions(file.get(), text, &conventions, &error))
        << error;
    std::string derived;
    ASSERT_TRUE(MaterializeTokenizer(json, conventions, &derived, &error))
        << error;
    if (!derived.empty())
      json = std::move(derived);
    TokenConventions bound_conventions;
    ASSERT_TRUE(
        ResolveTokenConventions(file.get(), text, &bound_conventions, &error))
        << error;
    std::string bound_derived;
    ASSERT_TRUE(
        MaterializeTokenizer(json, bound_conventions, &bound_derived, &error))
        << error;
    if (!bound_derived.empty())
      json = std::move(bound_derived);
    PreparedTokenBindings prepared;
    ASSERT_TRUE(PrepareTokenBindings({}, text, json, &prepared, &error))
        << error;
    EXPECT_EQ(prepared.facts().tokenizer_model, "gpt2");
    EXPECT_EQ(prepared.facts().pre_tokenizer, "qwen2");
    ASSERT_TRUE(FinalizeTokenPolicy(
        file.get(), prepared, text, publication, {"<|im_end|>\n"},
        {"<|im_start|>", "<|im_end|>"}, &bound, &error))
        << error;
    EXPECT_EQ(bound.terminal.id, 151645);
    EXPECT_TRUE(prepared.globals().empty());
    EXPECT_EQ(bound.terminal.id, 151645);
    EXPECT_EQ(bound.encode_flags, 0u);
    if (qwen2)
      EXPECT_EQ(bound.roles.at("tokenizer.ggml.bos_token_id").id, 151643);
    else
      EXPECT_EQ(bound.roles.count("tokenizer.ggml.bos_token_id"), 0u);
    EXPECT_EQ(bound.roles.at("tokenizer.ggml.padding_token_id").id,
              qwen2 ? 151643 : 151654);
    EXPECT_EQ(bound.text_source.find("@loomify.tokens.bos_marker"),
              std::string::npos);
  }
}
TEST(TokenPolicyRealAssets, QwenOneShotAndIncrementalDecodeKeepActualText) {
  for (bool qwen2 : {false, true}) {
    const char *json_path = std::getenv(qwen2 ? "LOOMIFY_TEST_QWEN2_TOKENIZER"
                                              : "LOOMIFY_TEST_QWEN3_TOKENIZER");
    ASSERT_TRUE(json_path);
    std::ifstream stream(json_path, std::ios::binary);
    ASSERT_TRUE(stream);
    std::string json{std::istreambuf_iterator<char>(stream),
                     std::istreambuf_iterator<char>()};
    iree_tokenizer_t *raw = nullptr;
    auto status = iree_tokenizer_from_huggingface_json(
        iree_make_string_view(json.data(), json.size()),
        iree_allocator_system(), &raw);
    ASSERT_TRUE(iree_status_is_ok(status));
    std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> tokenizer(
        raw, iree_tokenizer_free);
    if (qwen2) {
      const auto *vocab = iree_tokenizer_vocab(tokenizer.get());
      for (const auto &marker : {"<tool_call>", "</tool_call>"}) {
        const auto id =
            iree_tokenizer_vocab_lookup(vocab, iree_make_cstring_view(marker));
        ASSERT_GE(id, 0);
        EXPECT_FALSE(iree_tokenizer_vocab_token_attrs(vocab, id) &
                     IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
      }
    }
    const std::string input =
        u8"<|im_start|><think>\n café 🦙 e\u0301 </think><|im_end|>";
    int32_t ids[128] = {};
    iree_host_size_t count = 0;
    status = iree_tokenizer_encode(
        tokenizer.get(), iree_make_string_view(input.data(), input.size()),
        IREE_TOKENIZER_ENCODE_FLAG_NONE,
        iree_tokenizer_make_token_output(ids, nullptr, nullptr, 128),
        iree_allocator_system(), &count);
    ASSERT_TRUE(iree_status_is_ok(status));
    ASSERT_GT(count, 0u);
    for (bool skip : {false, true}) {
      const auto flags = skip ? IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS
                              : IREE_TOKENIZER_DECODE_FLAG_NONE;
      char buffer[256];
      iree_host_size_t length = 0;
      status = iree_tokenizer_decode(
          tokenizer.get(), iree_tokenizer_make_token_id_list(ids, count), flags,
          iree_make_mutable_string_view(buffer, sizeof(buffer)),
          iree_allocator_system(), &length);
      ASSERT_TRUE(iree_status_is_ok(status));
      // Both matching artifacts declare NFC normalization before encoding.
      const std::string expected =
          skip ? u8"<think>\n café 🦙 é </think>"
               : u8"<|im_start|><think>\n café 🦙 é </think><|im_end|>";
      EXPECT_EQ(std::string(buffer, length), expected);
      iree_host_size_t state_size = 0;
      status = iree_tokenizer_decode_state_calculate_size(tokenizer.get(),
                                                          &state_size);
      ASSERT_TRUE(iree_status_is_ok(status));
      std::vector<std::max_align_t> storage(
          (state_size + sizeof(std::max_align_t) - 1) /
          sizeof(std::max_align_t));
      iree_tokenizer_decode_state_t *state = nullptr;
      status = iree_tokenizer_decode_state_initialize(
          tokenizer.get(), flags,
          iree_make_byte_span(storage.data(),
                              storage.size() * sizeof(std::max_align_t)),
          &state);
      ASSERT_TRUE(iree_status_is_ok(status));
      struct Cleanup {
        iree_tokenizer_decode_state_t *state;
        ~Cleanup() { iree_tokenizer_decode_state_deinitialize(state); }
      } cleanup{state};
      std::string incremental;
      for (iree_host_size_t i = 0; i < count;) {
        iree_host_size_t consumed = 0, written = 0;
        status = iree_tokenizer_decode_state_feed(
            state, iree_tokenizer_make_token_id_list(ids + i, 1),
            iree_make_mutable_string_view(buffer, sizeof(buffer)), &consumed,
            &written);
        ASSERT_TRUE(iree_status_is_ok(status));
        ASSERT_GT(consumed + written, 0u);
        incremental.append(buffer, written);
        i += consumed;
      }
      length = 0;
      status = iree_tokenizer_decode_state_finalize(
          state, iree_make_mutable_string_view(buffer, sizeof(buffer)),
          &length);
      ASSERT_TRUE(iree_status_is_ok(status));
      incremental.append(buffer, length);
      EXPECT_EQ(incremental, expected);
    }
  }
}
TEST(TokenPolicyRealAssets, Qwen2TokenizerTailBoundarySkipsUnmappedModelRows) {
  const char *json_path = std::getenv("LOOMIFY_TEST_QWEN2_TOKENIZER");
  ASSERT_TRUE(json_path);
  std::ifstream stream(json_path, std::ios::binary);
  ASSERT_TRUE(stream);
  std::string json{std::istreambuf_iterator<char>(stream),
                   std::istreambuf_iterator<char>()};
  iree_tokenizer_t *raw = nullptr;
  auto status = iree_tokenizer_from_huggingface_json(
      iree_make_string_view(json.data(), json.size()), iree_allocator_system(),
      &raw);
  ASSERT_TRUE(iree_status_is_ok(status));
  std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> tokenizer(
      raw, iree_tokenizer_free);
  const auto *vocab = iree_tokenizer_vocab(tokenizer.get());
  ASSERT_EQ(iree_tokenizer_vocab_capacity(vocab), 151665u);
  const auto last_piece = iree_tokenizer_vocab_token_text(vocab, 151664);
  EXPECT_EQ(std::string(last_piece.data, last_piece.size), "<|file_sep|>");
  EXPECT_EQ(iree_tokenizer_vocab_token_text(vocab, 151665).size, 0u);
  EXPECT_EQ(iree_tokenizer_vocab_token_text(vocab, 151935).size, 0u);
  struct Case {
    std::vector<int32_t> ids;
    std::string expected;
  };
  // The pinned native decoder intentionally skips out-of-range IDs, rather
  // than rejecting or inventing text. These padded GGUF output rows exist in
  // the model's 151936-entry vocabulary but are absent from its matching
  // tokenizer.
  const Case cases[] = {
      {{151664}, "<|file_sep|>"},
      {{151665}, ""},
      {{151935}, ""},
      {{151664, 151665, 151935, 151664}, "<|file_sep|><|file_sep|>"},
  };
  for (bool skip : {false, true}) {
    const auto flags = skip ? IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS
                            : IREE_TOKENIZER_DECODE_FLAG_NONE;
    for (const auto &test : cases) {
      char buffer[128];
      iree_host_size_t length = 99;
      status = iree_tokenizer_decode(
          tokenizer.get(),
          iree_tokenizer_make_token_id_list(test.ids.data(), test.ids.size()),
          flags, iree_make_mutable_string_view(buffer, sizeof(buffer)),
          iree_allocator_system(), &length);
      ASSERT_TRUE(iree_status_is_ok(status));
      EXPECT_EQ(std::string(buffer, length), test.expected);
      iree_host_size_t state_size = 0;
      ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_decode_state_calculate_size(
          tokenizer.get(), &state_size)));
      std::vector<std::max_align_t> storage(
          (state_size + sizeof(std::max_align_t) - 1) /
          sizeof(std::max_align_t));
      iree_tokenizer_decode_state_t *state = nullptr;
      ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_decode_state_initialize(
          tokenizer.get(), flags,
          iree_make_byte_span(storage.data(),
                              storage.size() * sizeof(std::max_align_t)),
          &state)));
      struct Cleanup {
        iree_tokenizer_decode_state_t *state;
        ~Cleanup() { iree_tokenizer_decode_state_deinitialize(state); }
      } cleanup{state};
      std::string incremental;
      for (size_t i = 0; i < test.ids.size();) {
        iree_host_size_t consumed = 0, written = 0;
        status = iree_tokenizer_decode_state_feed(
            state, iree_tokenizer_make_token_id_list(test.ids.data() + i, 1),
            iree_make_mutable_string_view(buffer, sizeof(buffer)), &consumed,
            &written);
        ASSERT_TRUE(iree_status_is_ok(status));
        ASSERT_GT(consumed + written, 0u);
        incremental.append(buffer, written);
        i += consumed;
      }
      length = 99;
      ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_decode_state_finalize(
          state, iree_make_mutable_string_view(buffer, sizeof(buffer)),
          &length)));
      incremental.append(buffer, length);
      EXPECT_EQ(incremental, test.expected);
    }
  }
}
TEST(TokenPolicyRealAssets, CompactChatmlBindsSourceBosAndTwoStops) {
  const char *asset = std::getenv("LOOMIFY_TEST_LFM3_GGUF");
  const char *tokenizer = std::getenv("LOOMIFY_TEST_LFM3_TOKENIZER");
  ASSERT_TRUE(asset && tokenizer) << "explicit immutable LFM3 assets required";
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(asset, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file);
  ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
  model::GgufCatalog catalog;
  model::TextMetadata text;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
  ASSERT_TRUE(model::ReadTextMetadata(file.get(), catalog, &text, &error))
      << error;
  std::ifstream input(tokenizer, std::ios::binary);
  ASSERT_TRUE(input);
  std::string json{std::istreambuf_iterator<char>(input),
                   std::istreambuf_iterator<char>()};
  std::optional<PublicationTokenFacts> facts;
  ASSERT_TRUE(
      DerivePublicationTokenFacts(file.get(), "lfm3", text, &facts, &error))
      << error;
  ASSERT_TRUE(facts);
  ASSERT_EQ(facts->raw_stops.size(), 2u);
  EXPECT_EQ(facts->raw_stops[0].id, 124895);
  EXPECT_EQ(facts->raw_stops[1].id, 124900);
  EXPECT_EQ(facts->terminal_index, 1u);
  BoundTokenPolicy bound;
  TokenConventions bound_conventions;
  ASSERT_TRUE(
      ResolveTokenConventions(file.get(), text, &bound_conventions, &error))
      << error;
  std::string bound_derived;
  ASSERT_TRUE(
      MaterializeTokenizer(json, bound_conventions, &bound_derived, &error))
      << error;
  if (!bound_derived.empty())
    json = std::move(bound_derived);
  PreparedTokenBindings prepared;
  ASSERT_TRUE(
      PrepareTokenBindings({"bos_token"}, text, json, &prepared, &error))
      << error;
  EXPECT_EQ(prepared.facts().tokenizer_model, "gpt2");
  EXPECT_EQ(prepared.facts().pre_tokenizer, "lfm2");
  ASSERT_TRUE(
      FinalizeTokenPolicy(file.get(), prepared, text, facts, {"<|im_end|>\n"},
                          {"<|im_start|>", "<|im_end|>"}, &bound, &error))
      << error;
  EXPECT_EQ(bound.roles.at("tokenizer.ggml.bos_token_id").id, 124894);
  EXPECT_EQ(bound.encode_flags, 0u);
  EXPECT_EQ(bound.text_source.find("@loomify.tokens.bos_marker"),
            std::string::npos);
  EXPECT_EQ(bound.terminal.id, 124900);
  EXPECT_EQ(prepared.globals().at("bos_token"),
            bound.roles.at("tokenizer.ggml.bos_token_id").piece);
  auto wrong = text;
  wrong.pre_tokenizer = "qwen2";
  const auto source = bound.text_source;
  PreparedTokenBindings renamed;
  ASSERT_TRUE(
      PrepareTokenBindings({"bos_token"}, wrong, json, &renamed, &error))
      << error;
  EXPECT_EQ(renamed.facts().pre_tokenizer, "qwen2");
  ASSERT_TRUE(FinalizeTokenPolicy(file.get(), renamed, wrong, facts,
                                  {"<|im_end|>\n"}, {}, &bound, &error))
      << error;
  EXPECT_EQ(bound.text_source, source);
}
} // namespace
} // namespace hrx::loomify_gguf
