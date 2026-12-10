// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/testing/platform_fixture.h"
#include "lib/loomify/configuration.h"
#include "lib/loomify/publication.h"
#include "lib/loomify/testing/qwen3_fixture.h"
#include "lib/loomify/testing/qwen2_fixture.h"
#include "tools/model/model_descriptor.h"
#include "tools/model/text_metadata.h"
#include "tools/model/testing/smollm3_fixture.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
namespace hrx::loomify_gguf {
namespace {
model::ModelDescriptor Descriptor(uint32_t layers = 36) {
  model::ModelDescriptor m;
  std::string error;
  if (!model::LoadModelDescriptor(model::testing::SmolLm3Catalog(layers), &m,
                                  &error))
    ADD_FAILURE() << error;
  return m;
}
TEST(PlatformMaterialization, smollm3) {
  ::hrx::loomify_gguf::testing::CheckPlatformMaterialization(
      model::testing::SmolLm3Catalog());
}
TEST(SmolLm3Configuration, AdoptsExistingFormatsAndPhysicalAliases) {
  const auto m = Descriptor();
  for (uint64_t rows : {1u, 17u, 65u}) {
    SCOPED_TRACE(rows);
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(
        DeriveConfiguration(m, "smol-weights", {rows, 512}, &facts, &error))
        << error;
    EXPECT_EQ(facts.parameters.size(), 3u + 36u * 9u);
    EXPECT_NE(facts.source.find("@loomify.model.layer_count = 36 : index"),
              std::string::npos);
    EXPECT_NE(facts.source.find("@loomify.model.query_heads = 16 : index"),
              std::string::npos);
    EXPECT_NE(facts.source.find("@loomify.model.kv_heads = 4 : index"),
              std::string::npos);
    EXPECT_NE(facts.source.find("@loomify.serving.token_capacity = " +
                                std::to_string(rows) + " : index"),
              std::string::npos);
    // The same layer facts drive admission and the authored rotary hook.
    EXPECT_NE(facts.source.find("@loomify.config.layer_rotary"),
              std::string::npos);
    for (const auto &binding : facts.parameters) {
      EXPECT_EQ(binding.source_asset, "smol-weights");
      const auto &originals =
          binding.layer ? m.layers[*binding.layer].tensors : m.globals;
      const auto found =
          std::find_if(originals.begin(), originals.end(),
                       [&](const auto &v) { return v.role == binding.role; });
      ASSERT_NE(found, originals.end());
      EXPECT_EQ(binding.tensor.name, found->tensor.name);
      EXPECT_EQ(binding.tensor.absolute_offset, found->tensor.absolute_offset);
      EXPECT_EQ(binding.tensor.storage_type, found->tensor.storage_type);
      EXPECT_EQ(binding.tensor.byte_size, found->tensor.byte_size);
      EXPECT_EQ(binding.tensor.normalized_extents,
                found->tensor.normalized_extents);
    }
    const auto output =
        std::find_if(facts.parameters.begin(), facts.parameters.end(),
                     [](const auto &b) { return b.role == "output"; });
    ASSERT_NE(output, facts.parameters.end());
    EXPECT_EQ(output->tensor.name, "token_embd.weight");
    EXPECT_EQ(output->tensor.storage_type, 14u);
    EXPECT_EQ(output->tensor.absolute_offset,
              m.globals.front().tensor.absolute_offset);
  }
}
TEST(SmolLm3Configuration, NewGeometryAndEncodingUseExistingOperations) {
  for (uint64_t hidden : {1024u, 1536u}) {
    const auto catalog = model::testing::SmolLm3Catalog(
        4, hidden, 8192, hidden / 128, hidden / 512, 512, 8);
    model::ModelDescriptor m;
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &m, &error)) << error;
    ASSERT_TRUE(
        DeriveConfiguration(m, "smol-variant", {17, 512}, &facts, &error))
        << error;
    EXPECT_TRUE(error.empty());
    EXPECT_NE(facts.source.find("@loomify.model.output_tag = 8 : index"),
              std::string::npos);
    EXPECT_NE(facts.source.find("@loomify.model.output_arithmetic = 1 : index"),
              std::string::npos);
    EXPECT_EQ(facts.parameters.size(), 3u + 4u * 9u);
    testing::CheckPlatformMaterialization(m);
  }
}
TEST(SmolLm3Configuration,
     RejectsMalformedAndUnsupportedContractsTransactionally) {
  for (int mutation = 0; mutation < 17; ++mutation) {
    SCOPED_TRACE(mutation);
    auto m = Descriptor(4);
    auto &l = m.layers.front();
    if (mutation == 0)
      m.output_tied_to_embedding = false;
    else if (mutation == 1)
      m.globals.back().tensor.absolute_offset += 256;
    else if (mutation == 2)
      --l.tensors.back().tensor.byte_size;
    else if (mutation == 3)
      l.tensors.front().tensor.normalized_extents[0]++;
    else if (mutation == 4)
      l.tensors.push_back(l.tensors.front());
    else if (mutation == 5)
      l.tensors.erase(l.tensors.begin());
    else if (mutation == 6)
      l.attention_window = 128;
    else if (mutation == 7)
      m.rope.scaling_factor = 2;
    else if (mutation == 8)
      m.rope.width = 64;
    else if (mutation == 9)
      l.query_heads = 15;
    else if (mutation == 10)
      l.index = 1;
    else if (mutation == 11)
      l.tensors[2].tensor.storage_type = 99;
    else if (mutation == 12 || mutation == 13) {
      auto t = l.tensors.front();
      t.role = mutation == 12 ? "query_norm" : "query_bias";
      l.tensors.push_back(std::move(t));
    } else if (mutation == 14)
      l.rope_base = 10000;
    else if (mutation == 15)
      l.rope_enabled = false;
    else
      m.layers[3].rope_enabled = true;
    ConfigurationFacts facts;
    facts.source = "unchanged";
    std::string error;
    EXPECT_FALSE(
        DeriveConfiguration(m, "smol-weights", {17, 512}, &facts, &error));
    EXPECT_EQ(facts.source, "unchanged");
    EXPECT_FALSE(error.empty());
  }
}
TEST(SmolLm3Configuration, QwenAdmissionFollowsProjectionOperations) {
  for (bool qwen2 : {false, true}) {
    for (uint32_t tag : {13u, 23u, 39u, 40u, 41u}) {
      auto qwen =
          qwen2 ? testing::qwen2::ModelFacts() : testing::Qwen3ModelFacts();
      ConfigurationFacts original;
      std::string error;
      ASSERT_TRUE(DeriveConfiguration(qwen, "qwen", {}, &original, &error))
          << error;
      auto &q = *std::find_if(qwen.layers[0].tensors.begin(),
                              qwen.layers[0].tensors.end(),
                              [](const auto &b) { return b.role == "query"; });
      q.tensor.storage_type = tag;
      ASSERT_TRUE(model::EncodedTensorByteSize(
          tag, q.tensor.normalized_extents[0], q.tensor.normalized_extents[1],
          &q.tensor.byte_size));
      ConfigurationFacts facts;
      facts.source = "unchanged";
      const bool supported = tag != 39 && tag != 40;
      EXPECT_EQ(DeriveConfiguration(qwen, "qwen", {}, &facts, &error),
                supported)
          << error;
      if (!supported) {
        EXPECT_EQ(facts.source, "unchanged");
        EXPECT_FALSE(error.empty());
      } else {
        EXPECT_TRUE(error.empty());
      }
    }
  }
}
#ifdef LOOMIFY_SMOLLM3_REAL_ASSETS
TEST(SmolLm3RealAssets, DerivesAllActualLayerBindingsWithoutTokenizer) {
  const char *path = std::getenv("LOOMIFY_TEST_SMOLLM3_GGUF");
  ASSERT_TRUE(path && *path) << "requires explicit immutable SmolLM3 GGUF gate";
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     &std::fclose);
  ASSERT_TRUE(file);
  model::GgufCatalog catalog;
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &m, &error)) << error;
  model::TextMetadata text;
  ASSERT_TRUE(model::ReadTextMetadata(file.get(), catalog, &text, &error))
      << error;
  std::optional<PublicationTokenFacts> publication;
  ASSERT_TRUE(DerivePublicationTokenFacts(file.get(), "smollm3", text,
                                          &publication, &error))
      << error;
  ASSERT_TRUE(publication);
  ASSERT_EQ(publication->raw_stops.size(), 1u);
  EXPECT_EQ(publication->raw_stops[0].id, 128012);
  EXPECT_EQ(publication->raw_stops[0].piece, "<|im_end|>");
  EXPECT_EQ(publication->terminal_index, 0u);
  EXPECT_TRUE(publication->configuration_source.empty());
  EXPECT_NE(publication->effective_source.find(
                "@loomify.publication.terminal_id = 128012"),
            std::string::npos);
  ASSERT_EQ(m.family, "smollm3");
  ASSERT_EQ(m.layers.size(), 36u);
  EXPECT_TRUE(m.output_tied_to_embedding);
  EXPECT_EQ(m.embedding_width, 2048u);
  EXPECT_EQ(m.vocabulary_size, 128256u);
  size_t iq = 0;
  for (const auto &l : m.layers)
    for (const auto &b : l.tensors)
      iq += b.tensor.storage_type == 23;
  EXPECT_EQ(iq, 20u);
  for (uint64_t rows : {1u, 17u, 65u}) {
    ConfigurationFacts facts;
    ASSERT_TRUE(DeriveConfiguration(m, path, {rows, 512}, &facts, &error))
        << error;
    EXPECT_EQ(facts.parameters.size(), 327u);
  }
}
#endif
} // namespace
} // namespace hrx::loomify_gguf
