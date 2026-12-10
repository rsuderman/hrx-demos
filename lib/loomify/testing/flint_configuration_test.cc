// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/testing/platform_fixture.h"
#include "lib/loomify/configuration.h"
#include "lib/loomify/testing/flint_fixture.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <set>
namespace hrx::loomify_gguf {
namespace {
TEST(FlintConfiguration, RoutedVocabularyFollowsSelectedOrdinaryGather) {
  for (const uint64_t vocabulary : {262144u, 262145u, 262207u, 262208u}) {
    SCOPED_TRACE(vocabulary);
    auto catalog = testing::flint::Catalog();
    for (auto &metadata : catalog.metadata)
      if (metadata.key == "tokenizer.ggml.tokens")
        metadata.element_count = vocabulary;
    uint64_t next = 4096;
    for (auto &tensor : catalog.tensors) {
      if (tensor.name == "token_embd.weight" ||
          tensor.name == "output.weight") {
        tensor.storage_type = 8;
        tensor.normalized_extents[1] = vocabulary;
        ASSERT_TRUE(model::EncodedTensorByteSize(
            8, tensor.normalized_extents[0], vocabulary, &tensor.byte_size));
      }
      tensor.absolute_offset = next;
      next += (tensor.byte_size + 31) / 32 * 32;
    }
    model::ModelDescriptor model;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &model, &error)) << error;
    ConfigurationFacts facts;
    facts.source = "preserved";
    if (vocabulary == 262144) {
      ASSERT_TRUE(
          DeriveConfiguration(model, "boundary", {17, 512}, &facts, &error))
          << error;
      EXPECT_NE(facts.source.find("@loomify.model.vocabulary_size = 262144"),
                std::string::npos);
      testing::CheckPlatformMaterialization(model);
    } else {
      EXPECT_FALSE(DeriveConfiguration(model, "rejected-tail", {17, 512},
                                       &facts, &error));
      EXPECT_EQ(facts.source, "preserved");
      EXPECT_FALSE(error.empty());
    }
  }
}
TEST(PlatformMaterialization, flint) {
  ::hrx::loomify_gguf::testing::CheckPlatformMaterialization(
      testing::flint::Catalog());
}
TEST(PlatformMaterialization, flintGroupedPrefillPreservesSmallDecode) {
  {
    std::string ir;
    testing::CheckPlatformMaterialization(testing::flint::Catalog(false), &ir,
                                          256);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.group64_counts_large["),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.group64_scatter_large["),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.pack_split_q8_small["),
              std::string::npos);
  }
  {
    std::string ir;
    testing::CheckPlatformMaterialization(testing::flint::Catalog(true), &ir,
                                          256);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.group64_counts_large["),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.group64_scatter_large["),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.pack_split_q8_small["),
              std::string::npos);
  }
}

TEST(FlintConfiguration, ExtractsSchedulesAndActualIndependentRoles) {
  for (bool bf16 : {false, true}) {
    auto c = testing::flint::Catalog(bf16);
    model::ModelDescriptor m;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
    ASSERT_EQ(m.layers.size(), 4u);
    ASSERT_TRUE(m.routed_experts);
    EXPECT_EQ(m.routed_experts->leading_dense_layers, 2u);
    EXPECT_EQ(m.routed_experts->shared_feed_forward_width, 1024u);
    EXPECT_EQ(m.routed_experts->shared_expert_count, 2u);
    EXPECT_EQ(m.layers[0].feed_forward_width, 6144u);
    EXPECT_EQ(m.layers[2].feed_forward_width, 512u);
    EXPECT_EQ(m.layers[2].attention_window, 513u);
    EXPECT_TRUE(m.layers[2].rope_enabled);
    EXPECT_EQ(m.layers[3].attention_window, 0u);
    EXPECT_FALSE(m.layers[3].rope_enabled);
    ConfigurationFacts f;
    ASSERT_TRUE(DeriveConfiguration(m, "weights.gguf", {8, 128}, &f, &error))
        << error;
    const auto router = std::find_if(
        f.parameters.begin(), f.parameters.end(), [](const auto &p) {
          return p.layer == 2 && p.role == "expert_router";
        });
    ASSERT_NE(router, f.parameters.end());
    EXPECT_EQ(router->tensor.storage_type, bf16 ? 30u : 0u);
    EXPECT_EQ(router->tensor.byte_size, bf16 ? 1048576u : 2097152u);
    const auto gate = std::find_if(
        f.parameters.begin(), f.parameters.end(),
        [](const auto &p) { return p.layer == 2 && p.role == "expert_gate"; });
    ASSERT_NE(gate, f.parameters.end());
    EXPECT_EQ(gate->tensor.rank, 3u);
    EXPECT_EQ(gate->tensor.normalized_extents,
              (std::array<int64_t, 4>{2048, 512, 256, 1}));
    EXPECT_NE(f.source.find("loomify.model.leading_dense_layers = 2"),
              std::string::npos);
  }
}
TEST(FlintConfiguration, ReaderRejectsIncompleteOrContradictoryStructure) {
  for (int change = 0; change < 8; ++change) {
    auto c = testing::flint::Catalog();
    if (change == 0)
      c.tensors.erase(
          std::find_if(c.tensors.begin(), c.tensors.end(), [](const auto &t) {
            return t.name == "blk.3.attn_sinks.weight";
          }));
    if (change == 1)
      for (auto &t : c.tensors)
        if (t.name == "blk.2.ffn_gate_exps.weight")
          t.rank = 2;
    if (change == 2)
      for (auto &t : c.tensors)
        if (t.name == "blk.2.ffn_gate_inp.weight")
          t.normalized_extents[1] = 255;
    for (auto &f : c.metadata) {
      if (change == 3 && f.key == "flint.attention.rope_pattern") {
        f.elements.pop_back();
        --f.element_count;
      }
      if (change == 4 && f.key == "flint.attention.sliding_window_pattern")
        f.elements_omitted = true;
      if (change == 5 && f.key == "flint.expert_weights_norm")
        f.scalar = false;
      if (change == 6 && f.key == "flint.leading_dense_block_count")
        f.scalar = uint64_t(4);
      if (change == 7 && f.key == "flint.attention.rope_pattern")
        f.element_type = 4;
    }
    model::ModelDescriptor m;
    m.family = "preserved";
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error)) << change;
    EXPECT_EQ(m.family, "preserved");
    EXPECT_FALSE(error.empty());
  }
}
TEST(FlintConfiguration, RequiredRoutingAndWindowMetadataCannotDefault) {
  for (const char *key :
       {"flint.expert_gating_func", "flint.expert_weights_scale",
        "flint.attention.sliding_window"}) {
    auto catalog = testing::flint::Catalog();
    catalog.metadata.erase(
        std::remove_if(catalog.metadata.begin(), catalog.metadata.end(),
                       [&](const auto &field) { return field.key == key; }),
        catalog.metadata.end());
    // Even an entirely global map retains the required physical window fact.
    for (auto &field : catalog.metadata)
      if (field.key == "flint.attention.sliding_window_pattern")
        for (auto &flag : field.elements)
          flag = false;
    model::ModelDescriptor model;
    model.family = "unchanged";
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(catalog, &model, &error)) << key;
    EXPECT_EQ(model.family, "unchanged");
    EXPECT_NE(error.find(key), std::string::npos);
  }
}
TEST(FlintConfiguration,
     ConfigurationRejectsBadPhysicalBindingsTransactionally) {
  for (int change = 0; change < 6; ++change) {
    model::ModelDescriptor m;
    std::string error;
    ASSERT_TRUE(
        model::LoadModelDescriptor(testing::flint::Catalog(), &m, &error))
        << error;
    for (auto &b : m.layers[2].tensors) {
      if (change == 0 && b.role == "expert_gate")
        --b.tensor.byte_size;
      if (change == 1 && b.role == "expert_down")
        b.tensor.rank = 2;
      if (change == 2 && b.role == "expert_router") {
        b.tensor.storage_type = 1;
        b.tensor.byte_size = 1048576;
      }
      if (change == 3 && b.role == "attention_sink")
        b.tensor.absolute_offset = std::numeric_limits<uint64_t>::max();
      if (change == 4 && b.role == "shared_down")
        b.tensor.normalized_extents[0] = 512;
    }
    if (change == 5)
      m.routed_experts->experts_per_token = 5;
    ConfigurationFacts f;
    f.source = "preserved";
    EXPECT_FALSE(DeriveConfiguration(m, "weights.gguf", {8, 128}, &f, &error))
        << change;
    EXPECT_EQ(f.source, "preserved");
    EXPECT_FALSE(error.empty());
  }
}
TEST(FlintConfiguration, ActualPublicationsRetainWholeLayerTables) {
  for (const auto *name :
       {"LOOMIFY_TEST_FLINT_GGUF", "LOOMIFY_TEST_FLINT_Q8_GGUF"}) {
    const auto *path = std::getenv(name);
    if (!path || !*path)
      GTEST_SKIP() << "set " << name << " to immutable maintained fixture";
    std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                       std::fclose);
    ASSERT_TRUE(file) << name;
    model::GgufCatalog c;
    model::ModelDescriptor m;
    std::string error;
    ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &c, &error)) << error;
    ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
    ASSERT_EQ(m.layers.size(), 49u);
    EXPECT_EQ(c.tensors.size(), 779u);
    EXPECT_FALSE(m.layers[0].rope_enabled);
    EXPECT_FALSE(m.layers[1].rope_enabled);
    EXPECT_TRUE(m.layers[2].rope_enabled);
    EXPECT_FALSE(m.layers[5].rope_enabled);
    EXPECT_FALSE(m.layers[48].rope_enabled);
    EXPECT_EQ(m.layers[48].attention_window, 0u);
    ConfigurationFacts f;
    ASSERT_TRUE(DeriveConfiguration(m, path, {8, 128}, &f, &error)) << error;
    EXPECT_EQ(
        std::count_if(f.parameters.begin(), f.parameters.end(),
                      [](const auto &p) { return p.role == "expert_router"; }),
        47);
    EXPECT_EQ(
        std::count_if(f.parameters.begin(), f.parameters.end(),
                      [](const auto &p) { return p.role == "shared_gate"; }),
        47);
    EXPECT_EQ(
        std::count_if(f.parameters.begin(), f.parameters.end(),
                      [](const auto &p) { return p.role == "attention_sink"; }),
        49);
    const auto *rope = model::FindMetadata(c, "flint.attention.rope_pattern");
    const auto *sliding =
        model::FindMetadata(c, "flint.attention.sliding_window_pattern");
    ASSERT_NE(rope, nullptr);
    ASSERT_NE(sliding, nullptr);
    ASSERT_EQ(rope->elements.size(), 49u);
    ASSERT_EQ(sliding->elements.size(), 49u);
    for (size_t i = 0; i < m.layers.size(); ++i) {
      EXPECT_EQ(m.layers[i].rope_enabled, std::get<bool>(rope->elements[i]))
          << i;
      EXPECT_EQ(m.layers[i].attention_window,
                std::get<bool>(sliding->elements[i]) ? 513u : 0u)
          << i;
    }
    EXPECT_EQ(f.parameters.size(), 779u);
    std::set<std::string> names;
    for (const auto &parameter : f.parameters) {
      const auto *actual = model::FindTensor(c, parameter.tensor.name);
      ASSERT_NE(actual, nullptr);
      EXPECT_TRUE(names.insert(parameter.tensor.name).second);
      EXPECT_EQ(parameter.tensor.absolute_offset, actual->absolute_offset);
      EXPECT_EQ(parameter.tensor.byte_size, actual->byte_size);
      EXPECT_EQ(parameter.tensor.storage_type, actual->storage_type);
      EXPECT_EQ(parameter.tensor.rank, actual->rank);
      EXPECT_EQ(parameter.tensor.normalized_extents,
                actual->normalized_extents);
    }
  }
}
} // namespace
} // namespace hrx::loomify_gguf
