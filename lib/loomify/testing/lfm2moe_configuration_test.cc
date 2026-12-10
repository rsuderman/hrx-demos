// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/testing/platform_fixture.h"
#include "lib/loomify/configuration.h"
#include "lib/loomify/testing/lfm2moe_fixture.h"
#include <gtest/gtest.h>
#include <memory>
#include <algorithm>
namespace hrx::loomify_gguf {
namespace {
void Check(const model::GgufCatalog &c) {
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_EQ(m.family, "lfm2moe");
  ASSERT_EQ(m.layers.size(), 40u);
  ASSERT_TRUE(m.routed_experts);
  EXPECT_EQ(m.routed_experts->leading_dense_layers, 2u);
  EXPECT_EQ(m.routed_experts->expert_count, 64u);
  EXPECT_EQ(m.routed_experts->experts_per_token, 4u);
  EXPECT_EQ(m.routed_experts->feed_forward_width, 1536u);
  EXPECT_EQ(m.embedding_width, 2048u);
  EXPECT_EQ(m.vocabulary_size, 128000u);
  EXPECT_EQ(m.key_head_width, 64u);
  EXPECT_TRUE(m.output_tied_to_embedding);
  int a = 0, conv = 0, q4 = 0, q6 = 0, roles = 2;
  auto expected = testing::Lfm2MoeCatalog();
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    EXPECT_EQ(l.index, i);
    EXPECT_EQ(l.feed_forward_width, 11776u);
    EXPECT_EQ(l.query_heads, 32u);
    if (i % 4 == 2) {
      EXPECT_EQ(l.kind, model::LayerKind::kAttention);
      EXPECT_EQ(l.attention_ordinal, a++);
      EXPECT_EQ(l.kv_heads, 8u);
      EXPECT_FALSE(l.convolution_ordinal);
    } else {
      EXPECT_EQ(l.kind, model::LayerKind::kShortConvolution);
      EXPECT_EQ(l.convolution_ordinal, conv++);
      EXPECT_EQ(l.kv_heads, 0u);
      EXPECT_FALSE(l.attention_ordinal);
    }
    for (const auto &b : l.tensors) {
      auto e =
          std::find_if(expected.tensors.begin(), expected.tensors.end(),
                       [&](const auto &t) { return t.name == b.tensor.name; });
      ASSERT_NE(e, expected.tensors.end());
      EXPECT_EQ(b.tensor.rank, e->rank);
      EXPECT_EQ(b.tensor.storage_type, e->storage_type);
      EXPECT_EQ(b.tensor.byte_size, e->byte_size);
      EXPECT_EQ(b.tensor.normalized_extents, e->normalized_extents);
      if (b.role == "expert_down") {
        q4 += b.tensor.storage_type == 12;
        q6 += b.tensor.storage_type == 14;
      }
    }
    roles += l.tensors.size();
  }
  EXPECT_EQ(a, 10);
  EXPECT_EQ(conv, 30);
  EXPECT_EQ(q4, 20);
  EXPECT_EQ(q6, 18);
  EXPECT_EQ(roles, 428);
  for (uint64_t C : {1, 17, 512}) {
    ConfigurationFacts facts;
    ASSERT_TRUE(DeriveConfiguration(m, "exact.gguf", {C, 1024}, &facts, &error))
        << error;
    EXPECT_EQ(facts.parameters.size(), 429u);
    EXPECT_NE(
        facts.source.find("@loomify.model.leading_dense_layers = 2 : index"),
        std::string::npos);
    EXPECT_NE(facts.source.find("@loomify.shortconv.history_base"),
              std::string::npos);
  }
}
TEST(Lfm2MoeFacts, UnusedResolvedSharedCountDoesNotChangeTheHybridPlan) {
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(testing::Lfm2MoeCatalog(), &m, &error))
      << error;
  ConfigurationFacts expected;
  ASSERT_TRUE(
      DeriveConfiguration(m, "fixture.gguf", {17, 1024}, &expected, &error))
      << error;
  m.routed_experts->shared_expert_count = 7;
  ConfigurationFacts actual;
  ASSERT_TRUE(
      DeriveConfiguration(m, "fixture.gguf", {17, 1024}, &actual, &error))
      << error;
  EXPECT_EQ(actual.source, expected.source);
  EXPECT_EQ(actual.parameters.size(), expected.parameters.size());
}
TEST(PlatformMaterialization, lfm2moe) {
  ::hrx::loomify_gguf::testing::CheckPlatformMaterialization(
      testing::Lfm2MoeCatalog());
}
TEST(PlatformMaterialization, lfm2moeGroupedPrefillPreservesSmallDecode) {
  {
    std::string ir;
    testing::CheckPlatformMaterialization(testing::Lfm2MoeCatalog(), &ir, 256);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.group64_counts_large["),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.group64_scatter_large["),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.pack_split_q8_small["),
              std::string::npos);
  }
}

TEST(Lfm2MoeFacts, CompleteLayerRoleAndFormatTable) {
  Check(testing::Lfm2MoeCatalog());
}
TEST(Lfm2MoeFacts, ActualFullHeader) {
  const char *p = std::getenv("LOOMIFY_LFM2MOE_GGUF");
  if (!p || !*p)
    GTEST_SKIP() << "optional actual LFM2MoE fixture not supplied";
  std::unique_ptr<FILE, decltype(&std::fclose)> f(std::fopen(p, "rb"),
                                                  std::fclose);
  ASSERT_TRUE(f);
  ASSERT_EQ(std::setvbuf(f.get(), nullptr, _IONBF, 0), 0);
  model::GgufCatalog c;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(f.get(), &c, &error)) << error;
  EXPECT_EQ(c.file_size, 14526259296u);
  Check(c);
}
TEST(Lfm2MoeConfiguration, AcceptsAlternateLeadingDenseCount) {
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(
      model::LoadModelDescriptor(testing::Lfm2MoeCatalog(1), &m, &error))
      << error;
  ASSERT_TRUE(m.routed_experts);
  EXPECT_EQ(m.routed_experts->leading_dense_layers, 1u);
  ConfigurationFacts facts;
  ASSERT_TRUE(DeriveConfiguration(m, "fixture", {17, 1024}, &facts, &error))
      << error;
  EXPECT_NE(
      facts.source.find("@loomify.model.leading_dense_layers = 1 : index"),
      std::string::npos);
  bool dense_gate = false, expert_gate = false;
  for (const auto &binding : facts.parameters) {
    dense_gate |= binding.tensor.name == "blk.0.ffn_gate.weight";
    expert_gate |= binding.tensor.name == "blk.1.ffn_gate_exps.weight";
    EXPECT_NE(binding.tensor.name, "blk.1.ffn_gate.weight");
  }
  EXPECT_TRUE(dense_gate);
  EXPECT_TRUE(expert_gate);
  testing::CheckPlatformMaterialization(testing::Lfm2MoeCatalog(1));
}
TEST(Lfm2MoeConfiguration, MaterializesAlternateExpertCountAndFanout) {
  testing::CheckPlatformMaterialization(
      testing::Lfm2MoeCatalog(1, 128, 6, 1280));
}
TEST(Lfm2MoeConfiguration, MaterializesWithoutLeadingDenseLayers) {
  testing::CheckPlatformMaterialization(testing::Lfm2MoeCatalog(0));
}
TEST(Lfm2MoeFacts, RejectsRoleMetadataAndShapeChanges) {
  for (const std::string kind :
       {"missing", "duplicate", "rank", "shape", "router", "bias",
        "dense_extra", "shared", "mtp", "leading", "gating", "scale",
        "weights_norm", "kv_count"}) {
    SCOPED_TRACE(kind);
    auto c = testing::Lfm2MoeCatalog();
    auto tensor = [&](const char *name) -> model::TensorRecord & {
      auto i = std::find_if(c.tensors.begin(), c.tensors.end(),
                            [&](const auto &t) { return t.name == name; });
      return *i;
    };
    if (kind == "missing")
      c.tensors.erase(c.tensors.begin() + 20);
    if (kind == "duplicate")
      c.tensors.push_back(c.tensors[20]);
    if (kind == "rank")
      tensor("blk.2.ffn_gate_exps.weight").rank = 2;
    if (kind == "shape")
      tensor("blk.2.ffn_gate_exps.weight").normalized_extents[2] = 63;
    if (kind == "router")
      tensor("blk.2.ffn_gate_inp.weight").normalized_extents[0] = 2047;
    if (kind == "bias")
      tensor("blk.2.exp_probs_b.bias").normalized_extents[0] = 63;
    if (kind == "dense_extra") {
      auto t = tensor("blk.0.ffn_up.weight");
      t.name = "blk.2.ffn_up.weight";
      c.tensors.push_back(t);
    }
    if (kind == "shared")
      c.metadata.push_back({"lfm2moe.expert_shared_count", 4, uint64_t(1)});
    if (kind == "mtp")
      c.metadata.push_back({"lfm2moe.nextn_predict_layers", 4, uint64_t(1)});
    if (kind == "scale")
      c.metadata.push_back({"lfm2moe.expert_weights_scale", 6, double(2)});
    if (kind == "weights_norm")
      c.metadata.push_back({"lfm2moe.expert_weights_norm", 7, false});
    for (auto &f : c.metadata) {
      if (kind == "leading" && f.key == "lfm2moe.leading_dense_block_count")
        f.scalar = uint64_t(3);
      if (kind == "gating" && f.key == "lfm2moe.expert_gating_func")
        f.scalar = uint64_t(1);
      if (kind == "kv_count" && f.key == "lfm2moe.attention.head_count_kv")
        f.elements.pop_back();
    }
    model::ModelDescriptor m;
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error));
    EXPECT_FALSE(error.empty());
  }
}
TEST(Lfm2MoeFacts, ConfigurationRejectsCorruptBindingsTransactionally) {
  model::ModelDescriptor original;
  std::string error;
  ASSERT_TRUE(
      model::LoadModelDescriptor(testing::Lfm2MoeCatalog(), &original, &error))
      << error;
  for (const std::string kind :
       {"tag", "bytes", "range", "rank", "duplicate", "bias_tag", "router_tag",
        "overlap", "grouping", "leading", "profile", "dense_expert"}) {
    SCOPED_TRACE(kind);
    auto m = original;
    auto &b = m.layers[2].tensors;
    auto role = [&](const char *r) -> model::TensorRecord & {
      return std::find_if(b.begin(), b.end(),
                          [&](const auto &t) { return t.role == r; })
          ->tensor;
    };
    if (kind == "tag")
      role("expert_gate").storage_type = 30;
    if (kind == "bytes")
      --role("expert_down").byte_size;
    if (kind == "range")
      role("expert_up").absolute_offset = UINT64_MAX - 4;
    if (kind == "rank")
      role("expert_down").rank = 2;
    if (kind == "duplicate")
      b.push_back(b.back());
    if (kind == "bias_tag")
      role("expert_correction_bias").storage_type = 1;
    if (kind == "router_tag")
      role("expert_router").storage_type = 30;
    if (kind == "overlap")
      role("expert_up").absolute_offset = role("expert_gate").absolute_offset;
    if (kind == "grouping")
      m.layers[2].kv_heads = 7;
    if (kind == "leading")
      m.routed_experts->leading_dense_layers = 1;
    if (kind == "profile")
      m.routed_experts->experts_per_token = 5;
    if (kind == "dense_expert")
      m.layers[0].tensors.push_back(
          *std::find_if(b.begin(), b.end(), [](const auto &t) {
            return t.role == "expert_router";
          }));
    ConfigurationFacts out;
    out.source = "unchanged";
    EXPECT_FALSE(DeriveConfiguration(m, "asset", {17, 1024}, &out, &error));
    EXPECT_TRUE(out.source == "unchanged");
  }
}
} // namespace
} // namespace hrx::loomify_gguf
