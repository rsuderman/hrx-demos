// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor.h"
#include "tools/model/testing/smollm3_fixture.h"
#include "gtest/gtest.h"
#include <algorithm>
namespace hrx::model {
namespace {
TEST(SmolLm3Descriptor, BindsActualGeometryAndMixedRolesWithoutHeadNorms) {
  auto c = testing::SmolLm3Catalog();
  ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(LoadModelDescriptor(c, &m, &error)) << error;
  EXPECT_EQ(m.family, "smollm3");
  EXPECT_EQ(m.embedding_width, 2048u);
  EXPECT_EQ(m.vocabulary_size, 128256u);
  EXPECT_EQ(m.training_context, 131072u);
  EXPECT_DOUBLE_EQ(m.rope.base, 5000000.0);
  ASSERT_EQ(m.layers.size(), 36u);
  EXPECT_TRUE(m.output_tied_to_embedding);
  ASSERT_EQ(m.globals.size(), 3u);
  EXPECT_EQ(m.globals.front().tensor.name, m.globals.back().tensor.name);
  EXPECT_EQ(m.globals.front().tensor.absolute_offset,
            m.globals.back().tensor.absolute_offset);
  EXPECT_EQ(m.globals.front().tensor.byte_size,
            m.globals.back().tensor.byte_size);
  for (const auto &layer : m.layers) {
    EXPECT_EQ(layer.attention_ordinal, layer.index);
    EXPECT_EQ(layer.query_heads, 16u);
    EXPECT_EQ(layer.kv_heads, 4u);
    EXPECT_EQ(layer.feed_forward_width, 11008u);
    EXPECT_EQ(layer.attention_window, 0u);
    EXPECT_EQ(layer.rope_enabled, (layer.index + 1) % 4 != 0);
    EXPECT_EQ(layer.rope_width, layer.rope_enabled ? 128u : 0u);
    ASSERT_EQ(layer.tensors.size(), 9u);
    const bool iq = layer.index == 27 || layer.index == 28 ||
                    layer.index == 29 || layer.index == 31 || layer.index == 32;
    for (const auto &binding : layer.tensors) {
      EXPECT_NE(binding.role, "query_norm");
      EXPECT_NE(binding.role, "key_norm");
      if (iq && (binding.role == "query" || binding.role == "key" ||
                 binding.role == "ffn_gate" || binding.role == "ffn_up"))
        EXPECT_EQ(binding.tensor.storage_type, 23u);
    }
  }
}
TEST(SmolLm3Descriptor, RejectsUnsupportedOrMalformedInputsTransactionally) {
  for (int mutation = 0; mutation < 10; ++mutation) {
    SCOPED_TRACE(mutation);
    auto c = testing::SmolLm3Catalog(4);
    if (mutation == 0)
      c.metadata.erase(c.metadata.begin());
    else if (mutation == 1 || mutation == 2) {
      auto t = c.tensors[2];
      t.name = mutation == 1 ? "blk.0.attn_q_norm.weight" : "blk.0.attn_q.bias";
      c.tensors.push_back(t);
    } else if (mutation == 3)
      c.metadata.push_back(
          {"smollm3.attention.sliding_window", 4, uint64_t(128)});
    else if (mutation == 4) {
      auto t = c.tensors[2];
      t.name = "blk.0.attn_qkv.weight";
      c.tensors.push_back(t);
    } else if (mutation == 5)
      c.tensors.erase(
          std::find_if(c.tensors.begin(), c.tensors.end(), [](const auto &t) {
            return t.name == "blk.0.ffn_down.weight";
          }));
    else if (mutation == 6)
      c.tensors[2].normalized_extents[0] = 2049;
    else if (mutation == 7) {
      for (auto &f : c.metadata)
        if (f.key == "smollm3.rope.dimension_count")
          f.scalar = uint64_t(64);
    } else if (mutation == 8)
      c.metadata.push_back(
          {"smollm3.rope.scaling.type", 8, std::string("yarn")});
    else
      c.metadata.push_back({"smollm3.expert_count", 4, uint64_t(128)});
    ModelDescriptor m;
    m.name = "unchanged";
    std::string error;
    EXPECT_FALSE(LoadModelDescriptor(c, &m, &error));
    EXPECT_EQ(m.name, "unchanged");
    EXPECT_FALSE(error.empty());
  }
}
} // namespace
} // namespace hrx::model
