// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/testing/d1_fixture.h"
#include "tools/model/tensor_names.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <set>
#include <gtest/gtest.h>
namespace hrx::model {
namespace {
MetadataRecord &Field(GgufCatalog &c, const char *key) {
  auto it = std::find_if(c.metadata.begin(), c.metadata.end(),
                         [&](const auto &f) { return f.key == key; });
  if (it == c.metadata.end())
    std::abort();
  return *it;
}
void Remove(GgufCatalog &c, const char *key) {
  c.metadata.erase(std::remove_if(c.metadata.begin(), c.metadata.end(),
                                  [&](const auto &f) { return f.key == key; }),
                   c.metadata.end());
}
void CheckD1(const GgufCatalog &c, const ModelDescriptor &m) {
  ASSERT_EQ(c.architecture, "lfm3");
  ASSERT_EQ(m.family, "lfm3-d1");
  ASSERT_TRUE(m.decision);
  EXPECT_EQ(m.decision->type, "lfm3-d1");
  EXPECT_DOUBLE_EQ(m.decision->noul_temperature, 1.3373984098434448);
  EXPECT_DOUBLE_EQ(m.decision->choice_temperature, 1.3373984098434448);
  EXPECT_DOUBLE_EQ(m.decision->score_temperature, 1.3373984098434448);
  EXPECT_EQ(m.embedding_width, 2048u);
  EXPECT_EQ(m.vocabulary_size, 128000u);
  EXPECT_EQ(m.training_context, 128000u);
  ASSERT_EQ(m.layers.size(), 24u);
  ASSERT_TRUE(m.short_convolution);
  EXPECT_EQ(m.short_convolution->kernel, 7u);
  EXPECT_EQ(m.short_convolution->history_rows, 6u);
  EXPECT_TRUE(m.output_tied_to_embedding);
  uint32_t attention = 0, convolution = 0, local = 0;
  std::set<std::string> names;
  auto bindings = [&](const auto &bs, std::optional<uint32_t> layer) {
    for (const auto &b : bs) {
      std::string expected;
      ASSERT_TRUE(ExpectedTensorName(m, b.role, layer, &expected));
      EXPECT_EQ(expected, b.tensor.name);
      auto it = std::find_if(c.tensors.begin(), c.tensors.end(),
                             [&](const auto &t) { return t.name == expected; });
      ASSERT_NE(it, c.tensors.end());
      EXPECT_EQ(b.tensor.normalized_extents, it->normalized_extents);
      EXPECT_EQ(b.tensor.storage_type, it->storage_type);
      EXPECT_EQ(b.tensor.byte_size, it->byte_size);
      EXPECT_EQ(b.tensor.absolute_offset, it->absolute_offset);
      names.insert(expected);
    }
  };
  bindings(m.globals, {});
  for (const auto &l : m.layers) {
    EXPECT_EQ(l.feed_forward_width, 7680u);
    EXPECT_EQ(l.query_heads, 16u);
    if (l.kind == LayerKind::kAttention) {
      EXPECT_EQ(l.kv_heads, 4u);
      EXPECT_EQ(l.attention_ordinal, attention++);
      EXPECT_FALSE(l.convolution_ordinal);
      local += l.attention_window != 0;
      EXPECT_EQ(l.attention_window, l.index % 4 == 0 ? 256u : 0u);
      EXPECT_EQ(l.rope_base, l.attention_window ? 1e4 : 1e6);
    } else {
      EXPECT_EQ(l.kind, LayerKind::kShortConvolution);
      EXPECT_EQ(l.convolution_ordinal, convolution++);
      EXPECT_FALSE(l.attention_ordinal);
      EXPECT_EQ(l.kv_heads, 0u);
    }
    bindings(l.tensors, l.index);
  }
  EXPECT_EQ(attention, 11u);
  EXPECT_EQ(convolution, 13u);
  EXPECT_EQ(local, 5u);
  EXPECT_EQ(names.size(), 287u);
  const auto output =
      std::find_if(m.globals.begin(), m.globals.end(),
                   [](const auto &b) { return b.role == "output"; });
  ASSERT_NE(output, m.globals.end());
  EXPECT_EQ(output->tensor.name, "token_embd.weight");
  EXPECT_EQ(output->tensor.storage_type, 14u);
}
TEST(D1Descriptor, RetainsDistinctTaskAndEveryActualShapeTagRangeAlias) {
  auto c = testing::D1Catalog();
  ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(LoadModelDescriptor(c, &m, &error)) << error;
  CheckD1(c, m);
}
TEST(D1Descriptor, RejectsMissingOrContradictoryTaskFactsTransactionally) {
  const auto good = testing::D1Catalog();
  const std::vector<std::function<void(GgufCatalog &)>> corruptions = {
      [](auto &c) { Remove(c, "lfm3.decision.type"); },
      [](auto &c) {
        Field(c, "lfm3.decision.type").scalar = std::string("chat");
      },
      [](auto &c) { Field(c, "lfm3.decision.type").source_type = 4; },
      [](auto &c) { Remove(c, "lfm3.attention.causal"); },
      [](auto &c) { Field(c, "lfm3.attention.causal").scalar = true; },
      [](auto &c) { Field(c, "lfm3.attention.causal").source_type = 4; },
      [](auto &c) { c.architecture = "lfm3-d1"; },
      [](auto &c) {
        Field(c, "lfm3.attention.head_count_kv").elements.pop_back();
      },
      [](auto &c) { c.tensors.front().normalized_extents[0] = 4096; },
      [](auto &c) { c.tensors.pop_back(); },
  };
  for (const auto &corrupt : corruptions) {
    auto c = good;
    corrupt(c);
    ModelDescriptor out;
    out.family = "preserve";
    out.name = "original";
    out.decision = DecisionDescriptor{"old", 2, 3, 4};
    std::string error;
    EXPECT_FALSE(LoadModelDescriptor(c, &out, &error));
    EXPECT_FALSE(error.empty());
    EXPECT_EQ(out.family, "preserve");
    EXPECT_EQ(out.name, "original");
    ASSERT_TRUE(out.decision);
    EXPECT_EQ(out.decision->type, "old");
    EXPECT_EQ(out.decision->score_temperature, 4);
  }
}
TEST(D1Descriptor, RequiresAllThreePositiveFiniteTemperatures) {
  const auto good = testing::D1Catalog();
  for (const char *name :
       {"lfm3.decision.temperature.noul", "lfm3.decision.temperature.choice",
        "lfm3.decision.temperature.score"}) {
    for (double value : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()}) {
      auto c = good;
      Field(c, name).scalar = value;
      ModelDescriptor out;
      out.name = "preserve";
      std::string error;
      EXPECT_FALSE(LoadModelDescriptor(c, &out, &error));
      EXPECT_EQ(out.name, "preserve");
    }
    auto c = good;
    Remove(c, name);
    ModelDescriptor out;
    std::string error;
    EXPECT_FALSE(LoadModelDescriptor(c, &out, &error));
    c = good;
    Field(c, name).scalar = std::string("1.337");
    Field(c, name).source_type = 8;
    EXPECT_FALSE(LoadModelDescriptor(c, &out, &error));
  }
}
TEST(D1Descriptor, ReadsExactImmutableCheckpoint) {
  const char *path = std::getenv("LOOMIFY_D1_GGUF");
  if (!path || !*path)
    GTEST_SKIP() << "LOOMIFY_D1_GGUF is not set";
  auto *file = std::fopen(path, "rb");
  ASSERT_NE(file, nullptr);
  GgufCatalog c;
  std::string error;
  const bool read = ReadGgufCatalog(file, &c, &error);
  EXPECT_EQ(std::fclose(file), 0);
  ASSERT_TRUE(read) << error;
  ModelDescriptor m;
  ASSERT_TRUE(LoadModelDescriptor(c, &m, &error)) << error;
  CheckD1(c, m);
}
} // namespace
} // namespace hrx::model
