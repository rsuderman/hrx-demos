// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/testing/platform_fixture.h"
#include "lib/loomify/configuration.h"
#include "tools/model/model_descriptor.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
namespace hrx::loomify_gguf {
namespace {
model::GgufCatalog Catalog(uint64_t layers = 26, uint64_t hidden = 3072,
                           uint64_t ffn = 9216, uint64_t qh = 32,
                           uint64_t kh = 8, uint64_t vocab = 131072) {
  model::GgufCatalog c;
  c.architecture = "mistral3";
  for (auto [key, value] : std::vector<std::pair<const char *, uint64_t>>{
           {"block_count", layers},
           {"embedding_length", hidden},
           {"feed_forward_length", ffn},
           {"context_length", 262144},
           {"vocab_size", vocab},
           {"attention.head_count", qh},
           {"attention.head_count_kv", kh},
           {"attention.key_length", 128},
           {"attention.value_length", 128},
           {"rope.dimension_count", 128},
           {"rope.scaling.original_context_length", 16384}})
    c.metadata.push_back({std::string("mistral3.") + key, 4, value});
  for (auto [key, value] : std::vector<std::pair<const char *, double>>{
           {"rope.freq_base", 1e6},
           {"attention.layer_norm_rms_epsilon", double(1e-5f)},
           {"rope.scaling.factor", 16},
           {"rope.scaling.yarn_beta_fast", 32},
           {"rope.scaling.yarn_beta_slow", 1},
           {"rope.scaling.yarn_log_multiplier", 1},
           {"attention.temperature_scale", double(.1f)}})
    c.metadata.push_back({std::string("mistral3.") + key, 6, value});
  c.metadata.push_back({"mistral3.rope.scaling.type", 8, std::string("yarn")});
  uint64_t next = 4096;
  auto tensor = [&](std::string name, uint32_t tag, uint64_t k,
                    uint64_t n = 1) {
    model::TensorRecord t;
    t.name = std::move(name);
    t.rank = n == 1 ? 1 : 2;
    t.normalized_extents = {int64_t(k), int64_t(n), 1, 1};
    t.storage_type = tag;
    t.byte_size = tag == 0 ? k * n * 4 : k / 256 * n * (tag == 12 ? 144 : 210);
    t.absolute_offset = next;
    next += (t.byte_size + 31) / 32 * 32;
    c.tensors.push_back(t);
  };
  tensor("token_embd.weight", 14, hidden, vocab);
  tensor("output_norm.weight", 0, hidden);
  for (unsigned i = 0; i < layers; ++i) {
    auto p = "blk." + std::to_string(i) + ".";
    tensor(p + "attn_norm.weight", 0, hidden);
    tensor(p + "ffn_norm.weight", 0, hidden);
    tensor(p + "attn_q.weight", 12, hidden, qh * 128);
    tensor(p + "attn_k.weight", 12, hidden, kh * 128);
    tensor(p + "attn_v.weight", (i < 3 || i >= 22 || i % 3 == 2) ? 14 : 12,
           hidden, kh * 128);
    tensor(p + "attn_output.weight", 12, qh * 128, hidden);
    tensor(p + "ffn_gate.weight", 12, hidden, ffn);
    tensor(p + "ffn_up.weight", 12, hidden, ffn);
    tensor(p + "ffn_down.weight", (i < 3 || i >= 22 || i % 3 == 2) ? 14 : 12,
           ffn, hidden);
  }
  return c;
}
TEST(PlatformMaterialization, mistral3) {
  ::hrx::loomify_gguf::testing::CheckPlatformMaterialization(Catalog());
}
TEST(Mistral3, DerivesIndependentQueryWidthTiedHeadAndResolvedYarn) {
  auto c = Catalog();
  model::ModelDescriptor m;
  ConfigurationFacts f;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  EXPECT_TRUE(m.output_tied_to_embedding);
  ASSERT_EQ(m.layers.size(), 26u);
  EXPECT_FLOAT_EQ(m.rope.yarn_amplitude, 1);
  EXPECT_FLOAT_EQ(m.attention_temperature_scale, .1f);
  ASSERT_TRUE(DeriveConfiguration(m, "fixture", {17, 512}, &f, &error))
      << error;
  EXPECT_NE(f.source.find("@loomify.model.query_size = 4096"),
            std::string::npos);
  EXPECT_NE(f.source.find("@loomify.model.hidden_size = 3072"),
            std::string::npos);
  EXPECT_NE(f.source.find("@loomify.model.kv_size = 1024"), std::string::npos);
  EXPECT_EQ(f.parameters.size(),
            237u); // Explicit output alias preserves the source identity.
}
TEST(Mistral3, RejectsMissingDuplicateAndEveryLateMatrixShapeRangeTagFailure) {
  for (const char *suffix :
       {"attn_norm.weight", "ffn_norm.weight", "attn_q.weight", "attn_k.weight",
        "attn_v.weight", "attn_output.weight", "ffn_gate.weight",
        "ffn_up.weight", "ffn_down.weight"})
    for (int kind = 0; kind < 7; ++kind) {
      auto c = Catalog();
      auto name = std::string("blk.25.") + suffix;
      auto it = std::find_if(c.tensors.begin(), c.tensors.end(),
                             [&](auto &t) { return t.name == name; });
      ASSERT_NE(it, c.tensors.end());
      if (kind == 0)
        c.tensors.erase(it);
      if (kind == 1)
        c.tensors.push_back(*it);
      if (kind == 2)
        it->normalized_extents[0]--;
      if (kind == 3)
        it->byte_size--;
      if (kind == 4)
        it->absolute_offset = UINT64_MAX - 2;
      if (kind == 5)
        it->storage_type = 999;
      if (kind == 6)
        it->rank = 4;
      model::ModelDescriptor m;
      ConfigurationFacts f;
      std::string error;
      f.source = "preserved";
      bool accepted = model::LoadModelDescriptor(c, &m, &error);
      if (accepted)
        accepted = DeriveConfiguration(m, "fixture", {}, &f, &error);
      EXPECT_FALSE(accepted) << name << ":" << kind;
      EXPECT_EQ(f.source, "preserved");
    }
}
TEST(Mistral3,
     RejectsOtherRotaryTemperatureGeometryAndUnexpectedGraphFeatures) {
  for (const char *key :
       {"rope.scaling.factor", "rope.scaling.yarn_beta_fast",
        "rope.scaling.yarn_beta_slow", "attention.temperature_scale"}) {
    auto c = Catalog();
    for (auto &f : c.metadata)
      if (f.key == std::string("mistral3.") + key)
        f.scalar = double(2);
    model::ModelDescriptor m;
    ConfigurationFacts f;
    std::string error;
    bool accepted = model::LoadModelDescriptor(c, &m, &error);
    if (accepted)
      accepted = DeriveConfiguration(m, "fixture", {}, &f, &error);
    EXPECT_FALSE(accepted) << key;
  }
  for (const char *key :
       {"expert_count", "nextn_predict_layers", "attention.sliding_window"}) {
    auto c = Catalog();
    c.metadata.push_back({std::string("mistral3.") + key, 4, uint64_t(1)});
    model::ModelDescriptor m;
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error)) << key;
  }
  for (const char *suffix :
       {"attn_q_norm.weight", "attn_q.bias", "rope_freqs.weight"}) {
    auto c = Catalog();
    auto t = c.tensors.front();
    t.name = std::string("blk.0.") + suffix;
    c.tensors.push_back(t);
    model::ModelDescriptor m;
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error)) << suffix;
  }
}
TEST(Mistral3, NonDefaultGeometryUsesTheSameLogicalAndNumericalPath) {
  for (const auto hidden : {2048u, 2560u}) {
    auto catalog = Catalog(4, hidden, 8192, 16, 8, 32768);
    model::ModelDescriptor model;
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &model, &error)) << error;
    ASSERT_TRUE(
        DeriveConfiguration(model, "nondefault", {17, 513}, &facts, &error))
        << error;
    EXPECT_EQ(model.layers.size(), 4u);
    EXPECT_NE(facts.source.find("@loomify.model.hidden_size = " +
                                std::to_string(hidden)),
              std::string::npos);
    auto &late = model.layers.back().tensors.back().tensor;
    ++late.byte_size;
    facts.source = "preserved";
    EXPECT_FALSE(
        DeriveConfiguration(model, "corrupt", {17, 513}, &facts, &error));
    EXPECT_EQ(facts.source, "preserved");
  }
}

TEST(Mistral3, ExactAssetWhenSupplied) {
  auto path = std::getenv("LOOMIFY_MISTRAL3_GGUF");
  if (!path)
    GTEST_SKIP() << "exact Ministral3 asset not supplied";
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file);
  model::GgufCatalog c;
  model::ModelDescriptor m;
  ConfigurationFacts f;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &c, &error)) << error;
  EXPECT_EQ(c.tensors.size(), 236u);
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(DeriveConfiguration(m, path, {17, 512}, &f, &error)) << error;
  EXPECT_EQ(m.embedding_width, 3072u);
  EXPECT_EQ(m.layers.front().query_heads, 32u);
}
} // namespace
} // namespace hrx::loomify_gguf
