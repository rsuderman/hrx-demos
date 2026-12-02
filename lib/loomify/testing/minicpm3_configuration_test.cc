// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/testing/platform_fixture.h"
#include "lib/loomify/configuration.h"
#include "tools/model/model_descriptor.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <set>
namespace hrx::loomify_gguf {
namespace {
model::GgufCatalog MiniCpm3Catalog() {
  model::GgufCatalog c;
  c.architecture = "minicpm3";
  c.name = "MiniCPM3 low-rank fixture";
  for (auto [key, value] :
       std::map<std::string, uint64_t>{{"block_count", 62},
                                       {"embedding_length", 2560},
                                       {"vocab_size", 73448},
                                       {"context_length", 32768},
                                       {"feed_forward_length", 6400},
                                       {"attention.head_count", 40},
                                       {"attention.head_count_kv", 40},
                                       {"attention.key_length", 96},
                                       {"rope.dimension_count", 32},
                                       {"attention.q_lora_rank", 768},
                                       {"attention.kv_lora_rank", 256}})
    c.metadata.push_back({"minicpm3." + key, 4, value});
  c.metadata.push_back(
      {"minicpm3.attention.layer_norm_rms_epsilon", 12, double(float(1e-5))});
  uint64_t next = 4096;
  auto tensor = [&](std::string name, uint32_t tag, uint64_t in,
                    uint64_t out = 1) {
    model::TensorRecord t;
    t.name = std::move(name);
    t.rank = out == 1 ? 1 : 2;
    t.normalized_extents = {int64_t(in), int64_t(out), 1, 1};
    t.storage_type = tag;
    t.byte_size =
        tag == 0 ? in * out * 4 : in * out / 256 * (tag == 12 ? 144 : 210);
    t.absolute_offset = next;
    next += (t.byte_size + 255) / 256 * 256;
    c.tensors.push_back(t);
  };
  tensor("token_embd.weight", 14, 2560, 73448);
  tensor("output_norm.weight", 0, 2560);
  tensor("rope_factors_short.weight", 0, 16);
  tensor("rope_factors_long.weight", 0, 16);
  for (uint32_t i = 0; i < 62; ++i) {
    const auto p = "blk." + std::to_string(i) + ".";
    tensor(p + "attn_norm.weight", 0, 2560);
    tensor(p + "ffn_norm.weight", 0, 2560);
    tensor(p + "attn_q_a.weight", 12, 2560, 768);
    tensor(p + "attn_q_a_norm.weight", 0, 768);
    tensor(p + "attn_q_b.weight", 12, 768, 3840);
    tensor(p + "attn_kv_a_mqa.weight", 12, 2560, 288);
    tensor(p + "attn_kv_a_norm.weight", 0, 256);
    tensor(p + "attn_kv_b.weight", 12, 256, 5120);
    tensor(p + "attn_output.weight", 12, 2560, 2560);
    tensor(p + "ffn_gate.weight", 12, 2560, 6400);
    tensor(p + "ffn_up.weight", 12, 2560, 6400);
    tensor(p + "ffn_down.weight", i % 2 ? 12 : 14, 6400, 2560);
  }
  return c;
}
TEST(PlatformMaterialization, minicpm3) {
  ::hrx::loomify_gguf::testing::CheckPlatformMaterialization(MiniCpm3Catalog());
}
TEST(MiniCpm3, OriginalRanksAndDistinctLogicalPhysicalHeads) {
  const auto c = MiniCpm3Catalog();
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(m.low_rank_attention);
  EXPECT_EQ(m.low_rank_attention->query_rank, 768u);
  EXPECT_EQ(m.low_rank_attention->kv_rank, 256u);
  EXPECT_EQ(m.key_head_width, 96u);
  EXPECT_EQ(m.value_head_width, 64u);
  EXPECT_EQ(m.rope.original_context, 32768u);
  EXPECT_EQ(m.layers[61].tensors.size(), 12u);
  EXPECT_TRUE(m.output_tied_to_embedding);
  for (const auto rows : {1u, 8u, 17u, 65u}) {
    ConfigurationFacts f;
    ASSERT_TRUE(DeriveConfiguration(m, "fixture", {rows, 4096}, &f, &error))
        << error;
    EXPECT_EQ(f.parameters.size(), 749u);
    EXPECT_NE(f.source.find("@minicpm3.model.key_head_size = 96 : index"),
              std::string::npos);
    EXPECT_NE(f.source.find("@minicpm3.model.value_head_size = 64 : index"),
              std::string::npos);
    EXPECT_NE(f.source.find("@minicpm3.model.physical_head_size = 128 : index"),
              std::string::npos);
    EXPECT_NE(f.source.find("@loomify.serving.kv_size = 5120 : index"),
              std::string::npos);
    std::set<std::string> names;
    for (const auto &b : f.parameters) {
      names.insert(b.tensor.name);
      EXPECT_NE(b.role, "query");
      EXPECT_NE(b.role, "key");
      EXPECT_NE(b.role, "value");
    }
    EXPECT_EQ(names.size(), 748u);
  }
}
TEST(MiniCpm3, RejectMalformedNativeFactsTransactionally) {
  model::ModelDescriptor original;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(MiniCpm3Catalog(), &original, &error))
      << error;
  for (int mutation = 0; mutation < 18; ++mutation) {
    auto m = original;
    ConfigurationSettings s{8, 4096};
    if (mutation == 0)
      m.low_rank_attention.reset();
    if (mutation == 1)
      m.low_rank_attention->query_rank = 769;
    if (mutation == 2)
      m.low_rank_attention->kv_rank = 255;
    if (mutation == 3)
      m.key_head_width = 128;
    if (mutation == 4)
      m.value_head_width = 96;
    if (mutation == 5)
      m.layers[2].kv_heads = 20;
    if (mutation == 6)
      m.layers[3].rope_width = 96;
    if (mutation == 7)
      m.layers[7].attention_window = 32;
    if (mutation == 8)
      m.rope.original_context = 4096;
    if (mutation == 9)
      m.rope.longrope_amplitude = 1.2;
    if (mutation == 10)
      m.globals[2].tensor.absolute_offset += 256;
    if (mutation == 11)
      m.globals[3].tensor.byte_size -= 4;
    if (mutation == 12)
      m.layers[0].tensors[3].tensor.normalized_extents[0] = 256;
    if (mutation == 13)
      m.layers[61].tensors[7].tensor.byte_size--;
    if (mutation == 14)
      m.layers[0].tensors[2].tensor.storage_type = 14;
    if (mutation == 15)
      s.context_capacity = 32769;
    if (mutation == 16)
      m.family = "qwen3";
    if (mutation == 17)
      m.vision_language = model::VisionLanguageDescriptor{};
    ConfigurationFacts out;
    out.source = "prior";
    EXPECT_FALSE(DeriveConfiguration(m, "fixture", s, &out, &error))
        << mutation;
    EXPECT_EQ(out.source, "prior");
    EXPECT_FALSE(error.empty());
  }
}
TEST(MiniCpm3, RejectMalformedOriginalTensorShapesTransactionally) {
  for (const auto *name :
       {"blk.0.attn_q_a.weight", "blk.61.attn_q_b.weight",
        "blk.7.attn_kv_a_mqa.weight", "blk.1.attn_kv_a_norm.weight",
        "blk.2.attn_kv_b.weight", "rope_factors_long.weight"}) {
    auto c = MiniCpm3Catalog();
    auto t = std::find_if(c.tensors.begin(), c.tensors.end(),
                          [&](const auto &t) { return t.name == name; });
    ASSERT_NE(t, c.tensors.end());
    --t->normalized_extents[0];
    model::ModelDescriptor out;
    out.family = "prior";
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &out, &error)) << name;
    EXPECT_EQ(out.family, "prior");
  }
}
#ifdef LOOMIFY_MINICPM3_REAL_ASSETS
TEST(MiniCpm3RealAssets, AllOriginalRecordsAndBoundedCapacities) {
  const char *path = std::getenv("HRX_MINICPM3_GGUF");
  ASSERT_NE(path, nullptr);
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file);
  model::GgufCatalog c;
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &c, &error)) << error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_EQ(c.tensors.size(), 748u);
  ASSERT_EQ(m.layers.size(), 62u);
  for (auto rows : {1u, 8u, 65u}) {
    ConfigurationFacts f;
    ASSERT_TRUE(DeriveConfiguration(m, path, {rows, 4096}, &f, &error))
        << error;
    std::set<std::string> names;
    for (const auto &b : f.parameters) {
      const auto *t = model::FindTensor(c, b.tensor.name);
      ASSERT_NE(t, nullptr);
      EXPECT_EQ(b.tensor.normalized_extents, t->normalized_extents);
      EXPECT_EQ(b.tensor.storage_type, t->storage_type);
      EXPECT_EQ(b.tensor.byte_size, t->byte_size);
      EXPECT_EQ(b.tensor.absolute_offset, t->absolute_offset);
      names.insert(b.tensor.name);
    }
    EXPECT_EQ(names.size(), c.tensors.size());
  }
}
#endif
} // namespace
} // namespace hrx::loomify_gguf
