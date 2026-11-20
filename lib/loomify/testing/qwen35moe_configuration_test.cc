// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/configuration.h"
#include "tools/model/model_descriptor.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <memory>
namespace hrx::loomify_gguf {
namespace {
model::GgufCatalog Catalog() {
  model::GgufCatalog c;
  c.architecture = "qwen35moe";
  auto integer = [&](const char *key, uint64_t value) {
    c.metadata.push_back({std::string("qwen35moe.") + key, 4, value});
  };
  for (auto [key, value] : std::vector<std::pair<const char *, uint64_t>>{
           {"block_count", 40},
           {"embedding_length", 2048},
           {"context_length", 262144},
           {"vocab_size", 248320},
           {"attention.head_count", 16},
           {"attention.head_count_kv", 2},
           {"attention.key_length", 256},
           {"attention.value_length", 256},
           {"expert_count", 256},
           {"expert_used_count", 8},
           {"expert_feed_forward_length", 512},
           {"expert_shared_feed_forward_length", 512},
           {"ssm.conv_kernel", 4},
           {"ssm.inner_size", 4096},
           {"ssm.state_size", 128},
           {"ssm.group_count", 16},
           {"ssm.time_step_rank", 32},
           {"rope.dimension_count", 64}})
    integer(key, value);
  c.metadata.push_back({"qwen35moe.attention.layer_norm_rms_epsilon", 6, 1e-6});
  c.metadata.push_back({"qwen35moe.rope.freq_base", 6, 1e7});
  model::MetadataRecord sections;
  sections.key = "qwen35moe.rope.dimension_sections";
  sections.source_type = 9;
  sections.element_type = 4;
  sections.element_count = 4;
  for (uint64_t v : {11, 11, 10, 0})
    sections.elements.push_back(v);
  c.metadata.push_back(sections);
  uint64_t next = 4096;
  auto tensor = [&](std::string name, uint32_t tag, uint64_t k, uint64_t n = 1,
                    uint64_t x = 1) {
    model::TensorRecord t;
    t.name = std::move(name);
    t.rank = x != 1 ? 3 : n != 1 ? 2 : 1;
    t.normalized_extents = {int64_t(k), int64_t(n), int64_t(x), 1};
    t.storage_type = tag;
    t.byte_size = tag == 0   ? k * n * x * 4
                  : tag == 8 ? k / 32 * n * x * 34
                             : k / 256 * n * x * 144;
    t.absolute_offset = next;
    next += (t.byte_size + 31) / 32 * 32;
    c.tensors.push_back(t);
  };
  tensor("token_embd.weight", 12, 2048, 248320);
  tensor("output.weight", 8, 2048, 248320);
  tensor("output_norm.weight", 0, 2048);
  for (unsigned i = 0; i < 40; ++i) {
    auto p = "blk." + std::to_string(i) + ".";
    tensor(p + "attn_norm.weight", 0, 2048);
    tensor(p + "post_attention_norm.weight", 0, 2048);
    tensor(p + "ffn_gate_inp.weight", 0, 2048, 256);
    tensor(p + "ffn_gate_exps.weight", 12, 2048, 512, 256);
    tensor(p + "ffn_up_exps.weight", 12, 2048, 512, 256);
    tensor(p + "ffn_down_exps.weight", 12, 512, 2048, 256);
    tensor(p + "ffn_gate_shexp.weight", 8, 2048, 512);
    tensor(p + "ffn_up_shexp.weight", 8, 2048, 512);
    tensor(p + "ffn_down_shexp.weight", 8, 512, 2048);
    tensor(p + "ffn_gate_inp_shexp.weight", 0, 2048);
    if ((i + 1) % 4) {
      tensor(p + "attn_qkv.weight", 8, 2048, 8192);
      tensor(p + "attn_gate.weight", 8, 2048, 4096);
      tensor(p + "ssm_conv1d.weight", 0, 4, 8192);
      tensor(p + "ssm_dt.bias", 0, 32);
      tensor(p + "ssm_a", 0, 32);
      tensor(p + "ssm_alpha.weight", 8, 2048, 32);
      tensor(p + "ssm_beta.weight", 8, 2048, 32);
      tensor(p + "ssm_norm.weight", 0, 128);
      tensor(p + "ssm_out.weight", 8, 4096, 2048);
    } else {
      tensor(p + "attn_q.weight", 8, 2048, 8192);
      tensor(p + "attn_k.weight", 8, 2048, 512);
      tensor(p + "attn_v.weight", 8, 2048, 512);
      tensor(p + "attn_output.weight", 8, 4096, 2048);
      tensor(p + "attn_q_norm.weight", 0, 256);
      tensor(p + "attn_k_norm.weight", 0, 256);
    }
  }
  return c;
}
void Relayout(model::GgufCatalog &c) {
  uint64_t next = 4096;
  for (auto &t : c.tensors) {
    const auto elements = uint64_t(t.normalized_extents[0]) *
                          uint64_t(t.normalized_extents[1]) *
                          uint64_t(t.normalized_extents[2]);
    switch (t.storage_type) {
    case 0:
      t.byte_size = elements * 4;
      break;
    case 8:
      t.byte_size = elements / 32 * 34;
      break;
    case 12:
      t.byte_size = elements / 256 * 144;
      break;
    case 13:
      t.byte_size = elements / 256 * 176;
      break;
    case 14:
      t.byte_size = elements / 256 * 210;
      break;
    default:
      FAIL() << "unhandled fixture encoding";
    }
    t.absolute_offset = next;
    next += (t.byte_size + 31) / 32 * 32;
  }
  c.file_size = next;
}

TEST(Qwen35Moe, CorrelatedSiblingRoleTuplesRemainIndependentPerLayer) {
  const std::vector<std::array<uint32_t, 6>> tuples = {
      {12, 12, 12, 8, 8, 8},    {12, 12, 14, 12, 12, 14},
      {12, 12, 12, 12, 12, 12}, {12, 14, 14, 8, 8, 8},
      {12, 14, 13, 8, 8, 8},    {12, 14, 12, 8, 8, 8},
      {12, 12, 14, 8, 8, 8},    {14, 8, 8, 8, 8, 8},
      {12, 12, 12, 14, 14, 14}};
  const std::array<const char *, 6> roles = {
      "ffn_gate_exps.weight",  "ffn_up_exps.weight",  "ffn_down_exps.weight",
      "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"};
  auto c = Catalog();
  for (unsigned layer = 0; layer < 40; ++layer)
    for (size_t role = 0; role < roles.size(); ++role) {
      const auto name = "blk." + std::to_string(layer) + "." + roles[role];
      auto it = std::find_if(c.tensors.begin(), c.tensors.end(),
                             [&](const auto &t) { return t.name == name; });
      ASSERT_NE(it, c.tensors.end());
      it->storage_type = tuples[layer % tuples.size()][role];
    }
  Relayout(c);
  model::ModelDescriptor m;
  ConfigurationFacts f;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(DeriveConfiguration(m, "fixture", {17, 512}, &f, &error))
      << error;
  for (unsigned layer = 0; layer < 40; ++layer)
    for (size_t role = 0; role < roles.size(); ++role) {
      const auto name = "blk." + std::to_string(layer) + "." + roles[role];
      auto it =
          std::find_if(f.parameters.begin(), f.parameters.end(),
                       [&](const auto &p) { return p.tensor.name == name; });
      ASSERT_NE(it, f.parameters.end());
      EXPECT_EQ(it->tensor.storage_type, tuples[layer % tuples.size()][role]);
    }
}

TEST(Qwen35Moe, ReusedMtpExclusionPreservesFortyOrdinaryLayers) {
  auto c = Catalog();
  for (auto &field : c.metadata)
    if (field.key == "qwen35moe.block_count")
      field.scalar = uint64_t(41);
  c.metadata.push_back({"qwen35moe.nextn_predict_layers", 4, uint64_t(1)});
  // An auxiliary source tensor remains physical input, never an ordinary role.
  auto tail =
      *std::find_if(c.tensors.begin(), c.tensors.end(), [](const auto &t) {
        return t.name == "blk.0.ffn_down_exps.weight";
      });
  tail.name = "blk.40.ffn_down_exps.weight";
  c.tensors.push_back(tail);
  Relayout(c);
  model::ModelDescriptor m;
  ConfigurationFacts f;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(DeriveConfiguration(m, "fixture", {17, 512}, &f, &error))
      << error;
  EXPECT_EQ(m.stored_layer_count, 41u);
  EXPECT_EQ(m.layers.size(), 40u);
  EXPECT_EQ(f.parameters.size(), 733u);
  for (const auto &p : f.parameters)
    EXPECT_NE(p.tensor.name.find("blk.40."), 0u);
  c.metadata.back().scalar = uint64_t(41);
  EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error));
}

TEST(Qwen35Moe, ValidEncodedBytesCannotBypassRoleSpecificTypePolicy) {
  const std::vector<std::pair<const char *, uint32_t>> invalid = {
      {"ffn_gate_exps.weight", 8}, {"ffn_up_exps.weight", 13},
      {"ffn_down_exps.weight", 0}, {"ffn_gate_shexp.weight", 13},
      {"ffn_up_shexp.weight", 13}, {"ffn_down_shexp.weight", 13}};
  for (auto [suffix, tag] : invalid) {
    auto c = Catalog();
    const auto name = "blk.39." + std::string(suffix);
    auto it = std::find_if(c.tensors.begin(), c.tensors.end(),
                           [&](const auto &t) { return t.name == name; });
    ASSERT_NE(it, c.tensors.end());
    it->storage_type = tag;
    Relayout(c);
    model::ModelDescriptor m;
    ConfigurationFacts f;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
    EXPECT_FALSE(DeriveConfiguration(m, "fixture", {17, 512}, &f, &error))
        << suffix << " tag " << tag;
  }
}

TEST(Qwen35Moe, CompleteFactsPreserveHybridOrdinalsAndTrueExpertRanks) {
  auto c = Catalog();
  model::ModelDescriptor m;
  std::string error;
  ConfigurationFacts f;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(DeriveConfiguration(m, "fixture", {17, 512}, &f, &error))
      << error;
  ASSERT_EQ(m.layers.size(), 40u);
  ASSERT_TRUE(m.routed_experts);
  unsigned gdn = 0, attention = 0;
  for (auto &l : m.layers) {
    EXPECT_EQ(l.feed_forward_width, 512u);
    if ((l.index + 1) % 4)
      EXPECT_EQ(l.recurrent_ordinal, gdn++);
    else
      EXPECT_EQ(l.attention_ordinal, attention++);
    for (auto &t : l.tensors)
      if (t.role == "expert_gate") {
        EXPECT_EQ(t.tensor.rank, 3u);
        EXPECT_EQ(t.tensor.normalized_extents[2], 256);
        EXPECT_EQ(t.tensor.byte_size, 150994944u);
      }
  }
  EXPECT_EQ(gdn, 30u);
  EXPECT_EQ(attention, 10u);
  EXPECT_NE(f.source.find("@loomify.config.layer_experts"), std::string::npos);
  EXPECT_NE(f.source.find("@loomify.config.layer_shared_ffn"),
            std::string::npos);
  EXPECT_EQ(f.source.find("@loomify.config.layer_ffn("), std::string::npos);
  EXPECT_EQ(f.parameters.size(), 733u);
}
TEST(Qwen35Moe, MixedExpertDownFormatsPreserveEachLayerBinding) {
  auto c = Catalog();
  const std::string suffix = ".ffn_down_exps.weight";
  for (auto &t : c.tensors) {
    if (t.name.size() >= suffix.size() &&
        t.name.compare(t.name.size() - suffix.size(), suffix.size(), suffix) ==
            0) {
      const auto end = t.name.find('.', 4);
      const auto layer = std::stoul(t.name.substr(4, end - 4));
      t.storage_type = layer == 0 ? 12 : layer < 37 ? 13 : 14;
    }
  }
  uint64_t next = 4096;
  for (auto &t : c.tensors) {
    const uint64_t elements = uint64_t(t.normalized_extents[0]) *
                              uint64_t(t.normalized_extents[1]) *
                              uint64_t(t.normalized_extents[2]);
    const uint64_t block_bytes = t.storage_type == 13 ? 176 : 210;
    if (t.storage_type == 13 || t.storage_type == 14)
      t.byte_size = elements / 256 * block_bytes;
    t.absolute_offset = next;
    next += (t.byte_size + 31) / 32 * 32;
  }
  c.file_size = next;
  model::ModelDescriptor m;
  ConfigurationFacts f;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(DeriveConfiguration(m, "fixture", {17, 512}, &f, &error))
      << error;
  ASSERT_EQ(m.layers.size(), 40u);
  for (const auto &layer : m.layers) {
    const auto tag = layer.index == 0 ? 12u : layer.index < 37 ? 13u : 14u;
    const auto down =
        std::find_if(layer.tensors.begin(), layer.tensors.end(),
                     [](const auto &t) { return t.role == "expert_down"; });
    ASSERT_NE(down, layer.tensors.end());
    EXPECT_EQ(down->tensor.storage_type, tag);
    EXPECT_EQ(down->tensor.byte_size, uint64_t(512) * 2048 * 256 / 256 *
                                          (tag == 12   ? 144
                                           : tag == 13 ? 176
                                                       : 210));
  }
  EXPECT_EQ(f.parameters.size(), 733u);
}

TEST(Qwen35Moe, RejectsMissingRankExtentAndPerLayerEncodingChanges) {
  for (const char *suffix :
       {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
        "ffn_gate_inp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
        "ffn_down_shexp.weight", "ffn_gate_inp_shexp.weight"}) {
    auto c = Catalog();
    auto name = std::string("blk.39.") + suffix;
    auto it = std::find_if(c.tensors.begin(), c.tensors.end(),
                           [&](auto &t) { return t.name == name; });
    ASSERT_NE(it, c.tensors.end());
    c.tensors.erase(it);
    model::ModelDescriptor m;
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error)) << name;
  }
  for (int mutation = 0; mutation < 4; ++mutation) {
    auto c = Catalog();
    auto &t = *std::find_if(c.tensors.begin(), c.tensors.end(), [](auto &t) {
      return t.name == "blk.39.ffn_down_exps.weight";
    });
    if (mutation == 0)
      t.rank = 2;
    if (mutation == 1)
      t.normalized_extents[2] = 128;
    if (mutation == 2)
      t.byte_size--;
    if (mutation == 3)
      t.storage_type = 14;
    model::ModelDescriptor m;
    std::string error;
    ConfigurationFacts f;
    bool accepted = model::LoadModelDescriptor(c, &m, &error);
    if (accepted)
      accepted = DeriveConfiguration(m, "fixture", {}, &f, &error);
    EXPECT_FALSE(accepted) << mutation;
  }
}
TEST(Qwen35Moe, AcceptsDescriptorNormalizedScalarGateMatrix) {
  auto c = Catalog();
  for (auto &t : c.tensors)
    if (t.name == "blk.39.ffn_gate_inp_shexp.weight")
      t.rank = 2;
  model::ModelDescriptor m;
  ConfigurationFacts f;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  EXPECT_TRUE(DeriveConfiguration(m, "fixture", {}, &f, &error)) << error;
}
TEST(Qwen35Moe, RejectsEveryLateLayerRoleWithInvalidRankExtentTagOrRange) {
  for (const char *suffix :
       {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
        "ffn_gate_inp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
        "ffn_down_shexp.weight", "ffn_gate_inp_shexp.weight"})
    for (int mutation = 0; mutation < 5; ++mutation) {
      auto c = Catalog();
      auto name = std::string("blk.39.") + suffix;
      auto &t = *std::find_if(c.tensors.begin(), c.tensors.end(),
                              [&](auto &t) { return t.name == name; });
      if (mutation == 0)
        t.rank = 4;
      if (mutation == 1)
        t.normalized_extents[0]--;
      if (mutation == 2)
        t.byte_size--;
      if (mutation == 3)
        t.storage_type = 1;
      if (mutation == 4)
        t.absolute_offset = UINT64_MAX - 2;
      model::ModelDescriptor m;
      ConfigurationFacts f;
      std::string error;
      bool accepted = model::LoadModelDescriptor(c, &m, &error);
      if (accepted)
        accepted = DeriveConfiguration(m, "fixture", {}, &f, &error);
      EXPECT_FALSE(accepted) << name << " mutation " << mutation;
    }
}
TEST(Qwen35Moe, RejectsRoutedLayerCountsOutsideTheSelectedProfile) {
  auto c = Catalog();
  model::ModelDescriptor m;
  ConfigurationFacts f;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  m.layers.pop_back();
  EXPECT_FALSE(DeriveConfiguration(m, "fixture", {}, &f, &error));
}
TEST(Qwen35Moe, ExactAssetFactsWhenExplicitlySupplied) {
  auto path = std::getenv("LOOMIFY_QWEN35MOE_GGUF");
  if (!path)
    GTEST_SKIP() << "exact asset not supplied";
  model::GgufCatalog c;
  model::ModelDescriptor m;
  std::string error;
  ConfigurationFacts f;
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file);
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &c, &error)) << error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(DeriveConfiguration(m, path, {17, 512}, &f, &error)) << error;
  EXPECT_EQ(m.layers.size(), 40u);
  EXPECT_EQ(f.parameters.size(), 733u);
  ASSERT_GE(m.stored_layer_count, m.layers.size());
  size_t auxiliary_tensors = 0;
  for (const auto &tensor : c.tensors)
    for (auto layer = m.layers.size(); layer < m.stored_layer_count; ++layer)
      if (tensor.name.rfind("blk." + std::to_string(layer) + ".", 0) == 0) {
        ++auxiliary_tensors;
        EXPECT_EQ(std::count_if(f.parameters.begin(), f.parameters.end(),
                                [&](const auto &p) {
                                  return p.tensor.name == tensor.name;
                                }),
                  0);
        break;
      }
  EXPECT_EQ(c.tensors.size(), f.parameters.size() + auxiliary_tensors);
  EXPECT_EQ(auxiliary_tensors > 0, m.stored_layer_count > m.layers.size());
}
} // namespace
} // namespace hrx::loomify_gguf
