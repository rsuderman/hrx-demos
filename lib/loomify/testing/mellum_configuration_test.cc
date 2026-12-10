// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/testing/platform_fixture.h"
#include "lib/loomify/configuration.h"
#include "lib/loomify/testing/mellum_fixture.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <set>
namespace hrx::loomify_gguf {
namespace {
[[maybe_unused]] model::MetadataRecord &Field(model::GgufCatalog &c,
                                              const std::string &key) {
  auto i = std::find_if(c.metadata.begin(), c.metadata.end(),
                        [&](const auto &f) { return f.key == key; });
  if (i == c.metadata.end())
    std::abort();
  return *i;
}
model::TensorBinding &Binding(model::ModelDescriptor &m,
                              const std::string &role, size_t layer = 0) {
  auto &b = m.layers[layer].tensors;
  auto i = std::find_if(b.begin(), b.end(),
                        [&](const auto &v) { return v.role == role; });
  if (i == b.end())
    std::abort();
  return *i;
}
void ExpectPreserved(const model::GgufCatalog &c, const ConfigurationFacts &f) {
  ASSERT_EQ(f.parameters.size(), c.tensors.size());
  std::set<std::string> names;
  for (const auto &p : f.parameters) {
    EXPECT_TRUE(names.insert(p.tensor.name).second);
    const auto *t = model::FindTensor(c, p.tensor.name);
    ASSERT_NE(t, nullptr);
    EXPECT_EQ(p.tensor.rank, t->rank);
    EXPECT_EQ(p.tensor.normalized_extents, t->normalized_extents);
    EXPECT_EQ(p.tensor.absolute_offset, t->absolute_offset);
    EXPECT_EQ(p.tensor.byte_size, t->byte_size);
    EXPECT_EQ(p.tensor.storage_type, t->storage_type);
  }
}
#ifndef LOOMIFY_MELLUM_REAL_ASSETS
TEST(PlatformMaterialization, mellum) {
  std::string materialized;
  ::hrx::loomify_gguf::testing::CheckPlatformMaterialization(
      testing::mellum::Catalog(), &materialized);
  // The actual generated family closure retains softmax routing, its fixed
  // three-wave mixed-codec gate/up schedule, and the separate residual add.
  for (const char *kernel :
       {"llm.routing.softmax_topk", "llm.experts.pack_split_q8_small",
        "llm.experts.indexed_swiglu_w3_small",
        "llm.experts.indexed_down_w1_small", "llm.routing.weighted_topk"})
    EXPECT_NE(materialized.find(std::string("kernel.launch @") + kernel + "["),
              std::string::npos)
        << kernel;
  EXPECT_EQ(
      materialized.find("kernel.launch @llm.routing.weighted_topk_residual["),
      std::string::npos);
  EXPECT_EQ(
      materialized.find("kernel.launch @llm.routing.weighted_topk_seeded["),
      std::string::npos);
}
TEST(PlatformMaterialization, mellumGroupedPrefillPreservesSmallDecode) {
  {
    std::string ir;
    testing::CheckPlatformMaterialization(testing::mellum::Catalog(), &ir, 256);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.group64_counts_large["),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.group64_scatter_large["),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.pack_split_q8_small["),
              std::string::npos);
  }
}

TEST(MellumConfiguration, PreservesOriginalRankThreeAndLayerSchedule) {
  auto c = testing::mellum::Catalog();
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_EQ(m.layers.size(), 6u);
  ASSERT_TRUE(m.routed_experts);
  EXPECT_EQ(m.routed_experts->feed_forward_width, 896u);
  EXPECT_EQ(m.layers[0].feed_forward_width, 7168u);
  EXPECT_EQ(m.rope.original_context, 8192u);
  EXPECT_FLOAT_EQ(m.rope.yarn_amplitude, 1.2772588729858398f);
  for (size_t i = 0; i < m.layers.size(); ++i) {
    EXPECT_EQ(m.layers[i].attention_window, i % 4 == 3 ? 0u : 1024u);
    EXPECT_EQ(Binding(m, "expert_down", i).tensor.rank, 3u);
    EXPECT_EQ(Binding(m, "expert_down", i).tensor.normalized_extents[0], 896);
  }
  for (uint32_t rows : {1, 17, 128}) {
    ConfigurationFacts f;
    ASSERT_TRUE(
        DeriveConfiguration(m, "fixture.gguf", {rows, 1152}, &f, &error))
        << error;
    ExpectPreserved(c, f);
    EXPECT_NE(f.source.find("@loomify.model.hidden_size = 2304"),
              std::string::npos);
    EXPECT_NE(f.source.find("@loomify.model.rope_amplitude = 1.277"),
              std::string::npos);
    EXPECT_NE(f.source.find("@loomify.config.layer_window"), std::string::npos);
    EXPECT_NE(f.source.find("@loomify.config.layer_experts"),
              std::string::npos);
  }
}
TEST(MellumConfiguration, UnusedResolvedLayerAnnotationsKeepSameFacts) {
  model::ModelDescriptor original;
  std::string error;
  ASSERT_TRUE(
      model::LoadModelDescriptor(testing::mellum::Catalog(), &original, &error))
      << error;
  ConfigurationFacts expected;
  ASSERT_TRUE(
      DeriveConfiguration(original, "same", {17, 1152}, &expected, &error))
      << error;
  for (bool absent : {false, true}) {
    auto descriptor = original;
    descriptor.training_context = 0;
    for (auto &layer : descriptor.layers) {
      layer.rope_enabled = !absent;
      if (absent) {
        layer.attention_ordinal.reset();
        layer.recurrent_ordinal.reset();
        layer.convolution_ordinal.reset();
      } else {
        layer.attention_ordinal = layer.index + 42;
        layer.recurrent_ordinal = layer.index + 43;
        layer.convolution_ordinal = layer.index + 44;
      }
    }
    ConfigurationFacts facts;
    ASSERT_TRUE(
        DeriveConfiguration(descriptor, "same", {17, 1152}, &facts, &error))
        << error;
    EXPECT_EQ(facts.source, expected.source);
    testing::CheckPlatformMaterialization(descriptor);
  }
}
TEST(MellumConfiguration, OperationVariantsNeedOnlyCatalogFacts) {
  for (bool larger : {false, true}) {
    auto catalog = testing::mellum::Catalog(larger ? 6 : 2);
    const uint64_t vocabulary = larger ? 262144 : 32768;
    Field(catalog, "tokenizer.ggml.tokens").element_count = vocabulary;
    uint64_t next = 4096;
    for (auto &tensor : catalog.tensors) {
      if (tensor.name == "token_embd.weight" ||
          tensor.name == "output.weight") {
        tensor.normalized_extents[1] = vocabulary;
        if (tensor.name == "output.weight")
          tensor.storage_type = larger ? 8 : 14;
        ASSERT_TRUE(model::EncodedTensorByteSize(
            tensor.storage_type, tensor.normalized_extents[0], vocabulary,
            &tensor.byte_size));
      }
      tensor.absolute_offset = next;
      next += (tensor.byte_size + 31) / 32 * 32;
    }
    model::ModelDescriptor descriptor;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
        << error;
    ConfigurationFacts facts;
    ASSERT_TRUE(
        DeriveConfiguration(descriptor, "variant", {17, 1152}, &facts, &error))
        << error;
    ExpectPreserved(catalog, facts);
    testing::CheckPlatformMaterialization(descriptor);
  }
}
// Header-only variants describe their own encoded spans; no real checkpoint
// bytes are reinterpreted. The expected head policy is the old profile0 policy.
TEST(MellumConfiguration, SharedHeadPreservesEveryAdmittedEncodingClass) {
  for (uint32_t tag : {0u, 1u, 2u, 3u, 6u, 7u, 8u, 11u, 12u, 13u, 14u, 20u, 21u,
                       22u, 23u, 30u, 41u}) {
    SCOPED_TRACE(tag);
    auto catalog = testing::mellum::Catalog(2);
    Field(catalog, "tokenizer.ggml.tokens").element_count = 32768;
    uint64_t next = 4096;
    for (auto &tensor : catalog.tensors) {
      if (tensor.name == "token_embd.weight" ||
          tensor.name == "output.weight") {
        tensor.normalized_extents[1] = 32768;
        if (tensor.name == "output.weight")
          tensor.storage_type = tag;
        ASSERT_TRUE(model::EncodedTensorByteSize(tensor.storage_type, 2304,
                                                 32768, &tensor.byte_size));
      }
      tensor.absolute_offset = next;
      next += (tensor.byte_size + 31) / 32 * 32;
    }
    model::ModelDescriptor descriptor;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
        << error;
    ConfigurationFacts facts;
    ASSERT_TRUE(DeriveConfiguration(descriptor, "header-only", {17, 1152},
                                    &facts, &error))
        << error;
    ExpectPreserved(catalog, facts);
    const bool raw = tag == 0 || tag == 1 || tag == 30;
    const bool compatible = tag == 12 || tag == 14;
    const auto mode = raw ? 3 : compatible ? 0 : 1;
    EXPECT_NE(facts.source.find("@loomify.model.output_arithmetic = " +
                                std::to_string(mode) + " : index"),
              std::string::npos);
    if (raw || compatible || tag == 8) {
      std::string ir;
      testing::CheckPlatformMaterialization(descriptor, &ir);
      const auto begin =
          ir.find("kernel.launch @llm.decoder.output_norm_last[");
      ASSERT_NE(begin, std::string::npos);
      const auto end = ir.find(
          "kernel.launch @qwen38_greedy_argmax_partial_rows_f32[", begin);
      ASSERT_NE(end, std::string::npos);
      const auto head = ir.substr(begin, end - begin);
      EXPECT_EQ(
          head.find("kernel.launch @ggml_quantize_q8_1_x4_qk_compat_f32[") !=
              std::string::npos,
          compatible);
      EXPECT_EQ(head.find("kernel.launch @ggml_quantize_q8_1_x4_f32[") !=
                    std::string::npos,
                !raw && !compatible);
    }
  }
}
TEST(MellumConfiguration, SharedCompatibleHeadKeepsVocabularyBoundary) {
  model::ModelDescriptor original;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(testing::mellum::Catalog(2), &original,
                                         &error))
      << error;
  for (uint64_t vocabulary : {262144u, 262145u, 262208u}) {
    auto descriptor = original;
    descriptor.vocabulary_size = vocabulary;
    for (auto &binding : descriptor.globals) {
      if (binding.role == "token_embedding" || binding.role == "output") {
        auto &tensor = binding.tensor;
        tensor.normalized_extents[1] = vocabulary;
        if (binding.role == "output")
          tensor.storage_type = 14;
        ASSERT_TRUE(model::EncodedTensorByteSize(
            tensor.storage_type, 2304, vocabulary, &tensor.byte_size));
      }
    }
    ConfigurationFacts facts;
    facts.source = "preserved";
    if (vocabulary == 262144) {
      ASSERT_TRUE(DeriveConfiguration(descriptor, "boundary", {17, 1152},
                                      &facts, &error))
          << error;
      std::string ir;
      testing::CheckPlatformMaterialization(descriptor, &ir);
      const auto begin =
          ir.find("kernel.launch @llm.decoder.output_norm_last[");
      ASSERT_NE(begin, std::string::npos);
      const auto end = ir.find(
          "kernel.launch @qwen38_greedy_argmax_partial_rows_f32[", begin);
      ASSERT_NE(end, std::string::npos);
      EXPECT_NE(
          ir.substr(begin, end - begin)
              .find("kernel.launch @ggml_quantize_q8_1_x4_qk_compat_f32["),
          std::string::npos);
    } else {
      EXPECT_FALSE(DeriveConfiguration(descriptor, "boundary", {17, 1152},
                                       &facts, &error));
      EXPECT_EQ(facts.source, "preserved");
      EXPECT_FALSE(error.empty());
    }
  }
}
TEST(MellumConfiguration, MaterializesAlternateAttentionGeometryAndFormats) {
  testing::CheckPlatformMaterialization(
      testing::mellum::Catalog(6, 24, 4, 768, true));
}
TEST(MellumConfiguration, RejectsUnsupportedOrMalformedFactsTransactionally) {
  const auto c = testing::mellum::Catalog();
  model::ModelDescriptor original;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &original, &error)) << error;
  for (int test = 0; test < 30; ++test) {
    SCOPED_TRACE(test);
    auto m = original;
    ConfigurationSettings s{17, 1152};
    switch (test) {
    case 0:
      m.family = "other";
      break;
    case 1:
      m.embedding_width = 2048;
      break;
    case 2:
      m.routed_experts->feed_forward_width = 768;
      break;
    case 3:
      m.routed_experts->expert_count = 128;
      break;
    case 4:
      m.routed_experts->experts_per_token = 5;
      break;
    case 5:
      m.routed_experts->shared_feed_forward_width = 896;
      break;
    case 6:
      m.key_head_width = 64;
      break;
    case 7:
      s.context_capacity = 131073;
      break;
    case 8:
      m.rope.scaling_kind = "linear";
      break;
    case 9:
      m.rope.yarn_amplitude = std::numeric_limits<float>::quiet_NaN();
      break;
    case 10:
      m.layers[0].attention_window = 262145;
      break;
    case 11:
      m.layers[1].rope_base = 10000;
      break;
    case 12:
      m.layers[3].rope_base = 10000;
      break;
    case 13:
      Binding(m, "expert_down").tensor.storage_type = 12;
      break;
    case 14:
      Binding(m, "expert_gate").tensor.rank = 2;
      break;
    case 15:
      --Binding(m, "expert_up").tensor.byte_size;
      break;
    case 16:
      Binding(m, "expert_router").tensor.normalized_extents[1] = 128;
      break;
    case 17:
      Binding(m, "query").tensor.storage_type = 12;
      break;
    case 18:
      Binding(m, "query_norm").tensor.normalized_extents[0] = 256;
      break;
    case 19:
      m.output_tied_to_embedding = true;
      break;
    case 20:
      m.rope.original_context = 0;
      break;
    case 21:
      m.rope.yarn_low = std::numeric_limits<float>::quiet_NaN();
      break;
    case 22:
      m.rope.yarn_high = std::numeric_limits<float>::infinity();
      break;
    case 23:
      m.rope.yarn_low = -1;
      break;
    case 24:
      m.rope.yarn_low = m.rope.yarn_high + 1;
      break;
    case 25:
      m.rope.yarn_high = 128;
      break;
    case 26:
      m.rope.yarn_high = std::numeric_limits<float>::quiet_NaN();
      break;
    case 27:
      m.vocabulary_size = 262145;
      for (auto &binding : m.globals)
        if (binding.role == "token_embedding" || binding.role == "output") {
          binding.tensor.normalized_extents[1] = m.vocabulary_size;
          ASSERT_TRUE(model::EncodedTensorByteSize(
              binding.tensor.storage_type, m.embedding_width, m.vocabulary_size,
              &binding.tensor.byte_size));
        }
      break;
    case 28:
      for (auto &layer : m.layers)
        if (layer.attention_window)
          layer.rope_base = 1;
      break;
    case 29:
      for (auto &binding : m.globals)
        if (binding.role == "token_embedding") {
          binding.tensor.storage_type = 0;
          ASSERT_TRUE(model::EncodedTensorByteSize(0, m.embedding_width,
                                                   m.vocabulary_size,
                                                   &binding.tensor.byte_size));
        }
      break;
    }
    ConfigurationFacts f;
    f.source = "preserved";
    EXPECT_FALSE(DeriveConfiguration(m, "fixture.gguf", s, &f, &error));
    EXPECT_EQ(f.source, "preserved");
    EXPECT_FALSE(error.empty());
  }
}
TEST(MellumReader, RejectsMalformedScheduleRolesAndRoutingTransactionally) {
  for (int test = 0; test < 15; ++test) {
    SCOPED_TRACE(test);
    auto c = testing::mellum::Catalog();
    auto &pattern = Field(c, "mellum.attention.sliding_window_pattern");
    switch (test) {
    case 0:
      pattern.element_type = 4;
      break;
    case 1:
      --pattern.element_count;
      break;
    case 2:
      pattern.elements.pop_back();
      break;
    case 3:
      pattern.elements_omitted = true;
      break;
    case 4:
      pattern.elements[0] = uint64_t{1};
      break;
    case 5:
      pattern.key = "mellum.absent";
      break;
    case 6:
      c.metadata.push_back({"mellum.expert_shared_count", 4, uint64_t{1}});
      break;
    case 7:
      c.metadata.push_back({"mellum.expert_weights_norm", 7, false});
      break;
    case 8:
      c.metadata.push_back({"mellum.expert_gating_func", 4, uint64_t{2}});
      break;
    case 9:
      c.metadata.push_back({"mellum.expert_weights_scale", 6, 2.0});
      break;
    case 10: {
      auto &t =
          *std::find_if(c.tensors.begin(), c.tensors.end(), [](const auto &t) {
            return t.name == "blk.0.ffn_up_exps.weight";
          });
      t.rank = 2;
      break;
    }
    case 11:
      c.tensors.erase(
          std::find_if(c.tensors.begin(), c.tensors.end(), [](const auto &t) {
            return t.name == "blk.0.attn_q_norm.weight";
          }));
      break;
    case 12:
      Field(c, "mellum.attention.sliding_window").key = "absent.window";
      break;
    case 13:
      Field(c, "mellum.rope.freq_base_swa").key = "absent.local_base";
      break;
    case 14:
      Field(c, "mellum.context_length").key = "absent.context";
      break;
    }
    model::ModelDescriptor m;
    m.name = "preserved";
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error));
    EXPECT_EQ(m.name, "preserved");
    EXPECT_FALSE(error.empty());
  }
}
#else
TEST(MellumRealAssets, AllOriginalTensorsAndSixFormatClasses) {
  const char *path = std::getenv("HRX_MELLUM_GGUF");
  ASSERT_TRUE(path && *path)
      << "manual real-asset target requires HRX_MELLUM_GGUF";
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file);
  ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
  model::GgufCatalog c;
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &c, &error)) << error;
  ASSERT_EQ(c.tensors.size(), 339u);
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_EQ(m.layers.size(), 28u);
  ASSERT_EQ(m.embedding_width, 2304u);
  ASSERT_EQ(m.vocabulary_size, 98304u);
  ASSERT_TRUE(m.routed_experts);
  EXPECT_EQ(m.routed_experts->feed_forward_width, 896u);
  std::set<std::array<uint32_t, 3>> tuples;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    EXPECT_EQ(m.layers[i].attention_window, i % 4 == 3 ? 0u : 1024u);
    tuples.insert({Binding(m, "expert_gate", i).tensor.storage_type,
                   Binding(m, "expert_up", i).tensor.storage_type,
                   Binding(m, "expert_down", i).tensor.storage_type});
  }
  EXPECT_EQ(tuples, (std::set<std::array<uint32_t, 3>>{{12, 12, 6},
                                                       {12, 12, 8},
                                                       {12, 13, 6},
                                                       {12, 14, 6},
                                                       {12, 14, 8},
                                                       {14, 8, 8}}));
  for (uint32_t rows : {1, 17, 128}) {
    ConfigurationFacts f;
    ASSERT_TRUE(DeriveConfiguration(m, path, {rows, 1152}, &f, &error))
        << error;
    ExpectPreserved(c, f);
  }
}
#endif
} // namespace
} // namespace hrx::loomify_gguf
