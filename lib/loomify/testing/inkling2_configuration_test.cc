// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/testing/platform_fixture.h"
#include "lib/loomify/architectures/ordinary_decoder.h"
#include "tools/model/testing/inkling2_fixture.h"
#include "gtest/gtest.h"
#include <cstdio>
#include <cstdlib>
#include <set>
#include <algorithm>
#include <vector>
#include <limits>

namespace hrx::loomify_gguf::internal {
namespace {
TEST(PlatformMaterialization, inkling2) {
  ::hrx::loomify_gguf::testing::CheckPlatformMaterialization(
      model::testing::Inkling2Catalog());
}
#ifdef LOOMIFY_INKLING2_REAL_ASSETS

TEST(Inkling2Configuration, ActualHeaderAndAllBindings) {
  const char *path = std::getenv("LOOMIFY_TEST_INKLING2_GGUF");
  ASSERT_NE(path, nullptr);
  FILE *file = std::fopen(path, "rb");
  ASSERT_NE(file, nullptr);
  model::GgufCatalog catalog;
  std::string error;
  const bool read = model::ReadGgufCatalog(file, &catalog, &error);
  std::fclose(file);
  ASSERT_TRUE(read) << error;
  ASSERT_EQ(catalog.tensors.size(), 744u);
  model::ModelDescriptor descriptor;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  for (const ConfigurationSettings &settings :
       {ConfigurationSettings{128, 512}, ConfigurationSettings{512, 4096}}) {
    ConfigurationFacts facts;
    ASSERT_TRUE(EmitArchitecture(descriptor, "immutable-input", settings,
                                 &facts, &error))
        << error;
    EXPECT_EQ(facts.parameters.size(), 744u);
    for (const auto &binding : facts.parameters) {
      const auto *tensor = model::FindTensor(catalog, binding.tensor.name);
      ASSERT_NE(tensor, nullptr);
      EXPECT_EQ(binding.tensor.absolute_offset, tensor->absolute_offset);
      EXPECT_EQ(binding.tensor.byte_size, tensor->byte_size);
      EXPECT_EQ(binding.tensor.storage_type, tensor->storage_type);
    }
  }
}
#endif
TEST(Inkling2Configuration, ExactPhysicalBindingsAndChronologicalState) {
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(
      model::LoadModelDescriptor(model::testing::Inkling2Catalog(), &m, &error))
      << error;
  for (const auto t : {1u, 128u, 512u}) {
    ConfigurationFacts facts;
    ASSERT_TRUE(EmitArchitecture(m, "synthetic", {t, 4096}, &facts, &error))
        << error;
    EXPECT_EQ(facts.specialized_decode, t > 1);
    EXPECT_EQ(facts.parameters.size(), 744u);
    const uint64_t history = std::max<uint64_t>(t, 129);
    const uint64_t history_origin = (768 + 4 * history + 255) / 256 * 256;
    const uint64_t cache_base = history_origin + 3833856;
    for (const auto &[key, value] :
         std::vector<std::pair<const char *, uint64_t>>{
             {"inkling2.convolution.history_base", history_origin},
             {"loomify.serving.recurrent_origin", history_origin},
             {"loomify.serving.recurrent_bytes", 3833856},
             {"loomify.attention.cache_base", cache_base},
             {"loomify.serving.cache_base", cache_base}}) {
      EXPECT_NE(facts.source.find(std::string("@") + key + " = " +
                                  std::to_string(value) + " : "),
                std::string::npos)
          << key;
    }
    std::set<std::string> identities;
    uint32_t scales = 0;
    for (const auto &binding : facts.parameters) {
      EXPECT_TRUE(identities.insert(binding.tensor.name).second);
      EXPECT_EQ(binding.source_asset, "synthetic");
      if (binding.role == "expert_gate_up_scale" ||
          binding.role == "expert_down_scale") {
        ++scales;
        ASSERT_TRUE(binding.layer);
        EXPECT_LT(*binding.layer, 20u);
      }
    }
    EXPECT_EQ(scales, 40u);
    EXPECT_NE(facts.source.find("@inkling2.model.logical_layer_count = 48"),
              std::string::npos);
    EXPECT_NE(facts.source.find("@loomify.serving.layer_count = 48"),
              std::string::npos);
    EXPECT_NE(facts.source.find("@loomify.model.vocabulary_size = 200058"),
              std::string::npos);
    EXPECT_NE(
        facts.source.find("@inkling2.model.padded_vocabulary_size = 201024"),
        std::string::npos);
    EXPECT_NE(facts.source.find("@inkling2.convolution.slot_bytes = 79872"),
              std::string::npos);
  }
}

TEST(Inkling2Configuration,
     RejectsMalformedFactsWithoutPublishingPartialOutput) {
  model::ModelDescriptor original;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(model::testing::Inkling2Catalog(),
                                         &original, &error))
      << error;
  for (int mutation = 0; mutation < 17; ++mutation) {
    auto m = original;
    ConfigurationSettings settings{128, 512};
    switch (mutation) {
    case 0:
      m.layers[0].tensors[0].tensor.rank = 3;
      break;
    case 1:
      m.layers[0].tensors[0].tensor.byte_size--;
      break;
    case 2:
      m.layers[0].tensors[0].tensor.storage_type = 12;
      break;
    case 3:
      m.layers[0].tensors.pop_back();
      break;
    case 4:
      m.globals[0].tensor.absolute_offset = m.globals[1].tensor.absolute_offset;
      break;
    case 5:
      m.inkling2->loop_passes = 2;
      break;
    case 6:
      m.inkling2->padded_vocabulary_size = 200058;
      break;
    case 7:
      m.inkling2->situ_beta = 1;
      break;
    case 8:
      m.layers[5].attention_window = 1024;
      break;
    case 9:
      m.layers[0].query_heads = 16;
      break;
    case 10:
      m.routed_experts->experts_per_token = 4;
      break;
    case 11:
      settings.token_capacity = 513;
      break;
    case 12:
      settings.context_capacity = 4097;
      break;
    case 13:
      settings.context_capacity = 127;
      break;
    case 14:
      settings.token_capacity = 0;
      break;
    case 15:
      m.globals[0].tensor.name = "bad.weight";
      break;
    case 16:
      m.globals[0].tensor.absolute_offset = UINT64_MAX;
      break;
    }
    ConfigurationFacts result;
    result.source = "untouched";
    EXPECT_FALSE(EmitArchitecture(m, "synthetic", settings, &result, &error))
        << mutation;
    EXPECT_FALSE(error.empty()) << mutation;
    EXPECT_EQ(result.source, "untouched") << mutation;
    EXPECT_TRUE(result.parameters.empty()) << mutation;
  }
}
TEST(Inkling2Configuration, RawEpsilonRemainsAdmittedWithFixedNumericalPolicy) {
  ConfigurationFacts baseline;
  for (const auto epsilon : {1e-6, 1e-3, 1e-12}) {
    auto catalog = model::testing::Inkling2Catalog();
    for (auto &field : catalog.metadata)
      if (field.key == "inkling2_loop.attention.layer_norm_rms_epsilon")
        field.scalar = epsilon;
    model::ModelDescriptor descriptor;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
        << error;
    EXPECT_DOUBLE_EQ(descriptor.rms_epsilon, epsilon);
    ConfigurationFacts facts;
    ASSERT_TRUE(
        EmitArchitecture(descriptor, "fixture", {17, 512}, &facts, &error))
        << error;
    if (epsilon == 1e-6)
      baseline = facts;
    EXPECT_TRUE(facts.source == baseline.source);
    EXPECT_DOUBLE_EQ(descriptor.rms_epsilon, epsilon);
  }
}

TEST(Inkling2Configuration, VocabularyAndPairedExpertCodecsNeedNoSourceEdits) {
  for (const auto V : {256u, 1025u, 262144u}) {
    auto catalog =
        model::testing::Inkling2Catalog(V - 1, V, V == 1025 ? 24 : 0);
    model::ModelDescriptor m;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &m, &error)) << error;
    ConfigurationFacts facts;
    ASSERT_TRUE(EmitArchitecture(m, "variant", {17, 512}, &facts, &error))
        << error;
    EXPECT_EQ(m.vocabulary_size, V - 1);
    EXPECT_EQ(facts.parameters.size(), V == 1025 ? 752u : 704u);
    EXPECT_NE(facts.source.find("@loomify.model.vocabulary_size = " +
                                std::to_string(V - 1)),
              std::string::npos);
    EXPECT_NE(facts.source.find("@qwen38.greedy_argmax.output_capacity = " +
                                std::to_string(V)),
              std::string::npos);
  }
}
TEST(Inkling2Configuration, SelectedVocabularyAndCodecBoundsAreTransactional) {
  for (int mutation = 0; mutation != 11; ++mutation) {
    auto catalog = mutation == 2 ? model::testing::Inkling2Catalog(254, 255)
                   : mutation == 3
                       ? model::testing::Inkling2Catalog(262144, 262145)
                       : model::testing::Inkling2Catalog();
    model::ModelDescriptor m;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &m, &error)) << error;
    if (mutation == 0)
      m.vocabulary_size = 0;
    if (mutation == 1)
      m.vocabulary_size = 201025;
    if (mutation == 2)
      m.inkling2->padded_vocabulary_size = 255;
    if (mutation == 3)
      m.inkling2->padded_vocabulary_size = 262145;
    if (mutation == 4)
      m.rms_epsilon = std::numeric_limits<double>::infinity();
    auto &bindings = m.layers[20].tensors;
    auto down =
        std::find_if(bindings.begin(), bindings.end(),
                     [](const auto &b) { return b.role == "expert_down"; });
    if (mutation == 5)
      down->tensor.storage_type = 40;
    if (mutation == 6)
      down->tensor.storage_type = 12;
    if (mutation == 7)
      bindings.push_back(bindings.front());
    if (mutation == 8)
      m.globals[1].tensor.rank = 2;
    if (mutation == 9)
      m.layers[0].tensors.back().tensor.byte_size--;
    if (mutation == 10)
      m.inkling2.reset();
    ConfigurationFacts facts;
    facts.source = "unchanged";
    EXPECT_FALSE(EmitArchitecture(m, "variant", {17, 512}, &facts, &error))
        << mutation;
    EXPECT_FALSE(error.empty()) << mutation;
    EXPECT_EQ(facts.source, "unchanged") << mutation;
    EXPECT_TRUE(facts.parameters.empty()) << mutation;
  }
}
} // namespace
} // namespace hrx::loomify_gguf::internal
