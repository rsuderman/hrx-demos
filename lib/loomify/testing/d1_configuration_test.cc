// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/testing/platform_fixture.h"
#include "lib/loomify/configuration.h"
#include "lib/loomify/gguf_model_builder.h"
#include "tools/model/testing/d1_fixture.h"
#include <algorithm>
#include <cstdlib>
#include <functional>
#include <limits>
#include <set>
#include <gtest/gtest.h>
namespace hrx::loomify_gguf {
namespace {
model::ModelDescriptor D1() {
  model::ModelDescriptor m;
  std::string error;
  if (!model::LoadModelDescriptor(model::testing::D1Catalog(), &m, &error))
    std::abort();
  return m;
}
model::TensorRecord &Tensor(model::ModelDescriptor &m, const char *role,
                            int layer = -1) {
  auto &bindings = layer < 0 ? m.globals : m.layers.at(layer).tensors;
  auto it = std::find_if(bindings.begin(), bindings.end(),
                         [&](const auto &b) { return b.role == role; });
  if (it == bindings.end())
    std::abort();
  return it->tensor;
}
TEST(PlatformMaterialization, d1) {
  ::hrx::loomify_gguf::testing::CheckPlatformMaterialization(D1());
}
TEST(D1Configuration, EmitsActualRolesTagsAndOnlyFiniteTaskState) {
  auto m = D1();
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(
      DeriveConfiguration(m, "fixture.gguf", {128, 512}, &facts, &error))
      << error;
  EXPECT_FALSE(facts.specialized_decode);
  EXPECT_NE(facts.source.find("@loomify.model.token_capacity = 512 : index"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@d1.packet.input_bytes = 27024 : offset"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@d1.packet.output_bytes = 1024 : offset"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@d1.model.temperature = "), std::string::npos);
  for (const char *absent :
       {"loomify.shortconv.history_base", "loomify.attention.cache_capacity",
        "loomify.serving.", "greedy_argmax"})
    EXPECT_EQ(facts.source.find(absent), std::string::npos) << absent;
  std::set<std::string> unique;
  for (const auto &p : facts.parameters) {
    EXPECT_EQ(p.source_asset, "fixture.gguf");
    const auto &expected =
        Tensor(m, p.role.c_str(), p.layer ? int(*p.layer) : -1);
    EXPECT_EQ(p.tensor.name, expected.name);
    EXPECT_EQ(p.tensor.normalized_extents, expected.normalized_extents);
    EXPECT_EQ(p.tensor.storage_type, expected.storage_type);
    EXPECT_EQ(p.tensor.byte_size, expected.byte_size);
    EXPECT_EQ(p.tensor.absolute_offset, expected.absolute_offset);
    unique.insert(p.tensor.name);
  }
  EXPECT_EQ(facts.parameters.size(), 288u);
  EXPECT_EQ(unique.size(), 287u);
}
TEST(D1Configuration, BindsCompleteQuestionCapacityAndCheckedPacketOffsets) {
  auto m = D1();
  for (uint64_t rows : {1, 17, 512}) {
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(
        DeriveConfiguration(m, "fixture.gguf", {1, rows}, &facts, &error))
        << error;
    const auto input = 16 + 16 * rows + 12 * 32 + 8 * 256 + 8 * 2048;
    EXPECT_NE(facts.source.find("@d1.packet.input_bytes = " +
                                std::to_string(input) + " : offset"),
              std::string::npos);
    EXPECT_NE(facts.source.find("@d1.packet.token_ranges_origin = " +
                                std::to_string(16 + 4 * rows) + " : offset"),
              std::string::npos);
    EXPECT_NE(facts.source.find("@d1.packet.question_ranges_origin = " +
                                std::to_string(16 + 16 * rows) + " : offset"),
              std::string::npos);
    EXPECT_NE(facts.source.find("@loomify.model.token_capacity = " +
                                std::to_string(rows) + " : index"),
              std::string::npos);
  }
}
TEST(D1Configuration,
     RejectsWrongTaskGeometryFormatsAndAliasesTransactionally) {
  const auto good = D1();
  const std::vector<std::function<void(model::ModelDescriptor &)>> mutations = {
      [](auto &m) { m.decision.reset(); },
      [](auto &m) { m.decision->type = "chat"; },
      [](auto &m) { m.family = "lfm3"; },
      [](auto &m) { m.embedding_width = 4096; },
      [](auto &m) { m.vocabulary_size = 128001; },
      [](auto &m) { m.layers.pop_back(); },
      [](auto &m) { m.layers[2].query_heads = 8; },
      [](auto &m) { m.layers[2].kv_heads = 8; },
      [](auto &m) { m.layers[4].attention_window = 0; },
      [](auto &m) { m.layers[0].kind = model::LayerKind::kAttention; },
      [](auto &m) { m.layers[7].feed_forward_width = 4096; },
      [](auto &m) { m.output_tied_to_embedding = false; },
      [](auto &m) { Tensor(m, "output").absolute_offset += 256; },
      [](auto &m) { Tensor(m, "token_embedding").storage_type = 13; },
      [](auto &m) { Tensor(m, "query_norm", 2).storage_type = 1; },
      [](auto &m) { --Tensor(m, "ffn_down", 0).byte_size; },
      [](auto &m) { Tensor(m, "ffn_gate", 1).absolute_offset = UINT64_MAX; },
  };
  for (const auto &mutate : mutations) {
    auto m = good;
    mutate(m);
    ConfigurationFacts out;
    out.source = "preserve";
    std::string error;
    EXPECT_FALSE(
        DeriveConfiguration(m, "fixture.gguf", {128, 512}, &out, &error));
    EXPECT_EQ(out.source, "preserve");
    EXPECT_FALSE(error.empty());
  }
}
TEST(D1Configuration, RejectsUnequalOrUnrepresentableTaskTemperatures) {
  auto good = D1();
  for (auto member : {&model::DecisionDescriptor::noul_temperature,
                      &model::DecisionDescriptor::choice_temperature,
                      &model::DecisionDescriptor::score_temperature}) {
    for (double value : {0.0, -1.0, 2.0, 1e-300, 1e300,
                         std::numeric_limits<double>::quiet_NaN()}) {
      auto m = good;
      (*m.decision).*member = value;
      ConfigurationFacts out;
      out.source = "preserve";
      std::string error;
      EXPECT_FALSE(
          DeriveConfiguration(m, "fixture.gguf", {128, 512}, &out, &error));
      EXPECT_EQ(out.source, "preserve");
    }
  }
}
TEST(D1Configuration, RejectsCapacityOutsideCompleteQuestionProfile) {
  auto m = D1();
  for (const auto &settings :
       {ConfigurationSettings{0, 512}, ConfigurationSettings{1, 0},
        ConfigurationSettings{1, 513}, ConfigurationSettings{18, 17}}) {
    ConfigurationFacts out;
    std::string error;
    EXPECT_FALSE(
        DeriveConfiguration(m, "fixture.gguf", settings, &out, &error));
  }
}
TEST(D1Configuration, OpensActualCheckpointWithoutCausalPublicationFacts) {
  const char *path = std::getenv("LOOMIFY_D1_GGUF");
  if (!path || !*path)
    GTEST_SKIP() << "LOOMIFY_D1_GGUF is not set";
  std::unique_ptr<GgufModelBuilder> builder;
  std::string error;
  ASSERT_TRUE(GgufModelBuilder::Open(path, &builder, &error)) << error;
  ASSERT_TRUE(builder->descriptor().decision);
  EXPECT_EQ(builder->descriptor().family, "lfm3-d1");
  EXPECT_FALSE(builder->publication_tokens());
  GgufBuildOptions options;
  options.context_capacity = 512;
  std::unique_ptr<GgufConfiguration> configured;
  ASSERT_TRUE(builder->ConfigureNumerical(options, &configured, &error))
      << error;
  EXPECT_FALSE(configured->has_package_configuration());
  EXPECT_EQ(configured->specialized_decode_root(), nullptr);
}
} // namespace
} // namespace hrx::loomify_gguf
