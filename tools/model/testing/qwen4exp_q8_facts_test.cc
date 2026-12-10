// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/architectures/qwen4exp.h"
#include "lib/loomify/architectures/qwen4exp.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cstdlib>
#include <memory>

namespace hrx::model {
namespace {

TEST(Qwen4ExpQ8Facts, ActiveTrunkUsesExactShardedBindingsAndGeometry) {
  const char *directory = std::getenv("HRX_QWEN4_Q8_GGUF_DIR");
  ASSERT_NE(directory, nullptr);
  const auto open = [&](const char *name) {
    return std::unique_ptr<FILE, decltype(&std::fclose)>(
        std::fopen((std::string(directory) + "/" + name).c_str(), "rb"),
        std::fclose);
  };
  const auto first = open("Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf");
  const auto second = open("Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf");
  ASSERT_TRUE(first && second);

  GgufCatalogSet catalogs;
  std::string error;
  ASSERT_TRUE(
      ReadGgufCatalogSet({first.get(), second.get()}, &catalogs, &error))
      << error;
  ModelDescriptor model;
  ASSERT_TRUE(ReadQwen4ExpDescriptor(catalogs.merged, &model, &error)) << error;
  ASSERT_TRUE(
      ResolveQwen4ExpVocabulary(first.get(), catalogs.merged, &model, &error))
      << error;
  ASSERT_TRUE(model.qwen4exp && model.ssm && model.routed_experts);
  EXPECT_EQ(model.stored_layer_count, 41u);
  ASSERT_EQ(model.layers.size(), 40u);
  ASSERT_TRUE(model.qwen4exp->next_token_predictor);
  EXPECT_EQ(model.qwen4exp->next_token_predictor->index, 40u);
  EXPECT_EQ(model.qwen4exp->next_token_predictor->kind, LayerKind::kAttention);
  EXPECT_EQ(model.qwen4exp->next_token_predictor->tensors.size(), 30u);
  EXPECT_EQ(model.embedding_width, 2048u);
  EXPECT_EQ(model.qwen4exp->hyperconnection_rank, 256u);
  EXPECT_EQ(model.qwen4exp->compression_ratios.size(), 40u);
  EXPECT_EQ(model.qwen4exp->ple_width, 128u);
  EXPECT_EQ(model.routed_experts->expert_count, 256u);
  EXPECT_EQ(model.routed_experts->experts_per_token, 8u);
  EXPECT_EQ(model.ssm->value_heads, 32u);
  EXPECT_EQ(model.layers[3].query_heads, 16u);
  EXPECT_EQ(model.layers[39].attention_ordinal, 9u);
  EXPECT_EQ(model.layers[38].recurrent_ordinal, 29u);

  using namespace hrx::loomify_gguf;
  ConfigurationSettings settings;
  settings.token_capacity = 128;
  settings.context_capacity = 2048;
  settings.weight_members = {"primary", "ple"};
  ConfigurationFacts configuration;
  ASSERT_TRUE(EmitQwen4ExpConfiguration(model, "primary", settings,
                                        &configuration, &error))
      << error;
  EXPECT_EQ(configuration.parameters.size(), 912u);
  EXPECT_NE(configuration.source.find("ple_embedding_tag = 8"),
            std::string::npos);
  EXPECT_NE(configuration.source.find("qsa_state_bytes = 43261440 : i64"),
            std::string::npos);
  const auto ple =
      std::find_if(configuration.parameters.begin(),
                   configuration.parameters.end(), [](const auto &p) {
                     return p.tensor.name == "per_layer_token_embd.weight";
                   });
  ASSERT_NE(ple, configuration.parameters.end());
  EXPECT_EQ(ple->source_asset, "ple");
  EXPECT_EQ(ple->tensor.storage_type, 8u);
  EXPECT_EQ(std::count_if(configuration.parameters.begin(),
                          configuration.parameters.end(),
                          [](const auto &p) {
                            return p.tensor.name.rfind("blk.40.", 0) == 0;
                          }),
            30u);
  EXPECT_NE(configuration.source.find("predictor_enabled = 1"),
            std::string::npos);
  EXPECT_NE(configuration.source.find("predictor_layer = 40"),
            std::string::npos);
}

} // namespace
} // namespace hrx::model
