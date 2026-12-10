// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/testing/platform_fixture.h"
#include "lib/loomify/configuration.h"
#include "lib/loomify/testing/gemma3_fixture.h"
#include "tools/model/gguf_catalog.h"
#include "tools/model/model_descriptor.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <limits>
#include <memory>
namespace hrx::loomify_gguf {
namespace {
using testing::gemma3::Catalog;
using testing::gemma3::Integer;
using testing::gemma3::Real;
void SetInteger(model::GgufCatalog &c, const char *key, uint64_t value) {
  for (auto &f : c.metadata)
    if (f.key == std::string("gemma3.") + key) {
      f.scalar = value;
      return;
    }
  Integer(c, key, value);
}
TEST(ClassicGemmaConfiguration, ReadsSandwichNormAndSourceWindowPolicy) {
  model::GgufCatalog catalog;
  catalog.architecture = "gemma2";
  for (const auto &[key, value] :
       std::vector<std::pair<const char *, uint64_t>>{
           {"block_count", 2},
           {"embedding_length", 768},
           {"context_length", 512},
           {"vocab_size", 512},
           {"feed_forward_length", 1024},
           {"attention.head_count", 2},
           {"attention.head_count_kv", 1},
           {"attention.key_length", 256},
           {"attention.value_length", 256},
           {"attention.sliding_window", 8}})
    Integer(catalog, key, value);
  Real(catalog, "attention.layer_norm_rms_epsilon", 1e-6);
  Real(catalog, "attn_logit_softcapping", 50);
  Real(catalog, "final_logit_softcapping", 30);
  for (auto &field : catalog.metadata)
    field.key.replace(0, 6, "gemma2");
  const auto tensor = [&](const std::string &name, uint64_t width,
                          uint64_t columns, uint32_t tag) {
    testing::gemma3::Tensor(catalog, name, width, columns, tag);
  };
  tensor("token_embd.weight", 768, 512, 14);
  tensor("output_norm.weight", 768, 1, 0);
  for (int layer = 0; layer < 2; ++layer) {
    const auto prefix = "blk." + std::to_string(layer) + ".";
    for (const char *norm : {"attn_norm.weight", "post_attention_norm.weight",
                             "ffn_norm.weight", "post_ffw_norm.weight"})
      tensor(prefix + norm, 768, 1, 0);
    tensor(prefix + "attn_q.weight", 768, 512, 12);
    tensor(prefix + "attn_k.weight", 768, 256, 12);
    tensor(prefix + "attn_v.weight", 768, 256, 14);
    tensor(prefix + "attn_output.weight", 512, 768, 12);
    tensor(prefix + "ffn_gate.weight", 768, 1024, 12);
    tensor(prefix + "ffn_up.weight", 768, 1024, 12);
    tensor(prefix + "ffn_down.weight", 1024, 768, 14);
  }

  model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  ASSERT_EQ(descriptor.layers.size(), 2);
  EXPECT_TRUE(descriptor.output_tied_to_embedding);
  EXPECT_EQ(descriptor.layers[0].attention_window, 8);
  EXPECT_EQ(descriptor.layers[1].attention_window, 0);
  EXPECT_EQ(descriptor.attention_logit_softcap, 50);
  EXPECT_EQ(descriptor.final_logit_softcap, 30);
  std::string ir;
  testing::CheckPlatformMaterialization(catalog, &ir);
  EXPECT_NE(
      ir.find("kernel.launch @llm.attention.attend_scaled_rows_with_softcap["),
      std::string::npos);
  EXPECT_NE(ir.find("kernel.launch @llm.output.softcap["), std::string::npos);
  EXPECT_EQ(ir.find("kernel.launch @gemma3_prepare_qk["), std::string::npos);

  catalog.metadata.erase(
      std::remove_if(catalog.metadata.begin(), catalog.metadata.end(),
                     [](const auto &field) {
                       return field.key == "gemma2.attn_logit_softcapping" ||
                              field.key == "gemma2.final_logit_softcapping";
                     }),
      catalog.metadata.end());
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  EXPECT_EQ(descriptor.attention_logit_softcap, 50);
  EXPECT_EQ(descriptor.final_logit_softcap, 30);
}

TEST(PlatformMaterialization, gemma3) {
  for (const auto &catalog :
       {testing::gemma3::Catalog(), testing::gemma3::LargeCatalog()}) {
    std::string ir;
    ::hrx::loomify_gguf::testing::CheckPlatformMaterialization(catalog, &ir);
    EXPECT_NE(
        ir.find("kernel.launch @llm.attention.attend_padded_h256_scaled_bulk["),
        std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.attention.attend_h256_scaled_small["),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.attention.attend_h256_scaled_rows["),
              std::string::npos);
    EXPECT_EQ(ir.find("kernel.launch @gemma3_attention_rows["),
              std::string::npos);
  }
}
TEST(Gemma3Configuration,
     DerivesDistinctQueryWidthMixedFormatsAndTiedIdentity) {
  auto c = Catalog();
  model::ModelDescriptor m;
  std::string e;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &e)) << e;
  ASSERT_EQ(m.layers.size(), 6);
  EXPECT_TRUE(m.output_tied_to_embedding);
  for (int i = 0; i < 6; ++i) {
    EXPECT_EQ(m.layers[i].attention_window, i == 5 ? 0 : 512);
    EXPECT_EQ(m.layers[i].rope_base, i == 5 ? 1e6 : 1e4);
  }
  ConfigurationFacts f;
  ASSERT_TRUE(DeriveConfiguration(m, "fixture", {128, 1024}, &f, &e)) << e;
  EXPECT_EQ(f.parameters.size(),
            81); // 2 globals, tied alias, 6*13 layer roles.
  EXPECT_NE(f.source.find("@loomify.model.query_size = 1024"),
            std::string::npos);
  EXPECT_NE(f.source.find("@loomify.model.hidden_size = 1152"),
            std::string::npos);
  EXPECT_NE(f.source.find("@ggml.linear_q5_0_q8_1_x4.output_capacity = 6912"),
            std::string::npos);
  EXPECT_EQ(f.source.find("command.program"), std::string::npos);
  std::map<std::string, uint32_t> formats;
  for (const auto &p : f.parameters)
    formats[p.tensor.name] = p.tensor.storage_type;
  for (int i = 0; i < 6; ++i) {
    const auto p = "blk." + std::to_string(i) + ".";
    EXPECT_EQ(formats[p + "attn_v.weight"], i % 2 ? 8 : 6);
    EXPECT_EQ(formats[p + "ffn_down.weight"], i % 2 ? 12 : 14);
  }
  const auto input =
      std::find_if(f.parameters.begin(), f.parameters.end(),
                   [](const auto &p) { return p.role == "token_embedding"; });
  const auto output =
      std::find_if(f.parameters.begin(), f.parameters.end(),
                   [](const auto &p) { return p.role == "output"; });
  ASSERT_NE(input, f.parameters.end());
  ASSERT_NE(output, f.parameters.end());
  EXPECT_EQ(input->tensor.name, output->tensor.name);
  EXPECT_EQ(input->tensor.absolute_offset, output->tensor.absolute_offset);
  c = {};
  m = {};
  EXPECT_FALSE(f.source.empty());
  EXPECT_EQ(output->tensor.storage_type, 8);
}
TEST(Gemma3Configuration,
     ActualSmallMixedCheckpointPreservesAllFormatsAndTiedRoot) {
  const char *path = std::getenv("LOOMIFY_TEST_GEMMA270_GGUF");
  if (!path || !*path)
    GTEST_SKIP() << "LOOMIFY_TEST_GEMMA270_GGUF not supplied";
  model::GgufCatalog catalog;
  model::ModelDescriptor descriptor;
  ConfigurationFacts facts;
  std::string error;
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file);
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  ASSERT_TRUE(DeriveConfiguration(descriptor, path, {17, 512}, &facts, &error))
      << error;
  EXPECT_EQ(catalog.tensors.size(), 236u);
  EXPECT_EQ(descriptor.embedding_width, 640u);
  EXPECT_EQ(descriptor.vocabulary_size, 262144u);
  EXPECT_EQ(descriptor.layers.size(), 18u);
  EXPECT_TRUE(descriptor.output_tied_to_embedding);
  EXPECT_EQ(facts.parameters.size(), 237u);
  size_t small_down = 0, other_down = 0, roots = 0;
  for (const auto &p : facts.parameters) {
    uint64_t bytes = 0;
    ASSERT_TRUE(model::EncodedTensorByteSize(
        p.tensor.storage_type, p.tensor.normalized_extents[0],
        p.tensor.normalized_extents[1], &bytes));
    EXPECT_EQ(p.tensor.byte_size, bytes) << p.tensor.name;
    if (p.role == "token_embedding" || p.role == "output") {
      EXPECT_EQ(p.tensor.name, "token_embd.weight");
      EXPECT_EQ(p.tensor.storage_type, 7u);
      EXPECT_EQ(p.tensor.byte_size, 125829120u);
      ++roots;
    }
    if (p.role == "ffn_down") {
      EXPECT_TRUE(p.tensor.storage_type == 21 || p.tensor.storage_type == 22);
      small_down += p.tensor.storage_type == 22;
      other_down += p.tensor.storage_type == 21;
    }
  }
  EXPECT_EQ(roots, 2u);
  EXPECT_GT(small_down, 0u);
  EXPECT_GT(other_down, 0u);
  EXPECT_EQ(small_down + other_down, 18u);
  EXPECT_NE(facts.source.find("@loomify.model.embedding_tag = 7"),
            std::string::npos);
  EXPECT_NE(
      facts.source.find("@ggml.linear_q5_1_q8_1_x4.output_capacity = 262144"),
      std::string::npos);
  EXPECT_NE(
      facts.source.find("@ggml.linear_iq2_s_q8_1_x4.output_capacity = 640"),
      std::string::npos);
}
TEST(Gemma3Configuration, RawBFloatModelRetainsActualRolesAndTiedRoot) {
  auto catalog = testing::gemma3::LargeCatalog(30);
  model::ModelDescriptor descriptor;
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  ASSERT_TRUE(DeriveConfiguration(descriptor, "bf16-fixture", {17, 256}, &facts,
                                  &error))
      << error;
  EXPECT_EQ(descriptor.embedding_width, 3840u);
  EXPECT_EQ(descriptor.vocabulary_size, 262208u);
  EXPECT_EQ(descriptor.layers.size(), 48u);
  EXPECT_TRUE(descriptor.output_tied_to_embedding);
  size_t raw = 0, f32 = 0;
  for (const auto &parameter : facts.parameters) {
    const auto &tensor = parameter.tensor;
    if (tensor.rank == 2) {
      EXPECT_EQ(tensor.storage_type, 30u) << tensor.name;
      EXPECT_EQ(tensor.byte_size, uint64_t{2} * tensor.normalized_extents[0] *
                                      tensor.normalized_extents[1]);
      ++raw;
    } else {
      EXPECT_EQ(tensor.storage_type, 0u) << tensor.name;
      ++f32;
    }
  }
  EXPECT_EQ(raw, 338u); // 337 stored matrices plus the tied output binding.
  EXPECT_EQ(f32, 289u);
  EXPECT_NE(facts.source.find("@loomify.model.embedding_tag = 30"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@loomify.model.output_tag = 30"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@loomify.model.vocabulary_size = 262208"),
            std::string::npos);
  const auto norm = std::find_if(
      descriptor.layers[0].tensors.begin(), descriptor.layers[0].tensors.end(),
      [](const auto &binding) { return binding.role == "input_norm"; });
  ASSERT_NE(norm, descriptor.layers[0].tensors.end());
  norm->tensor.storage_type = 30;
  facts.source = "unchanged";
  EXPECT_FALSE(DeriveConfiguration(descriptor, "bad-norm", {}, &facts, &error));
  EXPECT_EQ(facts.source, "unchanged");
}

TEST(Gemma3Configuration, WindowDefaultsOverridesAndUnsupportedMetadata) {
  auto c = Catalog();
  model::ModelDescriptor m;
  std::string e;
  c.metadata.erase(std::remove_if(c.metadata.begin(), c.metadata.end(),
                                  [](const auto &f) {
                                    return f.key ==
                                           "gemma3.attention.sliding_window";
                                  }),
                   c.metadata.end());
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &e)) << e;
  for (auto &l : m.layers) {
    EXPECT_EQ(l.attention_window, 0);
    EXPECT_EQ(l.rope_base, 1e6);
  }
  Integer(c, "attention.sliding_window", 512);
  Integer(c, "attention.sliding_window_pattern", 2);
  Real(c, "rope.freq_base_swa", 20000);
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &e)) << e;
  for (int i = 0; i < 6; ++i) {
    EXPECT_EQ(m.layers[i].attention_window, i % 2 ? 0 : 512);
    EXPECT_EQ(m.layers[i].rope_base, i % 2 ? 1e6 : 20000);
  }
  SetInteger(c, "attention.sliding_window_pattern", 0);
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &e)) << e;
  for (auto &l : m.layers)
    EXPECT_EQ(l.attention_window, 512);
  SetInteger(c, "attention.sliding_window", 0);
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &e)) << e;
  for (auto &l : m.layers)
    EXPECT_EQ(l.attention_window, 0);
  auto missing_base = c;
  missing_base.metadata.erase(
      std::remove_if(
          missing_base.metadata.begin(), missing_base.metadata.end(),
          [](const auto &f) { return f.key == "gemma3.rope.freq_base"; }),
      missing_base.metadata.end());
  EXPECT_FALSE(model::LoadModelDescriptor(missing_base, &m, &e));
  EXPECT_NE(e.find("rope.freq_base"), std::string::npos);
  Real(c, "final_logit_softcapping", 30);
  m.name = "sentinel";
  EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &e));
  EXPECT_EQ(m.name, "sentinel");
  EXPECT_NE(e.find("softcap"), std::string::npos);
  c = Catalog();
  model::MetadataRecord pattern;
  pattern.key = "gemma3.attention.sliding_window_pattern";
  pattern.source_type = 9;
  c.metadata.push_back(pattern);
  EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &e));
  EXPECT_NE(e.find("scalar integer"), std::string::npos);
}
TEST(Gemma3Configuration,
     CanonicalAttentionChecksManualOperandsTransactionally) {
  model::ModelDescriptor good;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(Catalog(), &good, &error)) << error;
  for (const char *role : {"query", "key", "value", "attention_output"}) {
    for (int trial = 0; trial < 6; ++trial) {
      SCOPED_TRACE(std::string(role) + ":" + std::to_string(trial));
      auto m = good;
      auto &bindings = m.layers[0].tensors;
      auto operand =
          std::find_if(bindings.begin(), bindings.end(),
                       [&](const auto &b) { return b.role == role; });
      ASSERT_NE(operand, bindings.end());
      if (trial == 0)
        operand->tensor.storage_type = 13;
      if (trial == 1)
        ++operand->tensor.byte_size;
      if (trial == 2)
        operand->tensor.rank = 1;
      if (trial == 3)
        operand->tensor.name = "wrong.weight";
      if (trial == 4)
        bindings.erase(operand);
      if (trial == 5)
        bindings.push_back(*operand);
      ConfigurationFacts facts;
      facts.source = "preserve";
      EXPECT_FALSE(DeriveConfiguration(m, "fixture", {8, 512}, &facts, &error));
      EXPECT_EQ(facts.source, "preserve");
      EXPECT_TRUE(facts.parameters.empty());
      EXPECT_FALSE(error.empty());
    }
  }
}

TEST(Gemma3Configuration, RejectsMissingNormWrongShapeEncodingAndInvalidRange) {
  auto c = Catalog();
  std::string e;
  model::ModelDescriptor m;
  c.tensors.erase(std::remove_if(c.tensors.begin(), c.tensors.end(),
                                 [](const auto &t) {
                                   return t.name ==
                                          "blk.0.post_ffw_norm.weight";
                                 }),
                  c.tensors.end());
  EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &e));
  EXPECT_NE(e.find("post_ffw_norm"), std::string::npos);
  c = Catalog();
  for (auto &t : c.tensors)
    if (t.name == "blk.0.attn_output.weight")
      t.normalized_extents[0] = 1152;
  EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &e));
  c = Catalog();
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &e)) << e;
  ConfigurationFacts f;
  f.source = "sentinel";
  m.layers[0].tensors[0].tensor.byte_size++;
  EXPECT_FALSE(DeriveConfiguration(m, "fixture", {}, &f, &e));
  EXPECT_EQ(f.source, "sentinel");
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &e));
  for (auto &b : m.layers[0].tensors)
    if (b.role == "query")
      b.tensor.storage_type = 13;
  EXPECT_FALSE(DeriveConfiguration(m, "fixture", {}, &f, &e));
  EXPECT_EQ(f.source, "sentinel");
}

TEST(Gemma3Configuration,
     DerivedLargeGeometryPreservesActualFormatsAndCacheWidth) {
  for (uint32_t tag : {12u, 14u, 8u}) {
    SCOPED_TRACE(tag);
    model::ModelDescriptor m;
    ConfigurationFacts f;
    std::string e;
    ASSERT_TRUE(
        model::LoadModelDescriptor(testing::gemma3::LargeCatalog(tag), &m, &e))
        << e;
    ASSERT_TRUE(DeriveConfiguration(m, "large-fixture", {128, 2048}, &f, &e))
        << e;
    EXPECT_EQ(f.parameters.size(), 627);
    for (const char *fact :
         {"@loomify.model.hidden_size = 3840 : index",
          "@loomify.model.vocabulary_size = 262208 : index",
          "@loomify.model.layer_count = 48 : index",
          "@loomify.model.query_heads = 16 : index",
          "@loomify.model.kv_heads = 8 : index",
          "@loomify.model.query_size = 4096 : index",
          "@loomify.model.kv_size = 2048 : index",
          "@loomify.serving.kv_size = 2048 : index",
          "@loomify.model.rope_factor_global = 8.000000000e+00 : f32",
          "@loomify.attention.cache_base = 1284 : offset"})
      EXPECT_NE(f.source.find(fact), std::string::npos) << fact;
    const auto embedding_tag = tag == 8 ? 8 : 14;
    EXPECT_NE(f.source.find("@loomify.model.embedding_tag = " +
                            std::to_string(embedding_tag)),
              std::string::npos);
    EXPECT_NE(f.source.find("@loomify.model.output_tag = " +
                            std::to_string(embedding_tag)),
              std::string::npos);
    for (size_t i = 0; i < m.layers.size(); ++i) {
      EXPECT_EQ(m.layers[i].attention_window, i % 6 == 5 ? 0 : 1024);
      EXPECT_EQ(m.layers[i].rope_base, i % 6 == 5 ? 1e6 : 1e4);
    }
    for (const auto &binding : f.parameters) {
      if (binding.role == "output" || binding.role == "token_embedding") {
        EXPECT_EQ(binding.tensor.storage_type, embedding_tag);
        EXPECT_EQ(binding.tensor.byte_size,
                  tag == 8 ? 1069808640u : 825955200u);
      }
      if (binding.layer && binding.role == "query")
        EXPECT_EQ(binding.tensor.storage_type, tag);
    }
  }
}

TEST(Gemma3Configuration, RejectsInvalidLargeGroupingRotaryAndTiedExtents) {
  const auto valid = testing::gemma3::LargeModelFacts();
  std::string e;
  ConfigurationFacts f;
  f.source = "sentinel";
  auto reject = [&](const model::ModelDescriptor &m) {
    EXPECT_FALSE(DeriveConfiguration(m, "large-fixture", {128, 2048}, &f, &e));
    EXPECT_EQ(f.source, "sentinel");
  };
  for (double factor : {0., -1., std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::quiet_NaN()}) {
    auto m = valid;
    m.rope.scaling_factor = factor;
    reject(m);
  }
  for (const char *kind : {"none", "yarn"}) {
    auto m = valid;
    m.rope.scaling_kind = kind;
    reject(m);
  }
  for (uint32_t heads : {0u, 3u, 33u}) {
    auto m = valid;
    m.layers[0].query_heads = heads;
    reject(m);
  }
  auto m = valid;
  m.layers[47].kv_heads = 4;
  reject(m);
  m = valid;
  for (auto &b : m.globals)
    if (b.role == "output")
      b.tensor.absolute_offset++;
  reject(m);
  m = valid;
  for (auto &b : m.globals)
    if (b.role == "output")
      b.tensor.byte_size--;
  reject(m);
  m = valid;
  for (auto &b : m.layers[0].tensors)
    if (b.role == "query")
      b.tensor.normalized_extents[1] = 3840;
  reject(m);
}

TEST(Gemma3Configuration, SelectedQueryPreparationHeadBoundIsTransactional) {
  for (uint64_t heads : {32u, 40u}) {
    auto catalog = testing::gemma3::LargeCatalog();
    for (auto &field : catalog.metadata)
      if (field.key == "gemma3.attention.head_count")
        field.scalar = heads;
    for (auto &tensor : catalog.tensors) {
      if (tensor.name.find(".attn_q.weight") != std::string::npos)
        tensor.normalized_extents[1] = heads * 256;
      else if (tensor.name.find(".attn_output.weight") != std::string::npos)
        tensor.normalized_extents[0] = heads * 256;
      else
        continue;
      ASSERT_TRUE(model::EncodedTensorByteSize(
          tensor.storage_type, tensor.normalized_extents[0],
          tensor.normalized_extents[1], &tensor.byte_size));
    }
    model::ModelDescriptor model;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &model, &error)) << error;
    ConfigurationFacts facts;
    facts.source = "unchanged";
    EXPECT_EQ(
        DeriveConfiguration(model, "head-bound", {17, 2048}, &facts, &error),
        heads == 32)
        << error;
    if (heads == 40) {
      EXPECT_EQ(error, "unsupported decoder attention head geometry");
      EXPECT_EQ(facts.source, "unchanged");
      EXPECT_TRUE(facts.parameters.empty());
    }
  }
}

TEST(Gemma3Configuration, ActualCheckpointLogicalReaderAndOwnedConfiguration) {
  const char *path = std::getenv("LOOMIFY_TEST_GEMMA_GGUF");
  if (!path || !*path)
    GTEST_SKIP() << "LOOMIFY_TEST_GEMMA_GGUF not supplied";
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file);
  ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
  model::GgufCatalog c;
  model::ModelDescriptor m;
  ConfigurationFacts f;
  std::string e;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &c, &e)) << e;
  EXPECT_EQ(c.tensors.size(), 340);
  EXPECT_LE(c.bytes_read, c.header_end);
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &e)) << e;
  ASSERT_EQ(m.layers.size(), 26);
  EXPECT_EQ(m.embedding_width, 1152);
  EXPECT_EQ(m.vocabulary_size, 262144);
  std::map<uint32_t, int> formats;
  for (auto &t : c.tensors)
    formats[t.storage_type]++;
  EXPECT_EQ(formats[0], 157);
  EXPECT_EQ(formats[6], 117);
  EXPECT_EQ(formats[8], 14);
  EXPECT_EQ(formats[12], 39);
  EXPECT_EQ(formats[14], 13);
  for (size_t i = 0; i < m.layers.size(); ++i)
    EXPECT_EQ(m.layers[i].attention_window, (i + 1) % 6 ? 512 : 0);
  ASSERT_TRUE(DeriveConfiguration(m, "actual-model", {128, 1024}, &f, &e)) << e;
  EXPECT_EQ(f.parameters.size(), 341);
  file.reset();
  c = {};
  m = {};
  EXPECT_NE(f.source.find("@loomify.model.layer_count = 26"),
            std::string::npos);
}
TEST(Gemma3Configuration, ActualBFloatCheckpointRetainsEveryStoredRole) {
  const char *path = std::getenv("LOOMIFY_TEST_GEMMA_BF16_GGUF");
  if (!path || !*path)
    GTEST_SKIP() << "LOOMIFY_TEST_GEMMA_BF16_GGUF not supplied";
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file);
  ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
  model::GgufCatalog catalog;
  model::ModelDescriptor descriptor;
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
  EXPECT_EQ(catalog.tensors.size(), 626u);
  EXPECT_LE(catalog.bytes_read, catalog.header_end);
  std::map<uint32_t, size_t> tags;
  for (const auto &tensor : catalog.tensors)
    ++tags[tensor.storage_type];
  EXPECT_EQ(tags[30], 337u);
  EXPECT_EQ(tags[0], 289u);
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  EXPECT_EQ(descriptor.embedding_width, 3840u);
  EXPECT_EQ(descriptor.vocabulary_size, 262208u);
  ASSERT_EQ(descriptor.layers.size(), 48u);
  ASSERT_TRUE(DeriveConfiguration(descriptor, "actual-bf16", {17, 1088}, &facts,
                                  &error))
      << error;
  EXPECT_EQ(facts.parameters.size(), 627u);
  for (const auto &parameter : facts.parameters) {
    const auto *stored = model::FindTensor(catalog, parameter.tensor.name);
    ASSERT_NE(stored, nullptr);
    EXPECT_EQ(parameter.tensor.absolute_offset, stored->absolute_offset);
    EXPECT_EQ(parameter.tensor.byte_size, stored->byte_size);
    EXPECT_EQ(parameter.tensor.storage_type, stored->storage_type);
  }
}

} // namespace
} // namespace hrx::loomify_gguf
