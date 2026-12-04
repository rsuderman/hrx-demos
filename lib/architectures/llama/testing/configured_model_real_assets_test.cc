// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/architectures/llama/testing/configured_model_test_support.h"
namespace hrx::loomify_gguf {
namespace {
TEST_F(ConfiguredLlamaModelTest, RealMiniCpmNumericalModel) {
  const char *path = std::getenv("LOOMIFY_TEST_MINICPM_GGUF");
  if (!path)
    GTEST_SKIP() << "requires explicit immutable MiniCPM GGUF gate";
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     &std::fclose);
  ASSERT_TRUE(file);
  ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
  model::ModelDescriptor descriptor;
  model::GgufCatalog catalog;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  ASSERT_EQ(descriptor.family, "llama");
  ASSERT_EQ(descriptor.layers.size(), 24u);
  ASSERT_EQ(descriptor.embedding_width, 1536u);
  ASSERT_EQ(descriptor.vocabulary_size, 130560u);
  ASSERT_FALSE(descriptor.output_tied_to_embedding);
  for (const auto &layer : descriptor.layers) {
    EXPECT_EQ(layer.query_heads, 16u);
    EXPECT_EQ(layer.kv_heads, 2u);
    EXPECT_EQ(layer.feed_forward_width, 4608u);
  }
  Build(descriptor, 17,
        {ProductForm::kBytecode, RoundtripPolicy::kBoth,
         CompilePolicy::kCompileBytecode});
}
TEST_F(ConfiguredLlamaModelTest, RealGgufMaintainedArchitectureAndEpochRoot) {
  const char *path = std::getenv("LOOMIFY_TEST_GGUF");
  if (!path)
    GTEST_SKIP() << "requires explicit immutable Llama GGUF gate";
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     &std::fclose);
  ASSERT_TRUE(file);
  ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
  model::ModelDescriptor descriptor;
  std::string error;
  model::GgufCatalog catalog;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  ASSERT_EQ(descriptor.family, "llama");
  file.reset();
  ASSERT_EQ(descriptor.layers.size(), 28u);
  auto down = [&](size_t layer) {
    for (const auto &t : descriptor.layers[layer].tensors)
      if (t.role == "ffn_down")
        return t.tensor.storage_type;
    return uint32_t(0);
  };
  EXPECT_EQ(down(0), 14u);
  EXPECT_EQ(down(1), 14u);
  EXPECT_EQ(down(3), 12u);
  Build(descriptor, 1, {ProductForm::kSource});
  Build(descriptor, 128,
        {ProductForm::kBytecode, RoundtripPolicy::kBytecodeOnly,
         CompilePolicy::kCompileBytecode});
}
TEST_F(ConfiguredLlamaModelTest, RealRawHalfDescriptorReachesBothProductForms) {
  const char *path = std::getenv("LOOMIFY_TEST_LLAMA_F16_GGUF");
  if (!path)
    GTEST_SKIP() << "requires explicit immutable raw F16 Llama GGUF";
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     &std::fclose);
  ASSERT_TRUE(file);
  model::GgufCatalog catalog;
  model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  ASSERT_EQ(descriptor.layers.size(), 28u);
  ASSERT_EQ(descriptor.vocabulary_size, 128256u);
  ASSERT_TRUE(descriptor.output_tied_to_embedding);
  std::vector<const model::TensorRecord *> tensors;
  for (const auto &binding : descriptor.globals)
    tensors.push_back(&binding.tensor);
  for (const auto &layer : descriptor.layers)
    for (const auto &binding : layer.tensors)
      tensors.push_back(&binding.tensor);
  std::set<std::string> half_matrices, full_vectors;
  for (const auto *tensor : tensors) {
    const bool matrix = tensor->rank == 2;
    ASSERT_EQ(tensor->storage_type, matrix ? 1u : 0u) << tensor->name;
    (matrix ? half_matrices : full_vectors).insert(tensor->name);
  }
  // Physical identities deduplicate the tied output alias. A Q8 checkpoint of
  // the same geometry must fail before Build's conditional raw-path checks.
  ASSERT_EQ(half_matrices.size(), 197u);
  ASSERT_EQ(full_vectors.size(), 58u);
  for (const auto product : {ProductForm::kBytecode, ProductForm::kSource}) {
    Build(descriptor, 8, {product});
    Build(descriptor, 17,
          {product, RoundtripPolicy::kBytecodeOnly,
           CompilePolicy::kCompileBytecode});
  }
}

TEST_F(ConfiguredLlamaModelTest,
       RealHyperclovaxUsesMaintainedArchitectureAndEpochRoot) {
  const char *path = std::getenv("LOOMIFY_TEST_HYPERCLOVAX_GGUF");
  if (!path)
    GTEST_SKIP() << "requires explicit immutable HyperCLOVAX GGUF gate";
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file);
  ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
  model::GgufCatalog catalog;
  model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  ASSERT_EQ(descriptor.family, "llama");
  ASSERT_EQ(descriptor.layers.size(), 24u);
  EXPECT_FALSE(descriptor.output_tied_to_embedding);
  for (uint64_t rows : {8u, 64u})
    Build(descriptor, rows,
          {ProductForm::kBytecode, RoundtripPolicy::kBytecodeOnly,
           CompilePolicy::kCompileBytecode});
  Build(descriptor, 64,
        {ProductForm::kSource, RoundtripPolicy::kBytecodeOnly,
         CompilePolicy::kCompileBytecode});
}
} // namespace
} // namespace hrx::loomify_gguf
