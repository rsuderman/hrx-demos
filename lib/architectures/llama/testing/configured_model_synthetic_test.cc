// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/architectures/llama/testing/configured_model_test_support.h"
namespace hrx::loomify_gguf {
namespace {
TEST_F(ConfiguredLlamaModelTest, MiniCpmIndependentAttentionGeometry) {
  auto descriptor =
      testing::LlamaModelFacts(1536, 130560, 4608, 24, 16, 12, false, false);
  descriptor.rms_epsilon = 1e-6;
  descriptor.rope.base = 5000000;
  descriptor.training_context = 131072;
  uint64_t offset = 4096;
  auto rebind = [&](model::TensorBinding &binding) {
    auto &t = binding.tensor;
    const auto a = uint64_t(t.normalized_extents[0]);
    const auto b = uint64_t(t.normalized_extents[1]);
    t.byte_size = t.storage_type == 0
                      ? a * b * 4
                      : a / 256 * b * (t.storage_type == 12 ? 144 : 210);
    t.absolute_offset = offset;
    offset += (t.byte_size + 255) / 256 * 256;
  };
  for (auto &binding : descriptor.globals)
    rebind(binding);
  for (auto &layer : descriptor.layers) {
    layer.kv_heads = 2;
    for (auto &binding : layer.tensors) {
      auto &t = binding.tensor;
      if (binding.role == "query")
        t.normalized_extents[1] = 2048;
      if (binding.role == "key" || binding.role == "value")
        t.normalized_extents[1] = 256;
      if (binding.role == "attention_output")
        t.normalized_extents[0] = 2048;
      if (binding.role == "query" || binding.role == "key")
        t.storage_type = 12;
      if (binding.role == "value" || binding.role == "ffn_down")
        t.storage_type = layer.index % 2 ? 12 : 14;
      rebind(binding);
    }
  }
  Build(descriptor, 3,
        {ProductForm::kBytecode, RoundtripPolicy::kBoth, CompilePolicy::kNone});
}
TEST_F(ConfiguredLlamaModelTest, Q8TiedAndIndependentHeadProducts) {
  for (bool independent : {false, true})
    for (uint64_t rows : {8, 17})
      Build(testing::LlamaQ8ModelFacts(independent), rows);
  Build(testing::LlamaQ8ModelFacts(true), 17, {ProductForm::kSource});
}
TEST_F(ConfiguredLlamaModelTest, RawHalfUsesExistingCompleteModelPrograms) {
  for (uint64_t rows : {1, 8, 17, 64})
    Build(testing::LlamaF16ModelFacts(), rows);
  Build(testing::LlamaF16ModelFacts(), 17,
        {ProductForm::kBytecode, RoundtripPolicy::kBytecodeOnly,
         CompilePolicy::kCompileBytecode});
  Build(testing::LlamaF16ModelFacts(), 17, {ProductForm::kSource});
}
TEST_F(ConfiguredLlamaModelTest,
       DeclarativeSizeAndQuantVariantsUseMaintainedProducts) {
  for (uint64_t hidden : {1024u, 2048u}) {
    SCOPED_TRACE(hidden);
    auto descriptor = testing::LlamaModelFacts(hidden, 32768, 2 * hidden, 2,
                                               hidden / 128, 14, true, false);
    if (hidden == 2048) {
      uint64_t next = 4096;
      std::map<std::string, model::TensorRecord> identities;
      auto retag = [&](model::TensorBinding &binding) {
        auto &tensor = binding.tensor;
        const auto old = identities.find(tensor.name);
        if (old != identities.end()) {
          tensor = old->second;
          return;
        }
        if (tensor.rank == 2)
          tensor.storage_type = 8;
        ASSERT_TRUE(model::EncodedTensorByteSize(
            tensor.storage_type, tensor.normalized_extents[0],
            tensor.normalized_extents[1], &tensor.byte_size));
        tensor.absolute_offset = next;
        next += (tensor.byte_size + 255) / 256 * 256;
        identities.emplace(tensor.name, tensor);
      };
      for (auto &binding : descriptor.globals)
        retag(binding);
      for (auto &layer : descriptor.layers)
        for (auto &binding : layer.tensors)
          retag(binding);
    }
    for (uint64_t rows : {1u, 17u})
      Build(descriptor, rows);
    if (hidden == 2048)
      Build(descriptor, 17, {ProductForm::kSource});
  }
}
TEST_F(ConfiguredLlamaModelTest, FullDescriptorFixtureUsesMaintainedProducts) {
  Build(testing::LlamaModelFacts(), 128);
  Build(testing::LlamaModelFacts(), 128, {ProductForm::kSource});
}
TEST_F(ConfiguredLlamaModelTest,
       PlainLlamaUsesOnlyActualBindingsInBothProducts) {
  for (const auto product : {ProductForm::kBytecode, ProductForm::kSource})
    for (uint64_t rows : {8u, 64u})
      Build(testing::LlamaPlainModelFacts(), rows, {product});
}
TEST_F(ConfiguredLlamaModelTest, RotaryFactorSourcesCompileForBothHeadWidths) {
  // Always compile the ordinary-factor branch, even without cached real models.
  // Stored-factor checkpoints must retain the same H/2 tensor contract.
  for (uint64_t head_width : {64u, 128u})
    for (bool checkpoint_factors : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "head_width=" << head_width
                   << " checkpoint_factors=" << checkpoint_factors);
      auto descriptor = testing::LlamaModelFacts(2048, 128256, 8192, 1, 16, 14,
                                                 true, checkpoint_factors);
      descriptor.key_head_width = descriptor.value_head_width = head_width;
      descriptor.rope.width = head_width;
      descriptor.layers[0].query_heads = 2048 / head_width;
      descriptor.layers[0].kv_heads = 1024 / head_width;
      for (auto &binding : descriptor.globals)
        if (binding.role == "rope_frequencies") {
          binding.tensor.normalized_extents[0] = head_width / 2;
          binding.tensor.byte_size = 4 * (head_width / 2);
        }
      Build(descriptor, 17,
            {ProductForm::kBytecode, RoundtripPolicy::kBytecodeOnly,
             CompilePolicy::kCompileBytecode});
      if (head_width == 128 && checkpoint_factors)
        Build(descriptor, 17,
              {ProductForm::kSource, RoundtripPolicy::kBytecodeOnly,
               CompilePolicy::kCompileBytecode});
    }
}
} // namespace
} // namespace hrx::loomify_gguf
