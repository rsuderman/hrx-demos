// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/architectures/geometry.h"
#include "lib/loomify/architectures/layer_values.h"
#include "lib/loomify/configuration_internal.h"
#include <gtest/gtest.h>
namespace hrx::loomify_gguf::internal {
namespace {
TEST(LayerGeometry, DistinguishesKeyValueAndOutputWidths) {
  AttentionSizes v{};
  ASSERT_TRUE(ComputeAttentionSizes(32, 4, 96, 64, &v, nullptr));
  EXPECT_EQ(v.query_width, 3072);
  EXPECT_EQ(v.key_width, 384);
  EXPECT_EQ(v.value_width, 256);
  EXPECT_EQ(v.output_input_width, 2048);
  EXPECT_FALSE(ComputeAttentionSizes(32, 3, 96, 64, &v, nullptr));
  EXPECT_EQ(v.output_input_width, 2048);
}
TEST(LayerGeometry, OrdinaryHistoryAndPoolHaveIndependentBounds) {
  OrdinaryLayout v{};
  ASSERT_TRUE(ComputeOrdinaryLayout(8, 65, &v, nullptr));
  EXPECT_EQ(v.history_capacity, 129);
  EXPECT_EQ(v.pool_capacity, 128);
  EXPECT_EQ(v.cache_base, 1284);
  EXPECT_EQ(v.map_origin, 2048);
  ASSERT_TRUE(ComputeOrdinaryLayout(512, 513, &v, nullptr));
  EXPECT_EQ(v.history_capacity, 512);
  EXPECT_EQ(v.pool_capacity, 576);
  EXPECT_EQ(v.cache_base, 2816);
  std::string error;
  EXPECT_FALSE(ComputeOrdinaryLayout(512, INT64_MAX, &v, &error));
  EXPECT_FALSE(error.empty());
  EXPECT_EQ(v.history_capacity, 512);
  EXPECT_EQ(v.pool_capacity, 576);
  EXPECT_EQ(v.cache_base, 2816);
  EXPECT_EQ(v.map_origin, 2048);
}
TEST(LayerGeometry, UnequalKvPlanesAndTotalOverflow) {
  KvStorageSizes v{};
  ASSERT_TRUE(ComputeKvStorageSizes(384, 256, 65, 2, &v, nullptr));
  EXPECT_EQ(v.key_plane_bytes, 49920);
  EXPECT_EQ(v.value_plane_bytes, 33280);
  EXPECT_EQ(v.layer_bytes, 83200);
  EXPECT_FALSE(ComputeKvStorageSizes(1, 1, INT64_MAX, 1, &v, nullptr));
  EXPECT_EQ(v.key_plane_bytes, 49920);
  EXPECT_EQ(v.value_plane_bytes, 33280);
  EXPECT_EQ(v.layer_bytes, 83200);
}
TEST(LayerGeometry, RecurrentStateIsSeparateFromConvolutionHistory) {
  RecurrentSizes v{};
  ASSERT_TRUE(ComputeRecurrentSizes(4, 1536, 128, 1024, &v, nullptr));
  EXPECT_EQ(v.convolution_history_elements, 4608);
  EXPECT_EQ(v.convolution_history_bytes, 18432);
  EXPECT_EQ(v.recurrent_state_elements, 131072);
  EXPECT_EQ(v.recurrent_state_bytes, 524288);
  EXPECT_FALSE(ComputeRecurrentSizes(0, 1536, 128, 1024, &v, nullptr));
  EXPECT_EQ(v.convolution_history_elements, 4608);
  EXPECT_EQ(v.recurrent_state_bytes, 524288);
  EXPECT_FALSE(ComputeRecurrentSizes(1, 1536, INT64_MAX, 1, &v, nullptr));
  EXPECT_EQ(v.recurrent_state_elements, 131072);
}
TEST(LayerGeometry, ConvolutionKernelOneNeedsNoHistory) {
  ShortConvSizes v{};
  ASSERT_TRUE(ComputeShortConvSizes(1, 2048, &v, nullptr));
  EXPECT_EQ(v.history_rows, 0);
  EXPECT_EQ(v.history_elements, 0);
  EXPECT_EQ(v.history_bytes, 0);
  ASSERT_TRUE(ComputeShortConvSizes(7, 2048, &v, nullptr));
  EXPECT_EQ(v.history_rows, 6);
  EXPECT_EQ(v.history_elements, 12288);
  EXPECT_EQ(v.history_bytes, 49152);
  EXPECT_FALSE(ComputeShortConvSizes(2, INT64_MAX, &v, nullptr));
  EXPECT_EQ(v.history_rows, 6);
  EXPECT_EQ(v.history_bytes, 49152);
}
TEST(LayerValues, FusedOverflowPreservesRowsAndCapacities) {
  Producer p;
  std::string error;
  p.error = &error;
  p.Projection(8, 128, 256);
  const auto capacities = p.projection_widths;
  ConfigRows rows{{99}};
  const ConfigRows original = rows;
  EXPECT_FALSE(
      BuildFusedFfnConfig(p, {128, uint64_t(INT64_MAX), 12, 8, 1, 1}, rows));
  EXPECT_FALSE(error.empty());
  EXPECT_EQ(rows, original);
  EXPECT_EQ(p.projection_widths, capacities);
  EXPECT_EQ(p.packed_input_width, 128);
  model::LayerDescriptor layer;
  for (const auto &sizes :
       {AttentionSizes{uint64_t(INT64_MAX), 1, 1, 128},
        AttentionSizes{1, uint64_t(INT64_MAX) - 1, 1, 128}}) {
    EXPECT_FALSE(BindFusedQkvMatrices(p, layer, 128, sizes, "qkv", rows));
    EXPECT_TRUE(p.facts.parameters.empty());
    EXPECT_EQ(rows, original);
    EXPECT_EQ(p.projection_widths, capacities);
  }
  EXPECT_EQ(rows, original);
  EXPECT_EQ(p.projection_widths, capacities);
  EXPECT_EQ(p.packed_input_width, 128);
}
model::LayerDescriptor FusedLayer() {
  model::LayerDescriptor layer;
  layer.index = 0;
  // Deliberately unequal Q/K/V widths and an O input distinct from Q.
  for (const auto &role : {"qkv", "attention_output"}) {
    const bool qkv = std::string(role) == "qkv";
    model::TensorRecord tensor;
    tensor.name = qkv ? "blk.0.attn_qkv.weight" : "blk.0.attn_output.weight";
    tensor.rank = 2;
    tensor.normalized_extents = qkv ? std::array<int64_t, 4>{256, 704, 1, 1}
                                    : std::array<int64_t, 4>{1024, 256, 1, 1};
    tensor.storage_type = qkv ? 13 : 8;
    tensor.byte_size = qkv ? 256 * 704 / 256 * 176 : 1024 * 256 / 32 * 34;
    tensor.absolute_offset = qkv ? 4096 : 1048576;
    layer.tensors.push_back({role, tensor});
  }
  return layer;
}
TEST(LayerValues, FusedQkvBindsDistinctWidthsRowAndParameterOrder) {
  model::ModelDescriptor model;
  model.family = "phi3";
  const auto layer = FusedLayer();
  Producer p;
  std::string error;
  p.model = &model;
  p.asset = "fixture.gguf";
  p.error = &error;
  ConfigRows rows{{99}};
  ASSERT_TRUE(BindFusedQkvMatrices(p, layer, 256, {512, 128, 64, 1024}, "qkv",
                                   rows, {13}, {8}))
      << error;
  ASSERT_EQ(rows.size(), 2);
  EXPECT_EQ(rows[1], (std::vector<uint64_t>{13, 8, 123904, 278528}));
  ASSERT_EQ(p.facts.parameters.size(), 2);
  EXPECT_EQ(p.facts.parameters[0].role, "qkv");
  EXPECT_EQ(p.facts.parameters[1].role, "attention_output");
  EXPECT_EQ(p.facts.parameters[0].tensor.absolute_offset, 4096);
  EXPECT_EQ(p.facts.parameters[1].tensor.absolute_offset, 1048576);
  EXPECT_EQ(p.facts.parameters[0].source_asset, "fixture.gguf");
  EXPECT_EQ(p.facts.parameters[1].layer, 0);
  EXPECT_EQ(p.projection_widths,
            (std::map<uint32_t, uint64_t>{{8, 256}, {13, 704}}));
  EXPECT_EQ(p.packed_input_width, 1024);
}
TEST(LayerValues,
     FusedQkvRejectsMalformedOperandsWithoutPublishingRowOrCapacity) {
  model::ModelDescriptor model;
  model.family = "phi3";
  for (size_t operand = 0; operand < 2; ++operand) {
    for (int mutation = 0; mutation < 10; ++mutation) {
      SCOPED_TRACE(operand);
      SCOPED_TRACE(mutation);
      auto layer = FusedLayer();
      auto &tensor = layer.tensors[operand].tensor;
      Producer p;
      std::string error;
      p.model = &model;
      p.error = &error;
      p.Projection(12, 128, 256);
      const auto capacities = p.projection_widths;
      ConfigRows rows{{99}};
      if (mutation == 0)
        layer.tensors.erase(layer.tensors.begin() + operand);
      if (mutation == 1)
        layer.tensors.push_back(layer.tensors[operand]);
      if (mutation == 2)
        tensor.rank = 3;
      if (mutation == 3)
        tensor.normalized_extents[1]++;
      if (mutation == 4)
        tensor.byte_size--;
      if (mutation == 5) {
        tensor.storage_type = 1; // Native-valid, excluded by operand policy.
        tensor.byte_size =
            tensor.normalized_extents[0] * tensor.normalized_extents[1] * 2;
      }
      if (mutation == 6)
        tensor.absolute_offset = uint64_t(INT64_MAX);
      if (mutation == 7)
        tensor.name = "unrelated.weight";
      if (mutation == 8) {
        // Even an internally consistent rank-three record is not a matrix.
        tensor.rank = 3;
        tensor.normalized_extents[2] = 2;
        tensor.byte_size *= 2;
      }
      if (mutation == 9) {
        auto previous = tensor;
        previous.absolute_offset++;
        p.identities.emplace(tensor.name, previous);
      }
      EXPECT_FALSE(BindFusedQkvMatrices(p, layer, 256, {512, 128, 64, 1024},
                                        "qkv", rows, {13}, {8}));
      EXPECT_FALSE(error.empty());
      EXPECT_EQ(rows, (ConfigRows{{99}}));
      EXPECT_EQ(p.projection_widths, capacities);
      EXPECT_EQ(p.packed_input_width, 128);
    }
  }
}
TEST(LayerValues, FusedQkvDefaultFormatsStillRequireCanonicalProvider) {
  model::ModelDescriptor model;
  model.family = "phi3";
  for (bool canonical : {false, true}) {
    auto layer = FusedLayer();
    auto &qkv = layer.tensors[0].tensor;
    const uint64_t hidden = canonical ? 128 : 64;
    qkv.storage_type = 8;
    qkv.normalized_extents[0] = hidden;
    qkv.byte_size = hidden * 704 / 32 * 34;
    auto &output = layer.tensors[1].tensor;
    output.normalized_extents[1] = hidden;
    output.byte_size = 1024 * hidden / 32 * 34;
    Producer p;
    std::string error;
    p.model = &model;
    p.error = &error;
    ConfigRows rows;
    EXPECT_EQ(BindFusedQkvMatrices(p, layer, hidden, {512, 128, 64, 1024},
                                   "qkv", rows),
              canonical)
        << error;
    if (!canonical) {
      EXPECT_TRUE(rows.empty());
      EXPECT_TRUE(p.projection_widths.empty());
      EXPECT_EQ(p.packed_input_width, 0);
    }
  }
}
model::ModelDescriptor SharedFfnModel(uint64_t hidden = 512,
                                      uint64_t width = 256, uint32_t tag = 8) {
  model::ModelDescriptor m;
  m.family = "qwen35moe";
  m.layers.resize(1);
  for (const char *role : {"shared_gate", "shared_up", "shared_down"}) {
    const bool down = std::string_view(role) == "shared_down";
    const auto in = down ? width : hidden, out = down ? hidden : width;
    model::TensorRecord t;
    EXPECT_TRUE(model::ExpectedTensorName(m, role, 0, &t.name));
    t.rank = out == 1 ? 1 : 2;
    t.normalized_extents = {int64_t(in), int64_t(out), 1, 1};
    t.storage_type = tag;
    EXPECT_TRUE(model::EncodedTensorByteSize(tag, in, out, &t.byte_size));
    t.absolute_offset = 4096 + m.layers[0].tensors.size() * 1048576;
    m.layers[0].tensors.push_back({role, t});
  }
  return m;
}
TEST(LayerValues, SharedFfnOwnsBindingOrderBothRowsAndCapacityMaxima) {
  auto m = SharedFfnModel();
  auto &t = m.layers[0].tensors;
  t[0].tensor.storage_type = 12;
  t[1].tensor.storage_type = 14;
  ASSERT_TRUE(
      model::EncodedTensorByteSize(12, 512, 256, &t[0].tensor.byte_size));
  ASSERT_TRUE(
      model::EncodedTensorByteSize(14, 512, 256, &t[1].tensor.byte_size));
  for (bool canonical : {false, true}) {
    Producer p;
    p.error = nullptr;
    p.model = &m;
    p.asset = "shared.gguf";
    p.Projection(8, 128, 1024);
    FfnValues v{};
    ASSERT_TRUE(
        canonical
            ? BindCanonicalSharedFfn(p, m.layers[0], 512, 256, &v, {12, 14, 8})
            : BindSharedFfn(p, m.layers[0], 512, 256, &v, {12, 14, 8}));
    ASSERT_EQ(p.facts.parameters.size(), 3);
    for (size_t i = 0; i < 3; ++i) {
      EXPECT_EQ(p.facts.parameters[i].role, t[i].role);
      EXPECT_EQ(p.facts.parameters[i].source_asset, "shared.gguf");
      EXPECT_TRUE(SameTensor(p.facts.parameters[i].tensor, t[i].tensor));
    }
    EXPECT_EQ(v.hidden_width, 512);
    EXPECT_EQ(p.projection_widths.at(12), 256);
    EXPECT_EQ(p.projection_widths.at(14), 256);
    EXPECT_EQ(p.projection_widths.at(8), 1024);
    EXPECT_EQ(p.packed_input_width, 512);
    const auto capacities = p.projection_widths;
    ConfigRows rows;
    AppendFfnRow(rows, v);
    AppendFfnFormatsRow(rows, v);
    EXPECT_EQ(rows,
              (ConfigRows{{256, 12, 14, 8, t[0].tensor.byte_size,
                           t[1].tensor.byte_size, t[2].tensor.byte_size},
                          {12, 14, 8, t[0].tensor.byte_size,
                           t[1].tensor.byte_size, t[2].tensor.byte_size}}));
    EXPECT_EQ(p.projection_widths, capacities);
    Producer old;
    old.error = nullptr;
    ConfigRows old_rows;
    ASSERT_TRUE(BuildFfnFormatsConfig(old, v, old_rows));
    EXPECT_EQ(old_rows[0], rows[1]);
    EXPECT_EQ(old.projection_widths.at(12), 256);
    EXPECT_EQ(old.projection_widths.at(14), 256);
    EXPECT_EQ(old.projection_widths.at(8), 512);
  }
}
TEST(LayerValues, SharedFfnKeepsNativeAdmissionAndRankInference) {
  // These direct binder witnesses lie outside current whole-model MoE bounds.
  for (auto m : {SharedFfnModel(64, 64), SharedFfnModel(128, 1, 0)}) {
    const auto hidden = m.layers[0].tensors[0].tensor.normalized_extents[0];
    const auto width = m.layers[0].tensors[0].tensor.normalized_extents[1];
    Producer native, canonical;
    native.error = canonical.error = nullptr;
    native.model = canonical.model = &m;
    native.asset = canonical.asset = "shared.gguf";
    FfnValues v{};
    ASSERT_TRUE(BindSharedFfn(native, m.layers[0], hidden, width, &v, {}));
    EXPECT_EQ(native.facts.parameters.size(), 3);
    EXPECT_FALSE(
        BindCanonicalSharedFfn(canonical, m.layers[0], hidden, width, &v));
  }
}
TEST(LayerValues, SharedFfnLateFailuresPreserveValuesAndCapacities) {
  for (bool canonical : {false, true}) {
    for (int change = 0; change < 9; ++change) {
      SCOPED_TRACE(canonical);
      SCOPED_TRACE(change);
      auto m = SharedFfnModel();
      auto &ts = m.layers[0].tensors;
      auto &down = ts.back().tensor;
      if (change == 0)
        ts.pop_back();
      if (change == 1)
        ts.push_back(ts.back());
      if (change == 2)
        down.rank = 1;
      if (change == 3)
        down.normalized_extents[0] = 128;
      if (change == 4)
        down.storage_type = 0;
      if (change == 5)
        --down.byte_size;
      if (change == 6)
        down.name = "wrong.weight";
      if (change == 7)
        down.absolute_offset = UINT64_MAX;
      Producer p;
      p.error = nullptr;
      p.model = &m;
      p.asset = "shared.gguf";
      p.Projection(8, 128, 1024);
      if (change == 8) {
        auto alias = down;
        ++alias.absolute_offset;
        p.identities.emplace(down.name, alias);
      }
      const auto capacities = p.projection_widths;
      FfnValues v{1, 2, 3, 4, 5, 6, 7, 8};
      EXPECT_FALSE(
          canonical ? BindCanonicalSharedFfn(p, m.layers[0], 512, 256, &v, {8})
                    : BindSharedFfn(p, m.layers[0], 512, 256, &v, {8}));
      ConfigRows rows;
      AppendFfnRow(rows, v);
      EXPECT_EQ(v.hidden_width, 1);
      EXPECT_EQ(rows, (ConfigRows{{2, 3, 4, 5, 6, 7, 8}}));
      EXPECT_EQ(p.projection_widths, capacities);
      EXPECT_EQ(p.packed_input_width, 128);
    }
  }
}
TEST(LayerValues, ZeroTagIsAnActualF32Operand) {
  Producer p;
  ConfigRows rows;
  ASSERT_TRUE(BuildAttentionConfig(
      p, {128, 256, 64, 32, 128, 0, 0, 0, 0, 131072, 32768, 16384, 65536},
      rows));
  EXPECT_EQ(p.projection_widths.at(0), 256);
  EXPECT_EQ(p.packed_input_width, 128);
  ASSERT_EQ(rows.size(), 1);
  EXPECT_EQ(rows[0][4], 131072);
}
TEST(LayerValues, ExpertsKeepWholeTensorBytesAndDoNotSizeDenseProjections) {
  model::ModelDescriptor model;
  model.family = "qwen3moe";
  model.layers.resize(1);
  auto &layer = model.layers.front();
  layer.index = 0;
  const std::array<const char *, 3> roles{"expert_gate", "expert_up",
                                          "expert_down"};
  const std::array<uint32_t, 3> tags{13, 8, 6};
  for (size_t i = 0; i < roles.size(); ++i) {
    model::TensorRecord tensor;
    ASSERT_TRUE(model::ExpectedTensorName(model, roles[i], 0, &tensor.name));
    tensor.rank = 3;
    tensor.storage_type = tags[i];
    tensor.normalized_extents = i == 2 ? std::array<int64_t, 4>{512, 256, 3, 1}
                                       : std::array<int64_t, 4>{256, 512, 3, 1};
    ASSERT_TRUE(model::EncodedTensorByteSize(
        tags[i], tensor.normalized_extents[0], tensor.normalized_extents[1] * 3,
        &tensor.byte_size));
    layer.tensors.push_back({roles[i], tensor});
  }
  Producer p;
  std::string error;
  p.error = &error;
  p.model = &model;
  p.asset = "fixture.gguf";
  p.Projection(12, 128, 64);
  const auto capacities = p.projection_widths;
  ConfigRows rows{{99}};
  ASSERT_TRUE(BindExpertMatrices(p, layer, 256, 512, 3, rows, {13}, {8}, {6}))
      << error;
  ASSERT_EQ(rows.size(), 2u);
  EXPECT_EQ(rows[1], (std::vector<uint64_t>{13, 8, 6, 270336, 417792, 270336}));
  EXPECT_EQ(p.projection_widths, capacities);
  EXPECT_EQ(p.packed_input_width, 128u);
  ASSERT_EQ(p.facts.parameters.size(), 3u);
  for (size_t i = 0; i < roles.size(); ++i) {
    EXPECT_EQ(p.facts.parameters[i].role, roles[i]);
    EXPECT_EQ(p.facts.parameters[i].tensor.byte_size, rows[1][i + 3]);
  }
  const auto original = rows;
  // Down-only Q5_0 cannot be admitted for the up operand, and a late invalid
  // tensor must not append a partial table row or change dense capacities.
  EXPECT_FALSE(BindExpertMatrices(p, layer, 256, 512, 3, rows, {13}, {6}, {6}));
  --layer.tensors.back().tensor.byte_size;
  EXPECT_FALSE(BindExpertMatrices(p, layer, 256, 512, 3, rows, {13}, {8}, {6}));
  EXPECT_EQ(rows, original);
  EXPECT_EQ(p.projection_widths, capacities);
  EXPECT_EQ(p.packed_input_width, 128u);
}
} // namespace
} // namespace hrx::loomify_gguf::internal
