// Copyright 2026 AMD ROCm Software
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
  EXPECT_FALSE(BuildFusedAttentionConfig(
      p, {128, uint64_t(INT64_MAX), 1, 1, 128, 12, 8, 1, 1}, rows));
  EXPECT_EQ(rows, original);
  EXPECT_EQ(p.projection_widths, capacities);
  EXPECT_EQ(p.packed_input_width, 128);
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
} // namespace
} // namespace hrx::loomify_gguf::internal
