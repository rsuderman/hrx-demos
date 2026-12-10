// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"
#include "gtest/gtest.h"
#include <cstring>
#include <limits>

namespace hrx::model {
namespace {
void Set(GgufCatalog &c, const std::string &key, MetadataScalar value,
         uint32_t type = 6) {
  const auto name = "fixture." + key;
  for (auto &field : c.metadata)
    if (field.key == name) {
      field.source_type = type;
      field.scalar = std::move(value);
      return;
    }
  c.metadata.push_back({name, type, std::move(value)});
}
GgufCatalog Yarn(double factor, uint64_t original_context) {
  GgufCatalog c;
  Set(c, "rope.scaling.type", std::string("yarn"), 8);
  Set(c, "rope.scaling.factor", factor);
  Set(c, "rope.scaling.original_context_length", original_context, 4);
  return c;
}
RopeDescriptor Resolve(const GgufCatalog &c, uint64_t head = 128,
                       uint64_t rotary = 128, double base = 1000000,
                       uint64_t training = 131072) {
  ModelDescriptor m;
  m.rope.width = rotary;
  m.key_head_width = head;
  m.training_context = training;
  m.layers.resize(2);
  internal::ReadRope({c, "fixture."}, m, base);
  EXPECT_EQ(m.layers[0].rope_base, base);
  EXPECT_EQ(m.layers[1].rope_base, base);
  return m.rope;
}
uint32_t Bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}
TEST(YarnFacts, SelectedMetadataProfilesHaveIndependentFrozenFacts) {
  // These expected endpoints and F32 bit patterns are frozen from the reviewed
  // equations and independent staged host calculation, not this resolver.
  struct Profile {
    const char *name;
    uint64_t head, rotary, original;
    double base, factor, beta_fast, log_multiplier, complete;
    float low, high;
    uint32_t amplitude_bits;
  };
  const Profile profiles[] = {
      {"Jan nano", 128, 128, 40960, 1e6, double(float(3.2)), 32, 0, 0, 24, 41,
       0x3f8ee36a},
      {"Bonsai1.7", 128, 128, 8192, 1e6, 4, 32, 0, 0, 17, 34, 0x3f91be9c},
      {"Bonsai4", 128, 128, 8192, 5e6, 4, 32, 0, 0, 15, 30, 0x3f91be9c},
      {"Bonsai8", 128, 128, 16384, 1e6, 4, 32, 0, 0, 20, 37, 0x3f91be9c},
      {"Ministral", 128, 128, 16384, 1e6, 16, 32, 1, 0, 20, 37, 0x3f800000},
      {"Mellum full", 128, 128, 8192, 500000, 16, 32, 0, 1.2772588729858398, 18,
       35, 0x3fa37d38},
      {"Laguna full", 128, 64, 8192, 500000, 32, 64, 0, 1.3465735912322998, 7,
       18, 0x3fac5c86},
      {"GPT OSS", 64, 64, 4096, 150000, 32, 32, 0, 0, 8, 18, 0x3fac5c86},
  };
  for (const auto &p : profiles) {
    SCOPED_TRACE(p.name);
    auto c = Yarn(p.factor, p.original);
    Set(c, "rope.scaling.yarn_beta_fast", p.beta_fast);
    Set(c, "rope.scaling.yarn_log_multiplier", p.log_multiplier);
    if (p.complete)
      Set(c, "rope.scaling.yarn_attn_factor", p.complete);
    const auto r = Resolve(c, p.head, p.rotary, p.base);
    EXPECT_EQ(r.scaling_kind, "yarn");
    EXPECT_EQ(r.scaling_factor, p.factor);
    EXPECT_EQ(r.original_context, p.original);
    EXPECT_EQ(r.width, p.rotary);
    EXPECT_EQ(r.base, p.base);
    EXPECT_EQ(r.yarn_beta_fast, p.beta_fast);
    EXPECT_EQ(r.yarn_beta_slow, 1);
    EXPECT_EQ(r.yarn_low, p.low);
    EXPECT_EQ(r.yarn_high, p.high);
    EXPECT_EQ(Bits(r.yarn_amplitude), p.amplitude_bits);
  }
}
TEST(YarnFacts, DefaultsPrecedenceAndSingleCompleteAmplitude) {
  GgufCatalog c;
  Set(c, "rope.scaling.type", std::string("yarn"), 8);
  auto r = Resolve(c, 128, 128, 1e6, 40960);
  EXPECT_EQ(r.scaling_factor, 1);
  EXPECT_EQ(r.original_context, 40960);
  EXPECT_EQ(Bits(r.yarn_amplitude), 0x3f800000u);
  Set(c, "rope.scale_linear", 4.0);
  EXPECT_EQ(Resolve(c).scaling_factor, 4);
  Set(c, "rope.scaling.factor", 2.0);
  Set(c, "rope.scale_linear", std::string("ignored legacy"), 8);
  EXPECT_EQ(Resolve(c).scaling_factor, 2);
  Set(c, "rope.scaling.attn_factor", 2.0);
  Set(c, "rope.scaling.yarn_attn_factor", 1.25);
  Set(c, "rope.scaling.yarn_log_multiplier", 0.0);
  EXPECT_EQ(Bits(Resolve(c).yarn_amplitude), 0x40200000u);
  Set(c, "rope.scaling.yarn_log_multiplier", 1.0);
  EXPECT_THROW(Resolve(c), std::runtime_error);
  Set(c, "rope.scaling.yarn_log_multiplier", 1e-100);
  EXPECT_THROW(Resolve(c), std::runtime_error);
  Set(c, "rope.scaling.factor", std::string("bad primary"), 8);
  Set(c, "rope.scale_linear", 4.0);
  EXPECT_THROW(Resolve(c), std::runtime_error);
}
TEST(YarnFacts, RejectsMalformedPresentPoliciesAndGeometry) {
  const auto infinity = std::numeric_limits<double>::infinity();
  const std::vector<std::pair<std::string, double>> bad_values{
      {"rope.scaling.factor", 0},
      {"rope.scaling.factor", -1},
      {"rope.scaling.factor", infinity},
      {"rope.scaling.factor", 1e100},
      {"rope.scaling.factor", 1e-100},
      {"rope.scaling.yarn_beta_fast", 0},
      {"rope.scaling.yarn_beta_slow", 0},
      {"rope.scaling.yarn_beta_slow", 33},
      {"rope.scaling.yarn_beta_fast", 1e100},
      {"rope.scaling.yarn_ext_factor", 0},
      {"rope.scaling.yarn_ext_factor", 2},
      {"rope.scaling.yarn_ext_factor", 1.0000000001},
      {"rope.scaling.attn_factor", 0},
      {"rope.scaling.attn_factor", -1},
      {"rope.scaling.attn_factor", 1e100},
      {"rope.scaling.yarn_attn_factor", 0},
      {"rope.scaling.yarn_attn_factor", -1},
      {"rope.scaling.yarn_attn_factor", infinity},
      {"rope.scaling.yarn_log_multiplier", -1},
      {"rope.scaling.yarn_log_multiplier", -1e-100},
      {"rope.scaling.alpha", 1},
      {"rope.scaling.finetuned", 0},
      {"rope.scaling.unknown_policy", 1},
  };
  for (const auto &[key, value] : bad_values) {
    SCOPED_TRACE(key);
    SCOPED_TRACE(value);
    auto c = Yarn(4, 8192);
    Set(c, key, value);
    EXPECT_THROW(Resolve(c), std::runtime_error);
  }
  for (const auto &key :
       {"rope.scaling.factor", "rope.scaling.yarn_beta_fast",
        "rope.scaling.yarn_beta_slow", "rope.scaling.yarn_ext_factor",
        "rope.scaling.attn_factor", "rope.scaling.yarn_attn_factor",
        "rope.scaling.yarn_log_multiplier"}) {
    auto c = Yarn(4, 8192);
    Set(c, key, true, 7);
    EXPECT_THROW(Resolve(c), std::runtime_error) << key;
    Set(c, key, std::string("1.0"), 8);
    EXPECT_THROW(Resolve(c), std::runtime_error) << key;
    Set(c, key, 1.0);
    for (auto &field : c.metadata)
      if (field.key == std::string("fixture.") + key)
        field.source_type = 9;
    EXPECT_THROW(Resolve(c), std::runtime_error) << key;
  }
  auto c = Yarn(4, 0);
  EXPECT_THROW(Resolve(c), std::runtime_error);
  c = Yarn(4, 8192);
  EXPECT_THROW(Resolve(c, 128, 0), std::runtime_error);
  EXPECT_THROW(Resolve(c, 128, 63), std::runtime_error);
  EXPECT_THROW(Resolve(c, 128, 256), std::runtime_error);
  for (double base : {0.5, 1.0, infinity, 1e100})
    EXPECT_THROW(Resolve(c, 128, 128, base), std::runtime_error);
  // Both endpoint clamps and the equal-endpoint denominator have explicit
  // facts.
  c = Yarn(1, 6);
  Set(c, "rope.scaling.yarn_beta_fast", 1.0);
  auto r = Resolve(c, 128, 128, 10000);
  EXPECT_EQ(r.yarn_low, 0);
  EXPECT_EQ(r.yarn_high, 0);
  c = Yarn(1, 131072);
  Set(c, "rope.scaling.yarn_beta_fast", 1e10);
  r = Resolve(c, 128, 128, 2);
  EXPECT_EQ(r.yarn_low, 0);
  EXPECT_EQ(r.yarn_high, 127);
}
TEST(YarnFacts, ExistingNoneLinearAdmissionIsUnchanged) {
  for (const auto &kind : {"none", "linear"}) {
    GgufCatalog c;
    Set(c, "rope.scaling.type", std::string(kind), 8);
    Set(c, "rope.scale_linear", 0.0);
    const auto r = Resolve(c, 128, 128, 1, 128);
    EXPECT_EQ(r.scaling_kind, kind);
    EXPECT_EQ(r.scaling_factor, 1);
    EXPECT_EQ(r.base, 1);
    EXPECT_EQ(r.original_context, 128);
    Set(c, "rope.scaling.attn_factor", 1.0);
    EXPECT_THROW(Resolve(c), std::runtime_error);
  }
}
} // namespace
} // namespace hrx::model
