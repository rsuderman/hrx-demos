// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/rotary_frequencies.h"
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
namespace hrx::loomify_gguf {
namespace {
// Volatile stores make each recipe rounding observable, including under FMA.
float F32(double value) {
  volatile float r = static_cast<float>(value);
  return r;
}
double Mul(double a, double b) {
  volatile double r = a * b;
  return r;
}
double Add(double a, double b) {
  volatile double r = a + b;
  return r;
}
uint32_t Bits(float value) {
  uint32_t r;
  std::memcpy(&r, &value, 4);
  return r;
}
constexpr double kPolynomial[] = {4.7794773323873853e-14,
                                  7.6471637318198164e-13,
                                  1.1470745597729725e-11,
                                  1.6059043836821613e-10,
                                  2.08767569878681e-09,
                                  2.505210838544172e-08,
                                  2.7557319223985888e-07,
                                  2.7557319223985893e-06,
                                  2.4801587301587302e-05,
                                  0.00019841269841269841,
                                  0.0013888888888888889,
                                  0.0083333333333333332,
                                  0.041666666666666664,
                                  0.16666666666666666,
                                  0.5,
                                  1.0,
                                  1.0};
} // namespace
bool OrdinaryRotaryFrequencyBits(uint64_t width, float log_step,
                                 std::vector<uint32_t> *bits) {
  if (!bits || !width || width > 512 || width % 2 || !std::isfinite(log_step) ||
      !std::numeric_limits<float>::is_iec559 ||
      !std::numeric_limits<double>::is_iec559 ||
      std::fegetround() != FE_TONEAREST)
    return false;
  std::vector<uint32_t> values;
  for (uint64_t pair = 0; pair < width / 2; ++pair) {
    const float x = F32(double(F32(double(pair))) * double(log_step));
    if (x < -80.0f || x > 80.0f)
      return false;
    const float power =
        std::round(F32(double(x) * double(1.4426950408889634f)));
    const int exponent = static_cast<int>(power) + 127;
    if (exponent <= 0 || exponent >= 255)
      return false;
    const double residual =
        Add(double(x), -Mul(double(power), 0.69314718055994529));
    double p = kPolynomial[0];
    for (unsigned i = 1; i < sizeof(kPolynomial) / sizeof(*kPolynomial); ++i)
      p = Add(Mul(p, residual), kPolynomial[i]);
    const uint32_t scale_bits = uint32_t(exponent) << 23;
    float scale;
    std::memcpy(&scale, &scale_bits, 4);
    values.push_back(Bits(F32(Mul(p, double(scale)))));
  }
  *bits = std::move(values);
  return true;
}
std::string EmitOrdinaryRotaryFrequencies(uint64_t width, float log_step,
                                          uint64_t stationary_pairs) {
  std::vector<uint32_t> bits;
  if (width != 128 || !OrdinaryRotaryFrequencyBits(width, log_step, &bits))
    return {};
  for (size_t pair = 0; pair < bits.size(); ++pair)
    if ((stationary_pairs >> pair) & 1)
      bits[pair] = 0;
  constexpr char hex[] = "0123456789abcdef";
  std::ostringstream out;
  out << "global.rodata.def @llm.rotary.frequency_data = align(16) bytes(\"";
  for (uint32_t word : bits)
    for (unsigned shift = 0; shift < 32; shift += 8) {
      const auto byte = (word >> shift) & 255;
      out << hex[byte >> 4] << hex[byte & 15];
    }
  int32_t step_bits;
  std::memcpy(&step_bits, &log_step, 4);
  out << "\")\n"
      << "template.decl @llm.decoder.qk_coefficients(%h: index, %lane: index, %position: index, %step: f32) -> (f32, f32)\n"
      << "template.decl @llm.decoder.qk_coefficients_table(%h: index, %lane: index, %position: index, %step: f32, %bits: i32, %table: buffer) -> (f32, f32)\n"
      << "template.def<@llm.decoder.qk_coefficients> priority(2) @llm_rotary_table_coefficients(%h: index, %lane: index, %position: index, %step: f32) -> (f32, f32) where [eq(%h, 128)] {\n"
      << "  %table = global.load @llm.rotary.frequency_data : buffer\n"
      << "  %bits = scalar.constant " << step_bits << " : i32\n"
      << "  %s, %c = template.apply<@llm.decoder.qk_coefficients_table>(%h, %lane, %position, %step, %bits, %table) : (index, index, index, f32, i32, buffer) -> (f32, f32)\n"
      << "  template.return %s, %c : f32, f32\n}\n";
  return out.str();
}
} // namespace hrx::loomify_gguf
