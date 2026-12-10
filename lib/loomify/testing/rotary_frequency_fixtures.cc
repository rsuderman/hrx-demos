// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/rotary_frequencies.h"
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  std::ofstream out(argv[1]);
  out << "template.decl @llm.attention.rope_frequency(%x: f32) -> (f32)\n"
      << "template.decl @llm.decoder.qk_coefficients_direct(%h: index, %lane: index, %pos: index, %step: f32) -> (f32, f32)\n"
      << "template.decl @llm.decoder.qk_coefficients_table(%h: index, %lane: index, %pos: index, %step: f32, %bits: i32, %table: buffer) -> (f32, f32)\n";
  const float steps[] = {
      -0.21586735246819178f, -0.14391157031212786f, 0.0f,
      0.34657359027997265f,  -0.34657359027997265f, 1.2698412698412698f,
      -1.2698412698412698f};
  unsigned id = 0;
  for (float step : steps) {
    std::vector<uint32_t> bits;
    if (!hrx::loomify_gguf::OrdinaryRotaryFrequencyBits(128, step, &bits))
      return 2;
    const auto name = "frequency_" + std::to_string(id++);
    constexpr char hex[] = "0123456789abcdef";
    out << "global.rodata.def @" << name << ".data = align(16) bytes(\"";
    for (uint32_t word : bits)
      for (unsigned shift = 0; shift < 32; shift += 8) {
        const auto byte = (word >> shift) & 255;
        out << hex[byte >> 4] << hex[byte & 15];
      }
    int32_t step_bits;
    std::memcpy(&step_bits, &step, 4);
    out << "\")\nkernel.def @" << name << "() {\n"
        << "  %four = index.constant 4 : index\n  %h = index.constant 128 : index\n  %one = index.constant 1 : index\n"
        << "  kernel.launch.config workgroups(%four, %one, %one) workgroup_size(%h, %one, %one) : index\n"
        << "} launch(%output: buffer) {\n"
        << "  %lane = kernel.workitem.id<x> : index\n  %group = kernel.workgroup.id<x> : index\n"
        << "  %origin = index.constant 0 : offset\n  %h = index.constant 128 : index\n  %half = index.constant 64 : index\n"
        << "  %pair = index.rem %lane, %half : index\n  %pi = index.cast %pair : index to i32\n"
        << "  %pf = scalar.sitofp %pi : i32 to f32\n"
        << "  %step = scalar.constant " << std::setprecision(9)
        << std::showpoint << step << " : f32\n"
        << "  %bits = scalar.constant " << step_bits << " : i32\n"
        << "  %x = scalar.mulf %pf, %step : f32\n"
        << "  %actual = template.apply<@llm.attention.rope_frequency>(%x) : (f32) -> (f32)\n"
        << "  %actual_bits = scalar.bitcast %actual : f32 to i32\n"
        << "  %table = global.load @" << name << ".data : buffer\n"
        << "  %expected = buffer.view %table[%origin] : buffer -> view<64xi32>\n"
        << "  %expected_bits = view.load %expected[%pair] : view<64xi32> -> i32\n"
        << "  %end = index.constant 262143 : index\n  %three = index.constant 3 : index\n"
        << "  %two = index.constant 2 : index\n  %middle = index.constant 65535 : index\n"
        << "  %is_last = index.cmp eq, %group, %three : index\n  %is_middle = index.cmp eq, %group, %two : index\n"
        << "  %small_pos = scf.select %is_middle, %middle, %group : index\n  %pos = scf.select %is_last, %end, %small_pos : index\n"
        << "  %s, %c = template.apply<@llm.decoder.qk_coefficients_direct>(%h, %lane, %pos, %step) : (index, index, index, f32) -> (f32, f32)\n"
        << "  %ts, %tc = template.apply<@llm.decoder.qk_coefficients_table>(%h, %lane, %pos, %step, %bits, %table) : (index, index, index, f32, i32, buffer) -> (f32, f32)\n"
        << "  %other = scalar.constant 0.125 : f32\n"
        << "  %fs, %fc = template.apply<@llm.decoder.qk_coefficients_direct>(%h, %lane, %pos, %other) : (index, index, index, f32) -> (f32, f32)\n"
        << "  %fts, %ftc = template.apply<@llm.decoder.qk_coefficients_table>(%h, %lane, %pos, %other, %bits, %table) : (index, index, index, f32, i32, buffer) -> (f32, f32)\n"
        << "  %fsbits = scalar.bitcast %fs : f32 to i32\n  %fcbits = scalar.bitcast %fc : f32 to i32\n"
        << "  %ftsbits = scalar.bitcast %fts : f32 to i32\n  %ftcbits = scalar.bitcast %ftc : f32 to i32\n"
        << "  %fsf = scalar.cmpi ne, %fsbits, %ftsbits : i32\n  %fcf = scalar.cmpi ne, %fcbits, %ftcbits : i32\n"
        << "  %fallback_failed = scalar.ori %fsf, %fcf : i1\n"
        << "  %sbits = scalar.bitcast %s : f32 to i32\n  %cbits = scalar.bitcast %c : f32 to i32\n"
        << "  %tsbits = scalar.bitcast %ts : f32 to i32\n  %tcbits = scalar.bitcast %tc : f32 to i32\n"
        << "  %f = scalar.cmpi ne, %actual_bits, %expected_bits : i32\n"
        << "  %sf = scalar.cmpi ne, %sbits, %tsbits : i32\n  %cf = scalar.cmpi ne, %cbits, %tcbits : i32\n"
        << "  %coeff_failed = scalar.ori %sf, %cf : i1\n  %first_failed = scalar.ori %f, %coeff_failed : i1\n  %failed = scalar.ori %first_failed, %fallback_failed : i1\n"
        << "  %flag = scalar.extui %failed : i1 to i32\n"
        << "  %out = buffer.view %output[%origin] : buffer -> view<4x128xi32>\n"
        << "  view.store %flag, %out[%group, %lane] : i32, view<4x128xi32>\n  kernel.return\n}\n"
        << "command.def @" << name << ".run() launch(%output: buffer) {\n"
        << "  kernel.launch @" << name
        << "(%output) : (buffer)\n  command.return\n}\n"
        << "func.def @" << name
        << ".expected(%output: buffer) {\n  func.return\n}\n"
        << "check.scenario @" << name
        << ".check {\n  check.trial[1](%trial: index, %entropy: check.entropy) {\n"
        << "    %output = check.generate.fill value(0) : tensor<512xi32>\n"
        << "    check.compare<@" << name << ".run, @" << name
        << ".expected>(%output) : (tensor<512xi32>) -> () {\n"
        << "      check.expect.bitwise actual(%output) expected(%output) : tensor<512xi32>\n"
        << "    }\n  }\n  check.return\n}\n";
  }
  return out.good() ? 0 : 3;
}
