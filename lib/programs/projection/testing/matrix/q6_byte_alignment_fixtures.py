#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Exact Q6 half staging across adjacent 210-byte blocks with uniform loads."""

from pathlib import Path
import struct
import sys
from types import SimpleNamespace

from canonical_fixtures import copy_body, f16, f32
from wide_q6_fixtures import weights


def emit(destination):
    wire, values = weights(SimpleNamespace(f16=f16, f32=f32), 512, 1, fault="scaled")
    expected = struct.pack("<512e", *values[0])
    text = f"""// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
// Odd 210-byte blocks are two-byte aligned, including with uniform addresses.
template.decl @ggml.q6k.f16_fma16(%weight:buffer,%origin:offset,%column:index) -> (vector<16xf16>)
global.rodata.def @q6_alignment.weights = bytes("{wire.hex()}")
global.rodata.def @q6_alignment.expected = bytes("{expected.hex()}")
func.def @q6_alignment.init(%weight:buffer) {{
{copy_body("q6_alignment.weights", "weight", len(wire), "i8")} func.return
}}
func.def @q6_alignment.reference(%weight:buffer,%output:buffer) {{
{copy_body("q6_alignment.expected", "output", len(expected), "i8")} func.return
}}
kernel.def @q6_alignment.stage() {{
 %groups = index.constant 32 : index
 %one = index.constant 1 : index
 kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%one,%one,%one) : index
}} launch(%weight:buffer,%output:buffer) {{
 %tile0 = kernel.workgroup.id<x> : index
 %tile = index.assume %tile0 [range(%tile0,0,31)] : index
 %step = index.constant 16 : index
 %column = index.mul %tile,%step : index
 %origin = index.constant 0 : offset
 %values = template.apply<@ggml.q6k.f16_fma16>(%weight,%origin,%column) : (buffer,offset,index) -> (vector<16xf16>)
 %out = buffer.view %output[%origin] : buffer -> view<512xf16>
 vector.store %values,%out[%column] : vector<16xf16>,view<512xf16>
 kernel.return
}}
command.def @q6_alignment.actual() launch(%weight:buffer,%output:buffer) {{
 kernel.launch @q6_alignment.stage[](%weight,%output) : [](buffer,buffer)
 command.return
}}
check.scenario @q6_alignment {{
 check.trial[1](%trial:index,%entropy:check.entropy) {{
  %weight = check.generate.fill value(83) : tensor<{len(wire)}xi8>
  %owner = check.generate.fill value(-99.0) : tensor<544xf16>
  %output = check.tensor.view %owner offset(32) : tensor<544xf16> -> tensor<512xf16>
  check.generate<@q6_alignment.init>(%weight) : (tensor<{len(wire)}xi8>) -> ()
  check.compare<@q6_alignment.actual,@q6_alignment.reference>(%weight,%output) : (tensor<{len(wire)}xi8>,tensor<512xf16>) -> () {{
   check.expect.bitwise actual(%owner) expected(%owner) : tensor<544xf16>
   check.expect.bitwise actual(%weight) expected(%weight) : tensor<{len(wire)}xi8>
  }}
 }}
 check.return
}}
"""
    Path(destination).write_text(text)


if __name__ == "__main__":
    emit(sys.argv[1])
