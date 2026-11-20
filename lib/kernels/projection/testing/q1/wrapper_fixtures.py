#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Q1 public policy-row count/poison/guard cases over independent dot budgets."""

from pathlib import Path
import struct
import sys
from contraction_fixtures import data

text = ["""// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
template.decl @llm.projection.policy_rows(%profile:index,%rows:index,%K:index,%N:index,%tag:index,%bytes:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
"""]
for capacity in (1, 8, 16, 17, 512):
    for active in sorted({0, capacity // 2, capacity}):
        name = f"q1_policy_r{capacity}_a{active}"
        width, columns = 128, 9
        weights, _, inputs, expected, budget = data(capacity, width, columns, "general")
        inputs = inputs[: active * width * 4] + struct.pack("<I", 0x7FC11223) * (
            (capacity - active) * width
        )
        expected = expected[: active * columns * 4] + bytes(
            (capacity - active) * columns * 4
        )
        for key, raw in [
            ("weight", weights),
            ("input", inputs),
            ("expected", expected),
        ]:
            text.append(
                f'global.rodata.def @{name}.{key}_data = bytes("{raw.hex()}")\n'
            )
        text.append(
            f"func.def @{name}.init(%weight:buffer,%input:buffer,%count:buffer) {{\n"
        )
        for key, size in [("weight", len(weights)), ("input", len(inputs))]:
            text.append(f""" %{key}_raw = global.load @{name}.{key}_data : buffer
 %{key}_origin = index.constant 0 : offset
 %{key}_src = buffer.view %{key}_raw[%{key}_origin] : buffer -> view<{size}xi8>
 %{key}_dst = buffer.view %{key}[%{key}_origin] : buffer -> view<{size}xi8>
 %{key}_zero = index.constant 0 : index
 %{key}_one = index.constant 1 : index
 %{key}_n = index.constant {size} : index
 scf.for %i = [%{key}_zero to %{key}_n step %{key}_one] {{
  %v = view.load %{key}_src[%i] : view<{size}xi8> -> i8
  view.store %v,%{key}_dst[%i] : i8,view<{size}xi8>
 }}
""")
        text.append(f""" %origin = index.constant 0 : offset
 %c = buffer.view %count[%origin] : buffer -> view<3xi32>
 %active = scalar.constant {active} : i32
 %zero = scalar.constant 0 : i32
 view.store %active,%c[0] : i32,view<3xi32>
 view.store %zero,%c[1] : i32,view<3xi32>
 view.store %zero,%c[2] : i32,view<3xi32>
 func.return
}}
command.def @{name}.actual() launch(%weight:buffer,%input:buffer,%count:buffer,%output:buffer) {{
 %profile = index.constant 1 : index
 %rows = index.constant {capacity} : index
 %K = index.constant {width} : index
 %N = index.constant {columns} : index
 %tag = index.constant 41 : index
 %bytes = index.constant {len(weights)} : index
 %origin = index.constant 0 : offset
 %w = buffer.view %weight[%origin] : buffer -> view<[%bytes]xi8>
 template.apply<@llm.projection.policy_rows>(%profile,%rows,%K,%N,%tag,%bytes,%count,%input,%w,%output) : (index,index,index,index,index,index,buffer,buffer,view<[%bytes]xi8>,buffer)
 command.return
}}
func.def @{name}.expected(%weight:buffer,%input:buffer,%count:buffer,%output:buffer) {{
 %data = global.load @{name}.expected_data : buffer
 %origin = index.constant 0 : offset
 %src = buffer.view %data[%origin] : buffer -> view<{capacity*columns}xf32>
 %dst = buffer.view %output[%origin] : buffer -> view<{capacity*columns}xf32>
 %zero = index.constant 0 : index
 %one = index.constant 1 : index
 %n = index.constant {capacity*columns} : index
 scf.for %i = [%zero to %n step %one] {{
  %v = view.load %src[%i] : view<{capacity*columns}xf32> -> f32
  view.store %v,%dst[%i] : f32,view<{capacity*columns}xf32>
 }}
 func.return
}}
check.scenario @{name}.case {{
 check.trial[1](%trial:index,%entropy:check.entropy) {{
  %wo = check.generate.fill value(83) : tensor<{len(weights)+32}xi8>
  %w = check.tensor.view %wo offset(16) : tensor<{len(weights)+32}xi8> -> tensor<{len(weights)}xi8>
  %xo = check.generate.fill value(71) : tensor<{len(inputs)+32}xi8>
  %x = check.tensor.view %xo offset(16) : tensor<{len(inputs)+32}xi8> -> tensor<{len(inputs)}xi8>
  %count = check.generate.fill value(0) : tensor<3xi32>
  check.generate<@{name}.init>(%w,%x,%count) : (tensor<{len(weights)}xi8>,tensor<{len(inputs)}xi8>,tensor<3xi32>) -> ()
  %yo = check.generate.fill value(-999.0) : tensor<{capacity*columns+8}xf32>
  %y = check.tensor.view %yo offset(16) : tensor<{capacity*columns+8}xf32> -> tensor<{capacity*columns}xf32>
  %pre = check.tensor.view %yo offset(0) : tensor<{capacity*columns+8}xf32> -> tensor<4xf32>
  %post = check.tensor.view %yo offset({(capacity*columns+4)*4}) : tensor<{capacity*columns+8}xf32> -> tensor<4xf32>
  %inactive = check.tensor.view %y offset({active*columns*4}) : tensor<{capacity*columns}xf32> -> tensor<{(capacity-active)*columns}xf32>
  check.compare<@{name}.actual,@{name}.expected>(%w,%x,%count,%y) : (tensor<{len(weights)}xi8>,tensor<{len(inputs)}xi8>,tensor<3xi32>,tensor<{capacity*columns}xf32>) -> () {{
   check.expect.bitwise actual(%wo) expected(%wo) : tensor<{len(weights)+32}xi8>
   check.expect.bitwise actual(%xo) expected(%xo) : tensor<{len(inputs)+32}xi8>
   check.expect.bitwise actual(%count) expected(%count) : tensor<3xi32>
   check.expect.bitwise actual(%pre) expected(%pre) : tensor<4xf32>
   check.expect.bitwise actual(%post) expected(%post) : tensor<4xf32>
""")
        if active < capacity:
            text.append(
                f"   check.expect.bitwise actual(%inactive) expected(%inactive) : tensor<{(capacity-active)*columns}xf32>\n"
            )
        text.append(
            f"""   check.expect.approximate actual(%y) expected(%y) atol({budget!r}) rtol(0.0) nan(same) : tensor<{capacity*columns}xf32>,tensor<{capacity*columns}xf32>
  }}
 }}
 check.return
}}
"""
        )
Path(sys.argv[1]).write_text("".join(text))
