#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Independent interleaved-row and staged-F32 partial-factor rotary anchors."""

import math
from pathlib import Path
import struct
import sys


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def floats(xs):
    return b"".join(struct.pack("<f", x) for x in xs)


text = ["""// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
kernel.decl @llm.projection.split_gate_up(%rows:index,%width:index) launch(%rows:index,%width:index,%count:buffer,%fused:buffer,%gate:buffer,%up:buffer)
kernel.decl @llm.attention.prepare_qk_partial_factored_h128(%rows:index,%heads:index) launch(%capacity:index,%step:f32,%amplitude:f32,%origin:offset,%epoch:buffer,%projection:buffer,%factors:buffer,%output:buffer)
"""]


def copy_blob(label, arg, data):
    text.append(f'global.rodata.def @{label}.data = bytes("{data.hex()}")\n')
    return f""" %{arg}_source = global.load @{label}.data : buffer
 %{arg}_origin = index.constant 0 : offset
 %{arg}_src = buffer.view %{arg}_source[%{arg}_origin] : buffer -> view<{len(data)}xi8>
 %{arg}_dst = buffer.view %{arg}[%{arg}_origin] : buffer -> view<{len(data)}xi8>
 %{arg}_zero = index.constant 0 : index
 %{arg}_one = index.constant 1 : index
 %{arg}_bytes = index.constant {len(data)} : index
 scf.for %{arg}_i = [%{arg}_zero to %{arg}_bytes step %{arg}_one] {{
  %{arg}_v = view.load %{arg}_src[%{arg}_i] : view<{len(data)}xi8> -> i8
  view.store %{arg}_v,%{arg}_dst[%{arg}_i] : i8,view<{len(data)}xi8>
 }}
"""


def case(name, inputs, outputs, body, budget=0, tails=None):
    init = "".join(
        copy_blob(name + "." + arg, arg, data) for arg, data in inputs.items()
    )
    expected = "".join(
        copy_blob(name + "." + arg, arg, floats(values))
        for arg, values in outputs.items()
    )
    signature = ",".join(f"%{arg}:buffer" for arg in [*inputs, *outputs])
    args = ",".join("%" + arg for arg in [*inputs, *outputs])
    types = ",".join("buffer" for _ in [*inputs, *outputs])
    text.append(
        f"""func.def @{name}.init({','.join('%'+a+':buffer' for a in inputs)}) {{
{init} func.return
}}
func.def @{name}.expected({signature}) {{
{expected} func.return
}}
command.def @{name}.actual() launch({signature}) {{
{body} command.return
}}
check.scenario @{name}.case {{
 check.trial[1](%trial:index,%entropy:check.entropy) {{
"""
    )
    tensor_types = []
    for arg, data in inputs.items():
        size = len(data)
        text.append(
            f"""  %{arg}_owner = check.generate.fill value(83) : tensor<{size+32}xi8>
  %{arg} = check.tensor.view %{arg}_owner offset(16) : tensor<{size+32}xi8> -> tensor<{size}xi8>
"""
        )
        tensor_types.append(f"tensor<{size}xi8>")
    text.append(
        f"  check.generate<@{name}.init>("
        + ",".join("%" + a for a in inputs)
        + ") : ("
        + ",".join(tensor_types)
        + ") -> ()\n"
    )
    for arg, values in outputs.items():
        n = len(values)
        text.append(
            f"""  %{arg}_owner = check.generate.fill value(-99.0) : tensor<{n+8}xf32>
  %{arg} = check.tensor.view %{arg}_owner offset(16) : tensor<{n+8}xf32> -> tensor<{n}xf32>
  %{arg}_prefix = check.tensor.view %{arg}_owner offset(0) : tensor<{n+8}xf32> -> tensor<4xf32>
  %{arg}_suffix = check.tensor.view %{arg}_owner offset({(n+4)*4}) : tensor<{n+8}xf32> -> tensor<4xf32>
"""
        )
        tensor_types.append(f"tensor<{n}xf32>")
    if tails:
        for ident, (arg, at, n) in enumerate(tails):
            text.append(
                f"  %tail{ident} = check.tensor.view %{arg} offset({at*4}) : tensor<{len(outputs[arg])}xf32> -> tensor<{n}xf32>\n"
            )
    text.append(
        f"  check.compare<@{name}.actual,@{name}.expected>({args}) : ("
        + ",".join(tensor_types)
        + ") -> () {\n"
    )
    for arg, data in inputs.items():
        text.append(
            f"   check.expect.bitwise actual(%{arg}_owner) expected(%{arg}_owner) : tensor<{len(data)+32}xi8>\n"
        )
    for arg, values in outputs.items():
        n = len(values)
        if budget:
            text.append(
                f"   check.expect.approximate actual(%{arg}) expected(%{arg}) atol({budget:.17e}) rtol(0.0) nan(same) : tensor<{n}xf32>,tensor<{n}xf32>\n"
            )
        else:
            text.append(
                f"   check.expect.bitwise actual(%{arg}) expected(%{arg}) : tensor<{n}xf32>\n"
            )
        for guard in ["prefix", "suffix"]:
            text.append(
                f"   check.expect.bitwise actual(%{arg}_{guard}) expected(%{arg}_{guard}) : tensor<4xf32>\n"
            )
    if tails:
        for ident, (_, _, n) in enumerate(tails):
            text.append(
                f"   check.expect.bitwise actual(%tail{ident}) expected(%tail{ident}) : tensor<{n}xf32>\n"
            )
    text.append("  }\n }\n check.return\n}\n")


for rows, width in [(1, 256), (17, 256), (65, 256), (17, 8192)]:
    for active in sorted({0, rows // 2, rows, -1, rows + 1}):
        live = active if 0 <= active <= rows else 0
        fused = []
        gate = []
        up = []
        for row in range(rows):
            g = [f32((row + 1) / 8 + (j % 17 - 8) / 16) for j in range(width)]
            u = [f32((row % 7 - 3) / 4 - (j % 13) / 32) for j in range(width)]
            fused += g + u if row < live else [math.nan] * (2 * width)
            gate += g if row < live else [0.0] * width
            up += u if row < live else [0.0] * width
        case(
            f"split_r{rows}_w{width}_n{active+1}",
            dict(fused=floats(fused), count=struct.pack("<3i", active, 11, 23)),
            dict(gate=gate, up=up),
            f""" %rows = index.constant {rows} : index
 %width = index.constant {width} : index
 kernel.launch @llm.projection.split_gate_up[%rows,%width](%rows,%width,%count,%fused,%gate,%up) : [index,index](index,index,buffer,buffer,buffer,buffer)
""",
        )

step = f32(-2 * math.log(10000) / 96)
amplitude = f32(1.190238118171692)
for rows, heads in [(1, 24), (1, 8), (17, 2), (65, 2)]:
    for base, active, nonuniform in dict.fromkeys(
        [
            (0, rows, False),
            (1, rows, True),
            (4095, 1, True),
            (4096, rows, True),
            (0, 0, True),
            (0, rows // 2, True),
        ]
    ):
        factors = [f32(0.5 + j / 32) if nonuniform else 1.0 for j in range(48)]
        raw = []
        out = []
        tails = []
        for row in range(rows):
            for head in range(heads):
                valid = 0 < active <= rows and row < active and base + row < 4096
                x = [f32(((j * 7 + head * 3 + row) % 29 - 14) / 4) for j in range(128)]
                for j, value in zip(
                    range(96, 102), [-0.0, 0.0, 2**-149, math.inf, -math.inf, math.nan]
                ):
                    x[j] = value
                raw += x if valid else [math.nan] * 128
                y = [0.0] * 128
                if valid:
                    y = x.copy()
                    for j in range(48):
                        frequency = f32(math.exp(f32(j * step)))
                        angle = f32(f32((base + row) * frequency) / factors[j])
                        c, s = math.cos(angle), math.sin(angle)
                        y[j] = f32(amplitude * (x[j] * c - x[j + 48] * s))
                        y[j + 48] = f32(amplitude * (x[j + 48] * c + x[j] * s))
                at = len(out)
                out += y
                tails.append(("output", at + 96, 32))
        # Same predeclared local trigonometric budget motif as YaRN fixtures.
        budget = 2e-5 + 2e-5 * 3.5 * amplitude
        case(
            f"rope_r{rows}_h{heads}_p{base}_n{active}_f{int(nonuniform)}",
            dict(
                epoch=bytes([71]) * 20 + struct.pack("<5i", active, base, 7, 9, 0),
                input=floats(raw),
                factors=floats(factors),
            ),
            dict(output=out),
            f""" %rows = index.constant {rows} : index
 %heads = index.constant {heads} : index
 %capacity = index.constant 4096 : index
 %origin = index.constant 20 : offset
 %step = scalar.constant {step:.17e} : f32
 %amplitude = scalar.constant {amplitude:.17e} : f32
 kernel.launch @llm.attention.prepare_qk_partial_factored_h128[%rows,%heads](%capacity,%step,%amplitude,%origin,%epoch,%input,%factors,%output) : [index,index](index,f32,f32,offset,buffer,buffer,buffer,buffer)
""",
            budget=budget,
            tails=tails,
        )

Path(sys.argv[1]).write_text("".join(text))
