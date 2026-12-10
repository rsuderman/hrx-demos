#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent finite Muse adapter anchors; no production arithmetic import."""

import math
from pathlib import Path
import struct
import sys


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bank(name, values):
    return (
        "global.rodata.def @muse.test."
        + name
        + ' = bytes("'
        + b"".join(struct.pack("<f", v) for v in values).hex()
        + '")\n'
    )


def copy(name, arg, count):
    return f"""  %{arg}_bank = global.load @muse.test.{name} : buffer
  %{arg}_src = buffer.view %{arg}_bank[%origin] : buffer -> view<{count}xf32>
  %{arg}_dst = buffer.view %{arg}[%origin] : buffer -> view<{count}xf32>
  %{arg}_size = index.constant {count} : index
  scf.for %i = [%zero to %{arg}_size step %one] {{
    %value = view.load %{arg}_src[%i] : view<{count}xf32> -> f32
    view.store %value, %{arg}_dst[%i] : f32,view<{count}xf32>
  }}\n"""


common = """  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %origin = index.constant 0 : offset
"""
lines = [
    """kernel.decl @muse_glimmer.embedding_norm(%rows:index,%width:index) launch(%rows:index,%width:index,%epsilon:f32,%count:buffer,%input:buffer,%output:buffer)
kernel.decl @llm.decoder.rmsnorm_active(%rows:index,%width:index) launch(%rows:index,%width:index,%epsilon:f32,%count:buffer,%input:buffer,%gamma:buffer,%output:buffer)
kernel.decl @muse_glimmer.sigmoid(%rows:index,%width:index) launch(%rows:index,%width:index,%count:buffer,%input:buffer,%output:buffer)
func.decl @muse_glimmer.score(%value:f32) -> (f32)
"""
]
for mode in ["unweighted", "weighted", "sigmoid", "score"]:
    for n in [0, 2, 4]:
        width = 6656 if mode in ["weighted", "unweighted"] else 128
        rows = 3
        size = rows * width
        active = n if 0 < n <= rows else 0
        values = [
            (
                f32(
                    (i % 31 - 15)
                    * (0.00001 if mode in ["weighted", "unweighted"] else 0.5)
                )
                if i < active * width
                else math.nan
            )
            for i in range(size)
        ]
        if mode == "score":
            values = [
                (
                    [-1000, -100, -1, -0.01, 0, 0.01, 1, 100, 1000][i % 9]
                    if i < active * width
                    else math.nan
                )
                for i in range(size)
            ]
        gamma = [f32(0.5 + (i % 7) / 8) for i in range(width)]
        epsilon = f32(1e-5)
        expected = [0.0] * size
        for row in range(active):
            x = values[row * width : (row + 1) * width]
            if mode in ["weighted", "unweighted"]:
                inv = 1 / math.sqrt(
                    math.fsum(float(v) * v for v in x) / width + epsilon
                )
                expected[row * width : (row + 1) * width] = [
                    f32(f32(v * inv) * (gamma[i] if mode == "weighted" else 1))
                    for i, v in enumerate(x)
                ]
            elif mode == "sigmoid":
                expected[row * width : (row + 1) * width] = [
                    f32(1 / (1 + math.exp(-v))) for v in x
                ]
            else:
                expected[row * width : (row + 1) * width] = [
                    f32(20 * math.tanh(float(f32(0.1961161345243454)) * v / 20))
                    for v in x
                ]
        name = f"{mode}{n}"
        decl = "%count:buffer,%input:buffer,%gamma:buffer,%output:buffer"
        types = (
            f"tensor<3xi32>,tensor<{size}xf32>,tensor<{width}xf32>,tensor<{size}xf32>"
        )
        lines.extend(
            [
                bank(name + "input", values),
                bank(name + "gamma", gamma),
                bank(name + "expected", expected),
            ]
        )
        lines.append(
            f"func.def @muse.test.{name}.init({decl}) {{\n"
            + common
            + copy(name + "input", "input", size)
            + copy(name + "gamma", "gamma", width)
            + "  func.return\n}\n"
        )
        lines.append(
            f"func.def @muse.test.{name}.expected({decl}) {{\n"
            + common
            + copy(name + "expected", "output", size)
            + "  func.return\n}\n"
        )
        text = (
            f"command.def @muse.test.{name}.actual() launch({decl}) {{\n"
            + common
            + f"  %rows = index.constant {rows} : index\n  %width = index.constant {width} : index\n  %epsilon = scalar.constant {epsilon!r} : f32\n"
        )
        if mode in ["weighted", "unweighted", "sigmoid"]:
            kernel = {
                "weighted": "llm.decoder.rmsnorm_active",
                "unweighted": "muse_glimmer.embedding_norm",
                "sigmoid": "muse_glimmer.sigmoid",
            }[mode]
            args = (
                "%rows,%width,"
                + ("%epsilon," if mode != "sigmoid" else "")
                + "%count,%input,"
                + ("%gamma," if mode == "weighted" else "")
                + "%output"
            )
            kinds = (
                "index,index,"
                + ("f32," if mode != "sigmoid" else "")
                + "buffer,buffer,"
                + ("buffer," if mode == "weighted" else "")
                + "buffer"
            )
            text += f"  kernel.launch @{kernel}[%rows,%width]({args}) : [index,index]({kinds})\n"
        else:
            # The pure score helper runs in a real kernel to observe device AFN behavior.
            text += "  kernel.launch @muse.test.score[%rows,%width](%rows,%width,%count,%input,%output) : [index,index](index,index,buffer,buffer,buffer)\n"
        lines.append(text + "  command.return\n}\n")
        lines.append(f"""check.scenario @muse.{name} {{
 check.trial[1](%trial:index,%entropy:check.entropy) {{
  %count = check.generate.fill value({n}) : tensor<3xi32>
  %input = check.generate.fill value(99.0) : tensor<{size}xf32>
  %gamma = check.generate.fill value(99.0) : tensor<{width}xf32>
  %storage = check.generate.fill value(-77.0) : tensor<{size+8}xf32>
  %output = check.tensor.view %storage offset(16) : tensor<{size+8}xf32> -> tensor<{size}xf32>
  %prefix = check.tensor.view %storage offset(0) : tensor<{size+8}xf32> -> tensor<4xf32>
  %suffix = check.tensor.view %storage offset({4*(size+4)}) : tensor<{size+8}xf32> -> tensor<4xf32>
  check.generate<@muse.test.{name}.init>(%count,%input,%gamma,%output) : ({types}) -> ()
  check.compare<@muse.test.{name}.actual,@muse.test.{name}.expected>(%count,%input,%gamma,%output) : ({types}) -> () {{
   check.expect.approximate actual(%output) expected(%output) atol(0.00001) rtol(0.00001) nan(same) : tensor<{size}xf32>,tensor<{size}xf32>
   check.expect.bitwise actual(%input) expected(%input) : tensor<{size}xf32>
   check.expect.bitwise actual(%gamma) expected(%gamma) : tensor<{width}xf32>
   check.expect.bitwise actual(%count) expected(%count) : tensor<3xi32>
   check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>
   check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>
  }}
 }}
 check.return
}}""")
# Host independent tanh anchors above, device invokes production pure helper.
lines.insert(
    1,
    """func.decl @llm.decoder.active_row(%row:index,%rows:index,%count:buffer) -> (i1)
kernel.def @muse.test.score(%rows0:index,%width0:index) {
 %rows=index.assume %rows0 [range(%rows0,1,512)] : index
 %one=index.constant 1 : index
 %threads=index.constant 128 : index
 kernel.launch.config workgroups(%one,%rows,%one) workgroup_size(%threads,%one,%one) : index
} launch(%rows0:index,%width0:index,%count:buffer,%input:buffer,%output:buffer) {
 %rows=index.assume %rows0 [range(%rows0,1,512)] : index
 %width=index.assume %width0 [range(%width0,128,128)] : index
 %row0=kernel.workgroup.id<y> : index
 %row=index.assume %row0 [range(%row0,0,511),lt(%row0,%rows)] : index
 %lane0=kernel.workitem.id<x> : index
 %lane=index.assume %lane0 [range(%lane0,0,127),lt(%lane0,%width)] : index
 %origin=index.constant 0 : offset
 %active=func.call @llm.decoder.active_row(%row,%rows,%count) : (index,index,buffer)->(i1)
 %in=buffer.view %input[%origin] : buffer -> view<[%rows]x[%width]xf32>
 %out=buffer.view %output[%origin] : buffer -> view<[%rows]x[%width]xf32>
 %value=scf.if %active -> (f32) {
  %raw=view.load %in[%row,%lane] : view<[%rows]x[%width]xf32> -> f32
  %score=func.call @muse_glimmer.score(%raw) : (f32)->(f32)
  scf.yield %score : f32
 } else { %zero=scalar.constant 0.0 : f32
  scf.yield %zero : f32 }
 view.store %value,%out[%row,%lane] : f32,view<[%rows]x[%width]xf32>
 kernel.return
}
""",
)
Path(sys.argv[1]).write_text("\n".join(lines) + "\n")
