#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Independent codec-role/tile coverage for the common fused product binding."""

import math
from pathlib import Path
import struct
import sys

import codec_tile_fixtures as c

h = c.h
TILES = ((64, 64), (64, 128), (128, 64), (128, 128))


def emit(destination, capacity=0):
    K, N = 256, 128
    pairs = list(
        dict.fromkeys(
            [(t, 12) for t in c.TAGS] + [(12, t) for t in c.TAGS] + [(14, 14)]
        )
    )
    if capacity:
        pairs = [(8, 12), (12, 8)]
    out = [
        "// Copyright 2026 AMD ROCm Software\n// SPDX-License-Identifier: MIT\n",
        h.fixture_config(tokens=512),
        "kernel.decl @llm.projection.prepare_scaled_f16(%C:index,%P:index,%K:index) launch(%C:index,%P:index,%K:index,%origin:offset,%count:buffer,%input:buffer,%scales:buffer,%output:buffer)\n",
        "kernel.decl @llm.platform.paired_matmul(%gt:index,%ut:index,%M:index,%TN:index,%logical_capacity: index,%rows:index,%K:index,%N:index,%depth:index,%factor:index) launch(%gt:index,%ut:index,%M:index,%TN:index,%logical_capacity: index,%rows:index,%K:index,%N:index,%depth:index,%factor:index,%count:buffer,%input:buffer,%scales:buffer,%gate:buffer,%up:buffer,%output:buffer)\n",
    ]
    data = {}
    for tag in c.TAGS:
        wire, logical = c.weights(tag, K, N)
        row_bytes = len(wire) // N
        up_wire = wire[row_bytes:] + wire[:row_bytes]
        rounded = [[h.f16(v) for v in row] for row in logical]
        # Rotate output channels for the up operand so swapping product planes
        # cannot accidentally pass when both codecs happen to match.
        up_rounded = rounded[1:] + rounded[:1]
        data[tag] = (wire, up_wire, rounded, up_rounded)
        out += [
            h.bank(f"paircodec{tag}.gate", wire),
            h.bank(f"paircodec{tag}.up", up_wire),
        ]
    for rows in ((capacity + 63) // 64 * 64,) if capacity else (128, 256):
        inputs = [c.x(r, k) for r in range(rows) for k in range(K)]
        out.append(
            h.bank(f"pairinputs{rows}", b"".join(struct.pack("<f", v) for v in inputs))
        )
    for gt, ut in pairs:
        gw, _, gl, _ = data[gt]
        _, uw, _, ul = data[ut]
        prefix = f"paircodec_g{gt}_u{ut}"
        golden = []
        for r in range(96):
            for col in range(N):
                gate = h.f32(math.fsum(c.x(r, k) * gl[col][k] for k in range(K)))
                up = h.f32(math.fsum(c.x(r, k) * ul[col][k] for k in range(K)))
                activation = h.f32(gate / (1.0 + math.exp(-gate)))
                golden.append(h.f32(activation * up))
        out.append(
            h.bank(prefix + ".golden", b"".join(struct.pack("<f", v) for v in golden))
        )
        for M, TN in (((64, 64),) if capacity else TILES):
            rows = (capacity + 63) // 64 * 64 if capacity else 2 * M
            name = f"{prefix}_m{M}_n{TN}"
            args = "%input:buffer,%gate:buffer,%up:buffer,%count:buffer,%output:buffer"
            types = f"tensor<{rows*K}xf32>,tensor<{len(gw)}xi8>,tensor<{len(uw)}xi8>,tensor<3xi32>,tensor<{rows*N}xf32>"
            out.append(
                f"""command.def @{name}.actual() launch({args}) {{
  %gt=index.constant {gt}:index
  %ut=index.constant {ut}:index
  %M=index.constant {M}:index
  %TN=index.constant {TN}:index
  %rows=index.constant {rows}:index
  %C=index.constant {capacity or rows}:index
  %K=index.constant {K}:index
  %N=index.constant {N}:index
  %one=index.constant 1:index
  %factor=index.constant 4:index
  %origin=index.constant 0:offset
  %hb=index.constant {rows*K*2}:offset
  %sb=index.constant {rows*8}:offset
  %half=buffer.alloca<global> align(256) %hb:buffer
  %scales=buffer.alloca<global> align(256) %sb:buffer
  kernel.launch @llm.projection.prepare_scaled_f16[%C,%rows,%K](%C,%rows,%K,%origin,%count,%input,%scales,%half):[index,index,index](index,index,index,offset,buffer,buffer,buffer,buffer)
  kernel.launch @llm.platform.paired_matmul[%gt,%ut,%M,%TN,%C,%rows,%K,%N,%one,%factor](%gt,%ut,%M,%TN,%C,%rows,%K,%N,%one,%factor,%count,%half,%scales,%gate,%up,%output):[index,index,index,index,index,index,index,index,index,index](index,index,index,index,index,index,index,index,index,index,buffer,buffer,buffer,buffer,buffer,buffer)
  command.return
}}
func.def @{name}.initialize({args}) {{
"""
                + h.copy_body(f"pairinputs{rows}", "input", rows * K, "f32")
                + h.copy_body(f"paircodec{gt}.gate", "gate", len(gw), "i8")
                + h.copy_body(f"paircodec{ut}.up", "up", len(uw), "i8")
                + f"""  func.return
}}
func.def @{name}.expected({args}) {{
  %origin=index.constant 0:offset
  %zero=index.constant 0:index
  %one=index.constant 1:index
  %rows=index.constant {rows}:index
  %N=index.constant {N}:index
  %period=index.constant 96:index
  %control=buffer.view %count[%origin]:buffer -> view<3xi32>
  %a32=view.load %control[%zero]:view<3xi32> -> i32
  %zero32=scalar.constant 0:i32
  %limit32=scalar.constant {capacity or rows}:i32
  %nonnegative=scalar.cmpi sge,%a32,%zero32:i32
  %bounded=scalar.cmpi sle,%a32,%limit32:i32
  %valid=scalar.andi %nonnegative,%bounded:i1
  %active=index.cast %a32:i32 to index
  %out=buffer.view %output[%origin]:buffer -> view<{rows}x{N}xf32>
  %values=global.load @{prefix}.golden:buffer
  %gold=buffer.view %values[%origin]:buffer -> view<96x{N}xf32>
  scf.if %valid {{
  scf.for %r=[%zero to %rows step %one] {{
    %live=index.cmp ult,%r,%active:index
    %rp=index.rem %r,%period:index
    scf.for %col=[%zero to %N step %one] {{
      %v=view.load %gold[%rp,%col]:view<96x{N}xf32> -> f32
      %z=scalar.constant 0.0:f32
      %selected=scf.select %live,%v,%z:f32
      view.store %selected,%out[%r,%col]:f32,view<{rows}x{N}xf32>
    }}
  }}
  }}
  func.return
}}
"""
            )
            for active in (
                (0, capacity - 1, capacity, capacity + 1, rows, rows + 1, -1)
                if capacity
                else (0, 1, M - 1, M, M + 1, rows)
            ):
                scenario = f"{name}_a{active}"
                out.append(f"""check.scenario @{scenario} {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %input=check.generate.fill value(-777.0):tensor<{rows*K}xf32>
    %gate=check.generate.fill value(0):tensor<{len(gw)}xi8>
    %up=check.generate.fill value(0):tensor<{len(uw)}xi8>
    %count=check.generate.fill value({active}):tensor<3xi32>
    %owner=check.generate.fill value(-991.0):tensor<{rows*N+8}xf32>
    %output=check.tensor.view %owner offset(16):tensor<{rows*N+8}xf32> -> tensor<{rows*N}xf32>
    %head=check.tensor.view %owner offset(0):tensor<{rows*N+8}xf32> -> tensor<4xf32>
    %tail=check.tensor.view %owner offset({16+rows*N*4}):tensor<{rows*N+8}xf32> -> tensor<4xf32>
{f'    %inactive=check.tensor.view %output offset({active*N*4}):tensor<{rows*N}xf32> -> tensor<{(rows-active)*N}xf32>' if 0 <= active < rows else ''}
    check.generate<@{name}.initialize>(%input,%gate,%up,%count,%output):({types}) -> ()
    check.compare<@{name}.actual,@{name}.expected>(%input,%gate,%up,%count,%output):({types}) -> () {{
      check.expect.approximate actual(%output) expected(%output) atol(0.0001) rtol(0.0005) nan(same):tensor<{rows*N}xf32>,tensor<{rows*N}xf32>
      check.expect.bitwise actual(%head) expected(%head):tensor<4xf32>
      check.expect.bitwise actual(%tail) expected(%tail):tensor<4xf32>
{f'      check.expect.bitwise actual(%inactive) expected(%inactive):tensor<{(rows-active)*N}xf32>' if 0 <= active < rows else ''}
      check.expect.bitwise actual(%input) expected(%input):tensor<{rows*K}xf32>
      check.expect.bitwise actual(%gate) expected(%gate):tensor<{len(gw)}xi8>
      check.expect.bitwise actual(%up) expected(%up):tensor<{len(uw)}xi8>
      check.expect.bitwise actual(%count) expected(%count):tensor<3xi32>
    }}
  }}
  check.return
}}
check.benchmark<@{scenario}> @bench_{scenario}
""")
    Path(destination).write_text("".join(out))


if __name__ == "__main__":
    emit(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
