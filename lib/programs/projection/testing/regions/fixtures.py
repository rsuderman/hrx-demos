#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Complete projection subjects using independent logical anchors and wire packing."""

import json
import math
from pathlib import Path
import struct
import sys

# Existing operation-owned scenario/oracle utilities, supplied by the BUILD rule.
sys.path.insert(0, str(Path(sys.argv[1]).parent))
sys.path.insert(0, str(Path(sys.argv[3]).parent))
import canonical_fixtures as logical
import preparation_subjects_fixtures as checks


def weights(width, patterns):
    """Encode logical signed Q6 codes independently; never call a device decoder."""
    wire, channels = bytearray(), []
    for channel in range(patterns):
        row = []
        for block in range(width // 256):
            d = (-1 if (channel + block) % 2 else 1) / 4096
            scales = [(-1 if (i + channel) % 2 else 1) * (i % 3 + 1) for i in range(16)]
            low, high = bytearray(128), bytearray(64)
            for k in range(256):
                half, within = divmod(k, 128)
                quarter, lane = divmod(within, 32)
                code = (lane * 3 + quarter * 5 + half * 7 + channel + block) % 64 - 32
                unsigned = code + 32
                low[half * 64 + quarter % 2 * 32 + lane] |= (unsigned & 15) << (
                    4 * (quarter // 2)
                )
                high[half * 32 + lane] |= (unsigned >> 4) << (2 * quarter)
                value = d * scales[k // 16] * code
                assert logical.f16(value) == value
                row.append(value)
            wire.extend(
                low + high + bytes(s & 255 for s in scales) + struct.pack("<e", d)
            )
        channels.append(row)
    return bytes(wire), channels


def emit(case):
    rows, width, columns = (case[k] for k in ("rows", "input_width", "output_width"))
    patterns = 32
    assert columns % patterns == 0 and rows % 128 == 0
    wire, channels = weights(width, patterns)
    wire *= columns // patterns
    inputs = [logical.input_row(r, width) for r in range(rows)]
    assert all(logical.f16(x) == x for row in inputs for x in row)
    # F64 products over authored logical weights, not decoded packed bytes.
    golden = []
    for row in inputs:
        values = [
            logical.f32(math.fsum(x * w for x, w in zip(row, channel)))
            for channel in channels
        ]
        golden.extend(values * (columns // patterns))
    common = {
        "count": struct.pack("<iii", rows, rows, rows),
        "input": struct.pack(
            "<" + "f" * (rows * width), *(x for row in inputs for x in row)
        ),
        "weight": wire,
        # The donor's original live-info is immutable input at this cut.
        "info": struct.pack(
            "<" + "i" * (rows * 4), *[v for r in range(rows) for v in (0, r, 1, 0)]
        ),
    }
    output = struct.pack("<" + "f" * len(golden), *golden)
    header = logical.fixture_config(tokens=rows)
    header += """
template.decl @llm.projection.matrix_fallback(%rows:index,%width:index,%columns:index,%tag:index,%bytes:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
template.decl @llm.ffn.down_rows(%profile:index,%phase:index,%rows:index,%width:index,%columns:index,%tag:index,%bytes:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
kernel.decl @g_row_scale_f16_live_lv(%rows:index) launch(%rows:index,%info:buffer,%width:index,%input:buffer,%scales:buffer,%half:buffer)
kernel.decl @g_gemm_q6_k_store_m128(%rows:index,%columns:index) launch(%rows:index,%width:index,%columns:index,%half:buffer,%scales:buffer,%weight:buffer,%output:buffer)
"""
    for arm in ("current", "reference", "pre_p1_current"):
        command = f"""  %R = index.constant {rows} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %B = index.constant {len(wire)} : index
  %tag = index.constant 14 : index
  %profile = index.constant 0 : index
  %zero = index.constant 0 : offset
"""
        if arm == "current":
            command += """  %w = buffer.view %weight[%zero] : buffer -> view<[%B]xi8>
  template.apply<@llm.ffn.down_rows>(%profile,%profile,%R,%K,%N,%tag,%B,%count,%input,%w,%product) : (index,index,index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)
"""
        elif arm == "pre_p1_current":
            # Retained pre-promotion matrix route: identical prepared packet,
            # Q6 m128 schedule and legacy publication at this exact shape.
            command += """  %w = buffer.view %weight[%zero] : buffer -> view<[%B]xi8>
  template.apply<@llm.projection.matrix_fallback>(%R,%K,%N,%tag,%B,%count,%input,%w,%product) : (index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)
"""
        else:
            command += f"""  %HB = index.constant {rows*width*2} : offset
  %SB = index.constant {rows*8} : offset
  %half = buffer.alloca<global> align(256) %HB : buffer
  %scales = buffer.alloca<global> align(256) %SB : buffer
  kernel.launch @g_row_scale_f16_live_lv[%R](%R,%info,%K,%input,%scales,%half) : [index](index,buffer,index,buffer,buffer,buffer)
  kernel.launch @g_gemm_q6_k_store_m128[%R,%N](%R,%K,%N,%half,%scales,%weight,%product) : [index,index](index,index,index,buffer,buffer,buffer,buffer)
"""
        header += checks.scenario(
            case["id"] + "_" + arm,
            [
                ("count", "i32", 3, -7),
                ("input", "f32", rows * width, -777.0),
                ("weight", "i8", len(wire), -23),
                ("info", "i32", rows * 4, -7),
                ("product", "f32", rows * columns, -991.0),
            ],
            common,
            {"product": output},
            command,
            benchmark=True,
            approximate=("product",),
            tolerances={"product": (case["atol"], case["rtol"])},
        )
    header += f"check.benchmark<@{case['id']}_pre_p1_current> @bench_{case['id']}_pre_p1_current_control\n"
    return header


if __name__ == "__main__":
    cases = json.loads(Path(sys.argv[4]).read_text())["cases"]
    Path(sys.argv[5]).write_text("".join(emit(case) for case in cases))
