#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Canonical row-reuse checks with full defined rows independent of count."""

import math
from pathlib import Path
import struct
import sys

from fixtures import F32, SCALES, input_value, pack_row, q4_parts


def weight_block(scale):
    block = bytearray((i * 13 + 7) % 256 for i in range(144))
    struct.pack_into("<ee", block, 0, scale, scale / 2)
    return bytes(block)


def goldens(rows, width):
    values = []
    for r in range(rows):
        payload = pack_row(r, width)
        for scale in SCALES:
            block = weight_block(scale)
            terms = []
            for k in range(0, width, 32):
                group, inner = divmod(k // 32, 4)
                d, s = struct.unpack_from("<ee", payload, group * 144 + inner * 4)
                codes = struct.unpack_from(
                    "<32b", payload, group * 144 + 16 + inner * 32
                )
                decoded = [q4_parts(block, i % 256) for i in range(k, k + 32)]
                ds, ms = decoded[0][1:]
                terms.append(
                    d * ds * sum(v[0] * q for v, q in zip(decoded, codes)) - s * ms
                )
            values.append(F32(math.fsum(terms)))
    return struct.pack(f"<{len(values)}f", *values)


def emit():
    out = [
        """// Full-row canonical packet; count never changes prepared or complete results.
config.def @ggml.quantize_q8_1_x4.group_capacity = 4096 : index
config.def @ggml.linear_q4k_q8_1_x4.token_capacity = 16 : index
config.def @ggml.linear_q4k_q8_1_x4.output_capacity = 32768 : index
kernel.decl @ggml_quantize_q8_1_x4_f32(%r: index, %k: index) launch(%r0: index, %k0: index, %input: buffer, %output: buffer)
kernel.decl @ggml_linear_q4k_q8_1_x4(%r: index, %k: index, %n: index) launch(%r0: index, %k0: index, %n0: index, %packed: buffer, %weight: buffer, %output: buffer)
kernel.decl @llm.projection.q4k_q8_quad(%r: index, %k: index, %n: index) launch(%r0: index, %k0: index, %n0: index, %packed: buffer, %weight: buffer, %output: buffer)
"""
    ]
    out.append(
        "template.decl @llm.projection.pack_input(%policy: index, %launch_rows: index, %row_capacity: index, %input_width: index, %row_origin: index, %fixed_count: i32, %count_origin: offset, %count: buffer, %input: buffer, %packed: buffer)\ntemplate.decl @llm.projection.project_packed(%policy: index, %weight_tag: index, %launch_rows: index, %row_capacity: index, %input_width: index, %output_width: index, %weight_bytes: index, %row_origin: index, %fixed_count: i32, %count_origin: offset, %count: buffer, %packed: buffer, %weight: view<[%weight_bytes]xi8>, %output: buffer)\n"
    )
    # Include Qwen3-0.6B and Qwen2.5-1.5B attention/FFN projection cells.
    # N13 also exercises masked output-column tails.
    for k, n, row_cases in [
        (2048, 1024, (1, 4, 5, 7, 8, 15, 16)),
        (1024, 3072, (8,)),
        (1536, 8960, (8,)),
        (8960, 1536, (8,)),
        (1536, 256, (8,)),
        (256, 13, (5,)),
    ]:
        max_rows = max(row_cases)
        row_bytes = k // 128 * 144
        wb = n * k // 256 * 144
        shape = f"k{k}_n{n}"
        raw = struct.pack(
            f"<{max_rows*k}f",
            *(input_value(r, c) for r in range(max_rows) for c in range(k)),
        )
        packed = b"".join(pack_row(r, k) for r in range(max_rows))
        # Each four-column tile repeats; store only one tile per shape.
        column_bytes = k // 256 * 144
        weight_tile = b"".join(weight_block(s) * (k // 256) for s in SCALES)
        gold = goldens(max_rows, k)
        gold_rows = [gold[start : start + 16] for start in range(0, len(gold), 16)]
        dense_gold = b"".join(row * (n // 4) + row[: 4 * (n % 4)] for row in gold_rows)
        for name, data in [
            ("input", raw),
            ("packed", packed),
            ("weight_tile", weight_tile),
            ("gold", dense_gold),
        ]:
            out.append(
                f'global.rodata.def @quad.{shape}.{name} = bytes("{data.hex()}")\n'
            )
        cases = [(r, "normal") for r in row_cases]
        if k == 2048:
            cases += [
                (8, mode)
                for mode in (
                    "row_origin",
                    "count_origin",
                    "fixed_count",
                    "partial_launch",
                )
            ]
        for rows, mode in cases:
            launch_rows = 4 if mode == "partial_launch" else rows
            row_origin = 1 if mode == "row_origin" else 0
            count_origin = 4 if mode == "count_origin" else 0
            fixed_count = 1 if mode == "fixed_count" else -1
            name = f"quad.m{rows}_{shape}_{mode}"
            args = "%input: buffer, %packed: buffer, %weight: buffer, %count: buffer, %output: buffer"
            common = "%input, %packed, %weight, %count, %output"
            types = f"tensor<{rows*k}xf32>, tensor<{rows*row_bytes}xi8>, tensor<{wb}xi8>, tensor<3xi32>, tensor<{rows*n}xf32>"
            out.append(f"""func.def @{name}.init({args}) {{
  %off = index.constant 0 : offset
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %tiles = index.constant {n // 4} : index
  %tile_bytes = index.constant {4 * column_bytes} : offset
  %input_bytes = index.constant {rows * k * 4} : offset
  %packed_bytes = index.constant {rows * row_bytes} : offset
  %raw = global.load @quad.{shape}.input : buffer
  %pack = global.load @quad.{shape}.packed : buffer
  %weights = global.load @quad.{shape}.weight_tile : buffer
  buffer.copy %raw[%off], %input[%off], %input_bytes
  buffer.copy %pack[%off], %packed[%off], %packed_bytes
  scf.for %tile = [%zero to %tiles step %one] {{
    %at = index.scale %tile, %tile_bytes : index, offset -> offset
    buffer.copy %weights[%off], %weight[%at], %tile_bytes
  }}
""")
            if n % 4:
                out.append(
                    f"""  %tail = index.constant {n // 4 * 4 * column_bytes} : offset
  %tail_bytes = index.constant {n % 4 * column_bytes} : offset
  buffer.copy %weights[%off], %weight[%tail], %tail_bytes
"""
                )
            out.append(f"""  func.return
}}
func.def @{name}.expected({args}) {{
  %off = index.constant 0 : offset
  %bytes = index.constant {launch_rows * n * 4} : offset
  %gold = global.load @quad.{shape}.gold : buffer
  buffer.copy %gold[%off], %output[%off], %bytes
  func.return
}}
""")
            for boundary in ("prepared", "complete"):
                for arm in ("baseline", "quad"):
                    subject = f"{name}.{boundary}.{arm}"
                    out.append(f"""command.def @{subject}() launch({args}) {{
  %R = index.constant {rows} : index
  %L = index.constant {launch_rows} : index
  %K = index.constant {k} : index
  %N = index.constant {n} : index
""")
                    packet = "%packed"
                    if boundary == "complete":
                        packet = "%private"
                        out.append(
                            f"""  %bytes = index.constant {rows*row_bytes} : offset
  %private = buffer.alloca<global> align(256) %bytes : buffer
  %policy = index.constant 1 : index
  %zero = index.constant {row_origin} : index
  %origin = index.constant {count_origin} : offset
  %dynamic = scalar.constant {fixed_count} : i32
  template.apply<@llm.projection.pack_input>(%policy,%L,%R,%K,%zero,%dynamic,%origin,%count,%input,%private) : (index,index,index,index,index,i32,offset,buffer,buffer,buffer)
"""
                        )
                    if arm == "baseline":
                        out.append(
                            f"""  kernel.launch @ggml_linear_q4k_q8_1_x4[%L,%K,%N](%R,%K,%N,{packet},%weight,%output) : [index,index,index](index,index,index,buffer,buffer,buffer)
"""
                        )
                    else:
                        out.append(f"""  %p = index.constant 1 : index
  %tag = index.constant 12 : index
  %B = index.constant {wb} : index
  %z = index.constant {row_origin} : index
  %off = index.constant {count_origin} : offset
  %w_off = index.constant 0 : offset
  %fixed = scalar.constant {fixed_count} : i32
  %w = buffer.view %weight[%w_off] : buffer -> view<{wb}xi8>
  template.apply<@llm.projection.project_packed>(%p,%tag,%L,%R,%K,%N,%B,%z,%fixed,%off,%count,{packet},%w,%output) : (index,index,index,index,index,index,index,index,i32,offset,buffer,buffer,view<{wb}xi8>,buffer)
""")
                    out.append("  command.return\n}\n")
                    counts = tuple(dict.fromkeys((0, 1, rows - 1, rows, -1, rows + 1)))
                    for count in counts:
                        case = f'{subject}.count_{str(count).replace("-", "neg")}'
                        out.append(f"""check.scenario @{case} {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %input_owner = check.generate.fill value(-991.0) : tensor<{rows*k+8}xf32>
    %input = check.tensor.view %input_owner offset(16) : tensor<{rows*k+8}xf32> -> tensor<{rows*k}xf32>
    %packed_owner = check.generate.fill value(79) : tensor<{rows*row_bytes+512}xi8>
    %packed = check.tensor.view %packed_owner offset(256) : tensor<{rows*row_bytes+512}xi8> -> tensor<{rows*row_bytes}xi8>
    %weight_owner = check.generate.fill value(79) : tensor<{wb+512}xi8>
    %weight = check.tensor.view %weight_owner offset(256) : tensor<{wb+512}xi8> -> tensor<{wb}xi8>
    %count = check.generate.fill value({count}) : tensor<3xi32>
    %owner = check.generate.fill value(-991.0) : tensor<{rows*n+8}xf32>
    %output = check.tensor.view %owner offset(16) : tensor<{rows*n+8}xf32> -> tensor<{rows*n}xf32>
    %prefix = check.tensor.view %owner offset(0) : tensor<{rows*n+8}xf32> -> tensor<4xf32>
    %suffix = check.tensor.view %owner offset({4*(rows*n+4)}) : tensor<{rows*n+8}xf32> -> tensor<4xf32>
    check.generate<@{name}.init>({common}) : ({types}) -> ()
    check.compare<@{subject}, @{name}.expected>({common}) : ({types}) -> () {{
      check.expect.approximate actual(%output) expected(%output) atol(0.0001) rtol(0.0005) nan(same) : tensor<{rows*n}xf32>, tensor<{rows*n}xf32>
""")
                        for operand, typ in [
                            ("prefix", "tensor<4xf32>"),
                            ("suffix", "tensor<4xf32>"),
                            ("input_owner", f"tensor<{rows*k+8}xf32>"),
                            ("packed_owner", f"tensor<{rows*row_bytes+512}xi8>"),
                            ("weight_owner", f"tensor<{wb+512}xi8>"),
                            ("count", "tensor<3xi32>"),
                        ]:
                            out.append(
                                f"      check.expect.bitwise actual(%{operand}) expected(%{operand}) : {typ}\n"
                            )
                        out.append("    }\n  }\n  check.return\n}\n")
                        if count == rows:
                            out.append(f"check.benchmark<@{case}> @bench_{case}\n")
    return "".join(out)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(emit())
