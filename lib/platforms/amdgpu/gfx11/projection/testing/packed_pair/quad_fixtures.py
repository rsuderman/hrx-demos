#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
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
    weights = b"".join(weight_block(s) for s in SCALES)
    out.append(f'global.rodata.def @quad.weights = bytes("{weights.hex()}")\n')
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
        for name, data in [
            ("input", raw),
            ("packed", packed),
            ("gold", goldens(max_rows, k)),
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
  %z = index.constant 0 : index
  %one = index.constant 1 : index
  %four = index.constant 4 : index
  %block = index.constant 144 : index
  %B = index.constant {wb} : index
  %X = index.constant {rows*k*4} : index
  %P = index.constant {rows*row_bytes} : index
  %stride = index.constant {k//256*144} : index
  %raw = global.load @quad.{shape}.input : buffer
  %pack = global.load @quad.{shape}.packed : buffer
  %weights = global.load @quad.weights : buffer
  %xsrc = buffer.view %raw[%off] : buffer -> view<{max_rows*k*4}xi8>
  %psrc = buffer.view %pack[%off] : buffer -> view<{max_rows*row_bytes}xi8>
  %wsrc = buffer.view %weights[%off] : buffer -> view<576xi8>
  %x = buffer.view %input[%off] : buffer -> view<{rows*k*4}xi8>
  %p = buffer.view %packed[%off] : buffer -> view<{rows*row_bytes}xi8>
  %w = buffer.view %weight[%off] : buffer -> view<{wb}xi8>
  scf.for %i = [%z to %X step %one] {{
    %v = view.load %xsrc[%i] : view<{max_rows*k*4}xi8> -> i8
    view.store %v, %x[%i] : i8, view<{rows*k*4}xi8>
  }}
  scf.for %i = [%z to %P step %one] {{
    %v = view.load %psrc[%i] : view<{max_rows*row_bytes}xi8> -> i8
    view.store %v, %p[%i] : i8, view<{rows*row_bytes}xi8>
  }}
  scf.for %i = [%z to %B step %one] {{
    %column = index.div %i, %stride : index
    %phase = index.rem %column, %four : index
    %base = index.mul %phase, %block : index
    %within = index.rem %i, %block : index
    %j = index.add %base, %within : index
    %v = view.load %wsrc[%j] : view<576xi8> -> i8
    view.store %v, %w[%i] : i8, view<{wb}xi8>
  }}
  func.return
}}
func.def @{name}.expected({args}) {{
  %off = index.constant 0 : offset
  %z = index.constant 0 : index
  %one = index.constant 1 : index
  %four = index.constant 4 : index
  %R = index.constant {launch_rows} : index
  %N = index.constant {n} : index
  %gold = global.load @quad.{shape}.gold : buffer
  %g = buffer.view %gold[%off] : buffer -> view<{max_rows}x4xf32>
  %y = buffer.view %output[%off] : buffer -> view<{rows}x{n}xf32>
  scf.for %r = [%z to %R step %one] {{
    scf.for %c = [%z to %N step %one] {{
      %phase = index.rem %c, %four : index
      %v = view.load %g[%r,%phase] : view<{max_rows}x4xf32> -> f32
      view.store %v, %y[%r,%c] : f32, view<{rows}x{n}xf32>
    }}
  }}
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
