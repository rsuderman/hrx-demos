#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent Q4_K/Q8_1 paired-row projection regression scenarios."""

import math
from pathlib import Path
import struct
import sys

F32 = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
SCALES = (1 / 1024, 3 / 2048, -5 / 4096, 7 / 8192)


def input_value(row, column):
    return F32(F32((((column + row * 3) % 7) - 3) * F32(0.17)) * F32((row + 1) / 8))


def pack_row(row, width):
    """Canonical F32 arithmetic, F16 metadata and exact x4 physical layout."""
    result = bytearray(width // 128 * 144)
    for start in range(0, width, 32):
        values = [input_value(row, k) for k in range(start, start + 32)]
        d = F32(max(abs(v) for v in values) / 127)
        inverse = F32(1 / d) if d else 0.0
        codes = [round(F32(v * inverse)) for v in values]
        # This fixture avoids half-way rounding ambiguities by construction.
        assert all(
            abs(abs(F32(v * inverse)) - math.floor(abs(F32(v * inverse))) - 0.5) > 1e-4
            for v in values
        )
        group, inner = divmod(start // 32, 4)
        base = group * 144
        struct.pack_into("<ee", result, base + inner * 4, d, F32(sum(codes) * d))
        struct.pack_into("<32b", result, base + 16 + inner * 32, *codes)
    return bytes(result)


def q4_parts(block, k):
    """Scalar wire decode, independent of production vector/lane code."""
    d, minimum = struct.unpack_from("<ee", block)
    fields = block[4:16]
    group = k // 32
    if group < 4:
        scale, bias = fields[group] & 63, fields[group + 4] & 63
    else:
        scale = (fields[group + 4] & 15) | ((fields[group - 4] >> 6) << 4)
        bias = (fields[group + 4] >> 4) | ((fields[group] >> 6) << 4)
    code = (block[16 + (group // 2) * 32 + k % 32] >> (4 * (group % 2))) & 15
    return code, F32(d * scale), F32(minimum * bias)


def anchors(width):
    golden, payloads = [], []
    for row in range(8):
        payload = pack_row(row, width)
        payloads.append(payload)
        for scale in SCALES:
            weight = bytearray([17] * 144)
            struct.pack_into("<ee", weight, 0, scale, scale / 2)
            terms = []
            for start in range(0, width, 32):
                group, inner = divmod(start // 32, 4)
                qd, qs = struct.unpack_from("<ee", payload, group * 144 + inner * 4)
                q8 = struct.unpack_from("<32b", payload, group * 144 + 16 + inner * 32)
                decoded = [q4_parts(weight, k % 256) for k in range(start, start + 32)]
                ds, ms = decoded[0][1:]
                terms.append(
                    qd * ds * sum(v[0] * q for v, q in zip(decoded, q8)) - qs * ms
                )
            golden.append(F32(math.fsum(terms)))
    return golden, b"".join(payloads)


def emit():
    k, n = 2048, 1024
    wb = n * (k // 256) * 144
    row_bytes = k // 128 * 144
    golden, payload = anchors(k)
    out = [
        f"""// Independent scalar wire oracle; no production decoder in expected output.
config.def @ggml.quantize_q8_1_x4.group_capacity = 256 : index
global.rodata.def @paired.gold = bytes("{struct.pack("<32f", *golden).hex()}")
global.rodata.def @paired.input = bytes("{payload.hex()}")
kernel.decl @llm.projection.prepare_f32_prefix(%rows: index, %width: index) launch(%rows0: index, %width0: index, %count: buffer, %input: buffer, %output: buffer)
kernel.decl @ggml_quantize_q8_1_x4_f32(%rows: index, %width: index) launch(%rows0: index, %width0: index, %input: buffer, %output: buffer)
kernel.decl @llm.projection.q4k_q8_pair(%rows: index, %width: index, %columns: index) launch(%rows0: index, %width0: index, %columns0: index, %count: buffer, %packed: buffer, %weight: buffer, %output: buffer)
"""
    ]
    args = "%input: buffer, %packed: buffer, %weight: buffer, %count: buffer, %output: buffer"
    common = "%input, %packed, %weight, %count, %output"
    for rows in (1, 7, 8):
        out.append(f"""func.def @paired.init_m{rows}({args}) {{
  %z = index.constant 0 : index
  %o = index.constant 1 : index
  %R = index.constant {rows} : index
  %K = index.constant {k} : index
  %N = index.constant {n} : index
  %seven = index.constant 7 : index
  %three = index.constant 3 : index
  %four = index.constant 4 : index
  %two = index.constant 2 : index
  %off = index.constant 0 : offset
  %ct = buffer.view %count[%off] : buffer -> view<3xi32>
  %a32 = view.load %ct[0] : view<3xi32> -> i32
  %raw_active = index.cast %a32 : i32 to index
  %zero_count = scalar.constant 0 : i32
  %nonnegative = scalar.cmpi sge, %a32, %zero_count : i32
  %fits = index.cmp ule, %raw_active, %R : index
  %valid = scalar.andi %nonnegative, %fits : i1
  %active = scf.select %valid, %raw_active, %z : index
  %x = buffer.view %input[%off] : buffer -> view<{rows}x{k}xf32>
  %source = global.load @paired.input : buffer
  %src = buffer.view %source[%off] : buffer -> view<{8*row_bytes}xi8>
  %dst = buffer.view %packed[%off] : buffer -> view<{rows}x{row_bytes}xi8>
  %bytes = index.constant {row_bytes} : index
  %poison = scalar.constant 127 : i8
  scf.for %r = [%z to %R step %o] {{
    %live = index.cmp ult, %r, %active : index
    %ri = index.cast %r : index to i32
    %one_i = scalar.constant 1 : i32
    %rnext = scalar.addi %ri, %one_i : i32
    %rf = scalar.uitofp %rnext : i32 to f32
    %eighth = scalar.constant 0.125 : f32
    %amplitude = scalar.mulf %rf, %eighth : f32
    scf.for %c = [%z to %K step %o] {{
      %shift = index.mul %r, %three : index
      %ordinal = index.add %c, %shift : index
      %phase = index.rem %ordinal, %seven : index
      %pi = index.cast %phase : index to i32
      %bias = scalar.constant 3 : i32
      %signed = scalar.subi %pi, %bias : i32
      %f = scalar.sitofp %signed : i32 to f32
      %unit = scalar.constant 0.17 : f32
      %base = scalar.mulf %f, %unit : f32
      %value = scalar.mulf %base, %amplitude : f32
      %poison_f = scalar.constant -777.0 : f32
      %raw_value = scf.select %live, %value, %poison_f : f32
      view.store %raw_value, %x[%r,%c] : f32, view<{rows}x{k}xf32>
    }}
    scf.for %b = [%z to %bytes step %o] {{
      %si = index.madd %r, %bytes, %b : index
      %v = view.load %src[%si] : view<{8*row_bytes}xi8> -> i8
      %byte = scf.select %live, %v, %poison : i8
      view.store %byte, %dst[%r,%b] : i8, view<{rows}x{row_bytes}xi8>
    }}
  }}
  %blocks = index.constant {k//256} : index
  %stride = index.constant {k//256*144} : offset
  %blockbytes = index.constant 144 : offset
  scf.for %c = [%z to %N step %o] {{
    %phase = index.rem %c, %four : index
""")
        for i, d in enumerate(SCALES):
            out.append(
                f"    %i{i} = index.constant {i} : index\n    %is{i} = index.cmp eq, %phase, %i{i} : index\n    %d{i} = scalar.constant {d!r} : f16\n"
            )
        out.append("""    %d01 = scf.select %is0, %d0, %d1 : f16
    %d23 = scf.select %is2, %d2, %d3 : f16
    %low = index.cmp ult, %phase, %two : index
    %d = scf.select %low, %d01, %d23 : f16
    %half = scalar.constant 0.5 : f16
    %minimum = scalar.mulf %d, %half : f16
    %rowbase = index.scale %c, %stride : index, offset -> offset
    scf.for %b = [%z to %blocks step %o] {
      %add = index.scale %b, %blockbytes : index, offset -> offset
      %base = index.add %rowbase, %add : offset
      %meta = buffer.view %weight[%base] : buffer -> view<2xf16>
      view.store %d, %meta[0] : f16, view<2xf16>
      view.store %minimum, %meta[1] : f16, view<2xf16>
    }
  }
  func.return
}
""")
        for boundary in ("prepared", "complete"):
            out.append(f"""command.def @paired.{boundary}_m{rows}() launch({args}) {{
  %R = index.constant {rows} : index
  %K = index.constant {k} : index
  %N = index.constant {n} : index
""")
            packed = "%packed"
            if boundary == "complete":
                packed = "%private_q8"
                out.append(f"""  %fb = index.constant {rows*k*4} : offset
  %qb = index.constant {rows*row_bytes} : offset
  %prefix = buffer.alloca<global> align(256) %fb : buffer
  %private_q8 = buffer.alloca<global> align(256) %qb : buffer
  kernel.launch @llm.projection.prepare_f32_prefix[%R,%K](%R,%K,%count,%input,%prefix) : [index,index](index,index,buffer,buffer,buffer)
  kernel.launch @ggml_quantize_q8_1_x4_f32[%R,%K](%R,%K,%prefix,%private_q8) : [index,index](index,index,buffer,buffer)
""")
            out.append(
                f"""  kernel.launch @llm.projection.q4k_q8_pair[%R,%K,%N](%R,%K,%N,%count,{packed},%weight,%output) : [index,index,index](index,index,index,buffer,buffer,buffer,buffer)
  command.return
}}
"""
            )
        out.append(f"""func.def @paired.expected_m{rows}({args}) {{
  %off = index.constant 0 : offset
  %z = index.constant 0 : index
  %o = index.constant 1 : index
  %R = index.constant {rows} : index
  %N = index.constant {n} : index
  %four = index.constant 4 : index
  %q = global.load @paired.gold : buffer
  %gold = buffer.view %q[%off] : buffer -> view<8x4xf32>
  %ct = buffer.view %count[%off] : buffer -> view<3xi32>
  %a32 = view.load %ct[0] : view<3xi32> -> i32
  %raw_active = index.cast %a32 : i32 to index
  %zero_count = scalar.constant 0 : i32
  %nonnegative = scalar.cmpi sge, %a32, %zero_count : i32
  %fits = index.cmp ule, %raw_active, %R : index
  %valid = scalar.andi %nonnegative, %fits : i1
  %a = scf.select %valid, %raw_active, %z : index
  %y = buffer.view %output[%off] : buffer -> view<{rows}x{n}xf32>
  %zero = scalar.constant 0.0 : f32
  scf.for %r = [%z to %R step %o] {{
    %live = index.cmp ult, %r, %a : index
    scf.for %c = [%z to %N step %o] {{
      %cp = index.rem %c, %four : index
      %v = view.load %gold[%r,%cp] : view<8x4xf32> -> f32
      %value = scf.select %live, %v, %zero : f32
      view.store %value, %y[%r,%c] : f32, view<{rows}x{n}xf32>
    }}
  }}
  func.return
}}
""")
    for boundary in ("prepared", "complete"):
        cases = [(8, a) for a in (0, 1, 3, 7, 8)] + [(7, 7), (1, 1)]
        if boundary == "prepared":
            cases += [(8, -1), (8, 9)]
        for rows, active in cases:
            case = f"{boundary}_m{rows}_a{str(active).replace('-', 'neg')}"
            expected_active = active if 0 <= active <= rows else 0
            types = f"tensor<{rows*k}xf32>,tensor<{rows*row_bytes}xi8>,tensor<{wb}xi8>,tensor<3xi32>,tensor<{rows*n}xf32>"
            out.append(f"""check.scenario @{case} {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %input = check.generate.fill value(0.0) : tensor<{rows*k}xf32>
    %packed = check.generate.fill value(0) : tensor<{rows*row_bytes}xi8>
    %weight = check.generate.fill value(17) : tensor<{wb}xi8>
    %count = check.generate.fill value({active}) : tensor<3xi32>
    %owner = check.generate.fill value(-991.0) : tensor<{rows*n+8}xf32>
    %output = check.tensor.view %owner offset(16) : tensor<{rows*n+8}xf32> -> tensor<{rows*n}xf32>
    %prefix_guard = check.tensor.view %owner offset(0) : tensor<{rows*n+8}xf32> -> tensor<4xf32>
    %suffix_guard = check.tensor.view %owner offset({4*(rows*n+4)}) : tensor<{rows*n+8}xf32> -> tensor<4xf32>
    check.generate<@paired.init_m{rows}>({common}) : ({types}) -> ()
""")
            if expected_active < rows:
                out.append(
                    f"    %inactive = check.tensor.view %output offset({4*expected_active*n}) : tensor<{rows*n}xf32> -> tensor<{(rows-expected_active)*n}xf32>\n"
                )
            out.append(
                f"""    check.compare<@paired.{boundary}_m{rows}, @paired.expected_m{rows}>({common}) : ({types}) -> () {{
      check.expect.approximate actual(%output) expected(%output) atol(0.0001) rtol(0.0005) nan(same) : tensor<{rows*n}xf32>, tensor<{rows*n}xf32>
"""
            )
            if expected_active < rows:
                out.append(
                    f"      check.expect.bitwise actual(%inactive) expected(%inactive) : tensor<{(rows-expected_active)*n}xf32>\n"
                )
            for name, typ in [
                ("prefix_guard", "tensor<4xf32>"),
                ("suffix_guard", "tensor<4xf32>"),
                ("input", f"tensor<{rows*k}xf32>"),
                ("packed", f"tensor<{rows*row_bytes}xi8>"),
                ("weight", f"tensor<{wb}xi8>"),
                ("count", "tensor<3xi32>"),
            ]:
                out.append(
                    f"      check.expect.bitwise actual(%{name}) expected(%{name}) : {typ}\n"
                )
            out.append("    }\n  }\n  check.return\n}\n")
    return "".join(out)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(emit())
