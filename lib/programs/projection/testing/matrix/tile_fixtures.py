#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Checked invocations of shared tile schedules with independent typed anchors."""

import math
from functools import lru_cache
import struct
import sys
from pathlib import Path

from fixtures import stage_weight


def value(row, column):
    return ((row % 11) - 5) * ((column % 7) - 3) / 128


def weight(tag, channel, block):
    data = bytearray([17] * {12: 144, 14: 210}[tag])
    d = (channel % 7 + 1) * (block % 3 + 1) / 4096
    if tag == 12:
        struct.pack_into("<ee", data, 0, d, d / 2)
    else:
        struct.pack_into("<e", data, 208, d)
    return data


@lru_cache(maxsize=None)
def expected(tag, k, row, channel):
    return math.fsum(
        value(row, i) * stage_weight(weight(tag, channel, i // 256), tag, i % 256)
        for i in range(k)
    )


def emit():
    out = ["// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n"]
    out.append(
        "kernel.decl @llm.projection.prepare_scaled_f16(%C:index,%P:index,%K:index) launch(%C:index,%P:index,%K:index,%origin:offset,%count:buffer,%input:buffer,%scales:buffer,%output:buffer)\n"
    )
    for tag in (12, 14):
        for tile in (64, 128):
            suffix = "" if tile == 64 else f"_m{tile}"
            symbol = f"llm.platform.q{4 if tag==12 else 6}k_scaled_f16_store{suffix}"
            out.append(
                f"kernel.decl @{symbol}(%P:index,%K:index,%N:index) launch(%P:index,%K:index,%N:index,%count:buffer,%input:buffer,%scales:buffer,%weight:buffer,%output:buffer)\n"
            )
        donor = f"llm.platform.q{4 if tag==12 else 6}k_donor_m256"
        out.append(
            f"kernel.decl @{donor}(%P:index,%N:index) launch(%P:index,%K:index,%N:index,%input:buffer,%scales:buffer,%weight:buffer,%output:buffer)\n"
        )
    out.append(
        """// Inputs in these tile fixtures are exact small dyadics, so power-of-two
// preparation has scale/inverse1 for each active row (including zero rows).
func.def @tile.expected_preparation(%C:index,%P:index,%K:index,%active:index,%input:buffer,%scales:buffer,%half:buffer) {
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %origin = index.constant 0 : offset
  %h = buffer.view %half[%origin] : buffer -> view<[%P]x[%K]xf16>
  %s = buffer.view %scales[%origin] : buffer -> view<[%P]x2xf32>
  %x = buffer.view %input[%origin] : buffer -> view<[%C]x[%K]xf32>
  %z = scalar.constant 0.0 : f32
  %u = scalar.constant 1.0 : f32
  scf.for %r = [%zero to %P step %one] {
    %live = index.cmp ult,%r,%active : index
    %factor = scf.select %live,%u,%z : f32
    view.store %factor,%s[%r,%zero] : f32,view<[%P]x2xf32>
    view.store %factor,%s[%r,%one] : f32,view<[%P]x2xf32>
    scf.for %c = [%zero to %K step %one] {
      %v = scf.if %live -> (f32) {
        %rbound = index.assume %r [lt(%r,%active),lt(%r,%C)] : index
        %v = view.load %x[%rbound,%c] : view<[%C]x[%K]xf32> -> f32
        scf.yield %v : f32
      } else {
        scf.yield %z : f32
      }
      %v16 = scalar.fptrunc %v : f32 to f16
      view.store %v16,%h[%r,%c] : f16,view<[%P]x[%K]xf16>
    }
  }
  func.return
}
"""
    )
    cases = []
    for tag in (12, 14):
        for tile in (64, 128, 256):
            physical = max(tile, 128)
            for active in (0, 1, 63, 64, 65, 127, 128):
                cases.append((tag, tile, physical, active, 256, 256))
            if tile == 256:
                for active in (129, 255, 256):
                    cases.append((tag, tile, 256, active, 256, 256))
            if tile != 256:
                cases.append((tag, tile, 256, 256, 256, 256))
            for active in (129, 511, 512):
                cases.append((tag, tile, 512, active, 256, 256))
            # ceil(129/64)*64 =192: both large schedules must fall back.
            cases.append((tag, tile, 129, 129, 256, 256))
        # Exact Llama projection role shapes and a distinct existing Qwen shape.
        for k, n in (
            (3072, 1024),
            (3072, 3072),
            (3072, 8192),
            (8192, 3072),
            (1024, 2048),
        ):
            for tile in (64, 128, 256):
                cases.append((tag, tile, 256, 129, k, n))
    cases = [(*case, False) for case in cases]
    for tile in (128, 256):
        for active in (0, 1, 65):
            cases.append((14, tile, tile, active, 256, 128, True))
    for tag, tile, capacity, active, k, n, overflow in cases:
        for prepared in (False, True):
            p = (capacity + 63) // 64 * 64
            selected = tile if p % tile == 0 else 64
            boundary = ("overflow_" if overflow else "") + (
                "prepared" if prepared else "complete"
            )
            name = f"tiled_q{tag}_m{tile}_c{capacity}_a{active}_k{k}_n{n}_{boundary}"
            wb = n * (k // 256) * {12: 144, 14: 210}[tag]
            codec = "q4k" if tag == 12 else "q6k"
            # The current M256 store accepts full tiles. Its partial and
            # invalid packets continue through a count-guarded base64 store.
            use_donor = selected == 256 and active == p and not overflow
            if use_donor:
                symbol = f"llm.platform.{codec}_donor_m256"
                launch = f"kernel.launch @{symbol}[%P,%N](%P,%K,%N,%half,%scales,%weight,%output) : [index,index](index,index,index,buffer,buffer,buffer,buffer)"
            else:
                suffix = "_m128" if selected == 128 else ""
                symbol = f"llm.platform.{codec}_scaled_f16_store{suffix}"
                launch = f"kernel.launch @{symbol}[%P,%K,%N](%P,%K,%N,%count,%half,%scales,%weight,%output) : [index,index,index](index,index,index,buffer,buffer,buffer,buffer,buffer)"
            out.append(
                f"""func.def @{name}.init(%input:buffer,%weight:buffer,%count:buffer,%scales:buffer,%half:buffer) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %K = index.constant {k} : index
  %N = index.constant {n} : index
  %C = index.constant {capacity} : index
  %active = index.constant {active} : index
  %eleven = index.constant 11 : index
  %seven = index.constant 7 : index
  %origin = index.constant 0 : offset
  %source = buffer.view %input[%origin] : buffer -> view<{capacity}x{k}xf32>
  %counts = buffer.view %count[%origin] : buffer -> view<3xi32>
  %active32 = scalar.constant {active} : i32
  view.store %active32, %counts[%zero] : i32, view<3xi32>
  scf.for %r = [%zero to %active step %one] {{
    %rp = index.rem %r, %eleven : index
    %ri = index.cast %rp : index to i32
    %five = scalar.constant 5 : i32
    %rs = scalar.subi %ri, %five : i32
    scf.for %c = [%zero to %K step %one] {{
      %cp = index.rem %c, %seven : index
      %ci = index.cast %cp : index to i32
      %three = scalar.constant 3 : i32
      %cs = scalar.subi %ci, %three : i32
      %product = scalar.muli %rs, %cs : i32
      %f = scalar.sitofp %product : i32 to f32
      %unit = scalar.constant 0.0078125 : f32
      %v = scalar.mulf %f, %unit : f32
      view.store %v, %source[%r,%c] : f32, view<{capacity}x{k}xf32>
    }}
  }}
  %blocks = index.constant {k//256} : index
  %blockbytes = index.constant {144 if tag==12 else 210} : offset
  %rowbytes = index.constant {wb//n} : offset
  %scaleadd = index.constant {0 if tag==12 else 208} : offset
  %three = index.constant 3 : index
  scf.for %c = [%zero to %N step %one] {{
    %cp = index.rem %c, %seven : index
    %ci0 = index.add %cp, %one : index
    %ci = index.cast %ci0 : index to i32
    %cf = scalar.sitofp %ci : i32 to f32
    %basechannel = index.scale %c, %rowbytes : index, offset -> offset
    scf.for %b = [%zero to %blocks step %one] {{
      %bp = index.rem %b,%three : index
      %bi0 = index.add %bp,%one : index
      %bi = index.cast %bi0 : index to i32
      %bf = scalar.sitofp %bi : i32 to f32
      %product = scalar.mulf %cf,%bf : f32
      %unit = scalar.constant 0.000244140625 : f32
      %d32 = scalar.mulf %product,%unit : f32
{'      %d = scalar.constant 4096.0 : f16' if overflow else '      %d = scalar.fptrunc %d32 : f32 to f16'}
      %delta = index.scale %b,%blockbytes : index,offset -> offset
      %blockbase = index.add %basechannel,%delta : offset
      %base = index.add %blockbase,%scaleadd : offset
      %v = buffer.view %weight[%base] : buffer -> view<{2 if tag==12 else 1}xf16>
      view.store %d, %v[0] : f16, view<{2 if tag==12 else 1}xf16>
"""
            )
            if tag == 12:
                out.append(
                    "    %halfunit = scalar.constant 0.5 : f16\n    %minimum = scalar.mulf %d,%halfunit : f16\n    view.store %minimum,%v[1] : f16,view<2xf16>\n"
                )
            out.append("    }\n")
            out.append("  }\n")
            if prepared:
                out.append(
                    f"  %P = index.constant {p} : index\n  func.call @tile.expected_preparation(%C,%P,%K,%active,%input,%scales,%half) : (index,index,index,index,buffer,buffer,buffer) -> ()\n"
                )
            out.append("  func.return\n}\n")
            out.append(
                f"""command.def @{name}.actual() launch(%input:buffer,%weight:buffer,%count:buffer,%scales:buffer,%half:buffer,%output:buffer) {{
  %C = index.constant {capacity} : index
  %P = index.constant {p} : index
  %K = index.constant {k} : index
  %N = index.constant {n} : index
  %origin = index.constant 0 : offset
{'' if prepared else '  kernel.launch @llm.projection.prepare_scaled_f16[%C,%P,%K](%C,%P,%K,%origin,%count,%input,%scales,%half) : [index,index,index](index,index,index,offset,buffer,buffer,buffer,buffer)'}
  {launch}
  command.return
}}
func.def @{name}.expected(%input:buffer,%weight:buffer,%count:buffer,%scales:buffer,%half:buffer,%output:buffer) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %P = index.constant {p} : index
  %N = index.constant {n} : index
  %C = index.constant {capacity} : index
  %active = index.constant {active} : index
  %eleven = index.constant 11 : index
  %seven = index.constant 7 : index
  %origin = index.constant 0 : offset
  %dest = buffer.view %output[%origin] : buffer -> view<{p}x{n}xf32>
""".replace(
                    "  %table = buffer.alloca<private> align(4) %table_bytes : buffer\n",
                    "",
                )
            )
            out.append(
                f"  %K = index.constant {k} : index\n  func.call @tile.expected_preparation(%C,%P,%K,%active,%input,%scales,%half) : (index,index,index,index,buffer,buffer,buffer) -> ()\n"
            )
            if overflow:
                out.append(
                    "  %nanbits = scalar.constant 2143289344 : i32\n  %nan = scalar.bitcast %nanbits : i32 to f32\n"
                )
            out.append(
                "  %z = scalar.constant 0.0 : f32\n  scf.for %r = [%zero to %P step %one] {\n    %rp = index.rem %r,%eleven : index\n    %live = index.cmp ult,%r,%active : index\n    scf.for %c = [%zero to %N step %one] {\n      %cp = index.rem %c,%seven : index\n"
            )
            # Sparse scalar table is independently computed on the host, not by
            # invoking optimized arithmetic or comparing two GPU implementations.
            last = "%z"
            for c in range(7):
                v = 0.0 if overflow else expected(tag, k, 6, c)
                out.append(
                    f"      %c{c} = index.constant {c} : index\n      %m{c} = index.cmp eq,%cp,%c{c} : index\n      %v{c} = scalar.constant {v!r} : f32\n      %s{c} = scf.select %m{c},%v{c},{last} : f32\n"
                )
                last = f"%s{c}"
            out.append(
                f"      %ri = index.cast %rp : index to i32\n      %five = scalar.constant 5 : i32\n      %rs = scalar.subi %ri,%five : i32\n      %rf = scalar.sitofp %rs : i32 to f32\n      %result = scalar.mulf %rf,{last} : f32\n      %value = scf.select %live,{'%nan' if overflow else '%result'},%z : f32\n      view.store %value,%dest[%r,%c] : f32,view<{p}x{n}xf32>\n    }}\n  }}\n  func.return\n}}\n"
            )
            inactive_view = (
                f"    %inactive = check.tensor.view %output offset({active*n*4}) : tensor<{p*n}xf32> -> tensor<{(p-active)*n}xf32>\n"
                if active < p
                else ""
            )
            inactive_check = (
                f"      check.expect.bitwise actual(%inactive) expected(%inactive) : tensor<{(p-active)*n}xf32>\n"
                if active < p
                else ""
            )
            requirement = (
                '  check.requires<hal.amdgpu.target> {target = "gfx1151"}\n'
                if use_donor
                else ""
            )
            out.append(f"""check.scenario @{name}.case {{
{requirement}  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %input_owner = check.generate.fill value(-777.0) : tensor<{capacity*k+8}xf32>
    %input = check.tensor.view %input_owner offset(16) : tensor<{capacity*k+8}xf32> -> tensor<{capacity*k}xf32>
    %weight_owner = check.generate.fill value(17) : tensor<{wb+32}xi8>
    %weight = check.tensor.view %weight_owner offset(16) : tensor<{wb+32}xi8> -> tensor<{wb}xi8>
    %count_owner = check.generate.fill value(0) : tensor<7xi32>
    %count = check.tensor.view %count_owner offset(8) : tensor<7xi32> -> tensor<3xi32>
    %scales_owner = check.generate.fill value(-123.0) : tensor<{p*2+8}xf32>
    %scales = check.tensor.view %scales_owner offset(16) : tensor<{p*2+8}xf32> -> tensor<{p*2}xf32>
    %half_owner = check.generate.fill value(-321.0) : tensor<{p*k+16}xf16>
    %half = check.tensor.view %half_owner offset(16) : tensor<{p*k+16}xf16> -> tensor<{p*k}xf16>
    %owner = check.generate.fill value(-991.0) : tensor<{p*n+8}xf32>
    %output = check.tensor.view %owner offset(16) : tensor<{p*n+8}xf32> -> tensor<{p*n}xf32>
{inactive_view}    %prefix = check.tensor.view %owner offset(0) : tensor<{p*n+8}xf32> -> tensor<4xf32>
    %suffix = check.tensor.view %owner offset({(p*n+4)*4}) : tensor<{p*n+8}xf32> -> tensor<4xf32>
    check.generate<@{name}.init>(%input,%weight,%count,%scales,%half) : (tensor<{capacity*k}xf32>,tensor<{wb}xi8>,tensor<3xi32>,tensor<{p*2}xf32>,tensor<{p*k}xf16>) -> ()
    check.compare<@{name}.actual,@{name}.expected>(%input,%weight,%count,%scales,%half,%output) : (tensor<{capacity*k}xf32>,tensor<{wb}xi8>,tensor<3xi32>,tensor<{p*2}xf32>,tensor<{p*k}xf16>,tensor<{p*n}xf32>) -> () {{
      check.expect.approximate actual(%output) expected(%output) atol(0.0001) rtol(0.0005) nan(same) : tensor<{p*n}xf32>, tensor<{p*n}xf32>
{inactive_check}      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>
      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>
      check.expect.bitwise actual(%input_owner) expected(%input_owner) : tensor<{capacity*k+8}xf32>
      check.expect.bitwise actual(%weight_owner) expected(%weight_owner) : tensor<{wb+32}xi8>
      check.expect.bitwise actual(%count_owner) expected(%count_owner) : tensor<7xi32>
      check.expect.bitwise actual(%scales_owner) expected(%scales_owner) : tensor<{p*2+8}xf32>
      check.expect.bitwise actual(%half_owner) expected(%half_owner) : tensor<{p*k+16}xf16>
    }}
  }}
  check.return
}}
check.benchmark<@{name}.case> @bench_{name}
""")
    return "".join(out)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(emit())
