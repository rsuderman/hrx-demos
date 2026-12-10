#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Actual H128/GQA2 padding control; independent F64 causal attention anchors."""

import math
from pathlib import Path
import struct
import sys


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def query(head, lane):
    return (head % 5 - 2) / 32 + (lane % 11 - 5) / 64


def key(token, head, lane):
    return ((token + head * 3 + lane) % 17 - 8) / 64


def value(token, head, lane):
    return (token % 13 - 6) / 8 + (head % 5) / 16 + (lane % 7) / 32


def anchor(length):
    scale = f32(1 / math.sqrt(128))
    output = []
    for head in range(16):
        kv_head = head // 2
        scores = [
            sum(query(head, lane) * key(token, kv_head, lane) for lane in range(128))
            * scale
            for token in range(length)
        ]
        maximum = max(scores)
        weights = [math.exp(score - maximum) for score in scores]
        denominator = sum(weights)
        output.extend(
            f32(
                sum(w * value(token, kv_head, lane) for token, w in enumerate(weights))
                / denominator
            )
            for lane in range(128)
        )
    # Strengthening the active absolute bound to1e-5 also proves relativeL2<=.002.
    assert math.sqrt(sum(x * x for x in output) / len(output)) >= 0.005
    return output


def bank(name, values):
    data = b"".join(struct.pack("<f", x) for x in values).hex()
    return f'global.rodata.def @{name} = bytes("{data}")\n'


def fixtures():
    lines = ["// Generated independent F64 anchors; not production arithmetic.\n"]
    lines.append(
        bank(
            "decoder.padding.query",
            [query(h, i) for h in range(16) for i in range(128)],
        )
    )
    for length in (128, 191, 254):
        lines.append(bank(f"decoder.padding.expected.{length}", anchor(length)))
    lines.append("""
func.def @decoder.padding.init(%length0: index, %alternate: i1, %count: i32, %position: i32, %epoch: buffer, %map: buffer, %query: buffer, %cache: buffer) {
  %length = index.assume %length0 [range(%length0, 128, 254)] : index
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %two = index.constant 2 : index
  %three = index.constant 3 : index
  %four = index.constant 4 : index
  %five = index.constant 5 : index
  %seven = index.constant 7 : index
  %eight = index.constant 8 : index
  %thirteen = index.constant 13 : index
  %seventeen = index.constant 17 : index
  %c64 = index.constant 64 : index
  %c128 = index.constant 128 : index
  %c1024 = index.constant 1024 : index
  %qwidth = index.constant 2048 : index
  %control_origin = index.constant 12 : offset
  %map_origin = index.constant 8 : offset
  %origin = index.constant 0 : offset
  %zero32 = scalar.constant 0 : i32
  %eight32 = scalar.constant 8 : i32
  %six32 = scalar.constant 6 : i32
  %key_step = scalar.constant 0.015625 : f32
  %value_step = scalar.constant 0.125 : f32
  %head_step = scalar.constant 0.0625 : f32
  %lane_step = scalar.constant 0.03125 : f32
  %words = buffer.view %epoch[%control_origin] : buffer -> view<5xi32>
  view.store %count, %words[0] : i32, view<5xi32>
  view.store %position, %words[1] : i32, view<5xi32>
  view.store %zero32, %words[2] : i32, view<5xi32>
  view.store %zero32, %words[3] : i32, view<5xi32>
  view.store %zero32, %words[4] : i32, view<5xi32>
  %pages = buffer.view %map[%map_origin] : buffer -> view<4xi32>
  scf.for %page = [%zero to %four step %one] {
    %reverse = index.sub %three, %page : index
    %is0 = index.cmp eq, %page, %zero : index
    %is1 = index.cmp eq, %page, %one : index
    %is2 = index.cmp eq, %page, %two : index
    %tail = scf.select %is2, %three, %one : index
    %middle = scf.select %is1, %zero, %tail : index
    %permuted = scf.select %is0, %two, %middle : index
    %selected = scf.select %alternate, %permuted, %reverse : index
    %entry = index.cast %selected : index to i32
    view.store %entry, %pages[%page] : i32, view<4xi32>
  }
  %query_bank = global.load @decoder.padding.query : buffer
  %qvalues = buffer.view %query_bank[%origin] : buffer -> view<2048xf32>
  %qout = buffer.view %query[%origin] : buffer -> view<262144xf32>
  scf.for %i = [%zero to %qwidth step %one] {
    %v = view.load %qvalues[%i] : view<2048xf32> -> f32
    view.store %v, %qout[%i] : f32, view<262144xf32>
  }
  // Layer1 in a two-layer physical bank; all other storage stays NaN poison.
  %key_origin = index.constant 1048592 : offset
  %value_origin = index.constant 1572880 : offset
  %keys = buffer.view %cache[%key_origin] : buffer -> view<256x1024xf16>
  %values = buffer.view %cache[%value_origin] : buffer -> view<256x1024xf16>
  scf.for %token = [%zero to %length step %one] {
    %page = index.div %token, %c64 : index
    %within = index.rem %token, %c64 : index
    %page32 = view.load %pages[%page] : view<4xi32> -> i32
    %page_index0 = index.cast %page32 : i32 to index
    // Both authored page tables above are permutations of exactly 0..3.
    %page_index = index.assume %page_index0 [range(%page_index0, 0, 3)] : index
    %physical_base = index.mul %page_index, %c64 : index
    %physical = index.add %physical_base, %within : index
    %token13 = index.rem %token, %thirteen : index
    %token32 = index.cast %token13 : index to i32
    %signed_token = scalar.subi %token32, %six32 : i32
    %tokenf = scalar.sitofp %signed_token : i32 to f32
    %value_base = scalar.mulf %tokenf, %value_step : f32
    scf.for %head = [%zero to %eight step %one] {
      %head3 = index.mul %head, %three : index
      %code0 = index.add %token, %head3 : index
      %head5 = index.rem %head, %five : index
      %head32 = index.cast %head5 : index to i32
      %headf = scalar.uitofp %head32 : i32 to f32
      %head_part = scalar.mulf %headf, %head_step : f32
      %head_base = index.mul %head, %c128 : index
      scf.for %lane = [%zero to %c128 step %one] {
        %code1 = index.add %code0, %lane : index
        %code = index.rem %code1, %seventeen : index
        %code32 = index.cast %code : index to i32
        %signed_code = scalar.subi %code32, %eight32 : i32
        %keyf = scalar.sitofp %signed_code : i32 to f32
        %k = scalar.mulf %keyf, %key_step : f32
        %lane7 = index.rem %lane, %seven : index
        %lane32 = index.cast %lane7 : index to i32
        %lanef = scalar.uitofp %lane32 : i32 to f32
        %lane_part = scalar.mulf %lanef, %lane_step : f32
        %v0 = scalar.addf %value_base, %head_part : f32
        %v = scalar.addf %v0, %lane_part : f32
        %k16 = scalar.fptrunc %k : f32 to f16
        %v16 = scalar.fptrunc %v : f32 to f16
        %column = index.add %head_base, %lane : index
        view.store %k16, %keys[%physical, %column] : f16, view<256x1024xf16>
        view.store %v16, %values[%physical, %column] : f16, view<256x1024xf16>
      }
    }
  }
  func.return
}
""")
    cases = (
        ("ctx128", 128, False, 1, 127),
        ("ctx191", 191, False, 1, 190),
        ("ctx254", 254, False, 1, 253),
        ("permuted191", 191, True, 1, 190),
        ("reset", 128, False, 0, 127),
        ("outside_capacity", 128, False, 1, 256),
    )
    args = (
        "%epoch: buffer, %map: buffer, %query: buffer, %cache: buffer, %output: buffer"
    )
    types = "tensor<12xi32>, tensor<8xi32>, tensor<262144xf32>, tensor<1048592xf16>, tensor<262144xf32>"
    for route in ("baseline", "compact"):
        lines.append(f"command.decl @decoder.padding.{route}() launch({args})\n")
    for name, length, alternate, count, position in cases:
        lines.append(f"""
func.def @decoder.padding.init.{name}(%epoch: buffer, %map: buffer, %query: buffer, %cache: buffer) {{
  %length = index.constant {length} : index
  %alternate = scalar.constant {str(alternate).lower()} : i1
  %count = scalar.constant {count} : i32
  %position = scalar.constant {position} : i32
  func.call @decoder.padding.init(%length, %alternate, %count, %position, %epoch, %map, %query, %cache) : (index, i1, i32, i32, buffer, buffer, buffer, buffer)
  func.return
}}
func.def @decoder.padding.expected.{name}({args}) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %end = index.constant 262144 : index
  %origin = index.constant 0 : offset
  %zero_value = scalar.constant 0.0 : f32
  %out = buffer.view %output[%origin] : buffer -> view<262144xf32>
  scf.for %i = [%zero to %end step %one] {{
    view.store %zero_value, %out[%i] : f32, view<262144xf32>
  }}
""")
        if count and position < 256:
            lines.append(f"""  %width = index.constant 2048 : index
  %bank = global.load @decoder.padding.expected.{length} : buffer
  %expected = buffer.view %bank[%origin] : buffer -> view<2048xf32>
  scf.for %i = [%zero to %width step %one] {{
    %v = view.load %expected[%i] : view<2048xf32> -> f32
    view.store %v, %out[%i] : f32, view<262144xf32>
  }}
""")
        lines.append("  func.return\n}\n")
        for route in ("baseline", "compact"):
            scenario = f"decoder.padding.{name}.{route}"
            lines.append(f"""
check.scenario @{scenario} {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %epoch = check.generate.fill value(99) : tensor<12xi32>
    %map = check.generate.fill value(99) : tensor<8xi32>
    %query = check.generate.fill value(nan) : tensor<262144xf32>
    %cache = check.generate.fill value(nan) : tensor<1048592xf16>
    %storage = check.generate.fill value(123.5) : tensor<262152xf32>
    %out = check.tensor.view %storage offset(16) : tensor<262152xf32> -> tensor<262144xf32>
    %prefix = check.tensor.view %storage offset(0) : tensor<262152xf32> -> tensor<4xf32>
    %suffix = check.tensor.view %storage offset(1048592) : tensor<262152xf32> -> tensor<4xf32>
    %active = check.tensor.view %out offset(0) : tensor<262144xf32> -> tensor<2048xf32>
    %inactive = check.tensor.view %out offset(8192) : tensor<262144xf32> -> tensor<260096xf32>
    check.generate<@decoder.padding.init.{name}>(%epoch, %map, %query, %cache) : (tensor<12xi32>, tensor<8xi32>, tensor<262144xf32>, tensor<1048592xf16>) -> ()
    check.compare<@decoder.padding.{route}, @decoder.padding.expected.{name}>(%epoch, %map, %query, %cache, %out) : ({types}) -> () {{
      check.expect.approximate actual(%storage) expected(%storage) atol(0.002) rtol(0.002) nan(same) : tensor<262152xf32>, tensor<262152xf32>
      check.expect.approximate actual(%active) expected(%active) atol(1.0000000000000001e-05) rtol(0.0) nan(same) : tensor<2048xf32>, tensor<2048xf32>
      check.expect.bitwise actual(%inactive) expected(%inactive) : tensor<260096xf32>
      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>
      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>
      check.expect.bitwise actual(%epoch) expected(%epoch) : tensor<12xi32>
      check.expect.bitwise actual(%map) expected(%map) : tensor<8xi32>
      check.expect.bitwise actual(%query) expected(%query) : tensor<262144xf32>
      check.expect.bitwise actual(%cache) expected(%cache) : tensor<1048592xf16>
    }}
  }}
  check.return
}}
""")
            if name.startswith("ctx"):
                lines.append(f"check.benchmark<@{scenario}> @bench_{name}_{route}\n")
    return "".join(lines)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(fixtures())
