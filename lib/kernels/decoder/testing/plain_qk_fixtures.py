#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent plain NeoX/adjacent/bypass anchors for the actual decoder operation.

Expectations use scalar Python math and explicit F32 wire rounding, without
importing any production or other fixture oracle. Rotary anchors model the
specified F32 log-frequency, exp and phase boundaries followed by independent
scalar radian trigonometry. This follows the current shared reduced-phase contract. The four
fixed groups keep individual Loom modules bounded, not an alternate runner.
"""

import math
from pathlib import Path
import struct
import sys


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


STEP = f32(-2 * math.log(5000000.0) / 128)

# Exact F32 neighbors of the first F16 midpoint above 1, plus an odd-LSB
# midpoint. Both signs exercise round-to-nearest, ties-to-even conversion.
# None of these inputs is already representable as F16.
CACHE_ROUNDING = (
    (f32(1 + 2**-11 - 2**-23), 0x3C00),
    (f32(1 + 2**-11), 0x3C00),
    (f32(1 + 2**-11 + 2**-23), 0x3C01),
    (f32(1 + 3 * 2**-11), 0x3C02),
    (f32(-(1 + 2**-11 - 2**-23)), 0xBC00),
    (f32(-(1 + 2**-11)), 0xBC00),
    (f32(-(1 + 2**-11 + 2**-23)), 0xBC01),
    (f32(-(1 + 3 * 2**-11)), 0xBC02),
)


def cases(mode):
    # name, rows, heads, base, active, context, rotary
    if mode == "rotate":
        return [
            ("q_pos0", 1, 16, 0, 1, 512, True),
            ("k_pos1", 1, 4, 1, 1, 512, True),
            ("q_pos63_full17", 17, 16, 63, 17, 512, True),
            ("k_pos64_partial17", 17, 4, 64, 9, 512, True),
            ("q_pos4095_full65", 65, 16, 4095, 65, 8192, True),
            ("k_pos4095_partial65", 65, 4, 4095, 33, 8192, True),
            ("context_tail", 17, 4, 511, 17, 512, True),
            ("one_active65", 65, 4, 1, 1, 512, True),
        ]
    if mode == "bypass":
        return [
            ("q_one", 1, 16, 1, 1, 512, False),
            ("k_one", 1, 4, 63, 1, 512, False),
            ("q_partial17", 17, 16, 64, 9, 512, False),
            ("k_full17", 17, 4, 63, 17, 512, False),
            ("q_full65", 65, 16, 4095, 65, 8192, False),
            ("k_partial65", 65, 4, 4095, 33, 8192, False),
            ("context_tail", 17, 4, 511, 17, 512, False),
        ]
    if mode == "invalid":
        rows = [
            ("zero_count", 0, 63),
            ("negative_count", -1, 63),
            ("excess_count", 18, 63),
            ("negative_base", 1, -1),
            ("past_context", 17, 512),
            ("maximum_base", 1, 2147483647),
        ]
        return [
            (f"{name}_{int(enabled)}", 17, 4, base, active, 512, enabled)
            for enabled in [False, True]
            for name, active, base in rows
        ]
    if mode == "cache":
        return [
            ("bypass_page_boundary", 3, 4, 63, 2, 128, False),
            ("rotary_origin", 1, 4, 0, 1, 128, True),
            ("no_active", 3, 4, 63, 0, 128, False),
        ]
    raise ValueError(mode)


def valid_rows(rows, base, active, context):
    if not (0 < active <= rows and base >= 0):
        return 0
    return min(active, max(0, context - base))


def anchors(
    rows, heads, base, active, context, enabled, cache_rounding=False, adjacent=False
):
    width = heads * 128
    live = valid_rows(rows, base, active, context)
    # The extra physical input row must remain unmodified and unconsumed.
    inputs = []
    for i in range((rows + 1) * width):
        if i >= live * width:
            inputs.append(math.nan)
        elif not enabled and i % 128 == 0:
            inputs.append(-0.0)
        elif not enabled and i % 128 == 64:
            inputs.append(0.0)
        else:
            # Nonunit and asymmetric amplitudes expose accidental head RMS.
            inputs.append(f32((i % 43 - 21) / 16 + 1.375))
    if cache_rounding and live:
        for i, (value, half_bits) in enumerate(CACHE_ROUNDING):
            packed = struct.pack("<e", value)
            assert int.from_bytes(packed, "little") == half_bits
            assert struct.unpack("<e", packed)[0] != value
            inputs[i] = value
    expected = [0.0] * (rows * width)
    for row in range(live):
        for head in range(heads):
            start = (row * heads + head) * 128
            for lane in range(128):
                if not enabled:
                    value = inputs[start + lane]
                else:
                    pair = lane // 2 if adjacent else lane % 64
                    # Current shared rotary specifies exp rounded to F32 and
                    # an F32 phase, reducing radians before approximate trig.
                    # Use independent scalar math, not its polynomial/reduction
                    # implementation or observed device outputs.
                    logarithm = f32(pair * STEP)
                    frequency = f32(math.exp(logarithm))
                    angle = f32((base + row) * frequency)
                    sine = f32(math.sin(angle))
                    cosine = f32(math.cos(angle))
                    lo, hi = (
                        (inputs[start + 2 * pair], inputs[start + 2 * pair + 1])
                        if adjacent
                        else (inputs[start + pair], inputs[start + pair + 64])
                    )
                    value = f32(
                        lo * cosine - hi * sine
                        if (lane % 2 == 0 if adjacent else lane < 64)
                        else lo * sine + hi * cosine
                    )
                expected[start + lane] = value
    return inputs, expected, live


def bank(lines, name, values, encoding="f"):
    blob = b"".join(struct.pack("<" + encoding, x) for x in values).hex()
    lines.append(f'global.rodata.def @plain.oracle.{name} = bytes("{blob}")')


def copy_bank(lines, name, argument, count, dtype="f32"):
    lines.append(f"""  %{argument}_bank = global.load @plain.oracle.{name} : buffer
  %{argument}_src = buffer.view %{argument}_bank[%zero_origin] : buffer -> view<{count}x{dtype}>
  %{argument}_dst = buffer.view %{argument}[%zero_origin] : buffer -> view<{count}x{dtype}>
  %{argument}_count = index.constant {count} : index
  scf.for %i = [%zero to %{argument}_count step %one] {{
    %copied = view.load %{argument}_src[%i] : view<{count}x{dtype}> -> {dtype}
    view.store %copied, %{argument}_dst[%i] : {dtype}, view<{count}x{dtype}>
  }}""")


def emit(mode):
    adjacent = mode.startswith("adjacent_")
    mode = mode.removeprefix("adjacent_")
    lines = [
        "// Generated fixed plain-QK fixtures: independent scalar anchors.",
        "kernel.decl @llm.decoder.prepare_plain_qk_h128(%rows:index,%heads:index) launch(%capacity:index,%step:f32,%rotary:index,%enabled:i1,%adjacent:i1,%origin:offset,%epoch:buffer,%input:buffer,%output:buffer)",
    ]
    if mode == "cache":
        lines.append(
            "kernel.decl @llm.decoder.publish_kv_h128(%rows:index,%heads:index) launch(%layer:index,%layers:index,%capacity:index,%pool:index,%cache_base:offset,%origin:offset,%map_origin:offset,%epoch:buffer,%map:buffer,%key:buffer,%value:buffer,%cache:buffer)"
        )
    for ordinal, case in enumerate(cases(mode)):
        label, rows, heads, base, active, context, enabled = case
        name = f"{'adjacent_' if adjacent else ''}{mode}.{label}"
        width, size = heads * 128, rows * heads * 128
        cache = mode == "cache"
        inputs, expected, live = anchors(
            rows,
            heads,
            base,
            active,
            context,
            enabled,
            cache_rounding=cache,
            adjacent=adjacent,
        )
        input_size = (rows + 1) * width
        owner_size = size + width + 8
        origin = 12 if ordinal % 2 == 0 else 20
        bank(lines, name + ".input", inputs)
        bank(lines, name + ".expected", expected)
        if cache:
            values = [f32((i % 31 - 15) / 32 + 0.8125) for i in range(size)]
            if live:
                # V uses the same independent rounding witnesses in reverse
                # order, so swapped K/V cache planes cannot satisfy the oracle.
                for i, (value, _) in enumerate(reversed(CACHE_ROUNDING)):
                    values[i] = value
            cache_size = 16 + 2 * context * width
            cache_expected = [7.5] * cache_size
            for row in range(live):
                for lane in range(width):
                    cache_expected[8 + (base + row) * width + lane] = expected[
                        row * width + lane
                    ]
                    cache_expected[8 + (context + base + row) * width + lane] = values[
                        row * width + lane
                    ]
            bank(lines, name + ".value", values)
            bank(lines, name + ".cache", cache_expected, "e")
        extra_args = ",%value:buffer,%map:buffer,%cache:buffer" if cache else ""
        extra_values = ",%value,%map,%cache" if cache else ""
        extra_types = (
            f",tensor<{size}xf32>,tensor<2xi32>,tensor<{cache_size}xf16>"
            if cache
            else ""
        )
        lines.append(
            f"""func.def @plain.{name}.init(%epoch:buffer,%input:buffer{extra_args}) {{
  %zero_origin = index.constant 0 : offset
  %origin = index.constant {origin} : offset
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %descriptor = buffer.view %epoch[%origin] : buffer -> view<5xi32>
  %active = scalar.constant {active} : i32
  %base = scalar.constant {base} : i32
  %zero32 = scalar.constant 0 : i32
  view.store %active, %descriptor[0] : i32, view<5xi32>
  view.store %base, %descriptor[1] : i32, view<5xi32>
  view.store %zero32, %descriptor[2] : i32, view<5xi32>
  view.store %zero32, %descriptor[3] : i32, view<5xi32>
  view.store %zero32, %descriptor[4] : i32, view<5xi32>"""
        )
        copy_bank(lines, name + ".input", "input", input_size)
        if cache:
            copy_bank(lines, name + ".value", "value", size)
        lines.append("  func.return\n}")
        lines.append(
            f"""command.def @plain.{name}.actual() launch(%epoch:buffer,%input:buffer,%output:buffer{extra_args}) {{
  %rows = index.constant {rows} : index
  %heads = index.constant {heads} : index
  %capacity = index.constant {context} : index
  %step = scalar.constant {STEP!r} : f32
  %enabled = scalar.constant {str(enabled).lower()} : i1
  %adjacent = scalar.constant {str(adjacent).lower()} : i1
  %origin = index.constant {origin} : offset
  %rotary = index.constant 128 : index
  kernel.launch @llm.decoder.prepare_plain_qk_h128[%rows,%heads](%capacity,%step,%rotary,%enabled,%adjacent,%origin,%epoch,%input,%output) : [index,index](index,f32,index,i1,i1,offset,buffer,buffer,buffer)"""
        )
        if cache:
            lines.append(
                """  %layer = index.constant 0 : index
  %layers = index.constant 1 : index
  %pool = index.constant 0 : index
  %cache_base = index.constant 16 : offset
  %map_origin = index.constant 0 : offset
  kernel.launch @llm.decoder.publish_kv_h128[%rows,%heads](%layer,%layers,%capacity,%pool,%cache_base,%origin,%map_origin,%epoch,%map,%output,%value,%cache) : [index,index](index,index,index,index,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)"""
            )
        lines.append("  command.return\n}")
        lines.append(
            f"""func.def @plain.{name}.expected(%epoch:buffer,%input:buffer,%output:buffer{extra_args}) {{
  %zero_origin = index.constant 0 : offset
  %zero = index.constant 0 : index
  %one = index.constant 1 : index"""
        )
        copy_bank(lines, name + ".expected", "output", size)
        if cache:
            copy_bank(lines, name + ".cache", "cache", cache_size, "f16")
        lines.append("  func.return\n}")
        exact = not enabled or live == 0 or cache
        output_assert = (
            f"check.expect.bitwise actual(%out) expected(%out) : tensor<{size}xf32>"
            if exact
            else f"check.expect.approximate actual(%out) expected(%out) atol(0.00001) rtol(0.0001) nan(same) : tensor<{size}xf32>,tensor<{size}xf32>"
        )
        lines.append(
            f"""check.scenario @plain_qk.{name} {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %epoch = check.generate.fill value(99) : tensor<16xi32>
    %input = check.generate.fill value(99.0) : tensor<{input_size}xf32>
    %owner = check.generate.fill value(-77.0) : tensor<{owner_size}xf32>
    %out = check.tensor.view %owner offset(16) : tensor<{owner_size}xf32> -> tensor<{size}xf32>
    %prefix = check.tensor.view %owner offset(0) : tensor<{owner_size}xf32> -> tensor<4xf32>
    %padding = check.tensor.view %owner offset({4*(size+4)}) : tensor<{owner_size}xf32> -> tensor<{width}xf32>
    %suffix = check.tensor.view %owner offset({4*(size+width+4)}) : tensor<{owner_size}xf32> -> tensor<4xf32>"""
        )
        if cache:
            lines.append(
                f"""    %value = check.generate.fill value(99.0) : tensor<{size}xf32>
    %map = check.generate.fill value(0) : tensor<2xi32>
    %cache = check.generate.fill value(7.5) : tensor<{cache_size}xf16>"""
            )
        inactive = (rows - live) * width
        if inactive:
            lines.append(
                f"    %inactive = check.tensor.view %out offset({4*live*width}) : tensor<{size}xf32> -> tensor<{inactive}xf32>"
            )
        lines.append(
            f"""    check.generate<@plain.{name}.init>(%epoch,%input{extra_values}) : (tensor<16xi32>,tensor<{input_size}xf32>{extra_types}) -> ()
    check.compare<@plain.{name}.actual,@plain.{name}.expected>(%epoch,%input,%out{extra_values}) : (tensor<16xi32>,tensor<{input_size}xf32>,tensor<{size}xf32>{extra_types}) -> () {{
      {output_assert}
      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>
      check.expect.bitwise actual(%padding) expected(%padding) : tensor<{width}xf32>
      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>
      check.expect.bitwise actual(%epoch) expected(%epoch) : tensor<16xi32>
      check.expect.bitwise actual(%input) expected(%input) : tensor<{input_size}xf32>"""
        )
        if inactive:
            lines.append(
                f"      check.expect.bitwise actual(%inactive) expected(%inactive) : tensor<{inactive}xf32>"
            )
        if cache:
            lines.append(
                f"""      check.expect.bitwise actual(%value) expected(%value) : tensor<{size}xf32>
      check.expect.bitwise actual(%map) expected(%map) : tensor<2xi32>
      check.expect.bitwise actual(%cache) expected(%cache) : tensor<{cache_size}xf16>"""
            )
        lines.append("    }\n  }\n  check.return\n}")
    return "\n\n".join(lines) + "\n"


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(emit(sys.argv[1]))
