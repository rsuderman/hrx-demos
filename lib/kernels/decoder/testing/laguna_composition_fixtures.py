#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Finite v1 attention/softplus stage witnesses and propagated output bounds.

This does not replace the separately retained failed post-gate 1e-5 stress
contract. Budgets come from normalized-attention and gate-epilogue precedent,
not captured errors. All references use independent mathematical inputs.
"""

import math
from pathlib import Path
import struct
import sys

from head_sigmoid_fixtures import emit_case
from h128_wave32_fixtures import oracle
from reference import f32

ROWS, HEADS, WIDTH = 32, 64, 128
SIZE = ROWS * HEADS * WIDTH
ATTENTION_ATOL = 1e-5
GATE_ATOL = GATE_RTOL = 1e-6
UNIT_ROUNDOFF = 2**-24
SUBNORMAL = 2**-149
LOGITS = (-80.0, -3.0, 0.0, 1.5, 80.0)


def softplus(x):
    return max(x, 0.0) + math.log1p(math.exp(-abs(x)))


def output_bound(max_attention, gate):
    """Bound against true stages, then account for the rounded final gold."""
    attention_error = ATTENTION_ATOL + UNIT_ROUNDOFF * max_attention + SUBNORMAL
    gate_error = (
        GATE_ATOL + GATE_RTOL * abs(f32(gate)) + UNIT_ROUNDOFF * abs(gate) + SUBNORMAL
    )
    product_rounding = (
        UNIT_ROUNDOFF * (max_attention + attention_error) * (abs(gate) + gate_error)
        + SUBNORMAL
    )
    reference_rounding = UNIT_ROUNDOFF * max_attention * abs(gate) + SUBNORMAL
    bound = (
        abs(gate) * attention_error
        + max_attention * gate_error
        + attention_error * gate_error
        + product_rounding
        + reference_rounding
    )
    assert math.isfinite(bound) and bound > 0
    return math.nextafter(bound, math.inf)


def composed_checks(body, means, heads=HEADS):
    size = ROWS * heads * WIDTH
    views, checks = [], []
    for row in range(ROWS):
        for head in range(heads):
            index = row * heads + head
            name = f"composed_r{row}_h{head}"
            maximum = max(abs(means[index] + lane % 7 / 32) for lane in range(WIDTH))
            gate = softplus(LOGITS[(row + 2 * head) % len(LOGITS)])
            budget = output_bound(maximum, gate)
            views.append(
                f"    %{name}=check.tensor.view %out offset({index * WIDTH * 4}):tensor<{size}xf32> -> tensor<{WIDTH}xf32>\n"
            )
            checks.append(
                f"      check.expect.approximate actual(%{name}) expected(%{name}) atol({budget!r}) rtol(0.0) nan(same):tensor<{WIDTH}xf32>,tensor<{WIDTH}xf32>\n"
            )
    before = "    check.compare<"
    assert body.count(before) == 2
    body = body.replace(before, "".join(views) + before)
    old = f"      check.expect.approximate actual(%out) expected(%out) atol(0.00001) rtol(0.0) nan(same):tensor<{size}xf32>,tensor<{size}xf32>\n"
    assert body.count(old) == 2
    return body.replace(old, "".join(checks))


def gate_stage():
    width = len(LOGITS) * WIDTH
    values = b"".join(struct.pack("<f", value) for value in LOGITS)
    expected = b"".join(
        struct.pack("<f", f32(softplus(value)))
        for value in LOGITS
        for _ in range(WIDTH)
    )
    return f"""kernel.decl @llm.attention.decode_gate_h128(%heads:index) launch(%kind:index,%C:index,%co:offset,%go:offset,%oo:offset,%control:buffer,%gate:buffer,%out:buffer)
global.rodata.def @laguna_v1_gate.values=bytes("{values.hex()}")
global.rodata.def @laguna_v1_gate.gold=bytes("{expected.hex()}")
func.def @laguna_v1_gate.init(%control:buffer,%gate:buffer) {{
  %zero=index.constant 0:offset
  %co=index.constant 12:offset
  %cv=buffer.view %control[%co]:buffer -> view<2xi32>
  %i0=index.constant 0:index
  %i1=index.constant 1:index
  %count=scalar.constant 1:i32
  %base=scalar.constant 576:i32
  view.store %count,%cv[%i0]:i32,view<2xi32>
  view.store %base,%cv[%i1]:i32,view<2xi32>
  %source=global.load @laguna_v1_gate.values:buffer
  %bytes=index.constant 20:offset
  buffer.copy %source[%zero],%gate[%zero],%bytes
  func.return
}}
func.def @laguna_v1_gate.expected(%control:buffer,%gate:buffer,%out:buffer) {{
  %zero=index.constant 0:offset
  %bytes=index.constant {width * 4}:offset
  %source=global.load @laguna_v1_gate.gold:buffer
  buffer.copy %source[%zero],%out[%zero],%bytes
  func.return
}}
command.def @laguna_v1_gate.actual() launch(%control:buffer,%gate:buffer,%out:buffer) {{
  %heads=index.constant 5:index
  %kind=index.constant 1:index
  %C=index.constant 1024:index
  %co=index.constant 12:offset
  %zero=index.constant 0:offset
  kernel.launch @llm.attention.decode_gate_h128[%heads](%kind,%C,%co,%zero,%zero,%control,%gate,%out):[index](index,index,offset,offset,offset,buffer,buffer,buffer)
  command.return
}}
check.scenario @laguna_v1_gate.case {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %control=check.generate.fill value(-77):tensor<6xi32>
    %gowner=check.generate.fill value(-77.0):tensor<7xf32>
    %gate=check.tensor.view %gowner offset(4):tensor<7xf32> -> tensor<5xf32>
    %owner=check.generate.fill value(1.0):tensor<{width + 2}xf32>
    %out=check.tensor.view %owner offset(4):tensor<{width + 2}xf32> -> tensor<{width}xf32>
    %prefix=check.tensor.view %owner offset(0):tensor<{width + 2}xf32> -> tensor<1xf32>
    %suffix=check.tensor.view %owner offset({(width + 1) * 4}):tensor<{width + 2}xf32> -> tensor<1xf32>
    check.generate<@laguna_v1_gate.init>(%control,%gate):(tensor<6xi32>,tensor<5xf32>) -> ()
    check.compare<@laguna_v1_gate.actual,@laguna_v1_gate.expected>(%control,%gate,%out):(tensor<6xi32>,tensor<5xf32>,tensor<{width}xf32>) -> () {{
      check.expect.approximate actual(%out) expected(%out) atol({GATE_ATOL}) rtol({GATE_RTOL}) nan(same):tensor<{width}xf32>,tensor<{width}xf32>
      check.expect.bitwise actual(%control) expected(%control):tensor<6xi32>
      check.expect.bitwise actual(%gowner) expected(%gowner):tensor<7xf32>
      check.expect.bitwise actual(%prefix) expected(%prefix):tensor<1xf32>
      check.expect.bitwise actual(%suffix) expected(%suffix):tensor<1xf32>
    }}
  }}
  check.return
}}
"""


def emit_selected(path, mode):
    # One native pure window owner per module. Static kernel packets own QH;
    # unused metadata QH fields are not model configuration evidence.
    window = {"window": 512, "global": 0, "narrow": 63}[mode]
    cases = {
        "window": [
            ("partial17", 1024, 1088, 576, 17, 8, 8),
            ("short16", 1024, 1088, 576, 16, 8, 8),
            ("clipped8", 1024, 1088, 1016, 32, 8, 8),
            ("zero", 1024, 1088, 576, 0, 8, 8),
            ("excess33", 1024, 1088, 576, 33, 8, 8),
        ],
        "global": [
            ("partial17", 512, 576, 256, 17, 8, 6),
            ("dense32", 512, 0, 256, 32, 8, 6),
            ("negativebase", 512, 576, -1, 32, 8, 6),
            ("fresh32", 512, 0, 0, 32, 8, 8),
            ("smallpool", 128, 64, 0, 17, 1, 8),
        ],
        "narrow": [("full32", 1024, 1088, 576, 32, 8, 8)],
    }[mode]
    declarations, bodies = [], []
    functions = ""
    for tag, capacity, pool, base, count, kh, group in cases:
        active = (
            max(0, min(count, capacity - base))
            if 0 < count <= ROWS and base >= 0
            else 0
        )
        first = max(0, base + 1 - window) if window and active else 0
        mapping = [-77] * ((capacity + 63) // 64) if pool else []
        for page in range(first // 64, (base + active + 63) // 64 if active else 0):
            if pool:
                mapping[page] = (5 * page + 7) % (pool // 64)
        args = (ROWS, capacity, base, count, kh, pool, tuple(mapping), False)
        normal_decl, normal = emit_case(
            f"laguna_{mode}_{tag}_normalized",
            *args,
            window=window,
            group=group,
            head_sigmoid=False,
        )
        complete_decl, complete = emit_case(
            f"laguna_{mode}_{tag}_composed",
            *args,
            window=window,
            group=group,
            softplus=True,
            selected=True,
        )
        for declaration in (normal_decl, complete_decl):
            for line in declaration.splitlines(keepends=True):
                if (
                    line.startswith(("kernel.decl", "template.decl"))
                    and line not in declarations
                ):
                    declarations.append(line)
        if not functions:
            functions = (
                "func.def pure"
                + normal_decl.split("func.def pure", 1)[1].split("}\n", 1)[0]
                + "}\n"
            )
            functions += (
                "func.def pure"
                + complete_decl.split("func.def pure", 1)[1].split("}\n", 1)[0]
                + "}\n"
            )
        means, _ = oracle(
            ROWS, capacity, base, count, kh, "g4_dense", group, window=window
        )
        bodies.extend((normal, composed_checks(complete, means, group * kh)))
    Path(path).write_text(
        "".join(declarations) + functions + gate_stage() + "".join(bodies)
    )


def emit(path, global_first=False, zero_grid=False, selected_mode=None):
    if selected_mode is not None:
        emit_selected(path, selected_mode)
        return
    if zero_grid:
        declarations, body = emit_case(
            "laguna_native_zero",
            17,
            64,
            0,
            17,
            8,
            window=512,
            group=8,
            softplus=True,
            zero_grid=True,
        )
        Path(path).write_text(declarations + body)
        return
    mapping = [-77] * 16
    for page in range(1, 10):
        mapping[page] = (5 * page + 7) % 17
    args = (ROWS, 1024, 576, ROWS, 8, 1088, tuple(mapping), False)
    normal_declarations, normal = emit_case(
        "laguna_v1_normalized", *args, window=512, group=8, head_sigmoid=False
    )
    declarations, complete = emit_case(
        "laguna_v1_composed", *args, window=512, group=8, softplus=True
    )
    means, _ = oracle(ROWS, 1024, 576, ROWS, 8, "g4_dense", 8, window=512)
    heads = HEADS
    if global_first:
        mapping = [-77] * 8
        for page in range(5):
            mapping[page] = (5 * page + 7) % 9
        args = (ROWS, 512, 256, ROWS, 8, 576, tuple(mapping), False)
        normal_declarations, normal = emit_case(
            "laguna_v1_global_normalized", *args, window=0, group=6, head_sigmoid=False
        )
        declarations, complete = emit_case(
            "laguna_v1_global_composed", *args, window=0, group=6, softplus=True
        )
        means, _ = oracle(ROWS, 512, 256, ROWS, 8, "g4_dense", 6, window=0)
        heads = 48
    Path(path).write_text(
        "// Version1: independently checked stages and propagated F32 product budget.\n"
        + normal_declarations
        + declarations
        + normal
        + gate_stage()
        + composed_checks(complete, means, heads)
    )


if __name__ == "__main__":
    emit(
        sys.argv[-1],
        global_first="--global-first" in sys.argv,
        zero_grid="--zero-grid" in sys.argv,
        selected_mode=next(
            (
                mode
                for mode in ("window", "global", "narrow")
                if "--selected-" + mode in sys.argv
            ),
            None,
        ),
    )
