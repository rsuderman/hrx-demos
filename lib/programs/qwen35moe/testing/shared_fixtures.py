#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Shared FFN stride witnesses using the maintained scalar packet/oracle helpers."""

import importlib.util
import sys
from pathlib import Path

helper, destination, capacity = sys.argv[1:]
spec = importlib.util.spec_from_file_location("routed_oracles", helper)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
C, D, F = int(capacity), 2304, 768
assert C in (1, 17)
out = h.Emit(hidden=F, experts=1, model_width=D)
out.add(
    "template.decl @llm.ffn.canonical_swiglu(%rows:index,%hidden:index,%ffn:index,%gt:index,%ut:index,%dt:index,%gb:index,%ub:index,%db:index,%count:buffer,%normal:buffer,%gate_weight:view<[%gb]xi8>,%up_weight:view<[%ub]xi8>,%down_weight:view<[%db]xi8>,%down:buffer)"
)
h.emit_weight_initializer(out, "shared_gate_init", 12, D, F, experts=1)
h.emit_weight_initializer(out, "shared_up_init", 12, D, F, up=True, experts=1)
h.emit_weight_initializer(out, "shared_down_init", 8, F, D, experts=1)
GB, DB = D * F // 256 * 144, D * F // 32 * 34
args = ["count", "x", "gate", "up", "down", "out"]


def input_row(row):
    # Exact integer Q8 codes keep this stride witness away from the input
    # packer's half-code rounding boundary. The independent oracle is unchanged.
    values = [0.0] * D
    scale = (1, 1.125, 1.25)[row % 3] / 128
    for column, code in ((0, 127), (1, -61), (2, 29), (D - 1, 93)):
        values[column] = code * scale
    return values


for active in sorted(set((-1, 0, 1, C // 2, C, C + 1))):
    name = "shared_c" + str(C) + "_n" + str(active).replace("-", "m")
    out.func(name + ".init", args)
    h.count_init(out, active)
    for key in ("gate", "up", "down"):
        out.add(f"  func.call @shared_{key}_init(%{key}) : (buffer) -> ()")
    out.view("x", C * D)
    for row in range(C):
        for ch, value in enumerate(input_row(row)):
            if value:
                out.put(
                    "x", row * D + ch, value if row < active <= C else -777.0, C * D
                )
    out.end()
    out.command(
        name + ".actual",
        args,
        f"""  %C=index.constant {C} : index
  %D=index.constant {D} : index
  %F=index.constant {F} : index
  %gt=index.constant 12 : index
  %dt=index.constant 8 : index
  %GB=index.constant {GB} : index
  %DB=index.constant {DB} : index
  %zero=index.constant 0 : offset
  %g=buffer.view %gate[%zero] : buffer -> view<[%GB]xi8>
  %u=buffer.view %up[%zero] : buffer -> view<[%GB]xi8>
  %d=buffer.view %down[%zero] : buffer -> view<[%DB]xi8>
  template.apply<@llm.ffn.canonical_swiglu>(%C,%D,%F,%gt,%gt,%dt,%GB,%GB,%DB,%count,%x,%g,%u,%d,%out) : (index,index,index,index,index,index,index,index,index,buffer,buffer,view<[%GB]xi8>,view<[%GB]xi8>,view<[%DB]xi8>,buffer)""",
    )
    out.func(name + ".expected", args)
    out.zero("out", C * D)
    for row in range(active if 0 <= active <= C else 0):
        hidden = h.expert_hidden(
            row, 0, xs=input_row(row), gate_tag=12, up_tag=12, hidden=F, model_width=D
        )[1]
        for ch in (0, 1, D - 1):
            out.put("out", row * D + ch, h.dot(8, 0, ch, hidden), C * D)
    out.end()
    out.scenario(
        name,
        [
            ("count", 3, "i32", 0),
            ("x", C * D, "f32", "0.0"),
            ("gate", GB, "i8", 0),
            ("up", GB, "i8", 0),
            ("down", DB, "i8", 0),
            ("out", C * D, "f32", "99.0"),
        ],
        ["out"],
        approx={"out": (5e-4, 2e-3)},
    )
Path(destination).write_text("".join(out.lines))
