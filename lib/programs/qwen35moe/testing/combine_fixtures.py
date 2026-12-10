#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent F64 logistic/merge oracle, frozen before device execution."""

import importlib.util
import math
import sys
from pathlib import Path

helper, output, capacity = sys.argv[1:4]
D = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
assert 2048 <= D <= 3072 and D % 256 == 0
spec = importlib.util.spec_from_file_location("routed_fixture_helpers", helper)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
c = int(capacity)
assert c in (1, 17, 512)
out = h.Emit()
out.add(f"config.def @loomify.model.hidden_size = {D} : index")
out.add(
    "kernel.decl @loomify.qwen35moe.combine(%C:index) launch(%count:buffer,%logits:buffer,%shared:buffer,%routed:buffer)"
)
out.add(
    "kernel.decl @llm.decoder.residual(%C:index,%D:index) launch(%D0:index,%count:buffer,%branch:buffer,%residual:buffer)"
)


def fill(name, value, active):
    uid = out.serial
    out.serial += 1
    out.view(name, c * D)
    out.add(f"""  %begin{uid} = index.constant 0 : index
  %end{uid} = index.constant {active * D} : index
  %step{uid} = index.constant 1 : index
  %value{uid} = scalar.constant {float(value)!r} : f32
  scf.for %i{uid} = [%begin{uid} to %end{uid} step %step{uid}] {{
    view.store %value{uid}, %{name}_view[%i{uid}] : f32, view<{c*D}xf32>
  }}""")


for rv, sv in ((1.5, -2), (0, -2), (1.5, 0)):
    for logit in (0, -2, 2, -100, 100):
        probability = 1 / (1 + math.exp(-logit))
        branch = h.F(math.fsum((rv, probability * sv)))
        final = h.F(math.fsum((0.75, branch)))
        for n in sorted(set((-1, 0, 1, c // 2, c, c + 1))):
            active = n if 0 <= n <= c else 0
            name = f"combine_c{c}_a{n if n >= 0 else 'negative'}_r{int(rv*2)}s{abs(int(sv))}_z{'m' if logit < 0 else 'p'}{abs(logit)}"
            args = ["count", "logits", "shared", "routed", "residual"]
            out.func(name + ".init", args)
            h.count_init(out, n)
            fill("routed", rv, c)
            fill("residual", 0.75, c)
            out.end()
            out.command(
                name + ".actual",
                args,
                f"""  %C = index.constant {c} : index
   %D = index.constant {D} : index
   kernel.launch @loomify.qwen35moe.combine[%C](%count,%logits,%shared,%routed) : [index](buffer,buffer,buffer,buffer)
   kernel.launch @llm.decoder.residual[%C,%D](%D,%count,%routed,%residual) : [index,index](index,buffer,buffer,buffer)""",
            )
            out.func(name + ".expected", args)
            fill("routed", branch, active)
            fill("residual", final, active)
            out.end()
            approximate = (
                {} if logit == 0 else {"routed": (2e-5, 1e-4), "residual": (2e-5, 1e-4)}
            )
            out.scenario(
                name,
                [
                    ("count", 3, "i32", 0),
                    ("logits", c, "f32", float(logit)),
                    ("shared", c * D, "f32", float(sv)),
                    ("routed", c * D, "f32", 99.0),
                    ("residual", c * D, "f32", 99.0),
                ],
                ["routed", "residual"],
                approx=approximate,
            )
Path(output).write_text("".join(out.lines))
