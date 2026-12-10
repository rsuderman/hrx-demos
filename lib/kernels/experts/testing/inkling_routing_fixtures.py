#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent sparse F32 projection, biased ranking and epsilon weights."""

import importlib.util
import math
from pathlib import Path
import sys


def main():
    spec = importlib.util.spec_from_file_location("helpers", sys.argv[1])
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    out = h.Emit(model_width=2304)
    out.add(
        "kernel.decl @llm.routing.inkling2_top8_kernel(%T:index) launch(%T:index,%input:buffer,%router:buffer,%count:buffer,%bias:buffer,%ids:buffer,%weights:buffer)"
    )
    for case, capacity, active in [
        ("ties", 1, 1),
        ("biased", 17, 16),
        ("small", 1, 1),
        ("epsilon", 1, 1),
        ("underflow", 1, 1),
        ("empty", 1, 0),
    ]:
        name = f"inkling_{case}_c{capacity}_a{active}"
        logits = [h.F((e % 9 - 4) / 4) for e in range(128)]
        if case in ("ties", "small", "epsilon", "underflow"):
            logits = [
                {"ties": 0.0, "small": -30.0, "epsilon": -60.0, "underflow": -1000.0}[
                    case
                ]
            ] * 128
        bias = (
            [h.F(e / 64) for e in range(128)]
            if case in ("biased", "small", "epsilon")
            else [0.0] * 128
        )
        probabilities = [
            h.F(0.0 if z < -700 else 1 / (1 + math.exp(-z))) for z in logits
        ]
        scores = [h.F(p + b) for p, b in zip(probabilities, bias)]
        ids = sorted(range(128), key=lambda e: (-scores[e], e))[:8]
        total = 0.0
        for e in ids:
            total = h.F(total + probabilities[e])
        denominator = h.F(total + h.F(1e-20))
        weights = [h.F(h.F(probabilities[e] / denominator) * 8) for e in ids]
        args = ["input", "router", "count", "bias", "ids", "weights"]
        sizes = [capacity * 2304, 128 * 2304, 3, 128, capacity * 8, capacity * 8]
        out.func(name + ".init", args)
        for key, size, typ in [("input", sizes[0], "f32"), ("router", sizes[1], "f32")]:
            out.zero(key, size, typ)
        out.view("count", 3, "i32")
        out.put("count", 0, active, 3, "i32")
        out.view("bias", 128)
        for row in range(active):
            out.put("input", row * 2304, 1, sizes[0])
        for e in range(128):
            out.put("router", e * 2304, logits[e], sizes[1])
            out.put("bias", e, bias[e], 128)
        out.end()
        out.func(name + ".expected", args)
        out.view("ids", sizes[4], "i32")
        out.view("weights", sizes[5])
        for row in range(capacity):
            for slot in range(8):
                out.put(
                    "ids",
                    row * 8 + slot,
                    ids[slot] if row < active else 0,
                    sizes[4],
                    "i32",
                )
                out.put(
                    "weights",
                    row * 8 + slot,
                    weights[slot] if row < active else 0.0,
                    sizes[5],
                )
        out.end()
        out.command(
            name + ".actual",
            args,
            f"""  %T=index.constant {capacity}:index
  kernel.launch @llm.routing.inkling2_top8_kernel[%T](%T,%input,%router,%count,%bias,%ids,%weights):[index](index,buffer,buffer,buffer,buffer,buffer,buffer)""",
        )
        out.scenario(
            name,
            [
                (
                    key,
                    size,
                    "i32" if key in ("count", "ids") else "f32",
                    -13 if key in ("count", "ids") else -13.0,
                )
                for key, size in zip(args, sizes)
            ],
            ["ids", "weights"],
            approx={"weights": (1e-10, 2e-5)},
        )
        if case in ("ties", "biased"):
            h.benchmark_aliases(out, name, f"inkling_router_c{capacity}_a{active}")
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
