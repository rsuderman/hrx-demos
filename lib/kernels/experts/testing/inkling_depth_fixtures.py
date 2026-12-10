#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent normalized-key and normalized-value depth mixing anchors."""

import importlib.util
import math
from pathlib import Path
import struct
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def packed(values, fmt="f"):
    return struct.pack("<" + fmt * len(values), *values)


def main():
    paths = {Path(p).name: p for p in sys.argv[1:-1]}
    h = load(paths["fixtures.py"], "depth_helpers")
    raw = load(paths["real_weight_fixtures.py"], "depth_raw")
    out = h.Emit()
    out.add(
        "kernel.decl @llm.inkling2.depth_mix(%T:index,%D:index,%Q:index) launch(%T:index,%D:index,%Q:index,%count:buffer,%bank:buffer,%query:buffer,%output:buffer)"
    )
    for candidates, queries, capacity, active in [
        (2, 4, 17, 2),
        (5, 1, 1, 1),
        (4, 3, 4, 3),
        (5, 1, 1, 0),
        (2, 4, 1, -1),
    ]:
        name = f"depth_d{candidates}_q{queries}_t{capacity}_n{'negative' if active < 0 else active}"
        E = 2304

        def candidate(d, row, c):
            return h.F(
                (0.0, 0.125, 16.0, 2**-15, 131072.0)[d] * ((c + 3 * d + row) % 7 - 2)
            )

        bank = [
            candidate(d, r, c) if r < active else math.nan
            for d in range(candidates)
            for r in range(capacity)
            for c in range(E)
        ]
        query = [
            h.F((0.0, 0.02, -20000.0, 0.125)[q] * (c % 7 - 3))
            for q in range(queries)
            for c in range(E)
        ]
        normalized = {}
        for d in range(candidates):
            for r in range(max(0, active)):
                values = [candidate(d, r, c) for c in range(E)]
                energy = h.F(math.fsum(v * v for v in values))
                inverse = h.F(1 / math.sqrt(h.F(h.F(energy / E) + h.F(1e-6))))
                normalized[d, r] = [h.F(v * inverse) for v in values]
        expected = []
        for q in range(queries):
            for r in range(capacity):
                if r >= active:
                    expected.extend([0.0] * E)
                    continue
                scores = [
                    h.F(
                        math.fsum(
                            query[q * E + c] * normalized[d, r][c] for c in range(E)
                        )
                        / 48
                    )
                    for d in range(candidates)
                ]
                maximum = max(scores)
                exponentials = [h.F(math.exp(h.F(v - maximum))) for v in scores]
                total = 0.0
                for v in exponentials:
                    total = h.F(total + v)
                weights = [h.F(v / total) for v in exponentials]
                for c in range(E):
                    value = 0.0
                    for d in range(candidates):
                        value = h.fmadd(weights[d], normalized[d, r][c], value)
                    expected.append(value)
        data = {
            "count": packed([active, 0, 0], "i"),
            "bank": packed(bank),
            "query": packed(query),
            "reference": packed(expected),
        }
        for key, blob in data.items():
            raw.blob_initializer(out, name + "." + key, [(0, blob)])
        args = ["count", "bank", "query", "output"]
        out.func(name + ".init", args)
        for key in args[:-1]:
            out.add(f"  func.call @{name}.{key}(%{key}):(buffer)")
        out.end()
        out.func(name + ".expected", args)
        out.add(f"  func.call @{name}.reference(%output):(buffer)")
        out.end()
        out.command(
            name + ".actual",
            args,
            f"""  %T=index.constant {capacity}:index
  %D=index.constant {candidates}:index
  %Q=index.constant {queries}:index
  kernel.launch @llm.inkling2.depth_mix[%T,%D,%Q](%T,%D,%Q,%count,%bank,%query,%output):[index,index,index](index,index,index,buffer,buffer,buffer,buffer)""",
        )
        checks = h.Emit()
        checks.lines = []
        checks.scenario(
            name,
            [(key, len(data[key]), "i8", 99) for key in args[:-1]]
            + [("output", queries * capacity * E, "f32", -13.0)],
            ["output"],
            approx={"output": (1e-5, 1e-4)},
        )
        live = active if 0 <= active <= capacity else 0
        tail = (capacity - live) * E
        for line in checks.lines:
            if tail and line.startswith("    check.compare<"):
                for q in range(queries):
                    out.add(
                        f"    %tail{q}=check.tensor.view %output offset({4*(q*capacity+live)*E}):tensor<{queries*capacity*E}xf32> -> tensor<{tail}xf32>"
                    )
            out.lines.append(line)
            if tail and "check.expect.approximate actual(%output)" in line:
                for q in range(queries):
                    out.add(
                        f"      check.expect.bitwise actual(%tail{q}) expected(%tail{q}):tensor<{tail}xf32>"
                    )
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
