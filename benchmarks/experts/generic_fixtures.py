#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Whole selected split-Q8 versus grouped SwiGLU, with common weighted combine."""

from pathlib import Path
import sys


def generate(paths, destination, family, capacity, distribution):
    sys.path.insert(0, str(Path(paths["grouped_generic_fixtures.py"]).parent))
    import grouped_generic_fixtures as generic

    h = generic.load(paths["fixtures.py"], "generic_bench_math")
    baseline = generic.load(paths["baseline_fixtures.py"], "generic_bench_baseline")
    sys.path.insert(0, str(Path(paths["preparation_subjects_fixtures.py"]).parent))
    prep = generic.load(paths["preparation_subjects_fixtures.py"], "generic_bench_prep")
    # Real maintained model fixture geometries; selecting this component in a
    # benchmark does not change the architecture's production selection policy.
    d, f, x, t = {"qwen3moe": (2048, 768, 128, 8), "lfm2moe": (2048, 1536, 64, 4)}[
        family
    ]
    label = f"experts_generic_{family}_c{capacity}_{distribution}"
    chunks = []
    for arm in ("raw", "same_raw", "grouped"):
        chunks.append(
            generic.emit_case(
                h,
                baseline,
                prep,
                capacity,
                d,
                f,
                x,
                t,
                (12, 12, 14),
                capacity,
                distribution,
                case_name=label + "_" + arm,
                quantized=arm != "grouped",
                combine=True,
                benchmark=True,
            )
        )
    seen, lines = set(), []
    for line in "\n".join(chunks).splitlines(keepends=True):
        if line.startswith(("kernel.decl ", "template.decl ")):
            if line in seen:
                continue
            seen.add(line)
        lines.append(line)
    Path(destination).write_text("".join(lines))


if __name__ == "__main__":
    generate(
        {Path(p).name: p for p in sys.argv[1:-4]},
        sys.argv[-4],
        sys.argv[-3],
        int(sys.argv[-2]),
        sys.argv[-1],
    )
