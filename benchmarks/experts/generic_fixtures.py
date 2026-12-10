#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Whole selected split-Q8 versus grouped SwiGLU, with common weighted combine."""

from pathlib import Path
import sys


def generate(paths, destination, family, capacity, distribution, correctness=False):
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
    arms = ("raw", "grouped") if correctness else ("raw", "same_raw", "grouped")
    for arm in arms:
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
                device_setup=False,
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
    inputs = sys.argv[1:]
    correctness = inputs[-1] == "--correctness"
    if correctness:
        inputs.pop()
    paths, (destination, family, capacity, distribution) = inputs[:-4], inputs[-4:]
    generate(
        {Path(path).name: path for path in paths},
        destination,
        family,
        int(capacity),
        distribution,
        correctness=correctness,
    )
