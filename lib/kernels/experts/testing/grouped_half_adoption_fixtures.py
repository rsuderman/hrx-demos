#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Original-slot raw/half-policy oracles at actual-count dispatch boundaries."""

from pathlib import Path
import sys
import tempfile


def generate(paths, destination):
    sys.path.insert(0, str(Path(paths["grouped_half_composition_fixtures.py"]).parent))
    import grouped_half_composition_fixtures as composition

    text = []
    with tempfile.TemporaryDirectory() as scratch:
        for rows, counts in (
            (2, (1,)),
            (17, (0, 1, 8, 16, 17)),
            (64, (0, 1, 8, 16, 17, 63, 64)),
            (128, (65,)),
        ):
            path = Path(scratch) / f"m{rows}.loom"
            composition.generate(
                paths, path, tokens=rows, selected=True, active_cases=counts
            )
            text.extend(path.read_text().splitlines())
    # Every capacity calls the same typed APIs and weighted combine contract.
    seen = set()
    lines = []
    for line in text:
        if line.startswith(("kernel.decl ", "template.decl ")):
            if line in seen:
                continue
            seen.add(line)
        lines.append(line)
    Path(destination).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    generate({Path(p).name: p for p in sys.argv[1:-1]}, sys.argv[-1])
