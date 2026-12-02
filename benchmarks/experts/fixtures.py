#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Actual64-row MXFP4 expert operation with the production selected wrapper."""

from pathlib import Path
import sys
import tempfile


def generate(paths, destination):
    sys.path.insert(0, str(Path(paths["grouped_half_composition_fixtures.py"]).parent))
    import grouped_half_composition_fixtures as composition

    chunks = []
    with tempfile.TemporaryDirectory() as scratch:
        for policy in ("raw", "selected64", "same64"):
            selected = policy != "raw"
            path = Path(scratch) / (policy + ".loom")
            composition.generate(
                paths,
                path,
                tokens=64,
                selected=selected,
                raw_control=not selected,
                active_cases=(64,),
                families=("mxfp4",),
                balanced_ids=True,
            )
            old = (
                "grouped_half_selected_mxfp4_m64_active64"
                if selected
                else "grouped_half_complete_mxfp4_active64"
            )
            chunks.append(path.read_text().replace(old, "experts_mxfp4_c64_" + policy))
    seen, lines = set(), []
    for line in "\n".join(chunks).splitlines():
        if line.startswith(("kernel.decl ", "template.decl ")):
            if line in seen:
                continue
            seen.add(line)
        lines.append(line)
    Path(destination).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    generate({Path(p).name: p for p in sys.argv[1:-1]}, sys.argv[-1])
