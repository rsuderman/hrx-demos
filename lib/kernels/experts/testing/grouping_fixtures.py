#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Independent stable list-partition oracle, including the6016-row worst case."""

import importlib.util
from pathlib import Path
import struct
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def packed(values):
    return struct.pack("<" + "i" * len(values), *values)


def main():
    paths = {Path(p).name: p for p in sys.argv[1:-1]}
    h = load(paths["fixtures.py"], "group_helpers")
    raw = load(paths["real_weight_fixtures.py"], "group_raw")
    out = h.Emit()
    out.add(
        """kernel.decl @llm.experts.group_counts(%T:index) launch(%T:index,%count:buffer,%ids:buffer,%counts:buffer)
kernel.decl @llm.experts.group_offsets(%T:index,%R:index) launch(%T:index,%R:index,%counts:buffer,%offsets:buffer,%inverse:buffer,%forward:buffer,%tiles:buffer)
kernel.decl @llm.experts.group_pack(%T:index,%R:index) launch(%T:index,%R:index,%count:buffer,%ids:buffer,%counts:buffer,%offsets:buffer,%inverse:buffer,%forward:buffer,%tiles:buffer)"""
    )
    for capacity, active, distribution in [
        (1, 1, "skew"),
        (17, 2, "invalid_ids"),
        (17, 16, "balanced"),
        (128, 127, "skew"),
        (512, 512, "worst"),
        (1, 0, "empty"),
        (17, -1, "invalid"),
        (17, 18, "invalid"),
    ]:
        name = (
            f"group_c{capacity}_a{'negative' if active < 0 else active}_{distribution}"
        )
        rows = (8 * capacity + 128 * 15 + 15) // 16 * 16
        active_assignments = active * 8 if 0 <= active <= capacity else 0
        if distribution == "worst":
            ids = list(range(124)) * 33 + list(range(124, 128))
        elif distribution == "skew":
            ids = [127, 0, 64, 1, 126, 2, 63, 3] * capacity
        else:
            ids = [(a // 8 * 13 + a % 8 * 17) % 128 for a in range(capacity * 8)]
        if distribution == "invalid_ids":
            ids[:4] = [-1, 128, -2147483648, 2147483647]
        ids[active_assignments:] = [-13] * (len(ids) - active_assignments)
        groups = [
            [a for a in range(active_assignments) if ids[a] == e] for e in range(128)
        ]
        counts = list(map(len, groups))
        offsets, inverse, tiles = [], [], []
        forward = [-1] * (8 * capacity)
        for expert, assignments in enumerate(groups):
            offsets.append(len(inverse))
            for a in assignments:
                forward[a] = len(inverse)
                inverse.append(a)
            padded = (len(assignments) + 15) // 16 * 16
            inverse.extend([-1] * (padded - len(assignments)))
            tiles.extend([expert] * (padded // 16))
        if distribution == "worst":
            assert len(inverse) == 6016
        inverse.extend([-1] * (rows - len(inverse)))
        tiles.extend([-1] * (rows // 16 - len(tiles)))
        data = {
            "count": [active, 0, 0],
            "ids": ids,
            "counts": counts,
            "offsets": offsets,
            "inverse": inverse,
            "forward": forward,
            "tiles": tiles,
        }
        for key, values in data.items():
            raw.blob_initializer(out, name + "." + key, [(0, packed(values))])
        args = list(data)
        outputs = args[2:]
        out.func(name + ".init", args)
        for key in args[:2]:
            out.add(f"  func.call @{name}.{key}(%{key}):(buffer)")
        out.end()
        out.func(name + ".expected", args)
        for key in outputs:
            out.add(f"  func.call @{name}.{key}(%{key}):(buffer)")
        out.end()
        out.command(
            name + ".actual",
            args,
            f"""  %T=index.constant {capacity}:index
  %R=index.constant {rows}:index
  kernel.launch @llm.experts.group_counts[%T](%T,%count,%ids,%counts):[index](index,buffer,buffer,buffer)
  kernel.launch @llm.experts.group_offsets[%T,%R](%T,%R,%counts,%offsets,%inverse,%forward,%tiles):[index,index](index,index,buffer,buffer,buffer,buffer,buffer)
  kernel.launch @llm.experts.group_pack[%T,%R](%T,%R,%count,%ids,%counts,%offsets,%inverse,%forward,%tiles):[index,index](index,index,buffer,buffer,buffer,buffer,buffer,buffer,buffer)""",
        )
        out.scenario(
            name,
            [(key, len(values), "i32", -99) for key, values in data.items()],
            outputs,
        )
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
