#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent stable list partitions for legacy and finite clamped group64."""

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


def case(
    h,
    raw,
    out,
    capacity,
    active,
    distribution,
    experts=128,
    fanout=8,
    block=16,
    generic=False,
):
    clamped = block == 64
    suffix = f"_g64_x{experts}_t{fanout}" if clamped else ""
    suffix += "_general" if generic else ""
    name = f"group{suffix}_c{capacity}_a{'negative' if active < 0 else active}_{distribution}"
    n = fanout * capacity
    rows = (n + min(n, experts) * (block - 1) + block - 1) // block * block
    assignments = active * fanout if 0 <= active <= capacity else 0
    if distribution == "worst":
        ids = (
            list(range(experts - 1)) + [experts - 1] * (capacity * fanout - experts + 1)
            if clamped
            else list(range(124)) * 33 + list(range(124, 128))
        )
    elif distribution == "skew":
        ids = [experts - 1, 0, experts // 2, 1, experts - 2, 2, experts // 2 - 1, 3][
            :fanout
        ] * capacity
    else:
        ids = [
            (a // fanout * 13 + a % fanout * 17) % experts
            for a in range(capacity * fanout)
        ]
    if distribution == "invalid_ids":
        ids[:4] = [-1, experts, -2147483648, 2147483647]
    ids[assignments:] = [-13] * (len(ids) - assignments)
    effective = [min(experts - 1, max(0, e)) for e in ids] if clamped else ids
    groups = [
        [a for a in range(assignments) if effective[a] == e] for e in range(experts)
    ]
    counts = list(map(len, groups))
    offsets, inverse, tiles = [], [], []
    forward = [-1] * (fanout * capacity)
    for expert, members in enumerate(groups):
        offsets.append(len(inverse))
        for a in members:
            forward[a] = len(inverse)
            inverse.append(a)
        padded = (len(members) + block - 1) // block * block
        inverse.extend([-1] * (padded - len(members)))
        tiles.extend([expert] * (padded // block))
    occupied = len(inverse)
    assert occupied <= rows
    if distribution == "worst" and (not clamped or experts == 128):
        assert occupied == rows
    inverse.extend([-1] * (rows - len(inverse)))
    tiles.extend([-1] * (rows // block - len(tiles)))
    guard = [-17] * 4 if clamped else []
    data = {
        "count": guard + [active, 0, 0] + guard,
        "ids": guard + ids + guard,
        "counts": counts,
        "offsets": offsets,
        "inverse": inverse,
        "forward": forward,
        "tiles": tiles,
    }
    if clamped:
        data["occupied"] = [occupied]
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
    prefix = ""
    count_arg, ids_arg, count_type, ids_type = "%count", "%ids", "buffer", "buffer"
    if clamped:
        prefix = f"""  %origin16=index.constant 16:offset
  %cv=buffer.view %count[%origin16]:buffer -> view<3xi32>
  %iv=buffer.view %ids[%origin16]:buffer -> view<{capacity * fanout}xi32>
"""
        count_arg, ids_arg, count_type, ids_type = (
            "%cv",
            "%iv",
            "view<3xi32>",
            f"view<{capacity * fanout}xi32>",
        )
    if generic:
        launch = f"""  %X=index.constant {experts}:index
  %K=index.constant {fanout}:index
  kernel.launch @llm.experts.group64_counts[%T,%X](%T,%X,%K,{count_arg},{ids_arg},%counts):[index,index](index,index,index,{count_type},{ids_type},buffer)
  kernel.launch @llm.experts.group64_offsets[%T,%R](%T,%R,%X,%K,%counts,%offsets,%inverse,%forward,%tiles,%occupied):[index,index](index,index,index,index,buffer,buffer,buffer,buffer,buffer,buffer)
  kernel.launch @llm.experts.group64_pack[%T,%R,%X](%T,%R,%X,%K,{count_arg},{ids_arg},%counts,%offsets,%inverse,%forward,%tiles):[index,index,index](index,index,index,index,{count_type},{ids_type},buffer,buffer,buffer,buffer,buffer)"""
    else:
        launch = f"""  kernel.launch @llm.experts.group_counts{suffix}[%T](%T,{count_arg},{ids_arg},%counts):[index](index,{count_type},{ids_type},buffer)
  kernel.launch @llm.experts.group_offsets{suffix}[%T,%R](%T,%R,%counts,%offsets,%inverse,%forward,%tiles{',%occupied' if clamped else ''}):[index,index](index,index,buffer,buffer,buffer,buffer,buffer{',buffer' if clamped else ''})
  kernel.launch @llm.experts.group_pack{suffix}[%T,%R](%T,%R,{count_arg},{ids_arg},%counts,%offsets,%inverse,%forward,%tiles):[index,index](index,index,{count_type},{ids_type},buffer,buffer,buffer,buffer,buffer)"""
    out.command(
        name + ".actual",
        args,
        prefix + f"""  %T=index.constant {capacity}:index
  %R=index.constant {rows}:index
""" + launch,
    )
    out.scenario(
        name, [(key, len(values), "i32", -99) for key, values in data.items()], outputs
    )


def main():
    paths = {Path(p).name: p for p in sys.argv[1:-1]}
    h = load(paths["fixtures.py"], "group_helpers")
    raw = load(paths["real_weight_fixtures.py"], "group_raw")
    out = h.Emit()
    for suffix in ("", "_g64_x32_t4", "_g64_x128_t8"):
        out.add(
            f"""kernel.decl @llm.experts.group_counts{suffix}(%T:index) launch(%T:index,%count:buffer,%ids:buffer,%counts:buffer)
kernel.decl @llm.experts.group_offsets{suffix}(%T:index,%R:index) launch(%T:index,%R:index,%counts:buffer,%offsets:buffer,%inverse:buffer,%forward:buffer,%tiles:buffer{',%occupied:buffer' if suffix else ''})
kernel.decl @llm.experts.group_pack{suffix}(%T:index,%R:index) launch(%T:index,%R:index,%count:buffer,%ids:buffer,%counts:buffer,%offsets:buffer,%inverse:buffer,%forward:buffer,%tiles:buffer)"""
        )
    out.add(
        """kernel.decl @llm.experts.group64_counts(%M:index,%X:index) launch(%M:index,%X:index,%T:index,%count:buffer,%ids:buffer,%counts:buffer)
kernel.decl @llm.experts.group64_offsets(%M:index,%G:index) launch(%M:index,%G:index,%X:index,%T:index,%counts:buffer,%offsets:buffer,%inverse:buffer,%forward:buffer,%tiles:buffer,%occupied:buffer)
kernel.decl @llm.experts.group64_pack(%M:index,%G:index,%X:index) launch(%M:index,%G:index,%X:index,%T:index,%count:buffer,%ids:buffer,%counts:buffer,%offsets:buffer,%inverse:buffer,%forward:buffer,%tiles:buffer)"""
    )
    # Exercise the fixed 256-thread offset dispatch with both smaller banks
    # and the last expert, plus the full padded-capacity witness.
    for experts, fanout, capacity, active, distribution in [
        (32, 6, 1, 1, "balanced"),
        (64, 6, 17, 16, "invalid_ids"),
        (256, 6, 1, 1, "skew"),
        (256, 6, 17, 17, "balanced"),
        (256, 6, 17, 0, "empty"),
        (256, 6, 17, -1, "invalid"),
        (256, 6, 17, 18, "invalid"),
        (256, 8, 512, 512, "worst"),
    ]:
        case(h, raw, out, capacity, active, distribution, experts, fanout, 64, True)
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
        case(h, raw, out, capacity, active, distribution)
    for experts, fanout in ((32, 4), (128, 8)):
        for capacity, active, distribution in [
            (1, 1, "skew"),
            (65, 2, "invalid_ids"),
            (65, 63, "balanced"),
            (65, 64, "balanced"),
            (65, 65, "balanced"),
            (128, 127, "skew"),
            (512, 512, "worst"),
            (1, 0, "empty"),
            (65, -1, "invalid"),
            (65, 66, "invalid"),
        ]:
            case(h, raw, out, capacity, active, distribution, experts, fanout, 64)
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
