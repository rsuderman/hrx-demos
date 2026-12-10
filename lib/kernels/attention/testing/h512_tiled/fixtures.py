#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Frozen logical-cache fixtures for H512 scalar and staged-half attention."""

import importlib.util
import json
import math
from pathlib import Path
import struct
import sys

import reference as ref


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pack(values, kind="f"):
    return struct.pack("<" + kind * len(values), *values)


def generate(helper, raw, destination, C, KH, route):
    staged = route != "scalar"
    selected = route == "selected"
    QH, H, P, capacity = 8, 512, 192, 192
    M = KH * H
    qo, oo, co, mo = 0, 0, 16, 16
    ko, vo = 64, 64 + P * M * 2
    cachebytes = vo + P * M * 2 + 64
    args = ["control", "map", "query", "cache", "output"]
    o = helper.Emit()
    symbol = (
        "llm.attention.attend_padded_h512_tiled"
        if staged
        else "llm.attention.attend_padded_h512"
    )
    o.add(
        f"kernel.decl @{symbol}(%C:index,%heads:index) launch(%C:index,%heads:index,%KH:index,%capacity:index,%window:index,%pool:index,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer)"
    )
    if selected:
        for suffix in ["small", "bulk"]:
            out_symbol = "llm.attention.attend_padded_h512_" + suffix
            o.add(
                f"kernel.decl @{out_symbol}(%C:index,%heads:index) launch(%C:index,%heads:index,%KH:index,%capacity:index,%window:index,%pool:index,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer)"
            )
    summaries = []
    cached_initializers = {}
    cases = [
        (0, 0),
        (1, 0),
        (min(C, 3), 63),
        (C, 0),
        (C, 63),
        (C, capacity - 3),
        (-1, 0),
        (C + 1, 0),
        (C, -1),
        (C, capacity),
        (C, 0),
        (16, 63),
    ]
    for ordinal, (count, base) in enumerate(cases):
        valid = (
            max(0, min(count, C, capacity - base))
            if 0 <= count <= C and 0 <= base < capacity
            else 0
        )
        for paged in [False, True]:
            name = f"{route}_h512_kh{KH}_c{C}_a{valid}_case{ordinal}_paged{int(paged)}"
            mapping = [1, 2, 0] if paged else [0, 1, 2]
            keys = []
            values = []
            for head in range(KH):
                keys.append(
                    [
                        [
                            (
                                ref.f16(((i * 3 + t * 5 + head) % 9 - 4) / 32)
                                if i % 16 < 2
                                else 0.0
                            )
                            for i in range(H)
                        ]
                        for t in range(capacity)
                    ]
                )
                # Eleven independent value columns exercise all512 output lanes.
                values.append(
                    [
                        [
                            ref.f16(((d * 7 + t * 3 + head) % 17 - 8) / 16)
                            for d in range(H)
                        ]
                        for t in range(capacity)
                    ]
                )
            if ordinal == 3:
                # Opposite signed partials cancel across four128-dim waves.
                for head in range(KH):
                    for token in range(capacity):
                        keys[head][token] = [
                            (
                                ref.f16(
                                    (((i % 128) * 3 + token * 5 + head) % 9 - 4) / 32
                                )
                                if i % 16 < 2
                                else 0.0
                            )
                            for i in range(H)
                        ]
            if ordinal == 10:
                for head in range(KH):
                    for token in range(capacity):
                        keys[head][token] = [0.0] * H
                for head in range(KH):
                    for token in range(capacity):
                        keys[head][token][0] = 0.0 if token % 3 == 0 else -2.0
                        keys[head][token][128] = (
                            0.0 if token % 3 == 0 else (-2.0 if token % 3 == 1 else 0.0)
                        )
            cache = bytearray(b"\xcd" * cachebytes)
            for t in range(capacity):
                physical = mapping[t // 64] * 64 + t % 64
                for h in range(KH):
                    at = physical * M + h * H
                    struct.pack_into("<512e", cache, ko + 2 * at, *keys[h][t])
                    struct.pack_into("<512e", cache, vo + 2 * at, *values[h][t])
            queries = []
            expected = []
            budgets = []
            for row in range(C):
                for head in range(QH):
                    q = [
                        (
                            ref.f32(
                                ((i + row + head) % 7 - 3)
                                * (0.1 if ordinal % 2 else 0.125)
                            )
                            if i % 16 < 2
                            else 0.0
                        )
                        for i in range(H)
                    ]
                    if ordinal == 3:
                        q = [
                            (
                                ref.f32(
                                    ((i % 128) % 7 - 3)
                                    * 0.125
                                    * (1, -1, 2, -2)[i // 128]
                                )
                                if i % 16 < 2
                                else 0.0
                            )
                            for i in range(H)
                        ]
                    if ordinal == 10:
                        # Gaps16/17/32 exercise half-subnormal and zero tails.
                        q = [0.0] * H
                        q[0] = 8.0
                        q[128] = 0.5 if row % 2 == 0 else 8.0
                        if row == 0 and head == 0:
                            probs = [math.exp(ref.dot(q, k)) for k in keys[0][:3]]
                            assert any(0 < ref.f16(p) < 2**-14 for p in probs)
                            assert any(
                                p > 0 and ref.f16(p) == 0 for p in [math.exp(-32.0)]
                            )
                    queries.extend(q if row < valid else [math.nan] * H)
                    if row >= valid:
                        expected.extend([0.0] * H)
                        continue
                    kh = head // (QH // KH)
                    end = base + row + 1
                    ks, vs = keys[kh][:end], values[kh][:end]
                    expected.extend(
                        ref.reference(
                            q, ks, vs, tiled=(staged and (not selected or count > 16))
                        )
                    )
                    budgets.append(ref.bounds(q, ks, vs))
            maximum = (
                max([b["conformance_absolute"] for b in budgets], default=0.0)
                if staged and (not selected or count > 16)
                else 2e-5
            )
            assert math.isfinite(maximum)
            # Scalar tolerance is its existing finite budget; staged tolerance
            # is computed solely from inputs before any actual execution.
            summaries.append(
                dict(
                    name=name,
                    active_rows=valid,
                    staged=staged,
                    absolute_conformance=maximum,
                    maximum_scalar_drift_bound=max(
                        [b["scalar_drift_absolute"] for b in budgets], default=0.0
                    ),
                )
            )
            initial = {
                "control": pack([99] * 4 + [count, base, 31, 37, 41] + [99] * 4, "i"),
                "map": pack([99] * 4 + mapping + [99] * 4, "i"),
                "query": pack(queries),
                "cache": bytes(cache),
            }
            initializers = {}
            for key, data in initial.items():
                shared_key = (key, bytes(data))
                if shared_key not in cached_initializers:
                    cached_initializers[shared_key] = name + ".init_" + key
                    raw.blob_initializer(
                        o, cached_initializers[shared_key], [(0, data)]
                    )
                initializers[key] = cached_initializers[shared_key]
            raw.blob_initializer(o, name + ".expected_output", [(0, pack(expected))])
            o.func(name + ".init", args)
            for key, initializer in initializers.items():
                o.add(f"  func.call @{initializer}(%{key}) : (buffer)")
            o.end()
            o.func(name + ".expected", args)
            o.add(f"  func.call @{name}.expected_output(%output) : (buffer)")
            o.end()
            body = "\n".join(
                f"  %{k} = index.constant {v} : {typ}"
                for k, v, typ in [
                    ("C", C, "index"),
                    ("QH", QH, "index"),
                    ("KH", KH, "index"),
                    ("capacity", capacity, "index"),
                    ("window", 0, "index"),
                    ("pool", P if paged else 0, "index"),
                    ("stride", M * 2, "offset"),
                    ("ko", ko, "offset"),
                    ("vo", vo, "offset"),
                    ("mo", mo, "offset"),
                    ("co", co, "offset"),
                    ("qo", qo, "offset"),
                    ("oo", oo, "offset"),
                ]
            )
            body += f"\n  kernel.launch @{symbol}[%C,%QH](%C,%QH,%KH,%capacity,%window,%pool,%stride,%ko,%vo,%mo,%co,%qo,%oo,%control,%map,%query,%cache,%output) : [index,index](index,index,index,index,index,index,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)"
            if selected:
                before, launch = body.split("\n  kernel.launch", 1)
                launch = "  kernel.launch" + launch
                body = (
                    before
                    + "\n"
                    + launch.replace(
                        "attend_padded_h512_tiled[", "attend_padded_h512_small["
                    )
                    + "\n"
                    + launch.replace(
                        "attend_padded_h512_tiled[", "attend_padded_h512_bulk["
                    )
                )
            o.command(name + ".actual", args, body)
            tensors = [
                ("control", 13, "i32", 99),
                ("map", 11, "i32", 99),
                ("query", C * QH * H, "f32", "0.0"),
                ("cache", cachebytes // 4, "i32", 99),
                ("output", C * QH * H, "f32", "99.0"),
            ]
            o.scenario(name, tensors, args, approx={"output": (maximum, 0)}, repeat=1)
    Path(destination).write_text("".join(o.lines))
    Path(str(destination) + ".bounds.json").write_text(
        json.dumps(summaries, indent=2) + "\n"
    )


if __name__ == "__main__":
    helper = load(sys.argv[1], "fixture_helpers")
    raw = load(sys.argv[2], "raw_helpers")
    generate(
        helper,
        raw,
        sys.argv[3],
        int(sys.argv[4]),
        int(sys.argv[5]),
        sys.argv[6],
    )
