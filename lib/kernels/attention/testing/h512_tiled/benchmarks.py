#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Complete attention dispatch A/B, including candidate LDS staging.

Inputs are prepared Q/F16 cache: no Q/K normalization or KV publication is timed.
The unchanged preparation/publication costs are included in served-model A/B.
Uniform-score independent anchors isolate layout/masking from half-policy drift.
"""

import importlib.util
from pathlib import Path
import struct
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def emit(h, raw, destination):
    C, QH, KH, H, P = 128, 8, 1, 512, 2048
    ko, vo = 64, 64 + P * H * 2
    cache_bytes = vo + P * H * 2 + 64
    args = ["control", "map", "query", "cache", "output"]
    out = h.Emit()
    # All query/key scores are0. Runtime buffers prevent constant propagation;
    # both providers still execute their complete QK/softmax/PV schedules.
    cache = bytearray(b"\xcd" * cache_bytes)
    cache[ko:vo] = bytes(P * H * 2)
    values = [
        [(token % 13 - 6) / 32 + (d % 11 - 5) / 16 for d in range(H)]
        for token in range(P)
    ]
    for token, row in enumerate(values):
        struct.pack_into("<512e", cache, vo + token * H * 2, *row)
    raw.blob_initializer(out, "bench_h512.cache", [(0, bytes(cache))])
    for suffix in ["small", "bulk"]:
        out.add(
            f"kernel.decl @llm.attention.attend_padded_h512_{suffix}(%C:index,%heads:index) launch(%C:index,%heads:index,%KH:index,%capacity:index,%window:index,%pool:index,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer)"
        )
    for route in ["baseline", "tiled"]:
        symbol = "llm.attention.attend_padded_h512" + (
            "_tiled" if route == "tiled" else ""
        )
        out.add(
            f"kernel.decl @{symbol}(%C:index,%heads:index) launch(%C:index,%heads:index,%KH:index,%capacity:index,%window:index,%pool:index,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer)"
        )
        for base in [0, 1024]:
            name = f"h512_c128_kh1_base{base}_{route}"
            expected = []
            for row in range(C):
                length = base + row + 1
                # Period13 sum: complete periods sum0, only remainder remains.
                remainder = length % 13
                token_sum = sum(i - 6 for i in range(remainder)) / 32
                mean = [
                    h.F((token_sum + length * (d % 11 - 5) / 16) / length)
                    for d in range(H)
                ]
                expected.extend(mean * QH)
            raw.blob_initializer(
                out,
                name + ".expected_data",
                [(0, struct.pack("<" + "f" * len(expected), *expected))],
            )
            out.func(name + ".init", args)
            out.add("  func.call @bench_h512.cache(%cache) : (buffer)")
            out.zero("query", C * QH * H)
            out.view("control", 5, "i32")
            for i, x in enumerate([C, base, 0, 0, 1]):
                out.put("control", i, x, 5, "i32")
            out.view("map", 32, "i32")
            for i in range(32):
                out.put("map", i, i, 32, "i32")
            out.end()
            out.func(name + ".expected", args)
            out.add(f"  func.call @{name}.expected_data(%output) : (buffer)")
            out.end()
            body = "\n".join(
                f"  %{key} = index.constant {value} : {typ}"
                for key, value, typ in [
                    ("C", C, "index"),
                    ("QH", QH, "index"),
                    ("KH", KH, "index"),
                    ("capacity", P, "index"),
                    ("pool", P, "index"),
                    ("window", 0, "index"),
                    ("stride", H * 2, "offset"),
                    ("ko", ko, "offset"),
                    ("vo", vo, "offset"),
                    ("origin", 0, "offset"),
                ]
            )
            body += f"\n  kernel.launch @{symbol}[%C,%QH](%C,%QH,%KH,%capacity,%window,%pool,%stride,%ko,%vo,%origin,%origin,%origin,%origin,%control,%map,%query,%cache,%output) : [index,index](index,index,index,index,index,index,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)"
            if route == "tiled":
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
            out.command(name + ".actual", args, body)
            out.scenario(
                name,
                [
                    ("control", 5, "i32", 99),
                    ("map", 32, "i32", 99),
                    ("query", C * QH * H, "f32", "0.0"),
                    ("cache", cache_bytes // 4, "i32", 99),
                    ("output", C * QH * H, "f32", "99.0"),
                ],
                args,
                approx={"output": (2**-22, 0)},
            )
            out.add(f"check.benchmark<@{name}> @bench_{name}")
    Path(destination).write_text("".join(out.lines))


if __name__ == "__main__":
    emit(
        load(sys.argv[1], "fixture_helpers"),
        load(sys.argv[2], "raw_helpers"),
        sys.argv[3],
    )
