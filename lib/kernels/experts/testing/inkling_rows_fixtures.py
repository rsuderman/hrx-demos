# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Whole-chunk token bounds and F32 softcap saturation before greedy rank."""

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


def main():
    logical, padded = (
        (1001, 1025) if "--small-vocabulary" in sys.argv else (200058, 201024)
    )
    paths = {Path(p).name: p for p in sys.argv[1:-1]}
    h = load(paths["fixtures.py"], "row_helpers")
    raw = load(paths["real_weight_fixtures.py"], "row_wire")
    out = h.Emit()
    out.add(
        f"""kernel.decl @llm.inkling2.validate_chunk(%T:index,%C:index) launch(%T:index,%C:index,%epoch:buffer,%ids:buffer,%count:buffer,%checked:buffer)
kernel.decl @llm.inkling2.softcap() launch(%logits:buffer)
kernel.decl @qwen38_greedy_argmax_f32(%N:index) launch(%N:index,%logits:buffer,%token:buffer)
kernel.decl @llm.inkling2.finish_selected() launch(%count:buffer,%selected:buffer)
config.def @loomify.model.vocabulary_size={logical}:index
config.def @inkling2.model.padded_vocabulary_size={padded}:index
config.def @qwen38.greedy_argmax.output_capacity={padded}:index"""
    )
    for i, (capacity, n, base, begin, token) in enumerate(
        [
            (4, 2, 63, 0, logical - 1),
            (4, 4, 124, 0, 0),
            (4, 0, 0, 0, -1),
            (4, -1, 0, 0, 0),
            (4, 5, 0, 0, 0),
            (4, 2, 127, 0, 0),
            (4, 1, -1, 0, 0),
            (4, 1, 0, -1, 0),
            (4, 2, 0, 3, 0),
            (4, 1, 0, 0, -1),
            (4, 1, 0, 0, logical),
            (4, 1, 0, 0, padded - 1),
            (4, 2, 63, 1, logical - 1),
            (4, 1, 63, 4, logical - 1),
            (1, 1, 63, 0, logical - 1),
            (1, 1, 127, 0, 0),
            (1, 1, 63, 1, logical - 1),
            (1, 1, 63, -1, logical - 1),
            (1, 2, 63, 0, 0),
            (4, 2, 63, 0, (0, logical, 0, 0)),
            (4, 1, 63, 0, (logical - 1, logical, -1, padded - 1)),
        ]
    ):
        name = f"packet_{i}"
        epoch = [0, 0, 1, n, base, begin, 0, 7]
        ids = list(token) if isinstance(token, tuple) else [token] * capacity
        valid = (
            0 < n <= capacity
            and base >= 0
            and base + n <= 128
            and begin == 0
            and all(0 <= value < logical for value in ids[:n])
        )
        expected = epoch.copy()
        expected[3] = n if valid else 0
        data = {
            "epoch": struct.pack("<8i", *epoch),
            "ids": struct.pack("<" + "i" * capacity, *ids),
            "reference": struct.pack("<8i", *expected),
            "counts": struct.pack("<3i", n if valid else 0, 0, 0),
        }
        for key, blob in data.items():
            raw.blob_initializer(out, name + "." + key, [(0, blob)])
        args = ["epoch", "ids", "count", "checked"]
        out.func(name + ".init", args)
        for key in args[:2]:
            out.add(f" func.call @{name}.{key}(%{key}):(buffer)")
        out.end()
        out.func(name + ".expected", args)
        out.add(
            f" func.call @{name}.reference(%checked):(buffer)\n func.call @{name}.counts(%count):(buffer)"
        )
        out.end()
        out.command(
            name + ".actual",
            args,
            f""" %T=index.constant {capacity}:index
 %C=index.constant 128:index
 kernel.launch @llm.inkling2.validate_chunk[%T,%C](%T,%C,%epoch,%ids,%count,%checked):[index,index](index,index,buffer,buffer,buffer,buffer)""",
        )
        out.scenario(
            name,
            [
                ("epoch", 32, "i8", 99),
                ("ids", capacity * 4, "i8", 99),
                ("count", 3, "i32", 99),
                ("checked", 8, "i32", 99),
            ],
            ["count", "checked"],
        )
    name, V = "softcap_rank", padded
    values = [h.F((i % 9 - 4) / 4) for i in range(V)]
    values[10], values[11], values[logical] = 1000, 2000, 4000
    expected = [
        h.F(30 * math.tanh(v / 30)) if i < logical else h.F(-3.4028234663852886e38)
        for i, v in enumerate(values)
    ]
    for key, blob in [
        ("input", struct.pack("<" + "f" * V, *values)),
        ("reference", struct.pack("<" + "f" * V, *expected)),
    ]:
        raw.blob_initializer(out, name + "." + key, [(0, blob)])
    args = ["logits", "token"]
    out.func(name + ".init", args)
    out.add(f" func.call @{name}.input(%logits):(buffer)")
    out.end()
    out.func(name + ".expected", args)
    out.add(f" func.call @{name}.reference(%logits):(buffer)")
    out.view("token", 1, "i32")
    out.put("token", 0, 10, 1, "i32")
    out.end()
    out.command(
        name + ".actual",
        args,
        f""" %V=index.constant {V}:index
 kernel.launch @llm.inkling2.softcap(%logits):(buffer)
 kernel.launch @qwen38_greedy_argmax_f32[%V](%V,%logits,%token):[index](index,buffer,buffer)""",
    )
    out.scenario(
        name,
        [("logits", V, "f32", 99.0), ("token", 1, "i32", 99)],
        ["logits", "token"],
        approx={"logits": (2e-5, 2e-5)},
    )
    for i, (n, token) in enumerate(
        [
            (1, logical - 1),
            (17, 1),
            (0, 1),
            (-1, 1),
            (1, -1),
            (1, logical),
            (1, padded - 1),
        ]
    ):
        name = f"finish_{i}"
        args = ["count", "selected"]
        for key, values in {
            "counts": [n, 91, 92],
            "input": [token, 99, 111, 222],
            "reference": [token, int(n > 0 and 0 <= token < logical), 111, 222],
        }.items():
            raw.blob_initializer(
                out,
                name + "." + key,
                [(0, struct.pack("<" + "i" * len(values), *values))],
            )
        out.func(name + ".init", args)
        out.add(
            f" func.call @{name}.counts(%count):(buffer)\n func.call @{name}.input(%selected):(buffer)"
        )
        out.end()
        out.func(name + ".expected", args)
        out.add(f" func.call @{name}.reference(%selected):(buffer)")
        out.end()
        out.command(
            name + ".actual",
            args,
            " kernel.launch @llm.inkling2.finish_selected(%count,%selected):(buffer,buffer)",
        )
        out.scenario(
            name, [("count", 3, "i32", 99), ("selected", 4, "i32", 99)], ["selected"]
        )
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
