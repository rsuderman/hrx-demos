#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Independent exact binary-rational anchors for retained-weight BF16 dots."""

import importlib.util
import json
import math
from pathlib import Path
import struct
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def q51(block, mode):
    scale = (0.125, 0.0, -0.25)[mode]
    minimum = ((block % 5) - 2) / 8
    codes = [(j * 7 + block * 3) % 32 for j in range(32)]
    high = sum((code >> 4) << j for j, code in enumerate(codes))
    payload = bytes((codes[j] & 15) | ((codes[j + 16] & 15) << 4) for j in range(16))
    return struct.pack("<eeI", scale, minimum, high) + payload, [
        scale * code + minimum for code in codes
    ]


def main():
    paths = {Path(p).name: p for p in sys.argv[1:-1]}
    h = load(paths["fixtures.py"], "bf16_helpers")
    raw = load(paths["real_weight_fixtures.py"], "bf16_raw")
    out = h.Emit()
    out.add("""target.decl @llm.platform.experts.wave32
func.decl @llm.experts.bf16_partial(%tag:index,%width:index,%input_origin:offset,%weight_origin:offset,%lane:index,%input:buffer,%weight:buffer)->(f32)
kernel.def target(@llm.platform.experts.wave32) @bf16_probe(%tag:index,%width:index) {
  %one=index.constant 1:index
  %threads=index.constant 32:index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%threads,%one,%one):index
} launch(%tag:index,%width:index,%input:buffer,%weight:buffer,%output:buffer) {
  %lane=kernel.subgroup.lane.id:index
  %zero=index.constant 0:index
  %input_origin=index.constant 32:offset
  %weight_origin=index.constant 16:offset
  %partial=func.call @llm.experts.bf16_partial(%tag,%width,%input_origin,%weight_origin,%lane,%input,%weight):(index,index,offset,offset,index,buffer,buffer)->(f32)
  %sum=kernel.subgroup.reduce<addf> %partial:f32
  %leader=index.cmp eq,%lane,%zero:index
  scf.if %leader {
    %origin=index.constant 0:offset
    %v=buffer.view %output[%origin]:buffer -> view<1xf32>
    view.store %sum,%v[0]:f32,view<1xf32>
  }
  kernel.return
}""")
    real_rows = (
        json.loads(Path(paths["real_rows.json"]).read_text())["rows"]
        if "real_rows.json" in paths
        else None
    )
    cases = [
        (tag, width, mode, None)
        for tag, width, mode in (
            (7, 32, 0),
            (7, 640, 0),
            (7, 640, 1),
            (7, 640, 2),
            (8, 640, 0),
            (12, 2560, 0),
            (13, 2560, 0),
        )
    ]
    if real_rows is not None:
        cases = [
            (row["tag"], row["width"], row["name"], bytes.fromhex(row["wire_hex"]))
            for row in real_rows
        ]
    for tag, width, mode, real_wire in cases:
        values = [((i % 13) - 6) / 16 for i in range(width)]
        bits = [struct.unpack("<I", struct.pack("<f", x))[0] >> 16 for x in values]
        input_bytes = struct.pack("<" + "H" * width, *bits)
        logical, wire = [], bytearray()
        block = 32 if tag in (7, 8) else 256
        for i in range(width // block):
            if real_wire is not None:
                block_bytes = {7: 24, 8: 34, 12: 144, 13: 176}[tag]
                assert len(real_wire) == width // block * block_bytes
                encoded = real_wire[i * block_bytes : (i + 1) * block_bytes]
                if tag == 7:
                    scale, minimum, high = struct.unpack_from("<eeI", encoded)
                    decoded = [
                        scale
                        * (
                            ((encoded[8 + k % 16] >> (4 * (k // 16))) & 15)
                            | (((high >> k) & 1) << 4)
                        )
                        + minimum
                        for k in range(32)
                    ]
            elif tag == 7:
                encoded, decoded = q51(i, mode)
            else:
                encoded = h.packet(tag, 0, 0, i)
            if tag != 7:
                decoded = [
                    code * scale - minimum
                    for code, scale, minimum in (
                        h.decode(encoded, tag, k) for k in range(block)
                    )
                ]
            assert all(math.isfinite(value) for value in decoded)
            wire.extend(encoded)
            logical.extend(decoded)
        # The CPU anchor is exact binary-rational arithmetic. Q5_1 retains
        # bitwise witnesses; QK/Q8 observations use the established projection
        # policy, without claiming target intrinsics are bitwise mathematical sums.
        expected = sum(a * b for a, b in zip(values, logical))
        if real_wire is None:
            assert h.F(expected) == expected
        name = f"bf16_tag{tag}_k{width}_m{mode}"
        for key, offset, data in (
            ("input", 32, input_bytes),
            ("weight", 16, bytes(wire)),
            ("reference", 0, struct.pack("<f", expected)),
        ):
            raw.blob_initializer(out, name + "." + key, [(offset, data)])
        args = ["input", "weight", "output"]
        out.func(name + ".init", args)
        out.add(
            f"  func.call @{name}.input(%input):(buffer)\n  func.call @{name}.weight(%weight):(buffer)"
        )
        out.end()
        out.func(name + ".expected", args)
        out.add(f"  func.call @{name}.reference(%output):(buffer)")
        out.end()
        out.command(
            name + ".actual",
            args,
            f"  %tag=index.constant {tag}:index\n  %K=index.constant {width}:index\n  kernel.launch @bf16_probe[%tag,%K](%tag,%K,%input,%weight,%output):[index,index](index,index,buffer,buffer,buffer)",
        )
        out.scenario(
            name,
            [
                ("input", len(input_bytes) + 64, "i8", 99),
                ("weight", len(wire) + 32, "i8", 99),
                ("output", 1, "f32", -13.0),
            ],
            ["output"],
            approx=(
                {}
                if tag == 7 and real_wire is None
                else {"output": raw.BUDGETS["gate_values"]}
            ),
        )
    if real_rows is not None:
        Path(sys.argv[-1]).write_text("".join(out.lines))
        return
    out.add(
        "kernel.decl @llm.routing.softmax_top10(%C:index) launch(%capacity:index,%count:buffer,%logits:buffer,%ids:buffer,%weights:buffer)"
    )
    for capacity, active, mode in (
        (1, 1, "ties"),
        (1, 1, "edge"),
        (17, 1, "mixed"),
        (17, 17, "mixed"),
        (17, 0, "mixed"),
        (17, -1, "mixed"),
        (17, 18, "mixed"),
        (1, 1, "extreme"),
    ):
        name = f"top10_c{capacity}_a{'negative' if active < 0 else active}_{mode}"
        scores = []
        ids, probabilities = [], []
        for row in range(capacity):
            logits = [
                (
                    0.0
                    if mode == "ties"
                    else (
                        float(i == 511)
                        if mode == "edge"
                        else ((i * 17 + row * 3) % 23) / 8
                    )
                )
                for i in range(512)
            ]
            if mode == "extreme":
                logits = [1000.0 - i for i in range(512)]
            scores.extend(logits)
            if 0 <= active <= capacity and row < active:
                selected = sorted(range(512), key=lambda i: (-logits[i], i))[:10]
                maximum = logits[selected[0]]
                terms = [h.F(math.exp(h.F(logits[i] - maximum))) for i in selected]
                denominator = 0.0
                for term in terms:
                    denominator = h.F(denominator + term)
                ids.extend(selected)
                probabilities.extend(h.F(term / denominator) for term in terms)
        for key, data in (
            ("count", struct.pack("<iii", active, 0, 0)),
            ("logits", struct.pack("<" + "f" * len(scores), *scores)),
            ("expected_ids", struct.pack("<" + "i" * len(ids), *ids)),
            (
                "expected_weights",
                struct.pack("<" + "f" * len(probabilities), *probabilities),
            ),
        ):
            raw.blob_initializer(out, name + "." + key, [(0, data)] if data else [])
        args = ["count", "logits", "ids", "weights"]
        out.func(name + ".init", args)
        out.add(
            f"  func.call @{name}.count(%count):(buffer)\n  func.call @{name}.logits(%logits):(buffer)"
        )
        out.end()
        out.func(name + ".expected", args)
        out.add(
            f"  func.call @{name}.expected_ids(%ids):(buffer)\n  func.call @{name}.expected_weights(%weights):(buffer)"
        )
        out.end()
        out.command(
            name + ".actual",
            args,
            f"  %C=index.constant {capacity}:index\n  kernel.launch @llm.routing.softmax_top10[%C](%C,%count,%logits,%ids,%weights):[index](index,buffer,buffer,buffer,buffer)",
        )
        out.scenario(
            name,
            [
                ("count", 3, "i32", 99),
                ("logits", capacity * 512, "f32", -99.0),
                ("ids", capacity * 10, "i32", -13),
                ("weights", capacity * 10, "f32", -13.0),
            ],
            ["ids", "weights"],
            approx=(
                {"weights": raw.BUDGETS["probabilities"]}
                if 0 < active <= capacity
                else {}
            ),
        )
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
