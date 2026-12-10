#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent F64 finite attention and grouped-label probability witnesses."""

import math
from pathlib import Path
import struct
import sys


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def floats(values):
    return struct.pack("<" + "f" * len(values), *values)


def ints(values):
    return struct.pack("<" + "i" * len(values), *values)


def copy(name, destination, size):
    return f""" %src_{destination} = global.load @{name} : buffer
 %z_{destination} = index.constant 0 : offset
 %n_{destination} = index.constant {size} : offset
 buffer.copy %src_{destination}[%z_{destination}], %{destination}[%z_{destination}], %n_{destination}
"""


class SparseInput:
    """Initialize selected rows in a full physical table without a huge blob."""

    def __init__(self, size, segments):
        self.size = size
        self.segments = segments

    def __len__(self):
        return self.size


class Fixtures:
    def __init__(self):
        self.parts = [
            "// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n",
            """kernel.decl @llm.attention.decision_rows_h128(%rows:index,%qh:index,%kh:index) launch(%window:index,%scale:f32,%count:buffer,%ranges:buffer,%q:buffer,%k:buffer,%v:buffer,%gate:buffer,%output:buffer)
kernel.decl @llm.decision.grouped_probabilities(%questions:index) launch(%groups:index,%labels:index,%temperature:f32,%count:buffer,%qr:buffer,%gr:buffer,%logits:buffer,%output:buffer)
kernel.decl @d1.nonfinite_attention(%rows:index) launch(%window:index,%scalars:buffer,%count:buffer,%ranges:buffer,%q:buffer,%k:buffer,%v:buffer,%gate:buffer,%output:buffer)
kernel.decl @d1.nonfinite_groups(%questions:index) launch(%groups:index,%labels:index,%scalars:buffer,%count:buffer,%qr:buffer,%gr:buffer,%logits:buffer,%output:buffer)
""",
        ]

    def scenario(self, name, inputs, expected, written, body, atol, rtol):
        n = len(expected)
        arguments = ",".join("%" + k + ":buffer" for k in inputs) + ",%output:buffer"
        signatures = (
            ",".join("tensor<" + str(len(v)) + "xi8>" for v in inputs.values())
            + f",tensor<{n}xf32>"
        )
        args = ",".join("%" + k for k in inputs) + ",%output"
        for key, data in {**inputs, "expected": floats(expected)}.items():
            if isinstance(data, SparseInput):
                pieces = []
                for i, (offset, wire) in enumerate(data.segments):
                    symbol = f"{name}.{key}_{i}"
                    self.parts.append(
                        f'global.rodata.def @{symbol} = bytes("{wire.hex()}")\n'
                    )
                    pieces.append(
                        f" %src{i} = global.load @{symbol} : buffer\n"
                        f" %z{i} = index.constant 0 : offset\n"
                        f" %dst{i} = index.constant {offset} : offset\n"
                        f" %size{i} = index.constant {len(wire)} : offset\n"
                        f" buffer.copy %src{i}[%z{i}], %{key}[%dst{i}], %size{i}\n"
                    )
                self.parts.append(
                    f"func.def @{name}.init_{key}(%{key}:buffer) {{\n"
                    + "".join(pieces)
                    + " func.return\n}\n"
                )
                continue
            self.parts.append(
                f'global.rodata.def @{name}.{key} = bytes("{data.hex()}")\n'
            )
            if key != "expected":
                self.parts.append(
                    f'func.def @{name}.init_{key}(%{key}:buffer) {{\n{copy(name+"."+key,key,len(data))} func.return\n}}\n'
                )
        self.parts.append(
            f'func.def @{name}.reference({arguments}) {{\n{copy(name+".expected","output",n*4)} func.return\n}}\n'
        )
        self.parts.append(
            f"command.def @{name}.actual() launch({arguments}) {{\n{body}\n command.return\n}}\n"
        )
        self.parts.append(
            f"check.scenario @{name} {{\n check.trial[1](%trial:index,%entropy:check.entropy) {{\n"
        )
        for key, data in inputs.items():
            size = len(data)
            self.parts.append(
                f""" %{key}_owner = check.generate.fill value(53) : tensor<{size+32}xi8>
 %{key} = check.tensor.view %{key}_owner offset(16) : tensor<{size+32}xi8> -> tensor<{size}xi8>
 check.generate<@{name}.init_{key}>(%{key}) : (tensor<{size}xi8>) -> ()
"""
            )
        self.parts.append(
            f""" %owner = check.generate.fill value(-99.0) : tensor<{n+32}xf32>
 %output = check.tensor.view %owner offset(64) : tensor<{n+32}xf32> -> tensor<{n}xf32>
 %prefix = check.tensor.view %owner offset(0) : tensor<{n+32}xf32> -> tensor<16xf32>
 %suffix = check.tensor.view %owner offset({(n+16)*4}) : tensor<{n+32}xf32> -> tensor<16xf32>
"""
        )
        gaps = []
        start = None
        for i in range(n + 1):
            absent = i < n and i not in written
            if absent and start is None:
                start = i
            if not absent and start is not None:
                gaps.append((start, i - start))
                start = None
        for j, (start, length) in enumerate(gaps):
            self.parts.append(
                f" %gap{j} = check.tensor.view %output offset({start*4}) : tensor<{n}xf32> -> tensor<{length}xf32>\n"
            )
        self.parts.append(
            f" check.compare<@{name}.actual,@{name}.reference>({args}) : ({signatures}) -> () {{\n"
        )
        self.parts.append(
            f"  check.expect.approximate actual(%output) expected(%output) atol({atol}) rtol({rtol}) nan(same) : tensor<{n}xf32>,tensor<{n}xf32>\n"
        )
        for guard in ["prefix", "suffix"]:
            self.parts.append(
                f"  check.expect.bitwise actual(%{guard}) expected(%{guard}) : tensor<16xf32>\n"
            )
        for j, (_, length) in enumerate(gaps):
            self.parts.append(
                f"  check.expect.bitwise actual(%gap{j}) expected(%gap{j}) : tensor<{length}xf32>\n"
            )
        for key, data in inputs.items():
            self.parts.append(
                f"  check.expect.bitwise actual(%{key}_owner) expected(%{key}_owner) : tensor<{len(data)+32}xi8>\n"
            )
        self.parts.append(" }\n }\n check.return\n}\n")

    def attention(
        self,
        name,
        rows=17,
        active=17,
        window=0,
        bad_row=None,
        mutate=False,
        scale=None,
        uniform=False,
    ):
        scale = f32(1 / math.sqrt(128)) if scale is None else scale
        ranges = []
        for r in range(rows):
            if active == 1:
                start, length = 0, 1
            elif rows > 17:
                start, length = 0, rows
            else:
                start, length = (0, 5) if r < 5 else (5, 12)
            ranges.extend([start, length, r - start])
        valid_rows = (
            list(range(min(rows, max(0, active))))
            if 0 <= active <= rows
            and window in (0, 256)
            and scale == f32(1 / math.sqrt(128))
            else []
        )
        if bad_row is not None:
            ranges[bad_row * 3 : bad_row * 3 + 3] = [2147483647, 2147483647, 0]
            valid_rows.remove(bad_row)
        q, k, v, gate = [], [], [], []
        for r in range(rows):
            finite = 0 <= active <= rows and r < active
            q.extend(
                [
                    0.0 if uniform else ((r * 3 + h * 7 + l) % 13 - 6) / 16
                    for h in range(16)
                    for l in range(128)
                ]
                if finite
                else [math.nan] * (16 * 128)
            )
            k.extend(
                [
                    0.0 if uniform else ((r * 5 + h * 2 + l * 3) % 11 - 5) / 16
                    for h in range(4)
                    for l in range(128)
                ]
                if finite
                else [math.nan] * (4 * 128)
            )
            v.extend(
                [
                    (
                        (100.0 if r == 0 else r / 32) + h / 8 + (l % 3) / 16
                        if uniform
                        else ((r * 3 + h * 5 + l) % 19 - 9) / 8
                        + (23 if mutate and r >= 5 else 0)
                    )
                    for h in range(4)
                    for l in range(128)
                ]
                if finite
                else [math.nan] * (4 * 128)
            )
            gate.extend(
                [0.0 if uniform else (h % 5 - 2) / 4 for h in range(16)]
                if finite
                else [math.nan] * 16
            )
        expected = [-99.0] * (rows * 16 * 128)
        written = set()
        for r in valid_rows:
            start, length, _ = ranges[r * 3 : r * 3 + 3]
            begin, end = (
                (start, start + length)
                if window == 0
                else (max(start, r + 1 - 256), r + 1)
            )
            for h in range(16):
                kh = h // 4
                scores = [
                    (
                        0.0
                        if uniform
                        else sum(
                            float(q[(r * 16 + h) * 128 + l])
                            * float(k[(s * 4 + kh) * 128 + l])
                            for l in range(128)
                        )
                        * float(scale)
                    )
                    for s in range(begin, end)
                ]
                maximum = max(scores)
                weights = [math.exp(x - maximum) for x in scores]
                total = sum(weights)
                sigmoid = 1 / (1 + math.exp(-gate[r * 16 + h]))
                for l in range(128):
                    index = (r * 16 + h) * 128 + l
                    expected[index] = f32(
                        sum(
                            weight * float(v[(s * 4 + kh) * 128 + l])
                            for weight, s in zip(weights, range(begin, end))
                        )
                        / total
                        * sigmoid
                    )
                    written.add(index)
        inputs = {
            "count": ints([active, -2147483648, 2147483647]),
            "ranges": ints(ranges),
            "q": floats(q),
            "k": floats(k),
            "v": floats(v),
            "gate": floats(gate),
        }
        body = f""" %r = index.constant {rows} : index
 %qh = index.constant 16 : index
 %kh = index.constant 4 : index
 %w = index.constant {window} : index
 %scale_bits = scalar.constant {struct.unpack('<i',struct.pack('<f',scale))[0]} : i32
 %s = scalar.bitcast %scale_bits : i32 to f32
 kernel.launch @llm.attention.decision_rows_h128[%r,%qh,%kh](%w,%s,%count,%ranges,%q,%k,%v,%gate,%output) : [index,index,index](index,f32,buffer,buffer,buffer,buffer,buffer,buffer,buffer)"""
        if not math.isfinite(scale):
            inputs["scalars"] = floats([scale])
            body = f""" %r = index.constant {rows} : index
 %w = index.constant {window} : index
 kernel.launch @d1.nonfinite_attention[%r](%w,%scalars,%count,%ranges,%q,%k,%v,%gate,%output) : [index](index,buffer,buffer,buffer,buffer,buffer,buffer,buffer,buffer)"""
        self.scenario(name, inputs, expected, written, body, "0.00002", "0.0001")
        return expected

    def grouped(
        self,
        name,
        counts=(2, 5, 16),
        temperature=f32(1.3373984098434448),
        bad=None,
        pattern=None,
    ):
        qr = [0, 3, 5, 3, 2, 0, 0, 1, 10]
        gr = [0, 2, 2, 1, 3, 3, 6, 2, 8, 8] + [0, 0] * 7
        logits = [3, -2, 1, 0.5, 2.5, -9, -3, -3, -7, -9, -3, -1, -2, -8, -4, -1] + [
            math.nan
        ] * 8
        valid = {0, 1}
        if bad == "group_active":
            qr[3:6] = [4, 2, 0]
            valid = {0}
        if bad == "label_active":
            gr[8:10] = [16, 1]
            valid = {0}
        if bad == "label_width":
            gr[8:10] = [7, 9]
            valid = {0}
        if bad == "output":
            qr[2] = 11
            valid = {1}
        if bad == "overflow":
            qr[3:6] = [2147483647, 2, 0]
            valid = {0}
        if pattern == "single":
            qr[:3] = [2, 1, 5]
        if pattern == "ties":
            logits[:16] = [2.0] * 16
        if pattern == "negative":
            logits[:16] = [x - 1000 for x in logits[:16]]
        if pattern == "dominant":
            logits[0] = 1000
        if (
            counts == (0, 5, 16)
            or counts[0] < 0
            or counts[0] > 3
            or counts[1] > 12
            or counts[2] > 24
            or min(counts) < 0
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            valid = set()
        expected = [-99.0] * 12
        written = set()
        for question in valid:
            first, width, out = qr[question * 3 : question * 3 + 3]
            maxima = [
                max(logits[gr[g * 2] : sum(gr[g * 2 : g * 2 + 2])])
                for g in range(first, first + width)
            ]
            maximum = max(maxima)
            values = [math.exp((x - maximum) / float(temperature)) for x in maxima]
            total = sum(values)
            for i, v in enumerate(values):
                expected[out + i] = f32(v / total)
                written.add(out + i)
        inputs = {
            "count": ints(counts),
            "qr": ints(qr),
            "gr": ints(gr),
            "logits": floats(logits),
        }
        body = f""" %q = index.constant 3 : index
 %g = index.constant 12 : index
 %l = index.constant 24 : index
 %temperature_bits = scalar.constant {struct.unpack('<i',struct.pack('<f',temperature))[0]} : i32
 %t = scalar.bitcast %temperature_bits : i32 to f32
 kernel.launch @llm.decision.grouped_probabilities[%q](%g,%l,%t,%count,%qr,%gr,%logits,%output) : [index](index,index,f32,buffer,buffer,buffer,buffer,buffer)"""
        if not math.isfinite(temperature):
            inputs["scalars"] = floats([temperature])
            body = """ %q = index.constant 3 : index
 %g = index.constant 12 : index
 %l = index.constant 24 : index
 kernel.launch @d1.nonfinite_groups[%q](%g,%l,%scalars,%count,%qr,%gr,%logits,%output) : [index](index,index,buffer,buffer,buffer,buffer,buffer,buffer)"""
        self.scenario(name, inputs, expected, written, body, "0.0001", "0.0005")

    def grouped_boundary(self):
        # Nonzero first group/output, 255 groups, and the final eight labels.
        count = [1, 256, 2048]
        qr = [1, 255, 1]
        gr = [0, 0]
        for g in range(1, 256):
            gr.extend([2040 if g == 255 else (g - 1) * 8, 8])
        logits = [f32(((i * 7) % 23 - 11) / 8) for i in range(2048)]
        logits[-1] = 4.0
        maxima = [
            max(logits[gr[g * 2] : sum(gr[g * 2 : g * 2 + 2])]) for g in range(1, 256)
        ]
        temperature = f32(1.3373984098434448)
        weights = [math.exp((x - max(maxima)) / temperature) for x in maxima]
        expected = [-99.0] + [f32(x / sum(weights)) for x in weights]
        inputs = {
            "count": ints(count),
            "qr": ints(qr),
            "gr": ints(gr),
            "logits": floats(logits),
        }
        body = f""" %q = index.constant 1 : index
 %g = index.constant 256 : index
 %l = index.constant 2048 : index
 %t = scalar.constant {temperature!r} : f32
 kernel.launch @llm.decision.grouped_probabilities[%q](%g,%l,%t,%count,%qr,%gr,%logits,%output) : [index](index,index,f32,buffer,buffer,buffer,buffer,buffer)"""
        self.scenario(
            "d1_group_boundary",
            inputs,
            expected,
            set(range(1, 256)),
            body,
            "0.0001",
            "0.0005",
        )


def main(destination):
    f = Fixtures()
    baseline = f.attention("d1_global")
    local = f.attention("d1_local", window=256)
    mutated = f.attention("d1_other_question", mutate=True)
    assert baseline[: 5 * 16 * 128] == mutated[: 5 * 16 * 128]
    assert max(abs(a - b) for a, b in zip(baseline, local)) > 0.01
    f.attention("d1_window_boundary", rows=260, active=260, window=256, uniform=True)
    for active in [0, 1, -1, 18]:
        f.attention("d1_active_" + str(active).replace("-", "neg"), active=active)
    f.attention("d1_bad_range", bad_row=7)
    f.attention("d1_bad_window", window=1)
    for name, scale in [("zero", 0.0), ("nan", math.nan), ("infinity", math.inf)]:
        f.attention("d1_bad_scale_" + name, scale=scale)
    f.grouped("d1_groups")
    f.grouped("d1_groups_alternate_temperature", temperature=2.0)
    f.grouped("d1_groups_single", pattern="single")
    f.grouped_boundary()
    for pattern in ["ties", "negative", "dominant"]:
        f.grouped("d1_groups_" + pattern, pattern=pattern)
    for bad in ["group_active", "label_active", "label_width", "output", "overflow"]:
        f.grouped("d1_groups_bad_" + bad, bad=bad)
    for i, count in enumerate(
        [
            (0, 5, 16),
            (-1, 5, 16),
            (4, 5, 16),
            (2, 13, 16),
            (2, 5, 25),
            (2, -1, 16),
            (2, 5, -1),
        ]
    ):
        f.grouped("d1_groups_bad_count_" + str(i), counts=count)
    for name, t in [
        ("zero", 0.0),
        ("negative", -1.0),
        ("nan", math.nan),
        ("infinity", math.inf),
    ]:
        f.grouped("d1_groups_bad_temperature_" + name, temperature=t)
    Path(destination).write_text("".join(f.parts))


if __name__ == "__main__":
    main(sys.argv[1])
