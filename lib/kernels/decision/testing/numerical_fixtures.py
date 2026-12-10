#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""F64 D1 boundary wrappers; Q6 weights begin as logical signed codes/scales."""

import importlib.util
import math
import struct
from pathlib import Path
import sys
from types import SimpleNamespace

from fixtures import Fixtures, SparseInput, f32, floats, ints


def metadata(rows, active, bad_row=None):
    records = []
    for row in range(rows):
        first, size = (0, 1) if active == 1 else ((0, 5) if row < 5 else (5, rows - 5))
        records.extend([first, size, row - first])
    valid = list(range(active)) if 0 <= active <= rows else []
    if bad_row is not None:
        records[bad_row * 3 : bad_row * 3 + 3] = [2147483647, 2147483647, 0]
        valid.remove(bad_row)
    return records, valid


class NumericalFixtures(Fixtures):
    def __init__(self, encoder):
        super().__init__()
        self.parts = self.parts[:1]  # This provider has its own three entry contracts.
        self.parts.append(
            """kernel.decl @d1.prepare_qk(%rows:index,%heads:index) launch(%epsilon:f32,%step:f32,%use:i1,%count:buffer,%ranges:buffer,%raw:buffer,%gamma:buffer,%factors:buffer,%output:buffer)
kernel.decl @d1.shortconv7(%rows:index) launch(%count:buffer,%ranges:buffer,%bcx:buffer,%weight:buffer,%output:buffer)
kernel.decl @d1.label_logits_q6(%labels:index) launch(%rows:index,%count:buffer,%records:buffer,%hidden:buffer,%weight:buffer,%output:buffer)
kernel.decl @d1.clear_hidden(%rows:index) launch(%rows:index,%output:buffer)
kernel.decl @d1.prepare_counts() launch(%rows:index,%input:buffer,%output:buffer)
"""
        )
        spec = importlib.util.spec_from_file_location("independent_q6_encoder", encoder)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        half = lambda x: __import__("struct").unpack(
            "<e", __import__("struct").pack("<e", x)
        )[0]
        wire, self.logical = module.weights(SimpleNamespace(f16=half, f32=f32), 2048, 3)
        self.targets = [0, 777, 127999]
        self.weight = SparseInput(
            215040000,
            [
                (target * 1680, wire[i * 1680 : (i + 1) * 1680])
                for i, target in enumerate(self.targets)
            ],
        )

    def clear(self, rows):
        before = len(self.parts)
        body = f""" %rows = index.constant {rows} : index
 kernel.launch @d1.clear_hidden[%rows](%rows,%output) : [index](index,buffer)"""
        self.scenario(
            f"d1_clear_r{rows}",
            {"unused": ints([23])},
            [0.0] * (rows * 2048),
            set(range(rows * 2048)),
            body,
            "0.0",
            "0.0",
        )
        self.parts[before:] = [
            part.replace("value(-99.0)", "value(nan)") for part in self.parts[before:]
        ]

    def counts(self, name, header):
        words = [0] * 16
        if all(0 <= x <= limit for x, limit in zip(header, [512, 32, 256, 2048])):
            n, q, g, l = header
            for index, value in [(0, n), (8, l), (9, n), (12, q), (13, g), (14, l)]:
                words[index] = value
        # All 64 bytes are integer payload, compared bitwise through the view.
        expected = list(struct.unpack("<16f", ints(words)))
        body = """ %rows = index.constant 512 : index
 kernel.launch @d1.prepare_counts[](%rows,%input,%output) : [](index,buffer,buffer)"""
        self.scenario(
            name, {"input": ints(header)}, expected, set(), body, "0.0", "0.0"
        )

    def qk(self, name, heads=16, active=17, local=False, bad_row=None):
        rows = 17
        ranges, valid = metadata(rows, active, bad_row)
        raw = []
        for row in range(rows):
            position = ranges[row * 3 + 2]
            raw.extend(
                [
                    f32(((position * 3 + head * 7 + lane) % 17 - 8) / 16)
                    for head in range(heads)
                    for lane in range(128)
                ]
                if row < active and 0 <= active <= rows
                else [math.nan] * (heads * 128)
            )
        if heads not in (4, 16):
            valid = []
            raw = [math.nan] * len(raw)
        gamma = [f32(0.5 + (lane % 9) / 8) for lane in range(128)]
        factors = [1.0] * 32 + [f32(1e30)] * 32
        epsilon = f32(1e-5)
        step = f32(-2 * math.log(1e4 if local else 1e6) / 128)
        expected = [-99.0] * (rows * heads * 128)
        written = set()
        for row in valid:
            position = ranges[row * 3 + 2]
            for head in range(heads):
                base = (row * heads + head) * 128
                vector = raw[base : base + 128]
                divisor = math.sqrt(
                    math.fsum(float(x) * float(x) for x in vector) / 128 + epsilon
                )
                normal = [float(x) / divisor * float(g) for x, g in zip(vector, gamma)]
                for lane in range(128):
                    pair = lane % 64
                    angle = (
                        position
                        * math.exp(pair * float(step))
                        / (1.0 if local else factors[pair])
                    )
                    lo, hi = normal[pair], normal[pair + 64]
                    value = (
                        lo * math.cos(angle) - hi * math.sin(angle)
                        if lane < 64
                        else hi * math.cos(angle) + lo * math.sin(angle)
                    )
                    expected[base + lane] = f32(value)
                    written.add(base + lane)
        inputs = {
            "count": ints([active, -2147483648, 2147483647]),
            "ranges": ints(ranges),
            "raw": floats(raw),
            "gamma": floats(gamma),
            "factors": floats(factors),
        }
        body = f""" %rows = index.constant {rows} : index
 %heads = index.constant {heads} : index
 %epsilon = scalar.constant {epsilon!r} : f32
 %step = scalar.constant {step!r} : f32
 %use = scalar.constant {'false' if local else 'true'} : i1
 kernel.launch @d1.prepare_qk[%rows,%heads](%epsilon,%step,%use,%count,%ranges,%raw,%gamma,%factors,%output) : [index,index](f32,f32,i1,buffer,buffer,buffer,buffer,buffer,buffer)"""
        self.scenario(name, inputs, expected, written, body, "0.00002", "0.0001")
        return expected

    def conv(self, name, active=17, bad_row=None, mutate=False):
        rows, width = 17, 2048
        ranges, valid = metadata(rows, active, bad_row)
        bcx = []
        for row in range(rows):
            position = ranges[row * 3 + 2]
            for part in range(3):
                bcx.extend(
                    [
                        f32(
                            ((position * 3 + channel * 5 + part * 7) % 19 - 9) / 16
                            + (2 if mutate and row < 5 and part == 0 else 0)
                        )
                        for channel in range(width)
                    ]
                    if 0 <= active <= rows and row < active
                    else [math.nan] * width
                )
        weight = [
            f32(((channel * 3 + tap * 5) % 17 - 8) / 128)
            for channel in range(width)
            for tap in range(7)
        ]
        expected = [-99.0] * (rows * width)
        written = set()
        for row in valid:
            first = ranges[row * 3]
            for channel in range(width):
                terms = []
                for source in range(max(first, row - 6), row + 1):
                    tap = source - row + 6
                    b = bcx[(source * 3) * width + channel]
                    x = bcx[(source * 3 + 2) * width + channel]
                    terms.append(float(f32(b * x)) * float(weight[channel * 7 + tap]))
                expected[row * width + channel] = f32(
                    math.fsum(terms) * float(bcx[(row * 3 + 1) * width + channel])
                )
                written.add(row * width + channel)
        inputs = {
            "count": ints([active, 23, -7]),
            "ranges": ints(ranges),
            "bcx": floats(bcx),
            "weight": floats(weight),
        }
        body = f""" %rows = index.constant {rows} : index
 kernel.launch @d1.shortconv7[%rows](%count,%ranges,%bcx,%weight,%output) : [index](buffer,buffer,buffer,buffer,buffer)"""
        self.scenario(name, inputs, expected, written, body, "0.00001", "0.00001")
        return expected

    def head(self, name, rows=17, labels=17, active_l=17, active_n=17, bad=None):
        records = []
        hidden = [
            (
                f32(((row * 3 + column * 5) % 29 - 14) / 32)
                if row < active_n and 0 <= active_n <= rows
                else math.nan
            )
            for row in range(rows)
            for column in range(2048)
        ]
        for label in range(labels):
            records.extend([self.targets[label % 3], label % rows])
        invalid = set()
        if bad == "token":
            records[4 * 2] = 128000
            invalid.add(4)
        if bad == "negative":
            records[5 * 2] = -1
            invalid.add(5)
        if bad == "overflow":
            records[7 * 2] = 2147483647
            invalid.add(7)
        if bad == "row":
            records[3 * 2 + 1] = active_n
            invalid.add(3)
        expected = [-99.0] * labels
        written = set()
        cached = {}
        if 0 <= active_l <= labels and 0 <= active_n <= rows:
            for label in range(active_l):
                if label in invalid:
                    continue
                token, row = records[label * 2 : label * 2 + 2]
                if row >= active_n:
                    continue
                key = (token, row)
                if key not in cached:
                    values = self.logical[self.targets.index(token)]
                    cached[key] = f32(
                        math.fsum(
                            float(x) * float(w)
                            for x, w in zip(
                                hidden[row * 2048 : (row + 1) * 2048], values
                            )
                        )
                    )
                expected[label] = cached[key]
                written.add(label)
        inputs = {
            "count": ints([active_l, active_n, 2147483647]),
            "records": ints(records),
            "hidden": floats(hidden),
            "weight": self.weight,
        }
        body = f""" %rows = index.constant {rows} : index
 %labels = index.constant {labels} : index
 kernel.launch @d1.label_logits_q6[%labels](%rows,%count,%records,%hidden,%weight,%output) : [index](index,buffer,buffer,buffer,buffer,buffer)"""
        self.scenario(name, inputs, expected, written, body, "0.0001", "0.0005")


def main(destination, encoder):
    f = NumericalFixtures(encoder)
    for rows in [1, 17, 512]:
        f.clear(rows)
    for i, header in enumerate([[0, 0, 0, 0], [17, 2, 5, 16], [512, 32, 256, 2048]]):
        f.counts("d1_counts_" + str(i), header)
    for field, limit in enumerate([512, 32, 256, 2048]):
        for bad in [-1, limit + 1]:
            header = [17, 2, 5, 16]
            header[field] = bad
            f.counts(f"d1_counts_bad_{field}_{bad}".replace("-", "neg"), header)
    f.qk("d1_qk_unsupported_h8", heads=8)
    for heads in [4, 16]:
        global_rows = f.qk(f"d1_qk_global_h{heads}", heads=heads)
        local_rows = f.qk(f"d1_qk_local_h{heads}", heads=heads, local=True)
        assert (
            global_rows[: heads * 128] == global_rows[5 * heads * 128 : 6 * heads * 128]
        )
        # Local upper pairs must rotate; using global factors locally cannot pass.
        assert (
            max(
                abs(
                    global_rows[(4 * heads + h) * 128 + l]
                    - local_rows[(4 * heads + h) * 128 + l]
                )
                for h in range(heads)
                for l in range(32, 64)
            )
            > 0.001
        )
    for active in [0, 1, -1, 18]:
        f.qk("d1_qk_count_" + str(active).replace("-", "neg"), active=active)
    f.qk("d1_qk_bad_range", bad_row=7)
    base = f.conv("d1_conv")
    changed = f.conv("d1_conv_other_question", mutate=True)
    assert base[5 * 2048 :] == changed[5 * 2048 :]
    assert base[:2048] == base[5 * 2048 : 6 * 2048]
    for active in [0, 1, -1, 18]:
        f.conv("d1_conv_count_" + str(active).replace("-", "neg"), active=active)
    f.conv("d1_conv_bad_range", bad_row=7)
    f.head("d1_label_head")
    f.head("d1_label_full_capacity", rows=512, labels=2048, active_l=2048, active_n=512)
    for l, n in [(0, 17), (1, 1), (-1, 17), (18, 17), (17, -1), (17, 18)]:
        f.head(f"d1_label_counts_{l}_{n}".replace("-", "neg"), active_l=l, active_n=n)
    for bad in ["token", "negative", "overflow", "row"]:
        f.head("d1_label_bad_" + bad, bad=bad)
    Path(destination).write_text("".join(f.parts))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
