#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent Q5_1 d/m, high-bit and nibble values; canonical packet oracle."""

from pathlib import Path
import struct
import sys
from iq3_s_fixtures import helpers, emit


def weights(h, width, columns):
    wire, logical = bytearray(), []
    for column in range(columns):
        row = []
        for block in range(width // 32):
            codes = [(j * 5 + block * 3 + column * 7) % 32 for j in range(32)]
            codes[0], codes[15], codes[16], codes[31] = 0, 15, 16, 31
            d = (-1 if (column + block) % 2 else 1) * (column % 3 + 1) / 256
            m = ((column + block) % 5 - 2) / 256
            if block % 4 == 1:
                d = 0.0
                m = -1 / 64 if column % 2 else 1 / 64
            high = sum(((code >> 4) & 1) << j for j, code in enumerate(codes))
            wire.extend(struct.pack("<eeI", d, m, high))
            wire.extend(
                (codes[j] & 15) | ((codes[j + 16] & 15) << 4) for j in range(16)
            )
            row.extend(h.f32(h.f32(code * d) + m) for code in codes)
        logical.append(row)
    assert len(wire) == columns * (width // 32) * 24
    return wire, logical


if __name__ == "__main__":
    h = helpers(sys.argv[1])
    cases = [
        (rows, active, width, 13)
        for width in (128, 640, 1024)
        for rows, active in (
            (1, 1),
            (8, 0),
            (8, 1),
            (8, 8),
            (16, 16),
            (17, 0),
            (17, 1),
            (17, 17),
            (8, -1),
            (8, 9),
        )
    ]
    cases += [(1, 1, 640, 13, True), (8, 3, 640, 13, True)]
    cases += [(1, 1, 4544, 13), (8, 3, 192, 13)]
    emit(
        h,
        "full",
        sys.argv[3],
        format_name="q5_1",
        weight_tag=7,
        weight_factory=weights,
        cases_override=cases,
        atol=0.0001,
        rtol=0.0005,
    )
