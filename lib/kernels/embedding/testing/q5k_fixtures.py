#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Instantiate the existing independent Q5_K oracle at two row widths."""

import struct
import sys
from pathlib import Path

ROW_SCALES = (0.333251953125, -0.1715087890625, 0.125)
TOKEN_IDS = (2, 0, 1)
PACKED_SCALES = bytes((193, 194, 195, 196, 197, 198, 199, 200, 81, 98, 115, 132))


def delta(row, block):
    return ROW_SCALES[row] / (2 if block % 2 else 1)


def code_at(row, block, group, lane):
    return (3 * row + 5 * block + 7 * group + lane) % 32


def weight_block(row, block):
    groups = [
        [code_at(row, block, group, lane) for lane in range(32)] for group in range(8)
    ]
    high = bytes(
        sum((codes[lane] >> 4) << group for group, codes in enumerate(groups))
        for lane in range(32)
    )
    low = bytes(
        (a & 15) | (b & 15) << 4
        for group in range(0, 8, 2)
        for a, b in zip(groups[group], groups[group + 1])
    )
    return struct.pack("<ee", delta(row, block), 0.25) + PACKED_SCALES + high + low


def golden(blocks):
    # Analytic dequantization from fixture parameters, independent of packing.
    for row in TOKEN_IDS:
        for block in range(blocks):
            for group in range(8):
                scale = group + (1 if group < 4 else 45)
                minimum = group + (5 if group < 4 else 49)
                for lane in range(32):
                    yield code_at(row, block, group, lane) * (
                        delta(row, block) * scale
                    ) - 0.25 * minimum


def rodata(name, data):
    return f'global.rodata.def @q5.{name} = bytes("{data.hex()}")'


def main():
    template, width, output = sys.argv[1:]
    width = int(width)
    if width not in (2048, 5120):
        raise ValueError("Expected one of the two maintained fixture widths")
    blocks = width // 256
    row_bytes = blocks * 176
    weights = b"".join(
        weight_block(row, block) for row in range(3) for block in range(blocks)
    )
    banks = (
        rodata("weights", weights),
        rodata("ids", struct.pack("<3i", *TOKEN_IDS)),
        rodata("gold", struct.pack(f"<{3 * width}f", *golden(blocks))),
        rodata("zeros", bytes(8 * width)),
    )
    values = {
        "WIDTH": width,
        "BLOCKS": blocks,
        "RODATA": "\n".join(banks),
        "GOLD_BYTES": 12 * width,
        "ACTIVE_BYTES": 8 * width,
        "INACTIVE_ORIGIN": 128 + 8 * width,
        "ROW_BYTES": row_bytes,
        "WEIGHT_VALUES": 3 * row_bytes,
        "WEIGHT_OWNER": 3 * row_bytes + 512,
        "OUTPUT_VALUES": 4 * width,
        "OUTPUT_OWNER": 4 * width + 64,
    }
    text = Path(template).read_text()
    for name, value in values.items():
        text = text.replace(f"${name}$", str(value))
    if "$" in text:
        raise ValueError("Unexpanded fixture dimension")
    Path(output).write_text(text)


if __name__ == "__main__":
    main()
