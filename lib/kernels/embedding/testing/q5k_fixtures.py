#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Instantiate the existing independent Q5_K oracle at two row widths."""

import sys
from pathlib import Path


def main():
    template, width, output = sys.argv[1:]
    width = int(width)
    if width not in (2048, 5120):
        raise ValueError("Expected one of the two maintained fixture widths")
    blocks = width // 256
    row_bytes = blocks * 176
    values = {
        "WIDTH": width,
        "BLOCKS": blocks,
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
