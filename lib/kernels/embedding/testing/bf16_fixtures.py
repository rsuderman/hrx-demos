#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Exact BF16 wire/F32 bits, using the existing guarded gather fixture."""

from pathlib import Path
import sys
from f16_fixtures import emit_case, header

# Independently authored integer bit anchors. No production decoder or float
# conversion constructs the expected bits, including signalling NaN payloads.
ANCHORS = tuple(
    (word, word << 16)
    for word in (
        0x0000,
        0x8000,
        0x0001,
        0x007F,
        0x0080,
        0x3F80,
        0xBF80,
        0x7F7F,
        0xFF7F,
        0x7F80,
        0xFF80,
        0x7FC1,
        0xFFC1,
        0x7F81,
    )
)
CASES = (
    (3, 33, 3),
    (3, 257, 3),
    (3, 3840, 262208),
    (1, 32, 1),
    (3, 32768, 3),
    (512, 32, 3),
)

if __name__ == "__main__":
    Path(sys.argv[1]).write_text(
        header
        + "\n\n".join(emit_case(*case, tag=30, anchors=ANCHORS) for case in CASES)
        + "\n"
    )
