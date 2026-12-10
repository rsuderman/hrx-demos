#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Shared test-only projection provider bounds, independent of fixture math.

Add a packed format here once. A fixture may override its actual token/output
bounds or select a deliberate small provider subset; no second config provider
should be linked into a fixture which already emits these definitions.
"""

import argparse
from pathlib import Path

FORMATS = (
    "q4k",
    "q5_0",
    "q5_1",
    "q5k",
    "q6k",
    "q8_0",
    "q4_0",
    "q4_1",
    "iq4_xs",
    "iq4_nl",
    "iq3_s",
    "iq2_s",
    "q3k",
    "q1_0",
)


def fixture_config(
    *, tokens=2048, outputs=262144, groups=524288, overrides=None, formats=FORMATS
):
    """Emit one definition per selected bound; overrides are (tokens, outputs)."""
    overrides = overrides or {}
    if len(set(formats)) != len(formats) or set(formats) - set(FORMATS):
        raise ValueError("fixture formats must be a unique supported subset")
    if set(overrides) - set(formats):
        raise ValueError("override format is not selected")
    text = []
    for name in formats:
        token_limit, output_limit = overrides.get(name, (tokens, outputs))
        if token_limit <= 0 or output_limit <= 0:
            raise ValueError("fixture capacities must be positive")
        text.append(
            f"config.def @ggml.linear_{name}_q8_1_x4.token_capacity = {token_limit} : index\n"
            f"config.def @ggml.linear_{name}_q8_1_x4.output_capacity = {output_limit} : index\n"
        )
    if groups is not None:
        if groups <= 0:
            raise ValueError("fixture packing capacity must be positive")
        text.append(
            f"config.def @ggml.quantize_q8_1_x4.group_capacity = {groups} : index\n"
        )
    return "".join(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--outputs", type=int, default=262144)
    parser.add_argument("--groups", type=int, default=524288)
    parser.add_argument(
        "--override", action="append", default=[], metavar="FORMAT:TOKENS:OUTPUTS"
    )
    parser.add_argument("--formats-only", action="store_true")
    args = parser.parse_args()
    overrides = {}
    for value in args.override:
        name, tokens, outputs = value.split(":")
        if name in overrides:
            parser.error("duplicate fixture override")
        overrides[name] = (int(tokens), int(outputs))
    text = (
        "\n".join(FORMATS) + "\n"
        if args.formats_only
        else fixture_config(
            tokens=args.tokens,
            outputs=args.outputs,
            groups=args.groups,
            overrides=overrides,
        )
    )
    args.destination.write_text(text)
