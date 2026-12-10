#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Scaled/global H256 checks reuse the independently authored cache/oracle."""

import json
from pathlib import Path
import sys

from h256_fixtures import fixture


def emit(output):
    from canonical_fixtures import bank
    from preparation_subjects_fixtures import scenario

    text = [
        "kernel.decl @llm.attention.attend_padded_h256_scaled_tiled(%C:index,%heads:index) launch(%C:index,%heads:index,%KH:index,%capacity:index,%window:index,%scale:f32,%pool:index,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer,%strict_count:i1,%head_gate:i1,%gate_origin:offset,%gate:buffer)\n"
    ]
    launch = "%C:index,%heads:index,%KH:index,%capacity:index,%window:index,%scale:f32,%pool:index,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer,%strict_count:i1,%head_gate:i1,%gate_origin:offset,%gate:buffer"
    text.append(f"template.decl @llm.attention.attend_h256({launch})\n")
    text.append(
        f"kernel.decl @llm.attention.attend_h256_scaled_rows(%C:index,%heads:index) launch({launch})\n"
    )
    summaries = []
    cases = [
        (17, 17, 63, 0, 0.0625, True),
        (32, 17, 63, 37, 0.125, True),
        (64, 64, 576, 512, 0.0625, False),
        (17, 0, 63, 0, 0.0625, True),
        (17, -1, 63, 0, 0.0625, True),
        (17, 18, 63, 0, 0.0625, True),
        (17, 17, -1, 0, 0.0625, True),
        (17, 17, 2110, 0, 0.0625, True),
        (17, 17, 63, 512, 1.0, False),
    ]
    cases += [(17, 32, 47, 0, 0.0625, True)]
    cases += [
        (128, 16, 63, 7, 0.0625, True),
        (128, 1, 63, 0, 0.0625, True),
        (1, 1, 63, 0, 0.0625, True),
        (16, 16, 63, 7, 0.125, False),
    ]
    cases = [(*case, "mixed") for case in cases] + [
        (17, 17, 63, 0, 0.0625, True, "tail"),
        (17, 17, 63, 0, 0.125, True, "tail"),
        (17, 17, 63, 37, 0.0625, True, "cancel"),
        (31, 31, 63, 37, 0.125, True, "edge"),
    ]
    for number, (rows, count, base, window, scale, paged, kind) in enumerate(cases):
        for route in ("scaled", "scaled_selected", "scaled_raw"):
            if rows < 17 and route == "scaled":
                continue
            body, summary = fixture(
                scenario,
                bank,
                "secondary",
                rows,
                count,
                base,
                kind,
                paged,
                route=route,
                scale=scale,
                window_override=window,
                strict_count=not (rows == 17 and count == 32),
                head_gate=number % 2 == 0,
            )
            original = summary["name"]
            summary["name"] += f"_case{number}"
            text.append(body.replace(original, summary["name"]))
            summaries.append(summary)
    Path(output).write_text("".join(text))
    Path(output + ".bounds.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(sys.argv[1]).parent))
    emit(sys.argv[2])
