#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Complete scaled H256 evaluators with actual model-geometry provenance."""

import json
from pathlib import Path
import sys


def emit(output, profile, rows, base):
    from canonical_fixtures import bank
    from h256_fixtures import fixture
    from preparation_subjects_fixtures import scenario

    geometries = {
        "gemma3_1b": (4, 1, 256, 512),
        "gemma3_12b": (16, 8, 2048, 1024),
        "spark2_5": (16, 4, 1024, 512),
        "gemma3_1b_global": (4, 1, 256, 0),
        "spark2_5_global": (16, 4, 1024, 0),
    }
    geometry = geometries[profile]
    launch = "%C:index,%heads:index,%KH:index,%capacity:index,%window:index,%scale:f32,%pool:index,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer,%strict_count:i1,%head_gate:i1,%gate_origin:offset,%gate:buffer"
    text = [f"template.decl @llm.attention.attend_h256({launch})\n"]
    text.append(
        f"kernel.decl @llm.attention.attend_h256_scaled_rows(%C:index,%heads:index) launch({launch})\n"
    )
    summaries = []
    for route in ("scaled_raw", "scaled_selected"):
        body, summary = fixture(
            scenario,
            bank,
            profile,
            rows,
            rows,
            base,
            "mixed",
            True,
            route=route,
            scale=0.0625,
            strict_count=profile.startswith("spark2_5"),
            head_gate=profile.startswith("spark2_5"),
            geometry=geometry,
            capacity_override=(
                max(128, (base + rows + 63) // 64 * 64) if base == 63 else None
            ),
        )
        name = summary["name"]
        text.append(body)
        benchmark = f"bench_h256_{profile}_c{rows}_b{base}_{route}"
        text.append(f"check.benchmark<@{name}> @{benchmark}\n")
        text.append(f"check.benchmark<@{name}> @{benchmark}_control\n")
        window = geometry[3]
        visible = min(base + rows, window + rows - 1) if window else base + rows
        touched = visible * geometry[1] * 256 * 4
        summary.update(
            query_heads=geometry[0],
            kv_heads=geometry[1],
            model_provenance=profile,
            metric="prepared attention plus optional head sigmoid and selected fallback dispatch",
            benchmark=benchmark,
            touched_kv_bytes=touched,
            streaming_ring_count=(67108864 + touched - 1) // touched,
        )
        summaries.append(summary)
    Path(output).write_text("".join(text))
    Path(output + ".bounds.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    sys.path[:0] = [str(Path(sys.argv[1]).parent), str(Path(sys.argv[2]).parent)]
    emit(sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]))
