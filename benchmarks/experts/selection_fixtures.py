#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Current indexed fallback versus the actual common selected expert region."""

from pathlib import Path
import json
import sys

paths = {Path(p).name: p for p in sys.argv[1:-6]}
destination, family, capacity, active, minimum, distribution = sys.argv[-6:]
c, live, threshold = map(int, (capacity, active, minimum))
sys.path.insert(0, str(Path(paths["grouped_generic_fixtures.py"]).parent))
import grouped_generic_fixtures as generic

h = generic.load(paths["fixtures.py"], "selected_bench_math")
baseline = generic.load(paths["baseline_fixtures.py"], "selected_bench_baseline")
sys.path.insert(0, str(Path(paths["preparation_subjects_fixtures.py"]).parent))
prep = generic.load(paths["preparation_subjects_fixtures.py"], "selected_bench_prep")
d, f, x, t, tags = {
    "qwen3moe": (2048, 768, 128, 8, (12, 12, 14)),
    "lfm2moe": (2048, 1536, 64, 4, (12, 12, 14)),
    "mellum": (2304, 896, 64, 8, (12, 13, 6)),
    "qwen35moe": (2048, 512, 256, 8, (12, 12, 12)),
    "qwen35moe_large": (3072, 1024, 256, 8, (12, 12, 12)),
    "flint": (2048, 512, 256, 6, (12, 12, 12)),
    "flint_bf16": (2048, 512, 256, 6, (8, 8, 8)),
}[family]
label = f"experts_selected_{family}_c{c}_n{live}_m{threshold}_{distribution}"
chunks = []
for arm in ("raw", "selected"):
    chosen_minimum = threshold if arm == "selected" else 0
    grouped = chosen_minimum > 0 and c >= chosen_minimum and chosen_minimum <= live <= c
    chunks.append(
        generic.emit_case(
            h,
            baseline,
            prep,
            c,
            d,
            f,
            x,
            t,
            tags,
            live,
            distribution,
            case_name=label + "_" + arm,
            quantized=not grouped,
            combine=True,
            benchmark=True,
            selection_minimum=chosen_minimum,
            allow_half_scale_zero=True,
            setup_batch_rows=64,
        )
    )
seen, lines = set(), []
for line in "\n".join(chunks).splitlines(keepends=True):
    if line.startswith(("kernel.decl ", "template.decl ")):
        if line in seen:
            continue
        seen.add(line)
    lines.append(line)
Path(destination).write_text("".join(lines))
ids = [((a * 13 + a // t * 7) % x) for a in range(c * t)]
if distribution == "concentrated":
    choices = (0, x // 2, x - 2, x - 1)
    ids = [choices[a % 4] for a in range(c * t)]
selected = sorted(set(ids[: live * t]))
per_expert = sum(
    n * (k // generic.CODECS[tag][0]) * generic.CODECS[tag][1]
    for k, n, tag in ((d, f, tags[0]), (d, f, tags[1]), (f, d, tags[2]))
)
Path(destination + ".bounds.json").write_text(
    json.dumps(
        {
            "family": family,
            "compatible_consumers": (
                ["qwen35moe", "laguna"] if family == "qwen35moe" else [family]
            ),
            "C": c,
            "active": live,
            "minimum": threshold,
            "D": d,
            "F": f,
            "X": x,
            "T": t,
            "tags": tags,
            "boundary": "Complete shared selected-expert producer plus exactly one weighted combine; supplied IDs/weights; routers/RMS/shared/residual outside both arms",
            "selected_experts": selected,
            "touched_expert_bytes_per_binding": len(selected) * per_expert,
            "immutable_weight_bytes": x * per_expert,
            "input_recipe": "Maintained M1 independent deterministic codec/F16/split-Q8 oracle and synthetic operands",
            "subjects": {a: "bench_" + label + "_" + a for a in ("raw", "selected")},
        },
        indent=2,
    )
    + "\n"
)
