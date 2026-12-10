#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Complete indexed expert-region cases over the maintained independent oracle."""

import importlib.util
import json
import math
from pathlib import Path
import sys

helper, destination, profile, *capacity = sys.argv[1:]
spec = importlib.util.spec_from_file_location("indexed_expert_reference", helper)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
# Maintained family catalogs provide geometry and actual supported layer codecs.
profiles = {
    "qwen3moe": (2048, 768, 128, 8, (12, 12, 14)),
    "mellum": (2304, 896, 64, 8, (12, 13, 6)),
    "lfm2moe": (2048, 1536, 64, 4, (12, 12, 14)),
}
d, f, experts, top, tags = profiles[profile]
c = int(capacity[0]) if capacity else 17
assert c in (1, 17)


class IndexedRegion(h.Emit):
    def scenario(self, name, tensors, outputs, **kwargs):
        super().scenario(name, tensors, outputs, **kwargs)
        for active in sorted({1, c}):
            if name.endswith(f"_a{active}"):
                subject = f"bench_indexed_{profile}_c{c}_n{active}"
                self.add(f"check.benchmark<@{name}> @{subject}")
                self.add(f"check.benchmark<@{name}> @{subject}_control")


out = IndexedRegion(hidden=f, experts=experts, model_width=d, fanout=top)
h.emit_formats_composition(
    out, *tags, c=c, expert_width=f, experts=experts, selected=top != 8
)
Path(destination).write_text("".join(out.lines))
bytes_per_expert = sum(
    n * (k // h.BLOCKS[tag][0]) * h.BLOCKS[tag][1]
    for k, n, tag in ((d, f, tags[0]), (d, f, tags[1]), (f, d, tags[2]))
)
regimes = []
for active in sorted({1, c}):
    packets = (
        h.selected_ids(c, experts, top)
        if top != 8
        else [h.route(row, 1, experts)[2] for row in range(c)]
    )
    ids = sorted(
        {
            max(0, min(experts - 1, expert))
            for packet in packets[:active]
            for expert in packet
        }
    )
    touched = len(ids) * bytes_per_expert
    ring = math.ceil(67108864 / touched)
    regimes.append(
        dict(
            active=active,
            selected_ids=ids,
            touched_expert_bytes_per_binding=touched,
            streaming_ring_count=ring,
            actual_touched_expert_bytes=ring * touched,
            benchmark=f"bench_indexed_{profile}_c{c}_n{active}",
        )
    )
Path(destination + ".bounds.json").write_text(
    json.dumps(
        dict(
            profile=profile,
            C=c,
            D=d,
            F=f,
            X=experts,
            topK=top,
            codec_tags=list(tags),
            boundary=(
                "Complete indexed selected-expert region over supplied slot packets"
                if top != 8
                else "Complete direct routed expert region including F32 router/top8"
            )
            + ": split-Q8 input pack, indexed gate/up+SwiGLU, split-Q8 hidden pack, indexed down and ordered weighted combine; no family RMS/residual or whole model",
            input_recipe="Maintained deterministic sparse independent logical anchors; actual family geometry/codecs, synthetic activations",
            immutable_weight_bytes=experts * bytes_per_expert,
            regimes=regimes,
        ),
        indent=2,
    )
    + "\n"
)
