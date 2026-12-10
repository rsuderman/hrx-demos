#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Authored selected-expert subjects using the maintained independent fixtures.

Setup and scalar oracles are outside replay. The complete subject calls the
public operation, including both split-Q8 packs, scratch and ordered slot mix.
These sparse anchors are labeled separately from representative dense subjects.
"""

import importlib.util
from pathlib import Path
import sys


def main():
    helper, destination, stage, capacity = sys.argv[1:]
    spec = importlib.util.spec_from_file_location("expert_subject_helpers", helper)
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    c = int(capacity)
    assert c in (1, 17)

    class Subjects(h.Emit):
        def scenario(self, name, tensors, outputs, **kwargs):
            super().scenario(name, tensors, outputs, **kwargs)
            if name.endswith(f"_a{c}"):
                self.add(f"check.benchmark<@{name}> @bench_sparse_{stage}_c{c}")

    out = Subjects()
    if stage == "selected":
        h.emit_formats_composition(out, 12, 12, 8, c=c, selected=True)
    elif stage == "down":
        h.emit_formats_down(out, 8, c=c)
    elif stage == "router":
        h.CAPACITIES = (c,)
        h.emit_router(out, subject=True)
        if c == 17:
            for experts, fanout in ((64, 4), (128, 6)):
                out.experts, out.fanout = experts, fanout
                h.emit_router(out, experts, subject=True)
    else:
        raise ValueError(stage)
    Path(destination).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
