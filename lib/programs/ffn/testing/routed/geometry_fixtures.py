#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""G1 finite-profile cases using the maintained independent routed oracles.

Usage: geometry_fixtures.py HELPERS.py OUTPUT STAGE CAPACITY [TAGS...]
No source rewriting, observed GPU inputs or alternate math implementation.
"""

import importlib.util
import sys
from pathlib import Path


def main():
    helper, destination, stage, capacity, *tags = sys.argv[1:]
    spec = importlib.util.spec_from_file_location("routed_geometry_helpers", helper)
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    c = int(capacity)
    assert 1 <= c <= 512
    tags = [int(tag) for tag in tags]
    out = h.Emit(hidden=512, experts=256)
    if stage == "router":
        assert not tags
        h.CAPACITIES = (c,)
        h.emit_router(out, experts=256)
    elif stage == "pack":
        assert not tags
        h.CAPACITIES = (c,)
        h.emit_pack(out, hidden=512)
    elif stage == "pair":
        assert len(tags) == 2
        h.emit_formats_pair(out, *tags, c=c, expert_width=512, experts=256)
    elif stage == "id_bounds":
        assert len(tags) == 1
        h.emit_formats_down(out, *tags, c=c, hidden=512, experts=256, invalid_ids=True)
    elif stage == "down":
        assert len(tags) == 1
        h.emit_formats_down(out, *tags, c=c, hidden=512, experts=256)
    elif stage == "composition":
        assert len(tags) == 3
        h.emit_formats_composition(out, *tags, c=c, expert_width=512, experts=256)
    else:
        raise ValueError(stage)
    Path(destination).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
