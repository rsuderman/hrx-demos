#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Forced public pair candidates that must reject before target execution."""

import importlib.util
from pathlib import Path
import re
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    pair_path, matrix_path, routed_path, raw_path, config_path, destination = sys.argv[
        1:
    ]
    sys.path.insert(0, str(Path(config_path).parent))
    pair = load(pair_path, "pair_fixtures")
    m = load(matrix_path, "pair_matrix_anchors")
    h = load(routed_path, "pair_scenario_helpers")
    edits = [
        ("%C=index.constant 17:", "%C=index.constant 16:"),
        ("%C=index.constant 17:", "%C=index.constant 513:"),
        ("%K=index.constant 256:", "%K=index.constant 128:"),
        ("%K=index.constant 256:", "%K=index.constant 384:"),
        ("%N=index.constant 64:", "%N=index.constant 63:"),
        ("%N=index.constant 64:", "%N=index.constant 32832:"),
        ("%gt=index.constant 12:", "%gt=index.constant 8:"),
        ("%gt=index.constant 12:", "%gt=index.constant 14:"),
        ("%depth=index.constant 1:", "%depth=index.constant 0:"),
        ("%depth=index.constant 1:", "%depth=index.constant 2:"),
        ("%factor=index.constant 4:", "%factor=index.constant 0:"),
        ("%factor=index.constant 4:", "%factor=index.constant 5:"),
        ("9216", "9215"),
        ("13440", "13439"),
    ]
    result = []
    for i, (before, after) in enumerate(edits):
        out = h.Emit()
        # The reverse-order negative starts with Q4/Q4, so changing gate toQ6
        # produces the intentionally unoffered Q6/Q4 rather than legalQ6/Q6.
        up_tag = 12 if i == 7 else 14
        pair.emit_case(out, h, m, 12, up_tag, 17, 1, 256, 64, False)
        text = "".join(out.lines)
        name = re.search(r"command.def @([^ ]+)\.actual", text)[1]
        new = "reject_dense_pair_" + str(i)
        text = text.replace(name, new)
        start = text.index("command.def @" + new + ".actual")
        end = text.index("  command.return", start)
        body = text[start:end]
        assert before in body, (i, before)
        body = body.replace(before, after)
        text = text[:start] + body + text[end:]
        result.append(text)
    declarations = """template.decl @llm.projection.paired_matrix(%C:index,%K:index,%N:index,%gt:index,%ut:index,%gb:index,%ub:index,%depth:index,%factor:index,%count:buffer,%input:buffer,%gate:view<[%gb]xi8>,%up:view<[%ub]xi8>,%output:buffer)\n"""
    Path(destination).write_text(declarations + "".join(result))


if __name__ == "__main__":
    main()
