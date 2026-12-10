#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Complete production matrix/QKV routes and their pre-promotion controls."""

import json
import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(sys.argv[1]).parent))
sys.path.insert(0, str(Path(sys.argv[2]).parent))
import canonical_fixtures as h
import codec_tile_fixtures as codecs
import preparation_subjects_fixtures as checks


def emit(case):
    rows, width = case["rows"], case["input_width"]
    assert rows % 64 == 0
    inputs = [h.input_row(r, width) for r in range(rows)]
    common = {
        "count": struct.pack("<iii", rows, 73, -91),
        "input": b"".join(struct.pack("<f", x) for row in inputs for x in row),
    }
    buffers = [("count", "i32", 3, -7), ("input", "f32", rows * width, -777.0)]
    expected = {}
    operands = case["operands"]
    for role, operand in operands.items():
        n, tag = operand["output_width"], operand["tag"]
        # Repeated authored patterns keep oracle construction bounded; wire rows
        # are independent of production decoders and contain all codec fields.
        wire, logical = codecs.weights(tag, width, 16)
        rounded = [[h.f16(v) for v in row] for row in logical]
        common[role + "_weight"] = bytes(wire) * (n // 16)
        product = []
        for row in inputs:
            pattern = [
                h.f32(math.fsum(x * w for x, w in zip(row, channel)))
                for channel in rounded
            ]
            product.extend(pattern * (n // 16))
        expected[role + "_output"] = b"".join(struct.pack("<f", x) for x in product)
        buffers.extend(
            [
                (role + "_weight", "i8", len(common[role + "_weight"]), -23),
                (role + "_output", "f32", rows * n, -991.0),
            ]
        )
    out = ""
    for arm, suffix in [("baseline", "_fallback"), ("candidate", "")]:
        command = f"  %C=index.constant {rows}:index\n  %K=index.constant {width}:index\n  %origin=index.constant 0:offset\n"
        for role, operand in operands.items():
            command += f'  %{role}N=index.constant {operand["output_width"]}:index\n  %{role}T=index.constant {operand["tag"]}:index\n  %{role}B=index.constant {len(common[role+"_weight"])}:index\n  %{role}W=buffer.view %{role}_weight[%origin]:buffer->view<[%{role}B]xi8>\n'
        if case["operation"] == "matrix":
            command += f"  template.apply<@llm.projection.matrix{suffix}>(%C,%K,%singleN,%singleT,%singleB,%count,%input,%singleW,%single_output):(index,index,index,index,index,buffer,buffer,view<[%singleB]xi8>,buffer)\n"
        else:
            command += f"  template.apply<@llm.projection.matrix_qkv{suffix}>(%C,%K,%queryN,%keyN,%queryT,%keyT,%valueT,%queryB,%keyB,%valueB,%count,%input,%queryW,%keyW,%valueW,%query_output,%key_output,%value_output):(index,index,index,index,index,index,index,index,index,index,buffer,buffer,view<[%queryB]xi8>,view<[%keyB]xi8>,view<[%valueB]xi8>,buffer,buffer,buffer)\n"
        out += checks.scenario(
            case["id"] + "_" + arm,
            buffers,
            common,
            expected,
            command,
            benchmark=True,
            approximate=tuple(expected),
            tolerances={key: (0.0001, 0.0005) for key in expected},
        )
    out += f"check.benchmark<@{case['id']}_baseline> @bench_{case['id']}_baseline_control\n"
    return out


if __name__ == "__main__":
    cases = json.loads(Path(sys.argv[3]).read_text())["cases"]
    out = h.fixture_config(tokens=max(case["rows"] for case in cases))
    for suffix in ("", "_fallback"):
        out += f"template.decl @llm.projection.matrix{suffix}(%C:index,%K:index,%N:index,%tag:index,%B:index,%count:buffer,%input:buffer,%weight:view<[%B]xi8>,%output:buffer)\n"
        out += f"template.decl @llm.projection.matrix_qkv{suffix}(%C:index,%K:index,%Q:index,%KV:index,%qt:index,%kt:index,%vt:index,%QB:index,%KB:index,%VB:index,%count:buffer,%input:buffer,%qw:view<[%QB]xi8>,%kw:view<[%KB]xi8>,%vw:view<[%VB]xi8>,%q:buffer,%k:buffer,%v:buffer)\n"
    Path(sys.argv[4]).write_text(
        (out + "".join(emit(case) for case in cases)).replace("->", " -> ")
    )
