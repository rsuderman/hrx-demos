#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent two-output codec/extent witnesses, including mixed fallback."""

import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(sys.argv[1]).parent))
sys.path.insert(0, str(Path(sys.argv[2]).parent))
import canonical_fixtures as h
import codec_tile_fixtures as codecs
import preparation_subjects_fixtures as checks

CASES = []
for tags, columns, capacity, counts in [
    ((13, 8), (64, 128), 17, (0, 1, 17, 18, -1)),
    ((13, 8), (64, 13), 17, (1, 17, 18, -1)),
    ((13, 0), (64, 13), 17, (1, 17, 18, -1)),
    ((0, 13), (13, 64), 17, (1, 17)),
    ((12, 8), (64, 128), 1, (0, 1)),
    ((12, 8), (64, 128), 16, (0, 7, 16)),
    ((0, 1), (13, 64), 1, (0, 1)),
]:
    CASES.extend((tags, columns, capacity, active, False) for active in counts)
CASES.extend(
    (tags, columns, 17, active, True)
    for tags, columns in [
        ((13, 8), (64, 128)),
        ((13, 8), (64, 13)),
        ((13, 0), (64, 13)),
    ]
    for active in (1, -1)
)


def encoded_inputs(capacity, width):
    originals, canonical, packets = [], [], bytearray()
    for row in range(capacity):
        values, codes = checks.q8_row(row, width)
        originals.append(values)
        quantized = []
        for start in range(0, width, 32):
            d = max(map(abs, values[start : start + 32])) / 127
            quantized.extend(q * h.f16(d) for q in codes[start : start + 32])
        canonical.append(quantized)
        packets.extend(checks.packet_bytes(values, codes, False))
    return originals, canonical, packets


def emit(serial, tags, columns, capacity, active, prepacked):
    width = 256
    safe = active if 0 <= active <= capacity else 0
    valid = 0 <= active <= capacity
    inputs, canonical, packet = encoded_inputs(capacity, width)
    common = {
        "count": struct.pack("<3i", active, 73, -91),
        "input": struct.pack(
            "<" + "f" * (capacity * width), *(x for row in inputs for x in row)
        ),
    }
    buffers = [("count", "i32", 3, -7), ("input", "f32", capacity * width, -777.0)]
    if prepacked:
        common["canonical"] = bytes(packet)
        buffers.append(("canonical", "i8", len(packet), 83))
    name = "matrix_pair.case" + str(serial)
    command = f"  %C=index.constant {capacity}:index\n  %K=index.constant {width}:index\n  %origin=index.constant 0:offset\n"
    expected, approximate, intervals = {}, [], []
    for role, tag, n in zip(("left", "right"), tags, columns):
        regular = capacity > 16 and n >= 64 and n % 64 == 0
        raw = tag in (0, 1, 30)
        physical = ((capacity + 63) // 64 * 64) if regular else capacity
        wire, logical = codecs.weights(tag, width, n)
        common[role + "_weight"] = bytes(wire)
        buffers.extend(
            [
                (role + "_weight", "i8", len(wire), -23),
                (role, "f32", physical * n, -991.0),
            ]
        )
        output = [-991.0] * (physical * n)
        # Canonical bulk fallback owns C, including inactive rows. The default
        # form defines them with a zeroed packet; prepacked retains caller data.
        for row in range(physical):
            if regular:
                if not valid:
                    continue
                if row >= safe:
                    output[row * n : (row + 1) * n] = [0.0] * n
                    continue
                values = [h.f16(x) for x in inputs[row]]
                weights = [[h.f16(x) for x in channel] for channel in logical]
            elif raw:
                if row >= safe:
                    output[row * n : (row + 1) * n] = [0.0] * n
                    continue
                values, weights = inputs[row], logical
            else:
                # Legacy F32-prefix uses unsigned row<count, bounded by C.
                # Negative/oversized controls copy all allocated logical rows.
                canonical_live = safe if valid else capacity
                if not prepacked and row >= canonical_live:
                    output[row * n : (row + 1) * n] = [0.0] * n
                    continue
                values, weights = canonical[row], logical
            output[row * n : (row + 1) * n] = [
                h.f32(math.fsum(x * w for x, w in zip(values, channel)))
                for channel in weights
            ]
        expected[role] = struct.pack("<" + "f" * len(output), *output)
        if valid or not regular:
            approximate.append(role)
        if (valid or raw) and safe < physical and (regular or raw or not prepacked):
            intervals.append(
                (
                    role,
                    physical * n,
                    safe * n,
                    (physical - safe) * n,
                    not regular and not raw,
                )
            )
        command += f"  %{role}N=index.constant {n}:index\n  %{role}T=index.constant {tag}:index\n  %{role}B=index.constant {len(wire)}:index\n  %{role}W=buffer.view %{role}_weight[%origin]:buffer->view<[%{role}B]xi8>\n"
    packet_arg = ",%canonical" if prepacked else ""
    packet_type = ",buffer" if prepacked else ""
    suffix = "_prepacked" if prepacked else ""
    command += f"  template.apply<@llm.projection.matrix_pair{suffix}>(%C,%K,%leftN,%rightN,%leftT,%rightT,%leftB,%rightB,%count,%input{packet_arg},%leftW,%rightW,%left,%right):(index,index,index,index,index,index,index,index,buffer,buffer{packet_type},view<[%leftB]xi8>,view<[%rightB]xi8>,buffer,buffer)\n"
    out = checks.scenario(
        name, buffers, common, expected, command, approximate=tuple(approximate)
    )
    views, assertions = "", ""
    for role, total, begin, count, numeric_zero in intervals:
        views += f"    %{role}_inactive = check.tensor.view %{role} offset({begin*4}) : tensor<{total}xf32> -> tensor<{count}xf32>\n"
        if numeric_zero:
            assertions += f"      check.expect.approximate actual(%{role}_inactive) expected(%{role}_inactive) atol(0.0) rtol(0.0) nan(same) : tensor<{count}xf32>,tensor<{count}xf32>\n"
        else:
            assertions += f"      check.expect.bitwise actual(%{role}_inactive) expected(%{role}_inactive) : tensor<{count}xf32>\n"
    out = out.replace(
        f"    check.compare<@{name}.actual", views + f"    check.compare<@{name}.actual"
    )
    out = out.replace(
        "    }\n  }\n  check.return", assertions + "    }\n  }\n  check.return"
    )
    return out


if __name__ == "__main__":
    header = h.fixture_config(tokens=512)
    for suffix, extra in [("", ""), ("_prepacked", ",%canonical:buffer")]:
        header += f"template.decl @llm.projection.matrix_pair{suffix}(%C:index,%K:index,%LN:index,%RN:index,%lt:index,%rt:index,%LB:index,%RB:index,%count:buffer,%input:buffer{extra},%lw:view<[%LB]xi8>,%rw:view<[%RB]xi8>,%left:buffer,%right:buffer)\n"
    Path(sys.argv[3]).write_text(
        (header + "".join(emit(i, *case) for i, case in enumerate(CASES))).replace(
            "->", " -> "
        )
    )
