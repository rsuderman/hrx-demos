#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Complete local tile alternatives over two retained model-shaped regions."""

import importlib.util
import json
import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(sys.argv[1]).parent))
import canonical_fixtures as h
import codec_tile_fixtures as codecs
import preparation_subjects_fixtures as checks

spec = importlib.util.spec_from_file_location("q6_region", sys.argv[3])
q6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q6)
q6_case = json.loads(Path(sys.argv[3]).with_name("cases.json").read_text())["cases"][0]
assert (q6_case["rows"], q6_case["input_width"], q6_case["output_width"]) == (
    128,
    8192,
    3072,
)

HEADER = """
template.decl @llm.projection.matrix(%C:index,%K:index,%N:index,%tag:index,%B:index,%count:buffer,%input:buffer,%weight:view<[%B]xi8>,%output:buffer)
template.decl @llm.ffn.down_rows(%profile:index,%phase:index,%C:index,%K:index,%N:index,%tag:index,%B:index,%count:buffer,%input:buffer,%weight:view<[%B]xi8>,%output:buffer)
template.decl @llm.projection.gated_dense(%A:index,%C:index,%K:index,%N:index,%gt:index,%ut:index,%GB:index,%UB:index,%count:buffer,%input:buffer,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%output:buffer)
kernel.decl @llm.projection.prepare_scaled_f16(%C:index,%P:index,%K:index) launch(%C:index,%P:index,%K:index,%origin:offset,%count:buffer,%input:buffer,%scales:buffer,%output:buffer)
kernel.decl @llm.platform.regular_projection.codec14(%P:index,%N:index) launch(%C:index,%P:index,%K:index,%N:index,%count:buffer,%input:buffer,%scales:buffer,%weight:buffer,%output:buffer)
kernel.decl @llm.platform.paired_projection(%gt:index,%ut:index,%C:index,%P:index,%K:index,%N:index) launch(%gt:index,%ut:index,%C:index,%P:index,%K:index,%N:index,%count:buffer,%input:buffer,%scales:buffer,%gate:buffer,%up:buffer,%output:buffer)
kernel.decl @llm.platform.regular_matmul(%tag:index,%M:index,%TN:index,%C:index,%P:index,%K:index,%N:index,%depth:index,%factor:index,%A:index) launch(%tag:index,%M:index,%TN:index,%C:index,%P:index,%K:index,%N:index,%depth:index,%factor:index,%A:index,%count:buffer,%input:buffer,%scales:buffer,%weight:buffer,%output:buffer)
kernel.decl @llm.platform.paired_projection_tile(%gt:index,%ut:index,%M:index,%TN:index,%C:index,%P:index,%K:index,%N:index) launch(%gt:index,%ut:index,%M:index,%TN:index,%C:index,%P:index,%K:index,%N:index,%count:buffer,%input:buffer,%scales:buffer,%gate:buffer,%up:buffer,%output:buffer)
"""


def emit(profile, rows, active=None):
    paired = profile == "qwen3_gate_up"
    width, columns, tag = (1024, 3072, 12) if paired else (8192, 3072, 14)
    partial = active is not None
    if partial:
        assert (profile, rows, active) in (
            ("llama_q6_down", 256, 129),
            ("qwen3_gate_up", 128, 65),
        )
    else:
        active = rows
    patterns = 32
    # Preserve the retained Llama Q6 region's independently packed wire recipe.
    wire, logical = (
        codecs.weights(tag, width, patterns) if paired else q6.weights(width, patterns)
    )
    rounded = [[h.f16(v) for v in channel] for channel in logical]
    # Different up rows make swapped products observable without another codec.
    up_logical = rounded[1:] + rounded[:1]
    row_bytes = len(wire) // patterns
    up_wire = wire[row_bytes:] + wire[:row_bytes]
    wire = bytes(wire) * (columns // patterns)
    up_wire = bytes(up_wire) * (columns // patterns)
    inputs = [h.input_row(r, width) for r in range(rows)]
    assert all(h.f16(v) == v for row in inputs for v in row)
    # input_row repeats after51 rows; compute each logical anchor once.
    anchors = []
    for row in inputs[:51]:
        values = []
        for col, channel in enumerate(rounded):
            gate = h.f32(math.fsum(x * w for x, w in zip(row, channel)))
            if paired:
                up = h.f32(math.fsum(x * w for x, w in zip(row, up_logical[col])))
                gate = h.f32(gate / (1.0 + math.exp(-gate)))
                gate = h.f32(gate * up)
            values.append(gate)
        anchors.append(values * (columns // patterns))
    golden = [v for r in range(rows) for v in anchors[r % 51]]
    expected_product = golden[: active * columns] + [0.0] * ((rows - active) * columns)
    if partial:
        inputs[active:] = [[12345.0] * width for _ in range(rows - active)]
    common = {
        "count": struct.pack("<iii", active, 73, -91),
        "input": b"".join(struct.pack("<f", v) for row in inputs for v in row),
        "weight": wire,
    }
    buffers = [
        ("count", "i32", 3, -7),
        ("input", "f32", rows * width, -777.0),
        ("weight", "i8", len(wire), -23),
        ("product", "f32", rows * columns, -991.0),
    ]
    if paired:
        common["up"] = up_wire
        buffers.append(("up", "i8", len(up_wire), -23))
    out = ""
    alternatives = [
        ("baseline", 0, 0, 0, 0),
        ("m128", 128, 64 if paired else 128, 1, 4),
    ]
    if rows == 256:
        alternatives.append(
            ("m256", 256, 64 if paired else 128, 1 if paired else 2, 4 if paired else 1)
        )
    if partial:
        alternatives = [("old64", 64, 64, 1, 4), ("selected", 0, 0, 0, 0)]
    for arm, m, tn, depth, factor in alternatives:
        command = "".join(
            f"  %{key}=index.constant {value}:index\n"
            for key, value in [
                ("C", rows),
                ("K", width),
                ("N", columns),
                ("tag", tag),
                ("B", len(wire)),
                ("zero", 0),
                ("scaled", 1),
                ("M", m),
                ("TN", tn),
                ("depth", depth),
                ("factor", factor),
            ]
        )
        command += "  %origin=index.constant 0:offset\n"
        if not m:
            command += "  %w=buffer.view %weight[%origin]:buffer -> view<[%B]xi8>\n"
            if paired:
                command += "  %u=buffer.view %up[%origin]:buffer -> view<[%B]xi8>\n  template.apply<@llm.projection.gated_dense>(%scaled,%C,%K,%N,%tag,%tag,%B,%B,%count,%input,%w,%u,%product):(index,index,index,index,index,index,index,index,buffer,buffer,view<[%B]xi8>,view<[%B]xi8>,buffer)\n"
            elif rows == 128:
                # Preserve the actually adopted Llama down_rows regression cut.
                command += "  template.apply<@llm.ffn.down_rows>(%zero,%zero,%C,%K,%N,%tag,%B,%count,%input,%w,%product):(index,index,index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)\n"
            else:
                # Other capacities exercise the public P1 matrix provider;
                # architecture down_rows adoption belongs to its caller owner.
                command += "  template.apply<@llm.projection.matrix>(%C,%K,%N,%tag,%B,%count,%input,%w,%product):(index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)\n"
        else:
            command += f"  %hb=index.constant {rows*width*2}:offset\n  %sb=index.constant {rows*8}:offset\n  %half=buffer.alloca<global> align(256) %hb:buffer\n  %scales=buffer.alloca<global> align(256) %sb:buffer\n  kernel.launch @llm.projection.prepare_scaled_f16[%C,%C,%K](%C,%C,%K,%origin,%count,%input,%scales,%half):[index,index,index](index,index,index,offset,buffer,buffer,buffer,buffer)\n"
            if arm == "old64":
                command += "  %w=buffer.view %weight[%origin]:buffer -> view<[%B]xi8>\n"
                if paired:
                    command += "  %u=buffer.view %up[%origin]:buffer -> view<[%B]xi8>\n  kernel.launch @llm.platform.paired_projection[%tag,%tag,%C,%C,%K,%N](%tag,%tag,%C,%C,%K,%N,%count,%half,%scales,%w,%u,%product):[index,index,index,index,index,index](index,index,index,index,index,index,buffer,buffer,buffer,view<[%B]xi8>,view<[%B]xi8>,buffer)\n"
                else:
                    command += "  kernel.launch @llm.platform.regular_projection.codec14[%C,%N](%C,%C,%K,%N,%count,%half,%scales,%w,%product):[index,index](index,index,index,index,buffer,buffer,buffer,view<[%B]xi8>,buffer)\n"
            elif paired:
                command += "  kernel.launch @llm.platform.paired_projection_tile[%tag,%tag,%M,%TN,%C,%C,%K,%N](%tag,%tag,%M,%TN,%C,%C,%K,%N,%count,%half,%scales,%weight,%up,%product):[index,index,index,index,index,index,index,index](index,index,index,index,index,index,index,index,buffer,buffer,buffer,buffer,buffer,buffer)\n"
            else:
                command += "  kernel.launch @llm.platform.regular_matmul[%tag,%M,%TN,%C,%C,%K,%N,%depth,%factor,%zero](%tag,%M,%TN,%C,%C,%K,%N,%depth,%factor,%zero,%count,%half,%scales,%weight,%product):[index,index,index,index,index,index,index,index,index,index](index,index,index,index,index,index,index,index,index,index,buffer,buffer,buffer,buffer,buffer)\n"
        prefix = (
            f"local_edges_{profile}_r{rows}_a{active}"
            if partial
            else f"local_tiles_{profile}_r{rows}"
        )
        name = f"{prefix}_{arm}"
        out += checks.scenario(
            name,
            buffers,
            common,
            {"product": b"".join(struct.pack("<f", v) for v in expected_product)},
            command,
            benchmark=True,
            approximate=("product",),
            inactive=(rows - active) * columns,
            inactive_numeric_zero=True,
            tolerances={
                "product": (
                    (0.0001, 0.0005) if paired else (q6_case["atol"], q6_case["rtol"])
                )
            },
        )
        # Selected public routes retain logical-count rejection and inactive
        # output state. These are correctness cases, not timed partial workloads.
        if not partial and arm == "baseline" and rows == (128 if paired else 256):
            for count in (0, 1, rows - 1, -1, rows + 1):
                count_active = count if 0 <= count <= rows else 0
                inactive_value = 0.0 if 0 <= count <= rows else -991.0
                expected = golden[: count_active * columns] + [inactive_value] * (
                    (rows - count_active) * columns
                )
                inputs_for_count = dict(common)
                inputs_for_count["count"] = struct.pack("<iii", count, 73, -91)
                inputs_for_count["input"] = common["input"][
                    : count_active * width * 4
                ] + (struct.pack("<f", 12345.0) * ((rows - count_active) * width))
                suffix = "negative" if count < 0 else str(count)
                out += checks.scenario(
                    name + "_count_" + suffix,
                    buffers,
                    inputs_for_count,
                    {"product": b"".join(struct.pack("<f", v) for v in expected)},
                    command,
                    approximate=("product",),
                    inactive=(rows - count_active) * columns,
                    inactive_numeric_zero=(0 <= count <= rows),
                    tolerances={
                        "product": (
                            (0.0001, 0.0005)
                            if paired
                            else (q6_case["atol"], q6_case["rtol"])
                        )
                    },
                )
    name = (
        f"local_edges_{profile}_r{rows}_a{active}_old64"
        if partial
        else f"local_tiles_{profile}_r{rows}_baseline"
    )
    out += f"check.benchmark<@{name}> @bench_{name}_control\n"
    return out


if __name__ == "__main__":
    profile, rows = sys.argv[-3], int(sys.argv[-2])
    Path(sys.argv[-1]).write_text(
        h.fixture_config(tokens=rows)
        + HEADER
        + emit(
            profile,
            rows,
            next(
                (
                    int(arg.split("=", 1)[1])
                    for arg in sys.argv
                    if arg.startswith("--active=")
                ),
                None,
            ),
        )
    )
