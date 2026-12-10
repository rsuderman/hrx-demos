#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent prepared group64 anchors, exact wire strides and poisoned holes."""

import importlib.util
import math
from pathlib import Path
import struct
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def half(value):
    try:
        return struct.unpack("<e", struct.pack("<e", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def f32(value):
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def epilogue(h, kind, gate, up, gate_bias, up_bias):
    if kind == "mxfp4_down":
        return f32(gate + gate_bias)
    if kind == "mxfp4_gate_up":
        g = min(f32(gate + gate_bias), 7.0)
        u = max(-7.0, min(f32(up + up_bias), 7.0))
        z = f32(f32(1.702) * g)
        exponential = math.exp(-abs(z))
        logistic = f32(
            1 / (1 + exponential) if z >= 0 else exponential / (1 + exponential)
        )
        return f32(f32(g * logistic) * f32(u + 1))
    if kind == "q4_geglu":
        square = f32(gate * gate)
        cube = f32(square * gate)
        polynomial = h.fmadd(cube, f32(0.044715), gate)
        exponent = f32(polynomial * f32(-1.5957691216057308))
        exponential = math.inf if exponent > 89 else f32(math.exp(exponent))
        return f32(f32(gate / f32(exponential + 1)) * up)
    return gate


def half_codec(prep, reference):
    wire, expected = bytearray([99] * 19), bytearray()
    for exponent in range(256):
        wire.append(exponent)
        wire.extend(j | ((15 - j) << 4) for j in range(16))
        for code in list(range(16)) + list(reversed(range(16))):
            bits = reference.decode_bits(exponent, code)
            value = struct.unpack("<f", struct.pack("<I", bits))[0]
            expected.extend(struct.pack("<e", half(value)))
    wire.extend([99] * 13)
    header = """template.decl @llm.experts.grouped_half.values16(%tag:index,%weight:buffer,%origin:offset,%column:index) -> (vector<16xf16>)
kernel.def @grouped_half.codec() {
  %count=index.constant 256:index
  %one=index.constant 1:index
  kernel.launch.config workgroups(%count,%one,%one) workgroup_size(%one,%one,%one):index
} launch(%wire:buffer,%bits:buffer) {
  %id=kernel.workgroup.id<x>:index
  %block=index.assume %id [range(%id,0,255)]:index
  %stride=index.constant 17:offset
  %start=index.constant 19:offset
  %rel=index.scale %block,%stride:index,offset -> offset
  %at=index.add %start,%rel:offset
  %tag=index.constant 39:index
  %zero=index.constant 0:index
  %sixteen=index.constant 16:index
  %a=template.apply<@llm.experts.grouped_half.values16>(%tag,%wire,%at,%zero):(index,buffer,offset,index) -> (vector<16xf16>)
  %b=template.apply<@llm.experts.grouped_half.values16>(%tag,%wire,%at,%sixteen):(index,buffer,offset,index) -> (vector<16xf16>)
  %v=vector.concat<0> %a,%b:vector<16xf16>,vector<16xf16> -> vector<32xf16>
  %raw=vector.bitcast %v:vector<32xf16> to vector<16xi32>
  %o=index.constant 0:offset
  %out=buffer.view %bits[%o]:buffer -> view<256x16xi32>
  vector.store %raw,%out[%block,%zero]:vector<16xi32>,view<256x16xi32>
  kernel.return
}
"""
    return header + prep.scenario(
        "grouped_half_codec",
        [("wire", "i8", len(wire), 99), ("bits", "i32", 4096, -991)],
        {"wire": bytes(wire)},
        {"bits": bytes(expected)},
        "  kernel.launch @grouped_half.codec[](%wire,%bits):[](buffer,buffer)\n",
    )


def generate(paths, destination):
    h = load(paths["fixtures.py"], "grouped_helpers")
    raw = load(paths["real_weight_fixtures.py"], "grouped_raw")
    baseline = load(paths["baseline_fixtures.py"], "grouped_baseline")
    sys.path.insert(0, str(Path(paths["preparation_subjects_fixtures.py"]).parent))
    prep = load(paths["preparation_subjects_fixtures.py"], "grouped_prep")
    # Check the independent policy distinction before emitting any subject.
    narrowed = half(1.0004) - half(1.0)
    original = f32(1.0004) - f32(1.0)
    assert narrowed == 0 and abs(original * 1440) > 0.5
    codec = load(paths["mxfp4_fixtures.py"], "grouped_mx_codec")
    text = [baseline.rows_kernel(), half_codec(prep, codec)]
    for name, width, columns, experts, fanout, paired, biased in (
        ("mxfp4_gate_up", 2880, 2880, 32, 4, True, True),
        ("mxfp4_down", 2880, 2880, 32, 4, False, True),
        ("q4_geglu", 2816, 704, 128, 8, True, False),
        ("q8_down", 704, 2816, 128, 8, False, False),
        ("q5_down", 704, 2816, 128, 8, False, False),
    ):
        for groups in (64, 128, 256):
            case = f"grouped_half_{name}_g{groups}"
            tokens, count = 2, groups // 64
            weight_bytes = 141004800 if biased else 285474816 if paired else 269615104
            row_bytes = (
                width
                // (32 if biased or not paired else 256)
                * (17 if biased else 34 if not paired else 144)
            )
            expert_stride = row_bytes * columns * (2 if name == "q4_geglu" else 1)
            if name == "q5_down":
                weight_bytes = 174456832
                row_bytes = width // 32 * 22
                expert_stride = row_bytes * columns
            source_rows = tokens if paired else groups
            maps = [-1] * groups
            # Two slots for each token; rows do not gather a down source again.
            maps[0], maps[1] = 0, fanout + 1
            maps[2], maps[3] = -2, tokens * fanout
            if groups >= 128:
                maps[64], maps[65] = fanout - 1, 2 * fanout - 1
            tile_experts = [experts - 1] if groups == 64 else [0, experts - 1]
            if groups == 256:
                tile_experts += [-1, experts]
                maps[128] = maps[192] = 0
            overflow_holes = biased and groups == 256
            if overflow_holes:
                # Valid expert tile with no assignments: inf coefficients may
                # poison MMA, but publication must still select exact +zero.
                maps[64], maps[65] = -1, -1
            chosen = sorted(e for e in set(tile_experts) if 0 <= e < experts)
            emission = h.Emit()
            emission.lines = []
            logical = []
            setups = []
            roles = ("weight", "up") if paired and biased else ("weight",)
            for operand in range(2 if paired else 1):
                role = roles[operand] if biased else "weight"
                rows, values = {}, {}
                for expert in chosen:
                    for channel in range(4):
                        wire, anchor = baseline.wire_row(
                            h,
                            "mxfp4" if biased else "gemma4",
                            12 if paired else 6 if name == "q5_down" else 8,
                            expert,
                            channel,
                            width,
                            operand if paired else 2,
                        )
                        if overflow_holes and expert == experts - 1:
                            poisoned = bytearray(wire)
                            poisoned[::17] = bytes([250]) * (len(wire) // 17)
                            wire = bytes(poisoned)
                        rows[expert, channel] = wire
                        # Finite dyadic anchors have exact half coefficients.
                        # Q4 fixture coefficients are dyadic and fit its original
                        # half-metadata/FMA order; typed host values match exactly.
                        values[expert, channel] = [half(v) for v in anchor]
                symbol = case + ".load_" + str(operand)
                setup = baseline.rows_initializer(
                    emission,
                    symbol,
                    rows,
                    columns,
                    expert_stride,
                    row_bytes * columns if name == "q4_geglu" and operand else 0,
                    destination=role,
                    extent=weight_bytes,
                )
                setups.append(setup)
                logical.append(values)
            raw_input = [math.nan] * (source_rows * width)
            factors = [math.nan] * (source_rows * 2)
            live_sources = (
                range(tokens)
                if paired
                else (
                    row
                    for row in range(groups)
                    if 0 <= tile_experts[row // 64] < experts
                    and 0 <= maps[row] < tokens * fanout
                )
            )
            for row in live_sources:
                inverse = (0.5, 2.0, 1.0)[row % 3]
                factors[2 * row : 2 * row + 2] = [1 / inverse, inverse]
                raw_input[row * width : (row + 1) * width] = [
                    half(((i * 7 + row * 3) % 23 - 11) / 32) for i in range(width)
                ]
            biases = []
            for operand in range(2 if paired else 1):
                biases.append(
                    [
                        f32(
                            ((-7.0, 7.0, -0.125, 0.25)[(c + operand) % 4])
                            + (e % 3) / 16
                        )
                        for e in range(experts)
                        for c in range(columns)
                    ]
                )
            golden = [0.0] * (groups * columns)
            for row in range(groups):
                expert, assignment = tile_experts[row // 64], maps[row]
                if not (0 <= expert < experts and 0 <= assignment < tokens * fanout):
                    continue
                source = assignment // fanout if paired else row
                activation = raw_input[source * width : (source + 1) * width]
                inverse = factors[source * 2 + 1]
                values = []
                for channel in range(4):
                    gate = f32(
                        f32(
                            math.fsum(
                                a * b
                                for a, b in zip(activation, logical[0][expert, channel])
                            )
                        )
                        * inverse
                    )
                    up = (
                        f32(
                            f32(
                                math.fsum(
                                    a * b
                                    for a, b in zip(
                                        activation, logical[1][expert, channel]
                                    )
                                )
                            )
                            * inverse
                        )
                        if paired
                        else 0
                    )
                    bg = biases[0][expert * columns + channel] if biased else 0
                    bu = (
                        biases[1][expert * columns + channel]
                        if paired and biased
                        else 0
                    )
                    values.append(epilogue(h, name, gate, up, bg, bu))
                golden[row * columns : (row + 1) * columns] = [
                    values[c % 4] for c in range(columns)
                ]
            buffers = [
                ("tiles", "i32", count, -99),
                ("map", "i32", groups, -99),
                ("input", "f16", source_rows * width, -777.0),
                ("factors", "f32", source_rows * 2, -777.0),
                ("weight", "i8", weight_bytes, 99),
            ]
            inputs = {
                "tiles": prep.bytes_of(tile_experts, "i"),
                "map": prep.bytes_of(maps, "i"),
                "input": prep.bytes_of(raw_input, "e"),
                "factors": prep.bytes_of(factors, "f"),
            }
            if paired and biased:
                buffers.append(("up", "i8", weight_bytes, 99))
            if biased:
                buffers.append(("bias", "f32", experts * columns, -777.0))
                inputs["bias"] = prep.bytes_of(biases[0], "f")
            if paired and biased:
                buffers.append(("up_bias", "f32", experts * columns, -777.0))
                inputs["up_bias"] = prep.bytes_of(biases[1], "f")
            buffers.append(("product", "f32", groups * columns, -991.0))
            source_extent = "%M" if paired else "%G"
            decl = [
                ("tiles", "[%Q]xi32"),
                ("map", "[%G]xi32"),
                ("input", f"[{source_extent}]x{width}xf16"),
                ("factors", f"[{source_extent}]x2xf32"),
                ("weight", f"{weight_bytes}xi8"),
            ]
            if paired and biased:
                decl.append(("up", f"{weight_bytes}xi8"))
            if biased:
                decl.append(("bias", f"{experts}x{columns}xf32"))
            if paired and biased:
                decl.append(("up_bias", f"{experts}x{columns}xf32"))
            decl.append(("product", f"[%G]x{columns}xf32"))
            concrete = dict(decl)
            for role, shape in decl:
                concrete[role] = (
                    shape.replace("[%G]", str(groups))
                    .replace("[%Q]", str(count))
                    .replace("[%M]", str(tokens))
                )
            if groups == 64:
                text.append(
                    f"template.decl @llm.ffn.grouped_half.{name}(%G:index,%M:index,%Q:index,"
                    + ",".join(f"%{r}:view<{s}>" for r, s in decl)
                    + ")\n"
                )
            command = f"  %G=index.constant {groups}:index\n  %M=index.constant {tokens}:index\n  %Q=index.constant {count}:index\n  %origin=index.constant 0:offset\n"
            for role, _ in decl:
                command += f"  %{role}_view=buffer.view %{role}[%origin]:buffer -> view<{concrete[role]}>\n"
            command += (
                f"  template.apply<@llm.ffn.grouped_half.{name}>(%G,%M,%Q,"
                + ",".join("%" + r + "_view" for r, _ in decl)
                + "):(index,index,index,"
                + ",".join("view<" + concrete[r] + ">" for r, _ in decl)
                + ")\n"
            )
            for setup in setups:
                buffers += setup.buffers
                inputs.update(setup.inputs)
            command = "".join(setup.command for setup in setups) + command
            scenario = prep.scenario(
                case,
                buffers,
                inputs,
                {"product": prep.bytes_of(golden, "f")},
                command,
                benchmark=True,
                approximate=("product",),
                expected_initializers="".join(setup.expected for setup in setups),
            )
            # Exact positive-zero hole spans supplement approximate math, reusing
            # the scenario's existing retained-tail checks for final tile holes.
            live = [
                row
                for row in range(groups)
                if 0 <= tile_experts[row // 64] < experts
                and 0 <= maps[row] < tokens * fanout
            ]
            tail = (groups - max(live) - 1) * columns
            if tail:
                scenario = prep.scenario(
                    case,
                    buffers,
                    inputs,
                    {"product": prep.bytes_of(golden, "f")},
                    command,
                    benchmark=True,
                    approximate=("product",),
                    inactive=tail,
                    expected_initializers="".join(setup.expected for setup in setups),
                )
            if groups >= 128:
                view = f"    %inner_holes = check.tensor.view %product offset({2 * columns * 4}) : tensor<{groups * columns}xf32> -> tensor<{62 * columns}xf32>\n"
                scenario = scenario.replace(
                    "    check.compare<", view + "    check.compare<", 1
                )
                anchor = f"      check.expect.bitwise actual(%inner_holes) expected(%inner_holes) : tensor<{62 * columns}xf32>\n"
                lines = scenario.splitlines(keepends=True)
                index = next(
                    i
                    for i, line in enumerate(lines)
                    if "check.expect.approximate actual(%product)" in line
                )
                lines.insert(index + 1, anchor)
                scenario = "".join(lines)
            text.extend(emission.lines)
            text.append(scenario)
    Path(destination).write_text("\n".join(text))


if __name__ == "__main__":
    generate({Path(p).name: p for p in sys.argv[1:-1]}, sys.argv[-1])
