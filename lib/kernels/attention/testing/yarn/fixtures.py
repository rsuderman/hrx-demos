#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent staged-F32 and double YaRN anchors, frozen before device work."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


@dataclass(frozen=True)
class Profile:
    name: str
    head: int
    rotary: int
    base: float
    factor: float
    original: int
    context: int
    fast: float = 32.0
    slow: float = 1.0
    log_multiplier: float = 0.0
    complete: float = 0.0
    multiplier: float = 1.0
    kind: str = "yarn"


PROFILES = (
    Profile("none", 128, 128, 1e6, 1.0, 64, 128, kind="plain"),
    Profile("linear", 128, 128, 1e6, 4.0, 64, 128, kind="plain"),
    Profile("jan", 128, 128, 1e6, f32(3.2), 40960, 131072),
    Profile("bonsai17", 128, 128, 1e6, 4.0, 8192, 32768),
    Profile("bonsai4", 128, 128, 5e6, 4.0, 8192, 32768),
    Profile("bonsai8", 128, 128, 1e6, 4.0, 16384, 65536),
    Profile("ministral", 128, 128, 1e6, 16.0, 16384, 262144, log_multiplier=1.0),
    Profile(
        "mellum",
        128,
        128,
        500000.0,
        16.0,
        8192,
        131072,
        complete=f32(1.2772588729858398),
    ),
    Profile(
        "laguna",
        128,
        64,
        500000.0,
        32.0,
        8192,
        262144,
        fast=64.0,
        complete=f32(1.3465735912322998),
    ),
    Profile("gptoss", 64, 64, 150000.0, 32.0, 4096, 131072),
    Profile("equal", 256, 128, 10000.0, 1.0, 6, 128, fast=1.0, multiplier=2.0),
    Profile("clamped", 128, 128, 2.0, 1.0, 131072, 262144, fast=1e10),
)


def facts(p):
    # Independent equations: no descriptor, production helper, or donor import.
    def endpoint(beta):
        product = f32(f32(f32(beta) * 2.0) * f32(math.pi))
        ratio = f32(f32(p.original) / product)
        return f32(
            f32(f32(p.rotary) * f32(math.log(ratio)))
            / f32(2.0 * f32(math.log(f32(p.base))))
        )

    low = f32(max(0, math.floor(endpoint(p.fast))))
    high = f32(min(p.rotary - 1, math.ceil(endpoint(p.slow))))
    logarithm = f32(math.log(f32(p.factor))) if p.factor > 1 else 0.0
    magnitude = f32(1.0 + f32(f32(0.1) * logarithm))
    denominator = f32(1.0 + f32(f32(f32(0.1) * f32(p.log_multiplier)) * logarithm))
    amplitude = 1.0 if p.kind == "plain" else p.complete or f32(magnitude / denominator)
    return dict(
        low=low,
        high=high,
        amplitude=f32(f32(p.multiplier) * amplitude),
        factor=f32(p.factor),
        step=f32(-2.0 * math.log(p.base) / p.rotary),
    )


def phase(pair, position, p, resolved):
    if p.kind == "plain":
        frequency = f32(math.exp(f32(f32(pair) * resolved["step"])))
        return frequency, f32(f32(f32(position) * frequency) / resolved["factor"])

    one_minus_inverse = f32(1.0 - f32(1.0 / resolved["factor"]))
    width = f32(resolved["high"] - resolved["low"])
    denominator = max(width, f32(0.001))
    fraction = f32(f32(f32(pair) - resolved["low"]) / denominator)
    ramp = min(1.0, max(0.0, fraction))
    blend = f32(1.0 - f32(ramp * one_minus_inverse))
    frequency = f32(f32(math.exp(f32(f32(pair) * resolved["step"]))) * blend)
    return frequency, f32(f32(position) * frequency)


def rotate(values, position, p, resolved):
    result = list(values)
    frequencies, phases = [0.0] * p.head, [0.0] * p.head
    half = p.rotary // 2
    for pair in range(half):
        frequency, angle = phase(pair, position, p, resolved)
        c = f32(f32(math.cos(angle)) * resolved["amplitude"])
        s = f32(f32(math.sin(angle)) * resolved["amplitude"])
        a, b = values[pair], values[pair + half]
        result[pair] = f32(f32(a * c) - f32(b * s))
        result[pair + half] = f32(f32(b * c) + f32(a * s))
        for lane in (pair, pair + half):
            if p.kind == "yarn":
                frequencies[lane], phases[lane] = frequency, angle
    return result, frequencies, phases


def double_rotation(values, position, p, resolved):
    result = list(values)
    phases = []
    half = p.rotary // 2
    for j in range(half):
        u = min(
            1.0,
            max(
                0.0,
                (j - resolved["low"]) / max(resolved["high"] - resolved["low"], 0.001),
            ),
        )
        frequency = p.base ** (-2.0 * j / p.rotary) * (1.0 - u * (1.0 - 1.0 / p.factor))
        if p.kind == "plain":
            frequency = p.base ** (-2.0 * j / p.rotary) / p.factor
        angle = position * frequency
        phases.append(angle)
        c, s = (
            math.cos(angle) * resolved["amplitude"],
            math.sin(angle) * resolved["amplitude"],
        )
        a, b = values[j], values[j + half]
        result[j], result[j + half] = a * c - b * s, b * c + a * s
    return result, phases


def inputs(p, zero=False, count=1):
    values = []
    for row in range(3):
        for head in range(2):
            data = [f32((lane + 1) * 0.125) for lane in range(p.head)]
            for j in range(p.rotary // 2):
                pair = ((1.0, 2.0), (-2.5, 0.5), (0.0, 3.0))[(j + row) % 3]
                if head:
                    pair = ((-3.0, 0.5), (0.25, -3.25))[(j + row) % 2]
                data[j], data[j + p.rotary // 2] = pair
            if zero:
                data = [0.0] * p.head
            if row >= count:
                data = [math.nan] * p.head
            values += data
    return values


def cases(p):
    positions = dict.fromkeys(
        (0, 1, p.original - 1, p.original, p.original + 1, p.context - 1)
    )
    result = [(f"p{pos}", pos, 1, False) for pos in positions]
    if p.name == "jan":
        result += [
            ("partial", 0, 2, False),
            ("full", 0, 3, True),
            ("empty", 0, 0, False),
            ("negative_count", 0, -1, False),
            ("invalid_count", 0, 4, False),
            ("negative_position", -1, 2, False),
            ("past_context", p.context, 1, False),
            ("zero", 1, 1, True),
        ]
    if p.name == "laguna":
        result += [("partial", 63, 2, False)]
    return result


def record(p, label, position, count, zero=False):
    resolved = facts(p)
    source = inputs(p, zero, count)
    output, frequency, phases = [], [], []
    phase_delta, output_delta = 0.0, 0.0
    for row in range(3):
        valid = (
            0 < count <= 3
            and row < count
            and position >= 0
            and position + row < p.context
        )
        for head in range(2):
            start = (row * 2 + head) * p.head
            data = source[start : start + p.head]
            if valid:
                values, frequencies, angles = rotate(data, position + row, p, resolved)
                double_values, double_angles = double_rotation(
                    data, position + row, p, resolved
                )
                output_delta = max(
                    output_delta, max(abs(a - b) for a, b in zip(values, double_values))
                )
                phase_delta = max(
                    phase_delta,
                    max(
                        abs(angles[j] - double_angles[j]) for j in range(p.rotary // 2)
                    ),
                )
            else:
                values = frequencies = angles = [0.0] * p.head
            output += values
            frequency += frequencies
            phases += angles
    return dict(
        profile=p.name,
        label=label,
        position=position,
        count=count,
        zero=zero,
        resolved=resolved,
        input=source,
        output=output,
        frequency=frequency,
        phase=phases,
        double_phase_max_delta=phase_delta,
        double_output_max_delta=output_delta,
    )


def bank(name, values):
    return (
        f'global.rodata.def @{name} = bytes("'
        + struct.pack("<" + "f" * len(values), *values).hex()
        + '")\n'
    )


def emit(p):
    result = [
        "// Generated independent staged-F32 anchors; immutable before device execution.\n"
    ]
    result.append(
        f"kernel.decl @yarn.fixture.{'plain' if p.kind == 'plain' else 'rotate'}.h{p.head}(%h: index, %r: index, %rows: index) launch(%r: index, %capacity: index, %base: i32, %count: i32, %step: f32, %factor: f32, %low: f32, %high: f32, %amplitude: f32, %input: buffer, %out: buffer, %frequency: buffer, %phase: buffer)\n"
    )
    total = 6 * p.head
    ty = f"tensor<{total}xf32>"
    for label, position, count, zero in cases(p):
        r = record(p, label, position, count, zero)
        name = f"yarn.{p.name}.{label}"
        for key in ("input", "output", "frequency", "phase"):
            result.append(bank(name + "." + key, r[key]))
        result += [
            f"func.def @{name}.init(%input: buffer) {{",
            "  %origin = index.constant 0 : offset",
            "  %zero = index.constant 0 : index",
            "  %one = index.constant 1 : index",
            f"  %size = index.constant {total} : index",
            f"  %bank = global.load @{name}.input : buffer",
            f"  %data = buffer.view %bank[%origin] : buffer -> view<{total}xf32>",
            f"  %out = buffer.view %input[%origin] : buffer -> view<{total}xf32>",
            "  scf.for %i = [%zero to %size step %one] {",
            f"    %v = view.load %data[%i] : view<{total}xf32> -> f32",
            f"    view.store %v, %out[%i] : f32, view<{total}xf32>",
            "  }",
            "  func.return",
            "}",
        ]
        result += [
            f"func.def @{name}.expected(%input: buffer, %out: buffer, %frequency: buffer, %phase: buffer) {{",
            "  %origin = index.constant 0 : offset",
            "  %zero = index.constant 0 : index",
            "  %one = index.constant 1 : index",
            f"  %size = index.constant {total} : index",
        ]
        for key, arg in (
            ("output", "out"),
            ("frequency", "frequency"),
            ("phase", "phase"),
        ):
            result += [
                f"  %bank_{arg} = global.load @{name}.{key} : buffer",
                f"  %data_{arg} = buffer.view %bank_{arg}[%origin] : buffer -> view<{total}xf32>",
                f"  %target_{arg} = buffer.view %{arg}[%origin] : buffer -> view<{total}xf32>",
            ]
        result.append("  scf.for %i = [%zero to %size step %one] {")
        for arg in ("out", "frequency", "phase"):
            result += [
                f"    %v_{arg} = view.load %data_{arg}[%i] : view<{total}xf32> -> f32",
                f"    view.store %v_{arg}, %target_{arg}[%i] : f32, view<{total}xf32>",
            ]
        result += [
            "  }",
            "  func.return",
            "}",
            f"command.def @{name}.run() launch(%input: buffer, %out: buffer, %frequency: buffer, %phase: buffer) {{",
            f"  %h = index.constant {p.head} : index",
            f"  %r = index.constant {p.rotary} : index",
            "  %rows = index.constant 3 : index",
            f"  %capacity = index.constant {p.context} : index",
            f"  %base = scalar.constant {position} : i32",
            f"  %count = scalar.constant {count} : i32",
        ]
        for key, value in r["resolved"].items():
            literal = format(value, ".17g")
            if "." not in literal and "e" not in literal:
                literal += ".0"
            result.append(f"  %{key} = scalar.constant {literal} : f32")
        result += [
            f"  kernel.launch @yarn.fixture.{'plain' if p.kind == 'plain' else 'rotate'}.h{p.head}[%h, %r, %rows](%r, %capacity, %base, %count, %step, %factor, %low, %high, %amplitude, %input, %out, %frequency, %phase) : [index, index, index](index, index, i32, i32, f32, f32, f32, f32, f32, buffer, buffer, buffer, buffer)",
            "  command.return",
            "}",
            f"check.scenario @{name}.case {{",
            "  check.trial[1](%trial: index, %entropy: check.entropy) {",
            f"    %input_owner = check.generate.fill value(-321.0) : tensor<{total+8}xf32>",
            f"    %input = check.tensor.view %input_owner offset(16) : tensor<{total+8}xf32> -> {ty}",
            f"    check.generate<@{name}.init>(%input) : ({ty}) -> ()",
        ]
        for arg in ("out", "frequency", "phase"):
            result += [
                f"    %{arg}_owner = check.generate.fill value(123.5) : tensor<{total+8}xf32>",
                f"    %{arg} = check.tensor.view %{arg}_owner offset(16) : tensor<{total+8}xf32> -> {ty}",
                f"    %{arg}_prefix = check.tensor.view %{arg}_owner offset(0) : tensor<{total+8}xf32> -> tensor<4xf32>",
                f"    %{arg}_suffix = check.tensor.view %{arg}_owner offset({16+4*total}) : tensor<{total+8}xf32> -> tensor<4xf32>",
            ]
        for row in range(3):
            for head in range(2):
                offset = (row * 2 + head) * p.head * 4
                result.append(
                    f"    %head_{row}_{head} = check.tensor.view %out offset({offset}) : {ty} -> tensor<{p.head}xf32>"
                )
                if p.rotary < p.head:
                    result.append(
                        f"    %tail_{row}_{head} = check.tensor.view %out offset({offset+4*p.rotary}) : {ty} -> tensor<{p.head-p.rotary}xf32>"
                    )
        byte_ty = f"tensor<{total * 4}xi8>"
        for arg in ("input", "out", "frequency", "phase"):
            result.append(
                f"    %{arg}_bytes = check.tensor.view %{arg} offset(0) : {ty} -> {byte_ty}"
            )
        result.append(
            f"    check.compare<@{name}.run, @{name}.expected>(%input_bytes, %out_bytes, %frequency_bytes, %phase_bytes) : ({byte_ty}, {byte_ty}, {byte_ty}, {byte_ty}) -> () {{"
        )
        for arg in ("out", "frequency", "phase"):
            for suffix in ("prefix", "suffix"):
                result.append(
                    f"      check.expect.bitwise actual(%{arg}_{suffix}) expected(%{arg}_{suffix}) : tensor<4xf32>"
                )
        result.append(
            f"      check.expect.bitwise actual(%input_owner) expected(%input_owner) : tensor<{total+8}xf32>"
        )
        for row in range(3):
            valid = (
                0 < count <= 3
                and row < count
                and position >= 0
                and position + row < p.context
            )
            for head in range(2):
                v = f"%head_{row}_{head}"
                if not valid or position + row == 0:
                    result.append(
                        f"      check.expect.bitwise actual({v}) expected({v}) : tensor<{p.head}xf32>"
                    )
                else:
                    budget = (
                        0.0
                        if zero
                        else 2e-5
                        + 2e-5 * (3.5 if head else 3.0) * r["resolved"]["amplitude"]
                    )
                    result.append(
                        f"      check.expect.approximate actual({v}) expected({v}) atol({budget:.17e}) rtol(0.0) nan(same) : tensor<{p.head}xf32>, tensor<{p.head}xf32>"
                    )
                if p.rotary < p.head:
                    v = f"%tail_{row}_{head}"
                    result.append(
                        f"      check.expect.bitwise actual({v}) expected({v}) : tensor<{p.head-p.rotary}xf32>"
                    )
        for arg in ("frequency", "phase"):
            result.append(
                f"      check.expect.approximate actual(%{arg}) expected(%{arg}) atol(1.9999999999999999e-07) rtol(1.9999999999999999e-06) nan(same) : {ty}, {ty}"
            )
        result += ["    }", "  }", "  check.return", "}"]
        result.append(f"check.benchmark<@{name}.case> @{name}.benchmark")
    return "\n".join(result) + "\n"


def emit_observer(p, case, directory):
    """File-fed finite observer; maintained emit() assertions stay separate."""
    label, position, count, zero = case
    r = record(p, *case)
    total = 6 * p.head
    name = f"yarn.{p.name}.{label}"
    arguments = ("input", "out", "frequency", "phase")
    owners = tuple(arg + "_owner" for arg in arguments)
    params = ", ".join(f"%{arg}: buffer" for arg in arguments + owners)
    # Reuse the exact maintained command body/constants, adding unused owner
    # arguments so capture can verify the complete allocation around each view.
    maintained = emit(p)
    start = maintained.index(f"command.def @{name}.run(")
    end = maintained.index("\n}", start) + 2
    command = maintained[start:end]
    header_end = command.index(" {\n")
    command = f"command.def @{name}.run() launch({params})" + command[header_end:]
    declaration = maintained[maintained.index("kernel.decl") :].split("\n", 1)[0]
    result = [
        declaration,
        command,
        f"func.def @noop({params}) {{ func.return }}",
        f"check.scenario @{name}.observe {{",
        "  check.trial[1](%trial: index, %entropy: check.entropy) {",
    ]
    for arg in arguments:
        result += [
            f'    %{arg}_owner = check.file.read.npy path("{directory / (arg + ".npy")}") : tensor<{total+8}xf32>',
            f"    %{arg} = check.tensor.view %{arg}_owner offset(16) : tensor<{total+8}xf32> -> tensor<{total}xf32>",
            f"    %{arg}_bytes = check.tensor.view %{arg} offset(0) : tensor<{total}xf32> -> tensor<{total*4}xi8>",
            f"    %{arg}_owner_bytes = check.tensor.view %{arg}_owner offset(0) : tensor<{total+8}xf32> -> tensor<{(total+8)*4}xi8>",
        ]
    names = [f"%{arg}_bytes" for arg in arguments + owners]
    types = [f"tensor<{total*4}xi8>"] * 4 + [f"tensor<{(total+8)*4}xi8>"] * 4
    result += [
        f"    check.compare<@{name}.run, @noop>({', '.join(names)}) : ({', '.join(types)}) -> () {{",
        f"      check.expect.bitwise actual(%input_owner_bytes) expected(%input_owner_bytes) : {types[4]}",
        "    }",
        "  }",
        "  check.return",
        "}",
    ]
    return "\n".join(result) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=[p.name for p in PROFILES])
    parser.add_argument("output", type=Path)
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()
    p = next(p for p in PROFILES if p.name == args.profile)
    args.output.write_text(emit(p))
    if args.metadata:
        records = [record(p, *c) for c in cases(p)]
        for r in records:
            for key in ("input", "output", "frequency", "phase"):
                r.pop(key)
        args.metadata.write_text(
            json.dumps(dict(profile=p.__dict__, cases=records), indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
