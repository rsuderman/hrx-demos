#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Text-only M-RoPE reduction against the existing ordinary preparation kernels.

All four coordinates advance on every pair; no independent vision sections.
The independent selector includes the current CPU fourth-coordinate fallback.
"""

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


def packed(values, kind="f"):
    return struct.pack("<" + kind * len(values), *values)


def mrope(h, values, sections, interleaved, coordinates, step):
    result = list(values)
    for pair in range(64):
        sector = pair % sum(sections)
        if interleaved:
            axis = (
                1
                if sector % 3 == 1 and sector < 3 * sections[1]
                else (
                    2
                    if sector % 3 == 2 and sector < 3 * sections[2]
                    else 0 if sector % 3 == 0 and sector < 3 * sections[0] else 3
                )
            )
        else:
            axis = (
                0
                if sector < sections[0]
                else (
                    1
                    if sector < sum(sections[:2])
                    else 2 if sector < sum(sections[:3]) else 3
                )
            )
        frequency = h.F(math.exp(h.F(h.F(pair) * step)))
        angle = h.F(h.F(coordinates[axis]) * frequency)
        sine, cosine = h.F(math.sin(angle)), h.F(math.cos(angle))
        a, b = values[pair], values[pair + 64]
        result[pair] = h.F(h.F(a * cosine) - h.F(b * sine))
        result[pair + 64] = h.F(h.F(b * cosine) + h.F(a * sine))
    return result


def emit(h, raw, scalar, destination, third, capacity, context=256):
    C, H, heads = capacity, 128, 2
    sections = (24, 20, 20, 0) if third else (16, 24, 24, 0)
    step = h.F(-2 * math.log(5e6 if third else 1e6) / H)
    # Equal-coordinate algebra and the unequal-axis boundary are fixed on CPU
    # before any generated module is parsed or executed by a device.
    values = [h.F((i % 17 - 8) / 8) for i in range(H)]
    equal = mrope(h, values, sections, third, (11,) * 4, step)
    assert equal == scalar.rotary(h, values, 64, step, 11)
    unequal = mrope(h, values, sections, third, (11, 14, 18, 16), step)
    assert unequal != equal
    if third:
        assert all(unequal[j] != equal[j] for j in (61, 62))
    out = h.Emit()
    entry = "prepare_qk_h128" if third else "prepare_qk_bias_h128"
    scalar_args = "%epsilon:f32,%step:f32" if third else "%step:f32"
    out.add(
        f"kernel.decl @llm.decoder.{entry}(%C:index,%heads:index) launch(%capacity:index,{scalar_args},%origin:offset,%epoch:buffer,%input:buffer,%weight:buffer,%output:buffer)"
    )
    args = ["control", "input", "weight", "out"]
    counts = sorted(set((-1, 0, max(1, C // 2), C, C + 1)))
    for A in counts:
        for position in ((0, 11, context - C) if 0 < A <= C else (11,)):
            name = f'mrope_qwen{3 if third else 2}_c{C}_a{A if A>=0 else "negative"}_p{position}'
            weights = [
                h.F(0.5 + (i % 7) / 8) if third else h.F((i % 19 - 9) / 32)
                for i in range(H if third else heads * H)
            ]
            inputs, expected = [], []
            for row in range(C):
                for head in range(heads):
                    values = [
                        h.F(((i * 5 + row * 3 + head * 7) % 17 - 8) / 8)
                        for i in range(H)
                    ]
                    active = 0 <= row < A <= C
                    inputs += values if active else [float("nan")] * H
                    if not active:
                        expected += [0.0] * H
                        continue
                    prepared = (
                        scalar.rms(h, values, weights, h.F(1e-6))
                        if third
                        else [
                            h.F(x + weights[head * H + i]) for i, x in enumerate(values)
                        ]
                    )
                    expected += mrope(
                        h, prepared, sections, third, (position + row,) * 4, step
                    )
            control = [99] * 37
            control[16:21] = [A, position, 0, 0, 0]
            for key, data in {
                "control": packed(control, "i"),
                "input": packed(inputs),
                "weight": packed(weights),
            }.items():
                raw.blob_initializer(out, name + ".init_" + key, [(0, data)])
            raw.blob_initializer(out, name + ".expected_out", [(0, packed(expected))])
            out.func(name + ".init", args)
            for key in ["control", "input", "weight"]:
                out.add(f"  func.call @{name}.init_{key}(%{key}) : (buffer)")
            out.end()
            out.func(name + ".expected", args)
            out.add(f"  func.call @{name}.expected_out(%out) : (buffer)")
            out.end()
            scalars = f"%epsilon,%step" if third else "%step"
            types = "f32,f32" if third else "f32"
            out.command(
                name + ".actual",
                args,
                f"""  %C = index.constant {C} : index
  %heads = index.constant {heads} : index
  %capacity = index.constant {context} : index
  %origin = index.constant 64 : offset
  %epsilon = scalar.constant {h.F(1e-6)} : f32
  %step = scalar.constant {step} : f32
  kernel.launch @llm.decoder.{entry}[%C,%heads](%capacity,{scalars},%origin,%control,%input,%weight,%out) : [index,index](index,{types},offset,buffer,buffer,buffer,buffer)""",
            )
            tensors = [
                ("control", 37, "i32", 99),
                ("input", C * heads * H, "f32", "0.0"),
                ("weight", len(weights), "f32", "0.0"),
                ("out", C * heads * H, "f32", "99.0"),
            ]
            # Preserve the existing per-operation policy, not a new VL tolerance.
            budget = (2e-5, 2e-5) if third else (1e-5, 1e-4)
            out.scenario(
                name, tensors, args, approx={"out": budget}, repeat=3 if C == 17 else 1
            )
    Path(destination).write_text("".join(out.lines))


if __name__ == "__main__":
    helper, real, scalar, destination, profile, capacity, *context = sys.argv[1:]
    (context,) = context or ["256"]
    emit(
        load(helper, "h"),
        load(real, "raw"),
        load(scalar, "scalar"),
        destination,
        profile == "qwen3",
        int(capacity),
        int(context),
    )
