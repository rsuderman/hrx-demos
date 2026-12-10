#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent dot products and activations for the raw split-Q8 pair."""

import math
from pathlib import Path
import struct
import sys

from canonical_fixtures import fixture_config
from preparation_subjects_fixtures import scenario
from split_q8_gemv_fixtures import TAGS, activation, weight

DECLARATION = """template.decl @llm.platform.projection.split_q8_gate_up_activation(%C: index, %K: index, %N: index, %gt: index, %ut: index, %GB: index, %UB: index, %policy: index, %geglu: i1, %clear: i1, %count: buffer, %input: buffer, %gate: view<[%GB]xi8>, %up: view<[%UB]xi8>, %output: buffer)
"""


def f32_bytes(values):
    return struct.pack(f"<{len(values)}f", *values)


def nonlinearity(gate, geglu):
    if geglu:
        return (
            0.5
            * gate
            * (1 + math.tanh(math.sqrt(2 / math.pi) * (gate + 0.044715 * gate**3)))
        )
    if gate >= 0:
        return gate / (1 + math.exp(-gate))
    exp_gate = math.exp(gate)
    return gate * exp_gate / (1 + exp_gate)


def fixture(gate_tag, up_tag, width, columns, rows, count, policy, geglu, clear):
    gate_wire, gate_weights = weight(gate_tag, width, columns)
    up_wire, up_weights = weight(up_tag, width, columns)
    # Each row is a complete wire record. Reverse the second matrix's columns
    # so homogeneous pairs still have independent projections.
    stride = len(up_wire) // columns
    up_wire = b"".join(
        up_wire[i * stride : (i + 1) * stride] for i in reversed(range(columns))
    )
    up_weights.reverse()
    _, x = activation(width)
    inputs = []
    outputs = []
    active_rows = min(count % 2**32, rows)
    if policy == 1:
        active_rows = min(max(count, 0), rows)
    if policy == 2:
        active_rows = count if 0 < count <= rows else 0
    tolerance = 1e-6
    fill = -113.0
    for row in range(rows):
        polarity = (-1) ** row
        scale = polarity * (1 + row % 7) / 128
        shift = 32 * (row % (width // 32))
        row_input = [scale * v for v in x[shift:] + x[:shift]]
        inputs.extend(row_input)
        if row >= active_rows:
            outputs.extend([0.0 if clear else fill] * columns)
            continue
        for g, u in zip(gate_weights, up_weights, strict=True):
            g_terms = [w * a for w, a in zip(g, row_input, strict=True)]
            u_terms = [w * a for w, a in zip(u, row_input, strict=True)]
            g_dot, u_dot = math.fsum(g_terms), math.fsum(u_terms)
            nonlinear = nonlinearity(g_dot, geglu)
            outputs.append(nonlinear * u_dot)
            # The reductions have distinct cancellation. Bound the product
            # by their sums of absolute terms and the activation derivative.
            g_bound = math.fsum(map(abs, g_terms))
            u_bound = math.fsum(map(abs, u_terms))
            tolerance = max(
                tolerance,
                6e-6 * (1.2 * g_bound * abs(u_dot) + abs(nonlinear) * u_bound),
            )
    command = f"""  %C = index.constant {rows} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %gt = index.constant {gate_tag} : index
  %ut = index.constant {up_tag} : index
  %GB = index.constant {len(gate_wire)} : index
  %UB = index.constant {len(up_wire)} : index
  %policy = index.constant {policy} : index
  %geglu = scalar.constant {str(geglu).lower()} : i1
  %clear = scalar.constant {str(clear).lower()} : i1
  %origin = index.constant 0 : offset
  %g = buffer.view %gate[%origin] : buffer -> view<[%GB]xi8>
  %u = buffer.view %up[%origin] : buffer -> view<[%UB]xi8>
  template.apply<@llm.platform.projection.split_q8_gate_up_activation>(%C, %K, %N, %gt, %ut, %GB, %UB, %policy, %geglu, %clear, %count, %input, %g, %u, %product) : (index, index, index, index, index, index, index, index, i1, i1, buffer, buffer, view<[%GB]xi8>, view<[%UB]xi8>, buffer)
"""
    name = f"split_q8_pair_g{gate_tag}_u{up_tag}_k{width}_n{columns}_c{rows}_a{count+1}_p{policy}_glu{int(geglu)}"
    return scenario(
        name,
        [
            ("count", "i32", 3, -57),
            ("input", "f32", rows * width, -29.0),
            ("gate", "i8", len(gate_wire), -71),
            ("up", "i8", len(up_wire), -67),
            ("product", "f32", rows * columns, fill),
        ],
        {
            "count": struct.pack("<iii", count, 19, -31),
            "input": f32_bytes(inputs),
            "gate": gate_wire,
            "up": up_wire,
        },
        {"product": f32_bytes(outputs)},
        command,
        approximate=("product",) if active_rows else (),
        tolerances={"product": (tolerance, 0.0)},
        inactive=(rows - active_rows) * columns if clear else 0,
        inactive_numeric_zero=clear,
    )


def emit(destination):
    with destination.open("w") as stream:
        stream.write(DECLARATION)
        stream.write(fixture_config(tokens=16))
        for geglu in (False, True):
            for i, tag in enumerate(TAGS):
                mixed = TAGS[(i + 1) % len(TAGS)]
                stream.write(fixture(tag, tag, 1024, 3, 1, 1, 2, geglu, True))
                stream.write(fixture(tag, mixed, 3072, 5, 3, 2, 2, geglu, True))
        stream.write(fixture(14, 8, 8192, 7, 16, 3, 2, True, True))
        stream.write(fixture(12, 12, 3072, 3, 3, 2, 0, False, False))
        stream.write(fixture(12, 12, 3072, 3, 3, -1, 0, False, False))
        stream.write(fixture(12, 14, 3072, 3, 3, 2, 0, False, True))
        stream.write(fixture(12, 14, 3072, 3, 3, -1, 1, False, False))
        stream.write(fixture(12, 14, 3072, 3, 3, 0, 2, True, True))
        stream.write(fixture(12, 14, 3072, 3, 3, 4, 2, True, True))


if __name__ == "__main__":
    emit(Path(sys.argv[1]))
