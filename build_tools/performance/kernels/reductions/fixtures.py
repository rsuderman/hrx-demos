#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Finite independent reduction anchors; no target arithmetic is copied here."""

import math
from pathlib import Path
import struct
import sys

SIZES = {"f32": 4, "f16": 2, "i32": 4}
POISON = -37
HEADER = """// Copyright 2026 AMD ROCm Software
// SPDX-License-Identifier: MIT
config.def @qwen38.greedy_argmax.output_capacity = 262208:index
config.def @loomify.model.hidden_size = 3072:index
config.def @loomify.model.rms_epsilon = 0.00001:f32
kernel.decl @reductions.rms(%rows:index,%width:index) launch(%rows:index,%width:index,%divisor:f32,%epsilon:f32,%weighted:i1,%half:i1,%co:offset,%oo:offset,%count:buffer,%input:buffer,%gamma:buffer,%output:buffer)
kernel.decl @reductions.restore_words(%n:index) launch(%n:index,%seed:buffer,%output:buffer)
kernel.decl @qwen38_greedy_argmax_partial_rows_f32(%rows:index,%vocab:index) launch(%rows:index,%vocab:index,%logits:buffer,%partial:buffer,%partial_ids:buffer)
kernel.decl @qwen38_greedy_argmax_reduce_rows_f32(%rows:index,%vocab:index) launch(%rows:index,%vocab:index,%partial:buffer,%partial_ids:buffer,%ids:buffer)
kernel.decl @llama32_rmsnorm_f32(%rows:index) launch(%rows:index,%input:buffer,%gamma:buffer,%output:buffer)
"""


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def half(value):
    return struct.unpack("<e", struct.pack("<e", value))[0]


def rms_reference(values, gamma, divisor, epsilon, weighted=True, output_half=False):
    # Stable binary64 sum is independent of the device lane/tree reduction.
    square_sum = math.fsum(float(x) * x for x in values)
    inverse = f32(1.0 / math.sqrt(f32(f32(f32(square_sum) / divisor) + epsilon)))
    result = [
        f32(f32(x * inverse) * (g if weighted else 1.0)) for x, g in zip(values, gamma)
    ]
    return [half(v) for v in result] if output_half else result


def winner(values, begin=0):
    index = max(range(len(values)), key=lambda i: (values[i], -i))
    return values[index], begin + index


def copy_bank(name, role, kind, values):
    code = {"f32": "f", "f16": "e", "i32": "i"}[kind]
    data = b"".join(struct.pack("<" + code, v) for v in values)
    n = len(values)
    return (
        f'global.rodata.def @{name} = bytes("{data.hex()}")\n',
        f"""  %o_{role}=index.constant 0:offset
  %zero_{role}=index.constant 0:index
  %one_{role}=index.constant 1:index
  %n_{role}=index.constant {n}:index
  %b_{role}=global.load @{name}:buffer
  %s_{role}=buffer.view %b_{role}[%o_{role}]:buffer -> view<{n}x{kind}>
  %d_{role}=buffer.view %{role}[%o_{role}]:buffer -> view<{n}x{kind}>
  scf.for %i_{role}=[%zero_{role} to %n_{role} step %one_{role}] {{
    %v_{role}=view.load %s_{role}[%i_{role}]:view<{n}x{kind}> -> {kind}
    view.store %v_{role},%d_{role}[%i_{role}]:{kind},view<{n}x{kind}>
  }}
""",
    )


def scenario(name, buffers, inputs, outputs, command, approximate=(), exact=()):
    text, init, gold = [], "", ""
    for source, assignments in [("in", inputs), ("gold", outputs)]:
        for role, values in assignments.items():
            kind = next(k for r, k, n in buffers if r == role)
            const, body = copy_bank(
                name + "." + source + "_" + role, role, kind, values
            )
            text.append(const)
            if source == "in":
                init += body
            else:
                gold += body
    args = ",".join(f"%{r}:buffer" for r, _, _ in buffers)
    operands = ",".join(f"%{r}" for r, _, _ in buffers)
    types = ",".join(f"tensor<{n}x{k}>" for _, k, n in buffers)
    text += [
        f"func.def @{name}.init({args}) {{\n{init}  func.return\n}}\n",
        f"func.def @{name}.expected({args}) {{\n{gold}  func.return\n}}\n",
        f"command.def @{name}.actual() launch({args}) {{\n{command}  command.return\n}}\n",
        f"check.scenario @{name} {{\n check.trial[1](%trial:index,%entropy:check.entropy) {{\n",
    ]
    for role, kind, n in buffers:
        guard = 16 // SIZES[kind]
        fill = float(POISON) if kind.startswith("f") else POISON
        text.append(
            f"  %{role}_owner=check.generate.fill value({fill}):tensor<{n+2*guard}x{kind}>\n"
        )
        text.append(
            f"  %{role}=check.tensor.view %{role}_owner offset(16):tensor<{n+2*guard}x{kind}> -> tensor<{n}x{kind}>\n"
        )
        if role in approximate:
            for label, start in [("head", 0), ("tail", 16 + n * SIZES[kind])]:
                text.append(
                    f"  %{role}_{label}=check.tensor.view %{role}_owner offset({start}):tensor<{n+2*guard}x{kind}> -> tensor<{guard}x{kind}>\n"
                )
    for i, (role, start, n) in enumerate(exact):
        kind, total = next((k, n) for r, k, n in buffers if r == role)
        text.append(
            f"  %exact{i}=check.tensor.view %{role} offset({start*SIZES[kind]}):tensor<{total}x{kind}> -> tensor<{n}x{kind}>\n"
        )
    text.append(f"  check.generate<@{name}.init>({operands}):({types}) -> ()\n")
    text.append(
        f"  check.compare<@{name}.actual,@{name}.expected>({operands}):({types}) -> () {{\n"
    )
    for role, kind, n in buffers:
        guard = 16 // SIZES[kind]
        if role in approximate:
            text.append(
                f"   check.expect.approximate actual(%{role}) expected(%{role}) atol(0.00005) rtol(0.00005) nan(same):tensor<{n}x{kind}>,tensor<{n}x{kind}>\n"
            )
            for label in ["head", "tail"]:
                text.append(
                    f"   check.expect.bitwise actual(%{role}_{label}) expected(%{role}_{label}):tensor<{guard}x{kind}>\n"
                )
        else:
            text.append(
                f"   check.expect.bitwise actual(%{role}_owner) expected(%{role}_owner):tensor<{n+2*guard}x{kind}>\n"
            )
    for i, (role, _, n) in enumerate(exact):
        kind = next(k for r, k, _ in buffers if r == role)
        text.append(
            f"   check.expect.bitwise actual(%exact{i}) expected(%exact{i}):tensor<{n}x{kind}>\n"
        )
    text.append("  }\n }\n check.return\n}\n")
    text.append(f"check.benchmark<@{name}> @bench_{name}\n")
    return "".join(text)


def restore(role, words):
    return f"""  %n_{role}=index.constant {words}:index
  kernel.launch @reductions.restore_words[%n_{role}](%n_{role},%{role}_seed,%{role}):[index](index,buffer,buffer)
"""


def rms_case(
    width,
    active,
    weighted=True,
    output_half=False,
    setup=False,
    zero=False,
    dynamic=False,
    caller=False,
):
    name = (
        f"rms_h{width}_n{active}_w{int(weighted)}_f{16 if output_half else 32}_s{int(setup)}"
        + ("_zero" if zero else "")
    )
    if dynamic:
        name += "_range"
    if caller:
        name += "_caller"
    rows = 3
    kind = "f16" if output_half else "f32"
    prefix = 16 // SIZES[kind]
    epsilon = f32(0.000001 if width == 1024 else 0.00001)
    data = [
        [f32((((c * 7 + r * 3) % 23) - 11) / 8 * 2.0 ** (r - 1)) for c in range(width)]
        for r in range(rows)
    ]
    gamma = [f32((1 + c % 7) / 8 * (-1 if c % 5 == 0 else 1)) for c in range(width)]
    divisor = float(width)
    if zero:
        data = [[0.0] * width for _ in range(rows)]
    if dynamic:
        data = [
            [f32((-1 if c % 2 else 1) * 2.0 ** (-12 + c % 4)) for c in range(width)]
            for _ in range(rows)
        ]
        for row in data:
            row[-1] = 1024.0
    if output_half:
        # Width640 admits an exact sum of3200 and inverse RMS .5.
        data = [
            [
                (-1 if (c + r) % 3 == 0 else 1) * (1 if c % 2 == 0 else 3)
                for c in range(width)
            ]
            for r in range(rows)
        ]
        gamma = [f32(0.5 + (c % 9) / 4096) for c in range(width)]
        divisor = width * 1.25
        epsilon = 0.0
    expected = [POISON] * (prefix + rows * width)
    for r in range(active):
        expected[prefix + r * width : prefix + (r + 1) * width] = rms_reference(
            data[r], gamma, divisor, epsilon, weighted, output_half
        )
    inputs = dict(
        count=[-7, -7, -7, -7, active, 0, 0], input=sum(data, []), gamma=gamma
    )
    buffers = [
        ("count", "i32", 7),
        ("input", "f32", rows * width),
        ("gamma", "f32", width),
        ("output", kind, len(expected)),
    ]
    command = f"""  %rows=index.constant 3:index
  %width=index.constant {width}:index
  %divisor=scalar.constant {divisor}:f32
  %epsilon=scalar.constant {epsilon}:f32
  %weighted=scalar.constant {str(weighted).lower()}:i1
  %half=scalar.constant {str(output_half).lower()}:i1
  %co=index.constant 16:offset
  %oo=index.constant 16:offset
"""
    if setup:
        inputs["output_seed"] = [POISON] * len(expected)
        buffers.append(("output_seed", kind, len(expected)))
        command += restore("output", len(expected) * SIZES[kind] // 4)
    command += "  kernel.launch @reductions.rms[%rows,%width](%rows,%width,%divisor,%epsilon,%weighted,%half,%co,%oo,%count,%input,%gamma,%output):[index,index](index,index,f32,f32,i1,i1,offset,offset,buffer,buffer,buffer,buffer)\n"
    outputs = dict(output=expected)
    # Real maintained caller at an exactly matched width/epsilon/divisor policy.
    if caller:
        assert (
            width == 3072 and active == 3 and weighted and not output_half and not setup
        )
        buffers.append(("caller", "f32", rows * width))
        outputs["caller"] = expected[prefix:]
        command += "  kernel.launch @llama32_rmsnorm_f32[%rows](%rows,%input,%gamma,%caller):[index](index,buffer,buffer,buffer)\n"
    exact = [("output", 0, prefix)]
    if active < rows:
        exact.append(("output", prefix + active * width, (rows - active) * width))
    return scenario(
        name,
        buffers,
        inputs,
        outputs,
        command,
        approximate=() if output_half else tuple(outputs),
        exact=exact,
    )


def greedy_case(vocab, rows, setup=False):
    name = f"greedy_v{vocab}_r{rows}_s{int(setup)}"
    tiles = (vocab + 4095) // 4096
    data = []
    partial = []
    partial_ids = []
    ids = []
    for row in range(rows):
        logits = [f32(-10 + (i * 7 % 29) / 16) for i in range(vocab)]
        if row == 0:
            for i in ([4095, 4096, vocab - 1] if vocab > 4096 else [0, vocab - 1]):
                logits[i] = 5.0
        elif row == 1:
            logits[-1] = 7.0
        else:
            logits = [-8.0] * vocab
        _, selected = winner(logits)
        ids.append(selected)
        data += logits
        for tile in range(tiles):
            score, selected = winner(
                logits[tile * 4096 : min(vocab, (tile + 1) * 4096)], tile * 4096
            )
            partial.append(score)
            partial_ids.append(selected)
    # A whole unused physical row of every buffer remains poisoned.
    data += [99.0] * vocab
    partial += [POISON] * tiles
    partial_ids += [POISON] * tiles
    ids += [POISON]
    buffers = [
        ("logits", "f32", len(data)),
        ("partial", "f32", len(partial)),
        ("partial_ids", "i32", len(partial_ids)),
        ("ids", "i32", len(ids)),
    ]
    inputs = dict(logits=data)
    outputs = dict(partial=partial, partial_ids=partial_ids, ids=ids)
    command = (
        f"  %rows=index.constant {rows}:index\n  %vocab=index.constant {vocab}:index\n"
    )
    if setup:
        for role, kind, count in buffers[1:]:
            inputs[role + "_seed"] = [POISON] * count
            command += restore(role, count)
        buffers += [(r + "_seed", k, n) for r, k, n in buffers[1:]]
    command += "  kernel.launch @qwen38_greedy_argmax_partial_rows_f32[%rows,%vocab](%rows,%vocab,%logits,%partial,%partial_ids):[index,index](index,index,buffer,buffer,buffer)\n"
    command += "  kernel.launch @qwen38_greedy_argmax_reduce_rows_f32[%rows,%vocab](%rows,%vocab,%partial,%partial_ids,%ids):[index,index](index,index,buffer,buffer,buffer)\n"
    return scenario(name, buffers, inputs, outputs, command)


def emit(family):
    text = HEADER
    if family == "rms":
        for args in [
            (1, 1),
            (257, 3, False),
            (640, 3, True, True),
            (640, 1, False, True),
            (1024, 1),
            (3072, 0),
            (3072, 1),
            (3072, 3),
            (32768, 1),
            (1024, 3, True, False, False, True),
            (3072, 3, True, False, True),
        ]:
            text += rms_case(*args)
        text += rms_case(257, 1, dynamic=True)
        text += rms_case(3072, 3, caller=True)
    elif family == "greedy":
        for vocab, rows in [
            (256, 3),
            (4096, 1),
            (4097, 3),
            (8193, 3),
            (248320, 1),
            (262208, 1),
        ]:
            text += greedy_case(vocab, rows)
        text += greedy_case(8193, 3, True)
    else:
        raise ValueError(family)
    return text


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(emit(sys.argv[1]))
