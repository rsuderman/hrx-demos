#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Sparse complete-profile FFN witnesses, preserving full physical expert strides."""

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


def rounded(value):
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    result = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF
    return result, struct.unpack("<f", struct.pack("<I", result << 16))[0]


def main():
    paths = {Path(p).name: p for p in sys.argv[1:-1]}
    h = load(paths["fixtures.py"], "ffn_helpers")
    raw = load(paths["real_weight_fixtures.py"], "ffn_raw")
    primitive = load(paths["bf16_fixtures.py"], "ffn_bf16")
    out = h.Emit(model_width=2560, hidden=640, experts=512, fanout=10)
    out.add(
        "template.decl @llm.ffn.bf16_routed(%allow_grouped:i1,%C:index,%E:index,%F:index,%N:index,%EB:index,%FB:index,%GT:index,%UT:index,%DT:index,%G:index,%U:index,%D:index,%count:view<3xi32>,%input:view<[%C]x[%E]xbf16>,%router:view<[%N]x[%E]xf32>,%shared_gate:view<[%E]xf32>,%gate:view<[%G]xi8>,%up:view<[%U]xi8>,%down:view<[%D]xi8>,%sg:view<[%F]x[%EB]x34xi8>,%su:view<[%F]x[%EB]x34xi8>,%sd:view<[%E]x[%FB]x34xi8>,%output:view<[%C]x[%E]xbf16>)"
    )
    cases = (
        (1, 1, 12, 13, 7),
        (1, 1, 13, 12, 8),
        (17, 1, 12, 12, 7),
        (17, 17, 13, 13, 8),
        (1, 0, 12, 13, 7),
        (1, -1, 12, 13, 7),
        (1, 2, 12, 13, 7),
    )
    for capacity, active, gt, ut, dt in cases:
        name = f"ffn_bf16_c{capacity}_a{'negative' if active < 0 else active}_g{gt}_u{ut}_d{dt}"
        gate_row, up_row = 10 * (144 if gt == 12 else 176), 10 * (
            144 if ut == 12 else 176
        )
        down_row = 20 * (24 if dt == 7 else 34)
        sizes = {
            "gate": 512 * 640 * gate_row,
            "up": 512 * 640 * up_row,
            "down": 512 * 2560 * down_row,
            "sg": 640 * 80 * 34,
            "su": 640 * 80 * 34,
            "sd": 2560 * 20 * 34,
            "router": 512 * 2560 * 4,
            "shared_gate": 2560 * 4,
            "input": capacity * 2560 * 2,
            "count": 12,
        }
        chunks = {key: [] for key in sizes}
        chunks["count"] = [(0, struct.pack("<iii", active, 0, 0))]
        chunks["router"] = [
            (0, struct.pack("<f", 0.25)),
            (511 * 2560 * 4, struct.pack("<f", 0.5)),
        ]
        chunks["shared_gate"] = [(0, struct.pack("<f", -0.5))]
        for row in range(capacity):
            chunks["input"].append((row * 2560 * 2, struct.pack("<H", rounded(4.0)[0])))
        hidden = {}
        down_values = {}
        down_without_tail = {}
        for expert in (0, 511, 8):
            for feature in (0, 639):
                projections = []
                for key, tag, stride in (("gate", gt, gate_row), ("up", ut, up_row)):
                    wire = h.packet(tag, expert, feature, 0, up=key == "up")
                    code, scale, minimum = h.decode(wire, tag, 0)
                    projections.append(h.F(4.0 * (code * scale - minimum)))
                    chunks[key].append(((expert * 640 + feature) * stride, wire))
                gate, up = projections
                exponential = h.F(math.exp(h.F(-gate)))
                silu = h.F(gate / h.F(1.0 + exponential))
                hidden[expert, feature] = rounded(h.F(silu * up))[1]
            for channel in (0, 2559):
                partials = []
                for block, k, feature in ((0, 0, 0), (19, 31, 639)):
                    if dt == 7:
                        wire, decoded = primitive.q51(
                            7 + expert % 2 + channel % 2 + block, 0
                        )
                        weight = decoded[k]
                    else:
                        wire = h.packet(8, expert, channel, block, down=True)
                        code, scale, minimum = h.decode(wire, 8, k)
                        weight = code * scale - minimum
                    chunks["down"].append(
                        (
                            (expert * 2560 + channel) * down_row
                            + block * (24 if dt == 7 else 34),
                            wire,
                        )
                    )
                    partials.append(h.F(hidden[expert, feature] * weight))
                down_without_tail[expert, channel] = rounded(partials[0])[1]
                down_values[expert, channel] = rounded(h.F(partials[0] + partials[1]))[
                    1
                ]
        shared_hidden = {}
        for feature in (0, 639):
            projections = []
            for key, up in (("sg", False), ("su", True)):
                wire = bytearray(h.packet(8, 0, feature, 0, up=up))
                # Make the shared branch observable after BF16 rounding.
                struct.pack_into("<e", wire, 0, struct.unpack_from("<e", wire)[0] * 8)
                chunks[key].append((feature * 80 * 34, bytes(wire)))
                code, scale, minimum = h.decode(wire, 8, 0)
                projections.append(h.F(4.0 * (code * scale - minimum)))
            shared_hidden[feature] = rounded(
                h.F(
                    h.F(projections[0] / h.F(1.0 + h.F(math.exp(-projections[0]))))
                    * projections[1]
                )
            )[1]
        shared_down = {}
        shared_without_tail = {}
        for channel in (0, 2559):
            partials = []
            for block, k, feature in ((0, 0, 0), (19, 31, 639)):
                wire = h.packet(8, 0, channel, block, down=True)
                chunks["sd"].append((channel * 20 * 34 + block * 34, wire))
                code, scale, minimum = h.decode(wire, 8, k)
                partials.append(h.F(shared_hidden[feature] * (code * scale - minimum)))
            shared_without_tail[channel] = rounded(partials[0])[1]
            shared_down[channel] = rounded(h.F(partials[0] + partials[1]))[1]
        selected = [511, 0] + list(range(1, 9))
        terms = [h.F(math.exp(score - 2.0)) for score in (2.0, 1.0, *([0.0] * 8))]
        denominator = 0.0
        for term in terms:
            denominator = h.F(denominator + term)
        probabilities = [h.F(t / denominator) for t in terms]
        shared_probability = h.F(1.0 / h.F(1.0 + h.F(math.exp(2.0))))
        reference = bytearray(
            max(0, min(active, capacity)) * 2560 * 2 if 0 <= active <= capacity else 0
        )
        for row in range(active if 0 <= active <= capacity else 0):
            for channel in (0, 2559):
                value = 0.0
                for expert, probability in zip(selected, probabilities):
                    value = h.fmadd(
                        down_values.get((expert, channel), 0.0), probability, value
                    )
                routed_only = value
                value = h.fmadd(shared_down[channel], shared_probability, value)
                if channel == 0:
                    assert (
                        rounded(routed_only)[0] != rounded(value)[0]
                    ), "shared branch is not observable"
                    assert (
                        rounded(h.fmadd(shared_down[channel], 1.0, routed_only))[0]
                        != rounded(value)[0]
                    ), "shared sigmoid is not observable"
                    no_tail = 0.0
                    for expert, probability in zip(selected, probabilities):
                        no_tail = h.fmadd(
                            down_without_tail.get((expert, channel), 0.0),
                            probability,
                            no_tail,
                        )
                    no_tail = h.fmadd(shared_down[channel], shared_probability, no_tail)
                    assert (
                        rounded(no_tail)[0] != rounded(value)[0]
                    ), "routed hidden channel639 is not observable"
                    no_shared_tail = h.fmadd(
                        shared_without_tail[channel], shared_probability, routed_only
                    )
                    assert (
                        rounded(no_shared_tail)[0] != rounded(value)[0]
                    ), "shared hidden channel639 is not observable"
                    # Slot9 must survive the whole FFN; a top8-only consumer
                    # cannot pass merely because routing published ten IDs.
                    truncated = 0.0
                    for expert, probability in zip(selected[:8], probabilities[:8]):
                        truncated = h.fmadd(
                            down_values.get((expert, channel), 0.0),
                            probability,
                            truncated,
                        )
                    truncated = h.fmadd(
                        shared_down[channel], shared_probability, truncated
                    )
                    assert (
                        rounded(truncated)[0] != rounded(value)[0]
                    ), "slot9 is not observable"
                struct.pack_into(
                    "<H", reference, (row * 2560 + channel) * 2, rounded(value)[0]
                )
        for key in sizes:
            raw.blob_initializer(out, name + "." + key, chunks[key])
        raw.blob_initializer(
            out, name + ".reference", [(0, bytes(reference))] if reference else []
        )
        args = [
            "count",
            "input",
            "router",
            "shared_gate",
            "gate",
            "up",
            "down",
            "sg",
            "su",
            "sd",
            "output",
        ]
        out.func(name + ".init", args)
        for key in args[:-1]:
            out.add(f"  func.call @{name}.{key}(%{key}):(buffer)")
        out.end()
        out.func(name + ".expected", args)
        out.add(f"  func.call @{name}.reference(%output):(buffer)")
        out.end()
        body = f"""  %C=index.constant {capacity}:index
  %GT=index.constant {gt}:index
  %UT=index.constant {ut}:index
  %DT=index.constant {dt}:index
  %G=index.constant {sizes['gate']}:index
  %U=index.constant {sizes['up']}:index
  %D=index.constant {sizes['down']}:index
  %E=index.constant 2560:index
  %F=index.constant 640:index
  %N=index.constant 512:index
  %EB=index.constant 80:index
  %FB=index.constant 20:index
  %origin=index.constant 0:offset
"""
        types = {
            "count": "3xi32",
            "input": f"{capacity}x2560xbf16",
            "router": "512x2560xf32",
            "shared_gate": "2560xf32",
            "gate": f'{sizes["gate"]}xi8',
            "up": f'{sizes["up"]}xi8',
            "down": f'{sizes["down"]}xi8',
            "sg": "640x80x34xi8",
            "su": "640x80x34xi8",
            "sd": "2560x20x34xi8",
            "output": f"{capacity}x2560xbf16",
        }
        for key in args:
            body += (
                f"  %v_{key}=buffer.view %{key}[%origin]:buffer -> view<{types[key]}>\n"
            )
        body += (
            "  %allow_grouped = scalar.constant true : i1\n"
            "  template.apply<@llm.ffn.bf16_routed>(%allow_grouped,%C,%E,%F,%N,%EB,%FB,%GT,%UT,%DT,%G,%U,%D,"
            + ",".join("%v_" + key for key in args)
            + "):(i1,index,index,index,index,index,index,index,index,index,index,index,index,"
            + ",".join("view<" + types[key] + ">" for key in args)
            + ")"
        )
        out.command(name + ".actual", args, body)
        out.scenario(
            name,
            [(key, sizes[key], "i8", 0) for key in args[:-1]]
            + [("output", capacity * 1280, "i32", -13)],
            ["output"],
        )
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
