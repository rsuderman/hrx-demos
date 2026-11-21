#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Direct T1 F32 gate/up, SITU, down and ordered mixture anchors."""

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


def packed(values, fmt="f"):
    return struct.pack("<" + fmt * len(values), *values)


def main():
    paths = {Path(p).name: p for p in sys.argv[1:-1]}
    h = load(paths["fixtures.py"], "situ_helpers")
    raw = load(paths["real_weight_fixtures.py"], "situ_raw")
    nv = load(paths["nvfp4_fixtures.py"], "situ_nv")
    out = h.Emit(model_width=2304)
    out.add(
        "template.decl @llm.ffn.direct_situ_experts(%nv:i1,%G:index,%D:index,%count:buffer,%input:buffer,%ids:buffer,%weights:buffer,%gate_up:view<[%G]xi8>,%down:view<[%D]xi8>,%gate_up_scale:buffer,%down_scale:buffer,%output:buffer)"
    )
    for tag, invalid, count in (
        (40, False, 1),
        (8, False, 1),
        (40, True, 1),
        (8, True, 1),
        (40, False, 0),
        (8, False, -1),
        (40, False, 2),
        (40, "all", 1),
        (8, "all", 1),
    ):
        name = f"direct_situ_tag{tag}_count{count}" + (
            "_all_invalid" if invalid == "all" else "_invalid_ids" if invalid else ""
        )
        capacity, active, E, F = 1, int(count == 1), 2304, 1152
        block, stride = (64, 36) if tag == 40 else (32, 34)
        gate_up_bytes = 128 * E * E // block * stride
        down_bytes = 128 * E * F // block * stride
        selected = [127, 17, 0, 17, 127, 0, 17, 0]
        if invalid:
            selected[:2] = [-1, 128]
        if invalid == "all":
            selected = [-1, 128] * 4
        outer_g = {0: 0.75, 17: 1.5, 127: 0.5}
        outer_d = {0: 0.25, 17: 2.0, 127: 0.75}
        logical = {}
        for stage, width in (("gate_up", E), ("down", F)):
            out.func(name + "." + stage + "_init", ["destination"])
            out.add(
                "  %zero=index.constant 0:index\n  %one=index.constant 1:index\n  %four=index.constant 4:index\n  %sixteen=index.constant 16:index"
            )
            out.add(
                f"  %N=index.constant {E}:index\n  %K=index.constant {width//block}:index\n  %F=index.constant {F}:index\n  %row_bytes=index.constant {width//block*stride}:offset\n  %block_bytes=index.constant {stride}:offset"
            )
            for expert in (0, 17, 127):
                for pattern in range(8 if stage == "gate_up" else 4):
                    code = 1 + (pattern + expert % 3) % 6
                    if tag == 40:
                        scales = [8, 9, 10, 11] if stage == "gate_up" else [1, 2, 3, 4]
                        low, high = code, (code + 9) % 16
                        wire = bytes(scales) + bytes([low | (high << 4)]) * 32
                        values = []
                        for scale in scales:
                            values.extend(
                                struct.unpack(
                                    "<f", packed([nv.decoded(scale, c)], "I")
                                )[0]
                                for c in [low] * 8 + [high] * 8
                            )
                    else:
                        scale = h.H(0.00137 if stage == "gate_up" else 0.00219)
                        codes = [code if j < 16 else -code - 1 for j in range(32)]
                        wire = packed([scale], "e") + bytes(c % 256 for c in codes)
                        values = [h.F(c * scale) for c in codes]
                    logical[stage, expert, pattern] = values * (width // block)
                    symbol = f"{name}.{stage}.e{expert}.p{pattern}"
                    out.add(f'global.rodata.def @{symbol} = bytes("{wire.hex()}")')
                # Globals are module declarations and may precede the function
                # body only; collect them separately below before writing.
                out.add(f"  %expert{expert}=index.constant {expert*E}:index")
                out.add("  scf.for %r=[%zero to %N step %one] {")
                out.add(
                    f"    %wr=index.add %expert{expert},%r:index\n    %row_origin=index.scale %wr,%row_bytes:index,offset -> offset"
                )
                out.add("    %p=index.rem %r,%four:index")
                if stage == "gate_up":
                    out.add(
                        "    %up=index.cmp uge,%r,%F:index\n    %up_part=scf.select %up,%four,%zero:index\n    %pattern=index.add %p,%up_part:index"
                    )
                else:
                    out.add("    %pattern=index.add %p,%zero:index")
                # Select the small immutable encoded block, then repeat in K.
                out.add(f"    %packet0=global.load @{name}.{stage}.e{expert}.p0:buffer")
                previous = "packet0"
                for pattern in range(1, 8 if stage == "gate_up" else 4):
                    out.add(
                        f"    %p{pattern}=index.constant {pattern}:index\n    %is{pattern}=index.cmp eq,%pattern,%p{pattern}:index\n    %value{pattern}=global.load @{name}.{stage}.e{expert}.p{pattern}:buffer\n    %packet{pattern}=scf.select %is{pattern},%value{pattern},%{previous}:buffer"
                    )
                    previous = f"packet{pattern}"
                out.add(
                    f"    %source=buffer.view %{previous}[%origin]:buffer -> view<{stride}xi8>"
                )
                out.add("    scf.for %b=[%zero to %K step %one] {")
                out.add(
                    f"      %relative=index.scale %b,%block_bytes:index,offset -> offset\n      %at=index.add %row_origin,%relative:offset\n      %dst=buffer.view %destination[%at]:buffer -> view<{stride}xi8>"
                )
                header = stride - 32
                out.add(
                    f"      %header=vector.load %source[0]:view<{stride}xi8> -> vector<{header}xi8>\n      %codes=vector.load %source[{header}]:view<{stride}xi8> -> vector<32xi8>\n      vector.store %header,%dst[0]:vector<{header}xi8>,view<{stride}xi8>\n      vector.store %codes,%dst[{header}]:vector<32xi8>,view<{stride}xi8>\n    }}\n  }}"
                )
            out.end()
        # Move rodata declarations out of the authored initialization functions.
        declarations = [
            line for line in out.lines if line.startswith("global.rodata.def")
        ]
        out.lines = [
            line for line in out.lines if not line.startswith("global.rodata.def")
        ]
        out.lines = declarations + out.lines
        inputs = [
            h.F((c % 7 - 2 + row) / 32) if row < active else math.nan
            for row in range(capacity)
            for c in range(E)
        ]
        weights = [h.F((slot + 1) / 36) for row in range(capacity) for slot in range(8)]
        if invalid:
            for slot, expert in enumerate(selected):
                if expert < 0 or expert >= 128:
                    weights[slot] = math.nan
        ids = selected * active + [-13] * ((capacity - active) * 8)
        expected = []
        for row in range(active):
            per_expert = {}
            for expert in (0, 17, 127):
                projections = [
                    h.F(
                        math.fsum(
                            inputs[row * E + c] * logical["gate_up", expert, p][c]
                            for c in range(E)
                        )
                        * (outer_g[expert] if tag == 40 else 1)
                    )
                    for p in range(8)
                ]
                situ = []
                for c in range(F):
                    g, u = projections[c % 4], projections[4 + c % 4]
                    sigmoid = 1 / (1 + math.exp(-g))
                    # Independent F32 activation; no F16 staging in decode.
                    v = h.F(4 * math.tanh(g / 4) * sigmoid * 25 * math.tanh(u / 25))
                    situ.append(v)
                per_expert[expert] = [
                    h.F(
                        math.fsum(
                            situ[c] * logical["down", expert, p][c] for c in range(F)
                        )
                        * (outer_d[expert] if tag == 40 else 1)
                    )
                    for p in range(4)
                ]
            for c in range(E):
                value = 0.0
                for slot, expert in enumerate(selected):
                    if not 0 <= expert < 128:
                        continue
                    value = h.fmadd(
                        weights[row * 8 + slot], per_expert[expert][c % 4], value
                    )
                expected.append(value)
        expected.extend([0.0] * ((capacity - active) * E))
        data = {
            "count": packed([count, 0, 0], "i"),
            "input": packed(inputs),
            "ids": packed(ids, "i"),
            "weights": packed(weights),
            "gate_up_scale": packed([outer_g.get(e, math.nan) for e in range(128)]),
            "down_scale": packed([outer_d.get(e, math.nan) for e in range(128)]),
            "reference": packed(expected),
        }
        for key, blob in data.items():
            raw.blob_initializer(out, name + "." + key, [(0, blob)])
        args = [
            "count",
            "input",
            "ids",
            "weights",
            "gate_up",
            "down",
            "gate_up_scale",
            "down_scale",
            "output",
        ]
        out.func(name + ".init", args)
        for key in args[:-1]:
            out.add(
                f"  func.call @{name}.{key + '_init' if key in ('gate_up','down') else key}(%{key}):(buffer)"
            )
        out.end()
        out.func(name + ".expected", args)
        out.add(f"  func.call @{name}.reference(%output):(buffer)")
        out.end()
        out.command(
            name + ".actual",
            args,
            f"""  %T=index.constant {capacity}:index
  %G=index.constant {gate_up_bytes}:index
  %D=index.constant {down_bytes}:index
  %nv=scalar.constant {str(tag==40).lower()}:i1
  %origin=index.constant 0:offset
  %g=buffer.view %gate_up[%origin]:buffer -> view<[%G]xi8>
  %d=buffer.view %down[%origin]:buffer -> view<[%D]xi8>
  template.apply<@llm.ffn.direct_situ_experts>(%nv,%G,%D,%count,%input,%ids,%weights,%g,%d,%gate_up_scale,%down_scale,%output):(i1,index,index,buffer,buffer,buffer,buffer,view<[%G]xi8>,view<[%D]xi8>,buffer,buffer,buffer)""",
        )
        tensors = [
            (key, len(data[key]), "i8", 99)
            for key in args[:-1]
            if key not in ("gate_up", "down")
        ]
        tensors = [
            (
                key,
                (
                    gate_up_bytes
                    if key == "gate_up"
                    else down_bytes if key == "down" else len(data[key])
                ),
                "i8",
                99,
            )
            for key in args[:-1]
        ] + [("output", capacity * E, "f32", -13.0)]
        out.scenario(
            name,
            tensors,
            ["output"],
            approx={"output": (1e-4, 5e-4)} if active and invalid != "all" else {},
        )
        if active and not invalid:
            out.add(f"check.benchmark<@{name}> @bench_{name}")
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
