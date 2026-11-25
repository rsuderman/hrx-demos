#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Independent ready-LDS pair anchors, seeds, chains and rejected policies."""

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


def main():
    paths = {Path(p).name: p for p in sys.argv[1:-1]}
    h = load(paths["fixtures.py"], "pair_helpers")
    raw = load(paths["real_weight_fixtures.py"], "pair_raw")
    out = h.Emit()
    ret = "vector<8xf32>,vector<8xf32>,vector<8xf32>,vector<8xf32>"
    out.add(
        "target.decl @llm.platform.projection.scaled_f16.wave32\ntemplate.decl @llm.platform.gfx11.mma_f16_pair_16x32x64(%L:index,%G:index,%U:index,%depth:index,%factor:index,%lhs:view<16x[%L]xf16>,%gate:view<32x[%G]xf16>,%up:view<32x[%U]xf16>,%g0:vector<8xf32>,%g1:vector<8xf32>,%u0:vector<8xf32>,%u1:vector<8xf32>)->("
        + ret
        + ")"
    )
    negative = "--negative" in sys.argv
    profiles = [(80, 88, 96, 1, f, 2) for f in range(1, 5)] + [
        (64, 64, 64, 1, 4, 2),
        (256, 256, 256, 1, 4, 1),
    ]
    if negative:
        profiles = [
            (80, 88, 96, 0, 4, 2),
            (80, 88, 96, 2, 4, 2),
            (80, 88, 96, 1, 0, 2),
            (80, 88, 96, 1, 5, 2),
            (56, 88, 96, 1, 4, 2),
            (80, 70, 96, 1, 4, 2),
            (80, 88, 264, 1, 4, 2),
        ]
    for serial, (L, G, U, depth, factor, waves) in enumerate(profiles):
        name = ("reject_pair_" if negative else "paired_motif_") + str(serial)
        arrays = {
            "left": [
                ((r * 3 + k) % 11 - 5) / 8 if k < 64 else math.nan
                for r in range(waves * 16)
                for k in range(L)
            ],
            "gate": [
                ((r * 7 + k) % 9 - 4) / 16 if k < 64 else math.nan
                for r in range(waves * 32)
                for k in range(G)
            ],
            "up": [
                ((r * 5 + k * 3) % 13 - 6) / 32 if k < 64 else math.nan
                for r in range(waves * 32)
                for k in range(U)
            ],
        }
        for key in ("first_gate", "first_up", "second_gate", "second_up"):
            arrays[key] = []
            is_up = key.endswith("up")
            repeat = 2 if key.startswith("second") else 1
            stride = U if is_up else G
            weight = arrays["up" if is_up else "gate"]
            for row in range(waves * 16):
                for col in range(32):
                    wr = row // 16 * 32 + col
                    seed = (
                        (0.75 if col < 16 else -1.0)
                        if is_up
                        else (0.25 if col < 16 else -0.5)
                    )
                    dot = math.fsum(
                        arrays["left"][row * L + k] * weight[wr * stride + k]
                        for k in range(min(64, L, G, U))
                    )
                    arrays[key].append(h.F(seed + repeat * dot))
        for key, values in arrays.items():
            fmt = "e" if key in ("left", "gate", "up") else "f"
            raw.blob_initializer(
                out,
                name + "." + key,
                [(0, struct.pack("<" + fmt * len(values), *values))],
            )
        args = list(arrays)
        out.add(
            f"""kernel.def target(@llm.platform.projection.scaled_f16.wave32) @{name}.kernel() {{
  %one=index.constant 1:index
  %threads=index.constant {waves*32}:index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%threads,%one,%one):index
}} launch("""
            + ",".join("%" + a + ":buffer" for a in args)
            + """) {
  %o=index.constant 0:offset
  %z=index.constant 0:index
  %c16=index.constant 16:index
  %c32=index.constant 32:index
"""
            + f"  %L=index.constant {L}:index\n  %G=index.constant {G}:index\n  %U=index.constant {U}:index\n  %depth=index.constant {depth}:index\n  %factor=index.constant {factor}:index\n  %threads=index.constant {waves*32}:index\n  %thread=kernel.workitem.id<x>:index"
        )
        for key, stride, rows in [("left", L, 16), ("gate", G, 32), ("up", U, 32)]:
            size = waves * rows * stride
            out.add(f"""  %{key}_bytes=index.constant {size*2}:offset
  %{key}_elements=index.constant {size}:index
  %{key}_storage=buffer.alloca<workgroup> align(16) %{key}_bytes:buffer
  %{key}_global=buffer.view %{key}[%o]:buffer -> view<{size}xf16>
  %{key}_lds=buffer.view %{key}_storage[%o]:buffer -> view<{size}xf16>
  scf.for %{key}_i0=[%thread to %{key}_elements step %threads] {{
    %{key}_i=index.assume %{key}_i0 [range(%{key}_i0,0,{size-1})]:index
    %{key}_v=view.load %{key}_global[%{key}_i]:view<{size}xf16> -> f16
    view.store %{key}_v,%{key}_lds[%{key}_i]:f16,view<{size}xf16>
  }}""")
        out.add(f"""  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %wave0=kernel.subgroup.id:index
  %wave=index.assume %wave0 [range(%wave0,0,{waves-1})]:index
  %left_stride=index.constant {16*L*2}:offset
  %gate_stride=index.constant {32*G*2}:offset
  %up_stride=index.constant {32*U*2}:offset
  %out_stride=index.constant {16*32*4}:offset
  %lo=index.scale %wave,%left_stride:index,offset -> offset
  %go=index.scale %wave,%gate_stride:index,offset -> offset
  %uo=index.scale %wave,%up_stride:index,offset -> offset
  %oo=index.scale %wave,%out_stride:index,offset -> offset
  %lhs=buffer.view %left_storage[%lo]:buffer -> view<16x{L}xf16>
  %gate_tile=buffer.view %gate_storage[%go]:buffer -> view<32x{G}xf16>
  %up_tile=buffer.view %up_storage[%uo]:buffer -> view<32x{U}xf16>""")
        for i, seed in enumerate([0.25, -0.5, 0.75, -1.0]):
            out.add(
                f"  %seed{i}=vector.splatf {seed}:vector<8xf32>\n  %init{i}=vector.fragment<init> %seed{i} shape [%c16,%c16]:vector<8xf32>"
            )
        for stage, prefix, initials in [
            (1, "first", ["%init" + str(i) for i in range(4)]),
            (2, "second", ["%a" + str(i) for i in range(4)]),
        ]:
            names = ["%a" + str(i) if stage == 1 else "%b" + str(i) for i in range(4)]
            out.add(
                "  "
                + ",".join(names)
                + "=template.apply<@llm.platform.gfx11.mma_f16_pair_16x32x64>(%L,%G,%U,%depth,%factor,%lhs,%gate_tile,%up_tile,"
                + ",".join(initials)
                + "):(index,index,index,index,index,view<16x"
                + str(L)
                + "xf16>,view<32x"
                + str(G)
                + "xf16>,view<32x"
                + str(U)
                + "xf16>,"
                + ret
                + ")->("
                + ret
                + ")"
            )
            for operand, idx in [("gate", 0), ("up", 2)]:
                target = prefix + "_" + operand
                out.add(
                    f"  %{target}_view=buffer.view %{target}[%oo]:buffer -> view<16x32xf32>"
                )
                for col, var in [("%z", names[idx]), ("%c16", names[idx + 1])]:
                    out.add(
                        f"  vector.fragment.store<result> {var},%{target}_view[%z,{col}] shape [%c16,%c16]:vector<8xf32>,view<16x32xf32>"
                    )
        out.add("  kernel.return\n}")
        out.func(name + ".init", args)
        for key in args[:3]:
            out.add(f"  func.call @{name}.{key}(%{key}):(buffer)")
        out.end()
        out.func(name + ".expected", args)
        for key in args[3:]:
            out.add(f"  func.call @{name}.{key}(%{key}):(buffer)")
        out.end()
        out.command(
            name + ".actual",
            args,
            "  kernel.launch @"
            + name
            + ".kernel("
            + ",".join("%" + a for a in args)
            + "):("
            + ",".join("buffer" for a in args)
            + ")",
        )
        out.scenario(
            name,
            [
                (
                    (a, len(v) * 2, "i8", 99)
                    if a in args[:3]
                    else (a, len(v), "f32", -99.0)
                )
                for a, v in arrays.items()
            ],
            args[3:],
            approx={key: (1e-5, 1e-5) for key in args[3:]},
        )
        if not negative:
            out.add(f"check.benchmark<@{name}> @bench_{name}")
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
