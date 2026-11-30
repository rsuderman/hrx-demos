#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Independent A*B^T anchors for per-instance policies and padded LDS views."""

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


def packed(values, fmt):
    return struct.pack("<" + fmt * len(values), *values)


def main():
    paths = {Path(p).name: p for p in sys.argv[1:-1]}
    h = load(paths["fixtures.py"], "mma_helpers")
    raw = load(paths["real_weight_fixtures.py"], "mma_raw")
    out = h.Emit()
    out.add(
        "template.decl @llm.platform.gfx11.mma_f16_16x32x64(%L:index,%R:index,%depth:index,%factor:index,%lhs:view<16x[%L]xf16>,%rhs:view<32x[%R]xf16>,%a0:vector<8xf32>,%a1:vector<8xf32>) -> (vector<8xf32>,vector<8xf32>)\ntarget.decl @llm.platform.projection.scaled_f16.wave32"
    )
    out.add(
        "template.decl @llm.platform.gfx11.mma_f16_16x32x64_nonnegative_parts(%L:index,%R:index,%depth:index,%factor:index,%lhs:view<16x[%L]xf16>,%rhs:view<32x[%R]xf16>,%a0:vector<8xf32>,%a1:vector<8xf32>) -> (vector<8xf32>,vector<8xf32>)"
    )
    profiles = [
        (80, 88, 1, 4, 2, 2),
        (64, 64, 1, 1, 4, 3),
        (112, 120, 3, 2, 2, 1),
        (256, 256, 4, 4, 1, 4),
        (56, 88, 1, 4, 2, 2),
        (80, 88, 0, 4, 2, 2),
        (80, 88, 1, 0, 2, 2),
    ]
    negative = "--negative" in sys.argv
    if negative:
        profiles = profiles[4:]
    else:
        profiles = profiles[:4]
        # Every literal policy must resolve, including the non-default cells.
        profiles += [
            (80, 88, depth, factor, depth, factor + 1)
            for depth in range(1, 5)
            for factor in (1, 3)
        ]
    cases = [
        (f"reject_{i}" if negative else f"motif_{i}", profile, 2, False)
        for i, profile in enumerate(profiles)
    ]
    if not negative:
        # Same maintained arithmetic, staged operands and observable first result.
        # Two calls control bounded repetition; eight calls form a live chain.
        cases += [
            (
                f"motif_d{depth}_u{factor}_repeat{repeat}",
                (80, 88, depth, factor, depth, factor),
                repeat,
                True,
            )
            for depth, factor in ((1, 4), (2, 1))
            for repeat in (2, 8)
        ]
    if not negative:
        cases += [
            (name, (80, 88, 1, 4, 1, 4), 2, name == "motif_nonnegative_parts")
            for name in (
                "motif_nonnegative_parts",
                "motif_nonnegative_parts_q5_cancel",
                "motif_nonnegative_parts_q8_cancel",
                "motif_nonnegative_parts_q5_neg_a_cancel",
                "motif_nonnegative_parts_q8_neg_a_cancel",
                "motif_nonnegative_parts_q5_single0",
                "motif_nonnegative_parts_q5_single31",
                "motif_nonnegative_parts_q8_single0",
                "motif_nonnegative_parts_q8_single31",
            )
        ]
    for name, (left_stride, right_stride, d0, u0, d1, u1), repeat, benchmark in cases:
        explicit = name.startswith("motif_nonnegative_parts")
        motif = (
            "llm.platform.gfx11.mma_f16_16x32x64_nonnegative_parts"
            if explicit
            else "llm.platform.gfx11.mma_f16_16x32x64"
        )
        cancellation = name.endswith("_cancel")
        single = "_single" in name
        seed = 0.0 if cancellation or single else 0.25
        left = [
            ((r * 3 + k) % 11 - 5) / 8 if k < 64 else math.nan
            for r in range(32)
            for k in range(left_stride)
        ]
        right = [
            ((r * 7 + k) % 9 - 4) / 16 if k < 64 else math.nan
            for r in range(64)
            for k in range(right_stride)
        ]
        if cancellation or single:
            hx, hy, ha, hb = (
                (6144.0, 10920.0, -0.333251953125, 0.1875)
                if "_q5_" in name
                else (7592.0, 10920.0, -2.666015625, 1.853515625)
            )
            left = [
                (hx if k == 0 else hy if k == 31 else 0.0) if k < 64 else math.nan
                for row in range(32)
                for k in range(left_stride)
            ]
            if "_neg_a_" in name:
                hx, hy = -hx, -hy
                left = [
                    (hx if k == 0 else hy if k == 31 else 0.0) if k < 64 else math.nan
                    for row in range(32)
                    for k in range(left_stride)
                ]
            tag = 6 if "_q5_" in name else 8
            scales = [
                struct.unpack("<e", struct.pack("<H", bits))[0]
                for bits in (0x2555, 0xA492)
            ]
            center, levels = (16, 32) if tag == 6 else (128, 256)
            wire_row = [
                struct.unpack(
                    "<e",
                    struct.pack(
                        "<e",
                        (((k % 32) * 7 + (k // 32) * 5) % levels - center)
                        * scales[k // 32],
                    ),
                )[0]
                for k in range(64)
            ]
            assert wire_row[0] == ha and wire_row[31] == hb
            right = [
                wire_row[k] if k < 64 else math.nan
                for row in range(64)
                for k in range(right_stride)
            ]
            assert hx * ha + hy * hb == 0.0
            if single:
                selected = 0 if name.endswith("single0") else 31
                left = [
                    (
                        (
                            hx
                            if k == selected == 0
                            else hy if k == selected == 31 else 0.0
                        )
                        if k < 64
                        else math.nan
                    )
                    for row in range(32)
                    for k in range(left_stride)
                ]
        first, second = [], []
        for row in range(32):
            for col in range(32):
                rhs = row // 16 * 32 + col
                dot = (
                    0.0
                    if negative
                    else math.fsum(
                        left[row * left_stride + k] * right[rhs * right_stride + k]
                        for k in range(64)
                    )
                )
                first.append(h.F(seed + dot))
                second.append(h.F(seed + repeat * dot))
        for key, values, fmt in [
            ("left", left, "e"),
            ("right", right, "e"),
            ("first", first, "f"),
            ("second", second, "f"),
        ]:
            raw.blob_initializer(out, name + "." + key, [(0, packed(values, fmt))])
        chain = ""
        final0, final1 = "%s0", "%s1"
        for invocation in range(2, repeat):
            next0, next1 = f"%chain{invocation}_0", f"%chain{invocation}_1"
            chain += f"  {next0},{next1}=template.apply<@{motif}>(%L,%R,%d1,%u1,%lhs,%rhs,{final0},{final1}):(index,index,index,index,view<16x[%L]xf16>,view<32x[%R]xf16>,vector<8xf32>,vector<8xf32>) -> (vector<8xf32>,vector<8xf32>)\n"
            final0, final1 = next0, next1
        out.add(
            f"""kernel.def target(@llm.platform.projection.scaled_f16.wave32) @{name}.kernel() {{
  %one=index.constant 1:index
  %threads=index.constant 64:index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%threads,%one,%one):index
}} launch(%left:buffer,%right:buffer,%first:buffer,%second:buffer) {{
  %o=index.constant 0:offset
  %z=index.constant 0:index
  %step=index.constant 64:index
  %c16=index.constant 16:index
  %c32=index.constant 32:index
  %L=index.constant {left_stride}:index
  %R=index.constant {right_stride}:index
  %d0=index.constant {d0}:index
  %u0=index.constant {u0}:index
  %d1=index.constant {d1}:index
  %u1=index.constant {u1}:index
  %left_bytes=index.constant {len(left)*2}:offset
  %right_bytes=index.constant {len(right)*2}:offset
  %left_elements=index.constant {len(left)}:index
  %right_elements=index.constant {len(right)}:index
  %left_stage=buffer.alloca<workgroup> align(16) %left_bytes:buffer
  %right_stage=buffer.alloca<workgroup> align(16) %right_bytes:buffer
  %lv=buffer.view %left[%o]:buffer -> view<{len(left)}xf16>
  %rv=buffer.view %right[%o]:buffer -> view<{len(right)}xf16>
  %ls=buffer.view %left_stage[%o]:buffer -> view<{len(left)}xf16>
  %rs=buffer.view %right_stage[%o]:buffer -> view<{len(right)}xf16>
  %thread=kernel.workitem.id<x>:index
  scf.for %i0=[%thread to %left_elements step %step] {{
    %i=index.assume %i0 [range(%i0,0,{len(left)-1})]:index
    %value=view.load %lv[%i]:view<{len(left)}xf16> -> f16
    view.store %value,%ls[%i]:f16,view<{len(left)}xf16>
  }}
  scf.for %i0=[%thread to %right_elements step %step] {{
    %i=index.assume %i0 [range(%i0,0,{len(right)-1})]:index
    %value=view.load %rv[%i]:view<{len(right)}xf16> -> f16
    view.store %value,%rs[%i]:f16,view<{len(right)}xf16>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %wave0=kernel.subgroup.id:index
  %wave=index.assume %wave0 [range(%wave0,0,1)]:index
  %left_wave_bytes=index.constant {16*left_stride*2}:offset
  %right_wave_bytes=index.constant {32*right_stride*2}:offset
  %output_wave_bytes=index.constant {16*32*4}:offset
  %lo=index.scale %wave,%left_wave_bytes:index,offset -> offset
  %ro=index.scale %wave,%right_wave_bytes:index,offset -> offset
  %oo=index.scale %wave,%output_wave_bytes:index,offset -> offset
  %lhs=buffer.view %left_stage[%lo]:buffer -> view<16x[%L]xf16>
  %rhs=buffer.view %right_stage[%ro]:buffer -> view<32x[%R]xf16>
  %f=buffer.view %first[%oo]:buffer -> view<16x32xf32>
  %s=buffer.view %second[%oo]:buffer -> view<16x32xf32>
  %seed=vector.splatf {seed}:vector<8xf32>
  %initial=vector.fragment<init> %seed shape [%c16,%c16]:vector<8xf32>
  %f0,%f1=template.apply<@{motif}>(%L,%R,%d0,%u0,%lhs,%rhs,%initial,%initial):(index,index,index,index,view<16x[%L]xf16>,view<32x[%R]xf16>,vector<8xf32>,vector<8xf32>) -> (vector<8xf32>,vector<8xf32>)
  vector.fragment.store<result> %f0,%f[%z,%z] shape [%c16,%c16]:vector<8xf32>,view<16x32xf32>
  vector.fragment.store<result> %f1,%f[%z,%c16] shape [%c16,%c16]:vector<8xf32>,view<16x32xf32>
  %s0,%s1=template.apply<@{motif}>(%L,%R,%d1,%u1,%lhs,%rhs,%f0,%f1):(index,index,index,index,view<16x[%L]xf16>,view<32x[%R]xf16>,vector<8xf32>,vector<8xf32>) -> (vector<8xf32>,vector<8xf32>)
{chain}  vector.fragment.store<result> {final0},%s[%z,%z] shape [%c16,%c16]:vector<8xf32>,view<16x32xf32>
  vector.fragment.store<result> {final1},%s[%z,%c16] shape [%c16,%c16]:vector<8xf32>,view<16x32xf32>
  kernel.return
}}"""
        )
        args = ["left", "right", "first", "second"]
        out.func(name + ".init", args)
        for key in args[:2]:
            out.add(f"  func.call @{name}.{key}(%{key}):(buffer)")
        out.end()
        out.func(name + ".expected", args)
        for key in args[2:]:
            out.add(f"  func.call @{name}.{key}(%{key}):(buffer)")
        out.end()
        out.command(
            name + ".actual",
            args,
            f"  kernel.launch @{name}.kernel(%left,%right,%first,%second):(buffer,buffer,buffer,buffer)",
        )
        out.scenario(
            name,
            [
                ("left", len(left) * 2, "i8", 99),
                ("right", len(right) * 2, "i8", 99),
                ("first", 1024, "f32", -99.0),
                ("second", 1024, "f32", -99.0),
            ],
            ["first", "second"],
            approx={} if single else {"first": (1e-5, 1e-5), "second": (1e-5, 1e-5)},
        )
        if benchmark:
            out.add(f"check.benchmark<@{name}> @bench_{name}")
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
