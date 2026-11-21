#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Independent binary64 oracles for local/chained, wave and cross-wave sums."""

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


def pack(values, fmt):
    return struct.pack("<" + fmt * len(values), *values)


def main():
    paths = {Path(p).name: p for p in sys.argv[1:-1]}
    h = load(paths["fixtures.py"], "helpers")
    raw = load(paths["real_weight_fixtures.py"], "raw")
    out = h.Emit()
    out.add(
        """func.decl @llm.platform.gfx11.dot32_f32_accumulate(%x:vector<32xf32>,%w:vector<32xf32>,%init:f32)->(f32)
func.decl @llm.platform.gfx11.dot_f32_subgroup_sum(%local:f32)->(f32)
template.decl @llm.platform.gfx11.dot_f32_wave_sum(%W:index,%parts:view<[%W]x8xf32>,%r:index)->(f32)
target.decl @llm.platform.experts.wave32"""
    )
    for waves in (1, 2, 3, 4):
        for exact in (True, False):
            n = waves * 32
            name = f"dot_w{waves}_" + ("exact" if exact else "general")
            x = [
                h.F(((i * 3) % 13 - 6) / (8 if exact else 11.03))
                for i in range(2 * n * 32)
            ]
            w = [
                h.F(((i * 7) % 17 - 8) / (16 if exact else 13.17))
                for i in range(2 * n * 32)
            ]
            initials = [h.F((i % 5 - 2) / (4 if exact else 7.23)) for i in range(n)]
            if not exact:
                # Cancellation and tiny normal values, independent of reductions.
                for i in range(0, len(x), 19):
                    x[i] = h.F(1e-15 if i % 2 else -1e-15)
            terms = [
                [initials[t]]
                + [
                    x[c * n * 32 + t * 32 + k] * w[c * n * 32 + t * 32 + k]
                    for c in range(2)
                    for k in range(32)
                ]
                for t in range(n)
            ]
            all_terms = (
                terms
                + [
                    [v for row in terms[a * 32 : (a + 1) * 32] for v in row]
                    for a in range(waves)
                ]
                + [[v for row in terms for v in row]]
            )
            expected = [math.fsum(v) for v in all_terms]
            sizes = {
                "x": len(x) * 4,
                "w": len(w) * 4,
                "initial": n * 4,
                "output": len(expected) * 8,
            }
            for key, values, fmt in [
                ("x", x, "f"),
                ("w", w, "f"),
                ("initial", initials, "f"),
                ("reference", expected, "d"),
            ]:
                raw.blob_initializer(out, name + "." + key, [(0, pack(values, fmt))])
            args = ["x", "w", "initial", "output"]
            out.func(name + ".init", args)
            for k in args[:-1]:
                out.add(f"  func.call @{name}.{k}(%{k}):(buffer)")
            out.end()
            out.func(name + ".expected", args)
            out.add(f"  func.call @{name}.reference(%output):(buffer)")
            out.end()
            out.add(
                f"""kernel.def target(@llm.platform.experts.wave32) @{name}.kernel() {{
  %one=index.constant 1:index
  %threads=index.constant {n}:index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%threads,%one,%one):index
}} launch(%x:buffer,%w:buffer,%initial:buffer,%output:buffer) {{
  %tid=kernel.workitem.id<x>:index
  %wave=kernel.subgroup.id:index
  %lane=kernel.subgroup.lane.id:index
  %z=index.constant 0:index
  %r=index.constant 7:index
  %W=index.constant {waves}:index
  %local_at=index.constant {n}:index
  %cross_at=index.constant {n+waves}:index
  %origin=index.constant 0:offset
  %second=index.constant {n*32*4}:offset
  %x0=buffer.view %x[%origin]:buffer -> view<{n}x32xf32>
  %w0=buffer.view %w[%origin]:buffer -> view<{n}x32xf32>
  %x1=buffer.view %x[%second]:buffer -> view<{n}x32xf32>
  %w1=buffer.view %w[%second]:buffer -> view<{n}x32xf32>
  %iv=buffer.view %initial[%origin]:buffer -> view<{n}xf32>
  %ov=buffer.view %output[%origin]:buffer -> view<{n+waves+1}xf64>
  %a0=vector.load %x0[%tid,%z]:view<{n}x32xf32> -> vector<32xf32>
  %b0=vector.load %w0[%tid,%z]:view<{n}x32xf32> -> vector<32xf32>
  %a1=vector.load %x1[%tid,%z]:view<{n}x32xf32> -> vector<32xf32>
  %b1=vector.load %w1[%tid,%z]:view<{n}x32xf32> -> vector<32xf32>
  %init=view.load %iv[%tid]:view<{n}xf32> -> f32
  %first=func.call @llm.platform.gfx11.dot32_f32_accumulate(%a0,%b0,%init):(vector<32xf32>,vector<32xf32>,f32) -> (f32)
  %local=func.call @llm.platform.gfx11.dot32_f32_accumulate(%a1,%b1,%first):(vector<32xf32>,vector<32xf32>,f32) -> (f32)
  %value64=scalar.extf %local:f32 to f64
  view.store %value64,%ov[%tid]:f64,view<{n+waves+1}xf64>
  %sum=func.call @llm.platform.gfx11.dot_f32_subgroup_sum(%local):(f32) -> (f32)
  %bytes=index.constant {waves*8*4}:offset
  %partials=buffer.alloca<workgroup> align(16) %bytes:buffer
  %pv=buffer.view %partials[%origin]:buffer -> view<{waves}x8xf32>
  %leader=index.cmp eq,%lane,%z:index
  scf.if %leader {{
    view.store %sum,%pv[%wave,%r]:f32,view<{waves}x8xf32>
    %at=index.add %local_at,%wave:index
    %sum64=scalar.extf %sum:f32 to f64
    view.store %sum64,%ov[%at]:f64,view<{n+waves+1}xf64>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %first_thread=index.cmp eq,%tid,%z:index
  scf.if %first_thread {{
    %all=template.apply<@llm.platform.gfx11.dot_f32_wave_sum>(%W,%pv,%r):(index,view<{waves}x8xf32>,index) -> (f32)
    %all64=scalar.extf %all:f32 to f64
    view.store %all64,%ov[%cross_at]:f64,view<{n+waves+1}xf64>
  }}
  kernel.return
}}"""
            )
            out.command(
                name + ".actual",
                args,
                f"  kernel.launch @{name}.kernel(%x,%w,%initial,%output):(buffer,buffer,buffer,buffer)",
            )
            # F64 output guards use eight-byte elements, unlike the F32 helper.
            m = len(expected)
            out.add(
                f"check.scenario @{name} {{\n  check.trial[1](%trial:index,%entropy:check.entropy) {{"
            )
            for k in args[:-1]:
                out.add(f"    %{k}=check.generate.fill value(99):tensor<{sizes[k]}xi8>")
            out.add(
                f"""    %owner=check.generate.fill value(-99.0):tensor<{m+4}xf64>
    %output=check.tensor.view %owner offset(16):tensor<{m+4}xf64> -> tensor<{m}xf64>
    %prefix=check.tensor.view %owner offset(0):tensor<{m+4}xf64> -> tensor<2xf64>
    %suffix=check.tensor.view %owner offset({8*(m+2)}):tensor<{m+4}xf64> -> tensor<2xf64>"""
            )
            ty = (
                ", ".join(f"tensor<{sizes[k]}xi8>" for k in args[:-1])
                + f", tensor<{m}xf64>"
            )
            out.add(
                f"    check.generate<@{name}.init>(%x,%w,%initial,%output):({ty}) -> ()"
            )
            for i in range(m):
                out.add(
                    f"    %o{i}=check.tensor.view %output offset({8*i}):tensor<{m}xf64> -> tensor<1xf64>"
                )
            out.add(
                f"    check.compare<@{name}.actual,@{name}.expected>(%x,%w,%initial,%output):({ty}) -> () {{"
            )
            for k in args[:-1]:
                out.add(
                    f"      check.expect.bitwise actual(%{k}) expected(%{k}):tensor<{sizes[k]}xi8>"
                )
            for i, v in enumerate(all_terms):
                if exact:
                    out.add(
                        f"      check.expect.bitwise actual(%o{i}) expected(%o{i}):tensor<1xf64>"
                    )
                else:
                    out.add(
                        f"      check.expect.approximate actual(%o{i}) expected(%o{i}) atol({1e-5+1e-5*math.fsum(map(abs,v))}) rtol(0.0) nan(same):tensor<1xf64>,tensor<1xf64>"
                    )
            for k in ["prefix", "suffix"]:
                out.add(
                    f"      check.expect.bitwise actual(%{k}) expected(%{k}):tensor<2xf64>"
                )
            out.add("    }\n  }\n  check.return\n}")
    Path(sys.argv[-1]).write_text("\n".join(out.lines))


if __name__ == "__main__":
    main()
