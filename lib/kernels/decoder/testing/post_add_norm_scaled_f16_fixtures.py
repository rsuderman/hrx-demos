#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent scale, half-packet and residual checks for fused Gemma4 preparation."""

from pathlib import Path
import sys

HEADER = """kernel.decl @llm.decoder.rmsnorm_active(%rows:index,%width:index) launch(%rows:index,%width:index,%epsilon:f32,%count:buffer,%input:buffer,%gamma:buffer,%output:buffer)
kernel.decl @llm.decoder.residual(%rows:index,%width:index) launch(%width:index,%count:buffer,%source:buffer,%residual:buffer)
kernel.decl @llm.rmsnorm.post_add_scaled_f16(%capacity:index,%padded:index,%width:index) launch(%capacity:index,%padded:index,%width:index,%epsilon:f32,%count:buffer,%delta:buffer,%post_gamma:buffer,%residual:buffer,%gamma:buffer,%scales:buffer,%output:buffer)
kernel.decl @llm.projection.prepare_scaled_f16(%capacity:index,%padded:index,%width:index) launch(%capacity:index,%padded:index,%width:index,%origin:offset,%count:buffer,%input:buffer,%scales:buffer,%output:buffer)

kernel.def @fixture.reset_residual(%length:index) {
  %one = index.constant 1 : index
  %threads = index.constant 256 : index
  %bias = index.constant 255 : index
  %rounded = index.add %length,%bias : index
  %groups = index.div %rounded,%threads : index
  kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one) : index
} launch(%length:index,%original:buffer,%residual:buffer) {
  %g = kernel.workgroup.id<x> : index
  %lane = kernel.workitem.id<x> : index
  %threads = index.constant 256 : index
  %base = index.mul %g,%threads : index
  %i = index.add %base,%lane : index
  %inside = index.cmp ult, %i,%length : index
  scf.if %inside {
    %origin = index.constant 0 : offset
    %src = buffer.view %original[%origin] : buffer -> view<[%length]xf32>
    %dst = buffer.view %residual[%origin] : buffer -> view<[%length]xf32>
    %value = view.load %src[%i] : view<[%length]xf32> -> f32
    view.store %value,%dst[%i] : f32,view<[%length]xf32>
  }
  kernel.return
}
"""


def reset_fixture(elements, buffers, inputs, benchmark):
    if not benchmark:
        return ""
    # Each timed trial restores the same residual instead of repeatedly adding
    # a contribution into an already-mutated binding.
    buffers.append(("original", "f32", elements, -92.0))
    inputs["original"] = inputs["residual"]
    return f"""  %length = index.constant {elements} : index
  kernel.launch @fixture.reset_residual[%length](%length,%original,%residual) : [index](index,buffer,buffer)
"""


def scaled_fixture(prep, label, rows, padded, width, active, benchmark=False):
    elements = rows * width
    physical = padded * width
    n = active if 0 <= active <= rows else 0
    # RMS(±1) and RMS(±2) have exact inverse factors. A large gamma
    # gives nontrivial power-of-two scale and exact half-byte witnesses.
    basis = [(-1.0 if (i // width + i % width) % 2 else 1.0) for i in range(elements)]
    gamma = [65536.0 if i % 9 == 0 else float(i % 29 + 1) for i in range(width)]
    residual = [
        value * (2.0 if i < n * width else 1.0) for i, value in enumerate(basis)
    ]
    expected = [basis[i] * gamma[i % width] / 8 for i in range(n * width)]
    expected += [0.0] * (physical - n * width)
    scales = [0.125, 8.0] * n + [0.0, 0.0] * (padded - n)
    buffers = [
        ("count", "i32", 3, 97),
        ("delta", "f32", elements, -11.0),
        ("post_gamma", "f32", width, -13.0),
        ("residual", "f32", elements, -19.0),
        ("gamma", "f32", width, -205.0),
        ("packed", "f16", physical, -17.0),
        ("scales", "f32", padded * 2, -81.0),
    ]
    inputs = {
        "count": prep.bytes_of([active, 421, -507], "i"),
        "delta": prep.bytes_of(basis, "f"),
        "post_gamma": prep.bytes_of([1.0] * width, "f"),
        "residual": prep.bytes_of(basis, "f"),
        "gamma": prep.bytes_of(gamma, "f"),
    }
    outputs = {
        "residual": prep.bytes_of(residual, "f"),
        "packed": prep.bytes_of(expected, "e"),
        "scales": prep.bytes_of(scales, "f"),
    }
    base = reset_fixture(elements, buffers, inputs, benchmark)
    base += f"""  %rows = index.constant {rows} : index
  %padded = index.constant {padded} : index
  %width = index.constant {width} : index
  %epsilon = scalar.constant 0.0 : f32
"""
    legacy = base + f"""  %bytes = index.constant {elements * 4} : offset
  %zero = index.constant 0 : offset
  %norm = buffer.alloca<global> align(256) %bytes : buffer
  %post = buffer.alloca<global> align(256) %bytes : buffer
  kernel.launch @llm.decoder.rmsnorm_active[%rows,%width](%rows,%width,%epsilon,%count,%delta,%post_gamma,%post) : [index,index](index,index,f32,buffer,buffer,buffer,buffer)
  kernel.launch @llm.decoder.residual[%rows,%width](%width,%count,%post,%residual) : [index,index](index,buffer,buffer,buffer)
  kernel.launch @llm.decoder.rmsnorm_active[%rows,%width](%rows,%width,%epsilon,%count,%residual,%gamma,%norm) : [index,index](index,index,f32,buffer,buffer,buffer,buffer)
  kernel.launch @llm.projection.prepare_scaled_f16[%rows,%padded,%width](%rows,%padded,%width,%zero,%count,%norm,%scales,%packed) : [index,index,index](index,index,index,offset,buffer,buffer,buffer,buffer)
"""
    fused = (
        base
        + """  kernel.launch @llm.rmsnorm.post_add_scaled_f16[%rows,%padded,%width](%rows,%padded,%width,%epsilon,%count,%delta,%post_gamma,%residual,%gamma,%scales,%packed) : [index,index,index](index,index,index,f32,buffer,buffer,buffer,buffer,buffer,buffer,buffer)
"""
    )
    return "".join(
        prep.scenario(
            f"post_add_{label}_{role}",
            buffers,
            inputs,
            outputs,
            body,
            benchmark=benchmark,
        )
        for role, body in (("legacy", legacy), ("fused", fused))
    )


def main():
    *helpers, output = sys.argv[1:]
    helper = next(
        Path(path)
        for path in helpers
        if path.endswith("/preparation_subjects_fixtures.py")
    )
    sys.path.insert(0, str(helper.parent))
    import preparation_subjects_fixtures as prep

    text = [HEADER]
    for n in (-1, 0, 1, 6, 7, 8):
        label = f"scaled_c7_n{n}".replace("-", "m")
        text.append(scaled_fixture(prep, label, 7, 11, 256, n))
    text.append(scaled_fixture(prep, "scaled_p17", 17, 64, 1536, 17, benchmark=True))
    Path(output).write_text("".join(text))


if __name__ == "__main__":
    main()
