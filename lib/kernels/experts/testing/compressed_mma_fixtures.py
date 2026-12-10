#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Frozen dyadic MMA anchors with distinct experts, rows, tiles and hole NaNs."""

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
    nv = load(paths["nvfp4_fixtures.py"], "mma_nv_reference")
    out = h.Emit(model_width=2304)
    config = load(paths["fixture_config.py"], "mma_projection_config")
    out.add(config.fixture_config(tokens=512))
    out.add(
        "kernel.decl @llm.platform.experts.compressed_mma(%R:index,%K:index,%N:index) launch(%R:index,%K:index,%N:index,%nv:i1,%tiles:buffer,%map:buffer,%input:buffer,%scales:buffer,%outer:buffer,%weight:buffer,%output:buffer)"
    )
    out.add(
        """func.decl @llm.experts.compressed_f16_values16(%weight:buffer,%origin:offset,%column:index,%nv:i1) -> (vector<16xf16>)
kernel.def @staging.check(%K:index,%stride:offset) {
  %one=index.constant 1:index
  %chunks=index.constant 512:index
  kernel.launch.config workgroups(%chunks,%one,%one) workgroup_size(%one,%one,%one):index
} launch(%K:index,%stride:offset,%nv:i1,%weight:buffer,%output:buffer) {
  %r0=kernel.workgroup.id<x>:index
  %r=index.assume %r0 [range(%r0,0,511)]:index
  %origin=index.scale %r,%stride:index,offset -> offset
  %zero=index.constant 0:index
  %step=index.constant 16:index
  %o=index.constant 0:offset
  %destination=buffer.view %output[%o]:buffer -> view<512x[%K]xf16>
  scf.for %c=[%zero to %K step %step] {
    %values=func.call @llm.experts.compressed_f16_values16(%weight,%origin,%c,%nv):(buffer,offset,index,i1) -> (vector<16xf16>)
    vector.store %values,%destination[%r,%c]:vector<16xf16>,view<512x[%K]xf16>
  }
  kernel.return
}"""
    )
    out.add(
        "kernel.decl @llm.platform.q8_scaled_f16_store(%R:index,%K:index,%N:index) launch(%R:index,%K:index,%N:index,%count:buffer,%input:buffer,%scales:buffer,%weight:buffer,%output:buffer)"
    )
    out.add(
        "template.decl @llm.projection.q8_matrix(%T:index,%K:index,%N:index,%B:index,%count:buffer,%input:buffer,%weight:view<[%B]xi8>,%output:buffer)"
    )
    for tag in (8, 40):
        for width in (1152, 2304):
            name = f"mma_tag{tag}_k{width}"
            rows, columns = 48, 128
            wire = bytearray()
            reference_weights = []
            for expert in range(4):
                for column in range(columns):
                    values = []
                    for block in range(width // (64 if tag == 40 else 32)):
                        if tag == 40:
                            scales = [
                                24 + ((expert + column + block + s) % 4)
                                for s in range(4)
                            ]
                            wire.extend(scales)
                            for s in range(4):
                                low = [
                                    (j + column + expert + block + s) % 16
                                    for j in range(8)
                                ]
                                high = [
                                    (15 - j + column + 2 * expert + block + s) % 16
                                    for j in range(8)
                                ]
                                wire.extend(a | (b << 4) for a, b in zip(low, high))
                                values.extend(
                                    struct.unpack(
                                        "<f", packed([nv.decoded(scales[s], code)], "I")
                                    )[0]
                                    for code in low + high
                                )
                        else:
                            scale = h.H(
                                (0.00137, 0.00219, 0.00371)[
                                    (expert + column + block) % 3
                                ]
                            )
                            codes = [
                                (j + 3 * column + expert + block) % 255 - 127
                                for j in range(32)
                            ]
                            wire.extend(packed([scale], "e"))
                            wire.extend(c % 256 for c in codes)
                            values.extend(
                                struct.unpack("<e", packed([c * scale], "e"))[0]
                                for c in codes
                            )
                    reference_weights.append(values)
            stage_name = name + "_staging"
            expected_half = packed([v for row in reference_weights for v in row], "e")
            raw.blob_initializer(out, stage_name + ".weight", [(0, bytes(wire))])
            raw.blob_initializer(out, stage_name + ".reference", [(0, expected_half)])
            out.func(stage_name + ".init", ["weight", "output"])
            out.add(f"  func.call @{stage_name}.weight(%weight):(buffer)")
            out.end()
            out.func(stage_name + ".expected", ["weight", "output"])
            out.add(f"  func.call @{stage_name}.reference(%output):(buffer)")
            out.end()
            stride = width // (64 if tag == 40 else 32) * (36 if tag == 40 else 34)
            out.command(
                stage_name + ".actual",
                ["weight", "output"],
                f"""  %K=index.constant {width}:index
  %stride=index.constant {stride}:offset
  %nv=scalar.constant {str(tag == 40).lower()}:i1
  kernel.launch @staging.check[%K,%stride](%K,%stride,%nv,%weight,%output):[index,offset](index,offset,i1,buffer,buffer)""",
            )
            out.scenario(
                stage_name,
                [
                    ("weight", len(wire), "i8", 99),
                    ("output", len(expected_half) // 4, "i32", -13),
                ],
                ["output"],
            )
            inverse_map = [-1 if r in (3, 18) or r >= 32 else r for r in range(rows)]
            inputs = [
                (math.nan if inverse_map[r] < 0 else ((c + r) % 7 - 3) / 4)
                for r in range(rows)
                for c in range(width)
            ]
            inverses = [float(2 ** (r % 3)) for r in range(rows)]
            metadata = [v for inverse in inverses for v in (1 / inverse, inverse)]
            outer = [(e + 1) / 4 for e in range(128)]
            expected = []
            for r in range(rows):
                expert = 1 if r < 16 else 3
                for column in range(columns):
                    value = 0.0
                    if inverse_map[r] >= 0:
                        w = reference_weights[expert * columns + column]
                        dot = math.fsum(
                            inputs[r * width + c] * w[c] for c in range(width)
                        )
                        value = h.F(
                            h.F(dot * inverses[r]) * (outer[expert] if tag == 40 else 1)
                        )
                    expected.append(value)
            data = {
                "tiles": packed([1, 3, -1], "i"),
                "map": packed(inverse_map, "i"),
                "input": packed(inputs, "e"),
                "scales": packed(metadata, "f"),
                "outer": packed(outer, "f"),
                "weight": bytes(wire),
                "reference": packed(expected, "f"),
            }
            for key, blob in data.items():
                raw.blob_initializer(out, name + "." + key, [(0, blob)])
            args = ["tiles", "map", "input", "scales", "outer", "weight", "output"]
            out.func(name + ".init", args)
            for key in args[:-1]:
                out.add(f"  func.call @{name}.{key}(%{key}):(buffer)")
            out.end()
            out.func(name + ".expected", args)
            out.add(f"  func.call @{name}.reference(%output):(buffer)")
            out.end()
            out.command(
                name + ".actual",
                args,
                f"""  %R=index.constant {rows}:index
  %K=index.constant {width}:index
  %N=index.constant {columns}:index
  %nv=scalar.constant {str(tag == 40).lower()}:i1
  kernel.launch @llm.platform.experts.compressed_mma[%R,%K,%N](%R,%K,%N,%nv,%tiles,%map,%input,%scales,%outer,%weight,%output):[index,index,index](index,index,index,i1,buffer,buffer,buffer,buffer,buffer,buffer,buffer)""",
            )
            tensors = [(key, len(data[key]), "i8", 99) for key in args[:-1]]
            tensors.append(("output", rows * columns, "f32", -13.0))
            # Staging is checked bitwise above. MMA F32 accumulation has a
            # separate budget, tighter than the reviewed expert-stage budgets.
            checks = h.Emit()
            checks.lines = []
            checks.scenario(name, tensors, ["output"], approx={"output": (1e-5, 1e-5)})
            holes = [
                (3 * columns, columns),
                (18 * columns, columns),
                (32 * columns, 16 * columns),
            ]
            for line in checks.lines:
                if line.startswith("    check.compare<"):
                    for start, size in holes:
                        out.add(
                            f"    %hole{start}=check.tensor.view %output offset({4*start}):tensor<{rows*columns}xf32> -> tensor<{size}xf32>"
                        )
                out.lines.append(line)
                if "check.expect.approximate actual(%output)" in line:
                    for start, size in holes:
                        out.add(
                            f"      check.expect.bitwise actual(%hole{start}) expected(%hole{start}):tensor<{size}xf32>"
                        )
            if tag == 8 and width == 2304:
                for dense_active in (0, 63, 65):
                    dense_name = f"dense_q8_k2304_r128_n{dense_active}"
                    dense_rows, active = 128, dense_active
                    dense_input = [
                        (math.nan if r >= active else ((c + r) % 7 - 3) / 4)
                        for r in range(dense_rows)
                        for c in range(width)
                    ]
                    dense_inverses = [
                        float(2 ** (r % 3)) if r < active else 0.0
                        for r in range(dense_rows)
                    ]
                    dense_metadata = [
                        v
                        for inverse in dense_inverses
                        for v in (1 / inverse if inverse else 0.0, inverse)
                    ]
                    dense_expected = []
                    for r in range(dense_rows):
                        for column in range(columns):
                            value = 0.0
                            if r < active:
                                w = reference_weights[column]
                                value = h.F(
                                    math.fsum(
                                        dense_input[r * width + c] * w[c]
                                        for c in range(width)
                                    )
                                    * dense_inverses[r]
                                )
                            dense_expected.append(value)
                    dense_data = {
                        "count": packed([active, 0, 0], "i"),
                        "input": packed(dense_input, "e"),
                        "scales": packed(dense_metadata, "f"),
                        "weight": bytes(wire[: len(wire) // 4]),
                        "reference": packed(dense_expected, "f"),
                    }
                    for key, blob in dense_data.items():
                        raw.blob_initializer(out, dense_name + "." + key, [(0, blob)])
                    dense_args = ["count", "input", "scales", "weight", "output"]
                    out.func(dense_name + ".init", dense_args)
                    for key in dense_args[:-1]:
                        out.add(f"  func.call @{dense_name}.{key}(%{key}):(buffer)")
                    out.end()
                    out.func(dense_name + ".expected", dense_args)
                    out.add(f"  func.call @{dense_name}.reference(%output):(buffer)")
                    out.end()
                    out.command(
                        dense_name + ".actual",
                        dense_args,
                        f"""  %R=index.constant {dense_rows}:index
      %K=index.constant {width}:index
      %N=index.constant {columns}:index
      kernel.launch @llm.platform.q8_scaled_f16_store[%R,%K,%N](%R,%K,%N,%count,%input,%scales,%weight,%output):[index,index,index](index,index,index,buffer,buffer,buffer,buffer,buffer)""",
                    )
                    checks = h.Emit()
                    checks.lines = []
                    checks.scenario(
                        dense_name,
                        [
                            (key, len(dense_data[key]), "i8", 99)
                            for key in dense_args[:-1]
                        ]
                        + [("output", dense_rows * columns, "f32", -13.0)],
                        ["output"],
                        approx={"output": (1e-5, 1e-5)},
                    )
                    for line in checks.lines:
                        if line.startswith("    check.compare<"):
                            out.add(
                                f"    %inactive=check.tensor.view %output offset({4*active*columns}):tensor<{dense_rows*columns}xf32> -> tensor<{(dense_rows-active)*columns}xf32>"
                            )
                        out.lines.append(line)
                        if "check.expect.approximate actual(%output)" in line:
                            out.add(
                                f"      check.expect.bitwise actual(%inactive) expected(%inactive):tensor<{(dense_rows-active)*columns}xf32>"
                            )
                    adapter = dense_name + "_adapter"
                    full_input = [
                        v * dense_inverses[i // width]
                        for i, v in enumerate(dense_input)
                    ]
                    raw.blob_initializer(
                        out, adapter + ".input", [(0, packed(full_input, "f"))]
                    )
                    out.func(adapter + ".init", dense_args)
                    for key in dense_args[:-1]:
                        source_name = adapter if key == "input" else dense_name
                        out.add(f"  func.call @{source_name}.{key}(%{key}):(buffer)")
                    out.end()
                    out.func(adapter + ".expected", dense_args)
                    out.add(f"  func.call @{dense_name}.reference(%output):(buffer)")
                    out.end()
                    out.command(
                        adapter + ".actual",
                        dense_args,
                        f"""  %T=index.constant {dense_rows}:index
      %K=index.constant {width}:index
      %N=index.constant {columns}:index
      %B=index.constant {len(dense_data['weight'])}:index
      %o=index.constant 0:offset
      %w=buffer.view %weight[%o]:buffer -> view<[%B]xi8>
      template.apply<@llm.projection.q8_matrix>(%T,%K,%N,%B,%count,%input,%w,%output):(index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)""",
                    )
                    out.scenario(
                        adapter,
                        [
                            (
                                key,
                                (
                                    len(full_input) * 4
                                    if key == "input"
                                    else len(dense_data[key])
                                ),
                                "i8",
                                99,
                            )
                            for key in dense_args[:-1]
                        ]
                        + [("output", dense_rows * columns, "f32", -13.0)],
                        ["output"],
                        approx={"output": (1e-5, 1e-5)},
                    )
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
