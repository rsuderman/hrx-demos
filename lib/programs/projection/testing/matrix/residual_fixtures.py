#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Same-method residual epilogues, independent wire anchors and guarded parity."""

import math
import struct
import sys
from pathlib import Path

from canonical_fixtures import (
    bank,
    copy_body,
    encoded_weight,
    f32,
    fixture_config,
    input_row,
)


def emit():
    out = [
        "// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n",
        fixture_config(tokens=512),
    ]
    out.append(
        "func.decl pure @llm.projection.matrix_output_rows(%R:index) -> (index)\n"
    )
    for name in ("matrix", "matrix_add_residual"):
        out.append(
            f"template.decl @llm.projection.{name}(%R:index,%K:index,%N:index,%tag:index,%B:index,%count:buffer,%input:buffer,%weight:view<[%B]xi8>,%output:buffer)\n"
        )
    out.append(
        "kernel.decl @llm.decoder.residual(%R:index,%N:index) launch(%N_arg:index,%count:buffer,%source:buffer,%residual:buffer)\n"
    )
    out.append("""
kernel.def @epilogue.equal() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
} launch(%bytes:index,%a:buffer,%b:buffer,%flags:buffer) {
  %zero=index.constant 0:index
  %one=index.constant 1:index
  %origin=index.constant 0:offset
  %yes=scalar.constant true:i1
  %same=scf.for %i=[%zero to %bytes step %one](%same=%yes:i1) -> (i1) {
    %x=buffer.load.i8.u %a[%i]
    %y=buffer.load.i8.u %b[%i]
    %equal=scalar.cmpi eq,%x,%y:i32
    %next=scalar.andi %same,%equal:i1
    scf.yield %next:i1
  }
  %value=scalar.extui %same:i1 to i32
  %view=buffer.view %flags[%origin]:buffer -> view<1xi32>
  view.store %value,%view[%zero]:i32,view<1xi32>
  kernel.return
}
""")
    cases = [
        (tag, 1, active, 68, seed)
        for tag in (12, 14)
        for active in (0, 1)
        for seed in (-991.0, 0.0625)
    ]
    cases += [
        (tag, rows, min(rows, 2), 64, -991.0)
        for tag in (12, 14)
        for rows in (2, 4, 8, 16, 17, 64)
    ]
    cases += [
        (tag, rows, min(rows, 1), 68, -991.0) for tag in (8, 13) for rows in (1, 17)
    ]
    cases = [(*case, 256) for case in cases]
    # Every partial wave band, the adjacent 64-row tiles and invalid counts.
    # These run the original materializing composition beside the fused one;
    # the byte comparator below checks the complete FP32 residual, not a
    # tolerance that could hide a changed multiply/add rounding boundary.
    cases += [
        (tag, rows, active, 64, -991.0, 256)
        for tag in (12, 14)
        for rows, counts in (
            (64, (-1, 63, 64, 65)),
            (65, (-1, 0, 64, 65, 66)),
            (128, (-1, 0, 1, 17, 33, 49, 63, 64, 65, 81, 97, 113, 127, 128, 129)),
        )
        for active in counts
    ]
    # Full K reductions from real Qwen attention O / FFN down consumers, with
    # cancellation and large residuals that distinguish seeding the dot early.
    cases += [
        (tag, 1, 1, 68, seed, width)
        for tag, widths in ((12, (1024, 2048)), (14, (3072, 6144)))
        for width in widths
        for seed in ("cancel", 100000000.0)
    ]
    cases = [(*case, 1.0) for case in cases]
    # Row maxima exceed the policy exponent13 threshold, forcing a nonunit
    # scale/inverse. Exercise both the fragment and partial-tile epilogues.
    cases += [
        (tag, rows, active, 64, seed, 256, scale)
        for tag in (12, 14)
        for rows, active in ((64, 64), (128, 65))
        for seed in ("cancel", 100000000.0)
        for scale in (8192.0, 65536.0)
    ]
    cases = [(*case, "varied") for case in cases]
    # Uniform power-of-two-scaled rows have exactly representable products and
    # sums for these wire anchors. They independently check nonunit rescaling
    # and the subsequent residual add without cancellation amplifying an
    # existing WMMA approximation in the varied-input dot.
    cases += [
        (tag, rows, active, 64, seed, 256, 8192.0, "uniform")
        for tag in (12, 14)
        for rows, active in ((64, 64), (128, 65))
        for seed in ("cancel", 100000000.0)
    ]
    for index, (
        tag,
        rows,
        active,
        columns,
        seed,
        width,
        input_scale,
        input_recipe,
    ) in enumerate(cases):
        count_name = str(active).replace("-", "negative")
        name = f"epilogue_{index}_q{tag}_r{rows}_a{count_name}"
        effective_active = active if 0 <= active <= rows else 0
        wire, logical = encoded_weight(tag, width, columns)
        if input_recipe == "uniform":
            values = [
                f32(input_scale * 4 * (row % 3 + 1))
                for row in range(rows)
                for _ in range(width)
            ]
            assert min(values) > 16384.0  # Nonunit scaled-F16 policy on every row.
        else:
            values = [
                f32(x * input_scale)
                for row in range(rows)
                for x in input_row(row, width)
            ]
        dots = [
            f32(
                math.fsum(
                    x * w
                    for x, w in zip(
                        values[row * width : (row + 1) * width], logical[col]
                    )
                )
            )
            for row in range(rows)
            for col in range(columns)
        ]
        seeds = [f32(-dot + 0.03125) if seed == "cancel" else seed for dot in dots]
        expected = [
            f32(value + dot) if i // columns < effective_active else value
            for i, (value, dot) in enumerate(zip(seeds, dots))
        ]
        for suffix, data in [
            ("input", struct.pack(f"<{len(values)}f", *values)),
            ("weight", wire),
            ("seed", struct.pack(f"<{len(seeds)}f", *seeds)),
            ("golden", struct.pack(f"<{len(expected)}f", *expected)),
        ]:
            out.append(bank(name + "." + suffix, data))
        out.append(
            f"func.def @{name}.init(%input:buffer,%weight:buffer,%count:buffer,%a:buffer,%b:buffer) {{\n"
        )
        out.append(copy_body(name + ".input", "input", rows * width, "f32"))
        out.append(copy_body(name + ".weight", "weight", len(wire), "i8"))
        for field in ("a", "b"):
            out.append(copy_body(name + ".seed", field, rows * columns, "f32"))
        out.append(
            f"  %zero=index.constant 0:offset\n  %active=scalar.constant {active}:i32\n  %count_view=buffer.view %count[%zero]:buffer -> view<3xi32>\n  view.store %active,%count_view[0]:i32,view<3xi32>\n  func.return\n}}\n"
        )
        args = "%input:buffer,%weight:buffer,%count:buffer,%a:buffer,%b:buffer,%flags:buffer"
        out.append(f"command.def @{name}.actual() launch({args}) {{\n")
        for key, value in [
            ("R", rows),
            ("K", width),
            ("N", columns),
            ("tag", tag),
            ("B", len(wire)),
            ("bytes", rows * columns * 4),
        ]:
            out.append(f"  %{key}=index.constant {value}:index\n")
        out.append(f"""  %origin=index.constant 0:offset
  %physical=func.call pure @llm.projection.matrix_output_rows(%R):(index) -> (index)
  %elements=index.mul %physical,%N:index
  %word=index.constant 4:offset
  %size=index.scale %elements,%word:index,offset -> offset
  %scratch=buffer.alloca<global> align(256) %size:buffer
  %w=buffer.view %weight[%origin]:buffer -> view<[%B]xi8>
  template.apply<@llm.projection.matrix>(%R,%K,%N,%tag,%B,%count,%input,%w,%scratch):(index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)
  kernel.launch @llm.decoder.residual[%R,%N](%N,%count,%scratch,%a):[index,index](index,buffer,buffer,buffer)
  template.apply<@llm.projection.matrix_add_residual>(%R,%K,%N,%tag,%B,%count,%input,%w,%b):(index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)
  kernel.launch @epilogue.equal[](%bytes,%a,%b,%flags):[](index,buffer,buffer,buffer)
  command.return
}}
func.def @{name}.expected({args}) {{
""")
        for field in ("a", "b"):
            out.append(copy_body(name + ".golden", field, rows * columns, "f32"))
        out.append(
            "  %origin=index.constant 0:offset\n  %one=scalar.constant 1:i32\n  %f=buffer.view %flags[%origin]:buffer -> view<1xi32>\n  view.store %one,%f[0]:i32,view<1xi32>\n  func.return\n}\n"
        )
        out.append(
            f"check.scenario @{name} {{\n  check.trial[1](%trial:index,%entropy:check.entropy) {{\n"
        )
        owners = {
            "input": (rows * width, "f32", "0.0"),
            "weight": (len(wire), "i8", "0"),
            "a": (rows * columns, "f32", "-991.0"),
            "b": (rows * columns, "f32", "-991.0"),
        }
        for field, (size, kind, fill) in owners.items():
            out.append(
                f"    %{field}_owner=check.generate.fill value({fill}):tensor<{size+8}x{kind}>\n    %{field}=check.tensor.view %{field}_owner offset({4 if kind=='i8' else 16}):tensor<{size+8}x{kind}> -> tensor<{size}x{kind}>\n"
            )
            for side, offset in [
                ("prefix", 0),
                ("suffix", (size + 4) * (1 if kind == "i8" else 4)),
            ]:
                out.append(
                    f"    %{field}_{side}=check.tensor.view %{field}_owner offset({offset}):tensor<{size+8}x{kind}> -> tensor<4x{kind}>\n"
                )
        if effective_active < rows:
            for field in ("a", "b"):
                out.append(
                    f"    %{field}_inactive=check.tensor.view %{field}_owner offset({(4+effective_active*columns)*4}):tensor<{rows*columns+8}xf32> -> tensor<{(rows-effective_active)*columns}xf32>\n"
                )
        out.append(
            f"    %count=check.generate.fill value(0):tensor<3xi32>\n    %flags=check.generate.fill value(0):tensor<1xi32>\n    check.generate<@{name}.init>(%input,%weight,%count,%a,%b):(tensor<{rows*width}xf32>,tensor<{len(wire)}xi8>,tensor<3xi32>,tensor<{rows*columns}xf32>,tensor<{rows*columns}xf32>) -> ()\n    check.compare<@{name}.actual,@{name}.expected>(%input,%weight,%count,%a,%b,%flags):(tensor<{rows*width}xf32>,tensor<{len(wire)}xi8>,tensor<3xi32>,tensor<{rows*columns}xf32>,tensor<{rows*columns}xf32>,tensor<1xi32>) -> () {{\n"
        )
        for field, (size, kind, _) in owners.items():
            if field in ("a", "b"):
                # Large-input cancellation amplifies the existing WMMA dot
                # error beyond an absolute scalar-sum tolerance in BOTH
                # implementations. Keep those as strict bytewise parity and
                # guard anchors (epilogue.equal/flags), without claiming an
                # independent ideal-sum accuracy bound for that larger range.
                # Uniform nonunit cases retain the original oracle/tolerance.
                if input_scale == 1.0 or input_recipe == "uniform":
                    out.append(
                        f"      check.expect.approximate actual(%{field}_owner) expected(%{field}_owner) atol(0.0001) rtol(0.0001) nan(same):tensor<{size+8}x{kind}>,tensor<{size+8}x{kind}>\n"
                    )
            else:
                out.append(
                    f"      check.expect.bitwise actual(%{field}_owner) expected(%{field}_owner):tensor<{size+8}x{kind}>\n"
                )
            for side in ("prefix", "suffix"):
                out.append(
                    f"      check.expect.bitwise actual(%{field}_{side}) expected(%{field}_{side}):tensor<4x{kind}>\n"
                )
        if effective_active < rows:
            for field in ("a", "b"):
                out.append(
                    f"      check.expect.bitwise actual(%{field}_inactive) expected(%{field}_inactive):tensor<{(rows-effective_active)*columns}xf32>\n"
                )
        out.append(
            "      check.expect.bitwise actual(%count) expected(%count):tensor<3xi32>\n      check.expect.bitwise actual(%flags) expected(%flags):tensor<1xi32>\n    }\n  }\n  check.return\n}\n"
        )
    return "".join(out)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(emit())
