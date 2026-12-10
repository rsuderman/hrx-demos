#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Canonical matrix fallback witnesses from logical signed codes, never GPU data."""

import math
from pathlib import Path
import struct
import sys

# Bazel declares this parent helper as a generator input.
# Keep the matrix-local fixtures module ahead of the shared fixture_config.
sys.path.append(str(Path(__file__).parent.parent))
from fixture_config import fixture_config

f32 = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
f16 = lambda x: struct.unpack("<e", struct.pack("<e", x))[0]


def input_row(row, width):
    # Every block has an exact dyadic Q8 scale and a unique extremum. Policy1's
    # scale, inverse, rounding and stored F16 scale recover these values exactly.
    values = []
    for block in range(width // 32):
        scale = (row % 3 + 1) * 2.0 ** (block % 3 - 7)
        codes = [((j * 17 + block * 3 + row * 5) % 255) - 127 for j in range(32)]
        codes[0] = 127
        values.extend(f32(code * scale) for code in codes)
    return values


def encoded_weight(tag, width, columns):
    wire, logical = bytearray(), []
    for column in range(columns):
        weights = []
        block_width = 256 if tag in (12, 13, 14) else 32
        for block in range(width // block_width):
            scale = (-1 if (column + block) % 2 else 1) * (column % 4 + 1) / 4096
            assert f16(scale) == scale
            if tag == 12:
                codes = [1 + column % 15] * 256
                wire.extend(struct.pack("<ee", scale, 0.0))
                wire.extend(bytes([1] * 4 + [0] * 4 + [1] * 4))
                wire.extend(bytes([codes[0] * 17] * 128))
            elif tag == 14:
                code = 33 + column % 15
                codes = [code - 32] * 256
                wire.extend(bytes([(code & 15) * 17] * 128))
                wire.extend(bytes([(code >> 4) * 85] * 64))
                wire.extend(bytes([1] * 16))
                wire.extend(struct.pack("<e", scale))
            elif tag == 8:
                codes = [
                    ((j * 11 + column * 7 + block * 13) % 256) - 128 for j in range(32)
                ]
                codes[0], codes[-1] = -128, 127
                wire.extend(struct.pack("<e", scale))
                wire.extend(code & 255 for code in codes)
            elif tag == 6:
                codes = [
                    ((j * 7 + column * 3 + block * 5) % 32) - 16 for j in range(32)
                ]
                codes[0], codes[-1] = -16, 15
                unsigned = [code + 16 for code in codes]
                high = sum((code >> 4) << j for j, code in enumerate(unsigned))
                wire.extend(struct.pack("<eI", scale, high))
                wire.extend(
                    (unsigned[j] & 15) | ((unsigned[j + 16] & 15) << 4)
                    for j in range(16)
                )
            else:
                assert tag == 13
                code = 17 + column % 15
                codes = [code] * 256
                wire.extend(struct.pack("<ee", scale, 0.0))
                wire.extend(bytes([1] * 4 + [0] * 4 + [1] * 4))
                wire.extend(bytes([255] * 32))
                wire.extend(bytes([(code & 15) * 17] * 128))
            weights.extend(code * scale for code in codes)
        logical.append(weights)
    return wire, logical


def bank(name, data):
    return f'global.rodata.def @{name} = bytes("{data.hex()}")\n'


def copy_body(source, destination, size, kind, *, destination_offset=0):
    """Copy an immutable bank; destination_offset is a byte offset."""
    if not isinstance(destination_offset, int) or destination_offset < 0:
        raise ValueError("destination offset must be a nonnegative byte count")
    text = f"""  %origin_{destination} = index.constant 0 : offset
  %zero_{destination} = index.constant 0 : index
  %one_{destination} = index.constant 1 : index
  %size_{destination} = index.constant {size} : index
  %bank_{destination} = global.load @{source} : buffer
  %src_{destination} = buffer.view %bank_{destination}[%origin_{destination}] : buffer -> view<{size}x{kind}>
"""
    target_origin = f"%origin_{destination}"
    if destination_offset:
        target_origin = f"%destination_origin_{destination}"
        text += f"  {target_origin} = index.constant {destination_offset} : offset\n"
    text += f"  %dst_{destination} = buffer.view %{destination}[{target_origin}] : buffer -> view<{size}x{kind}>\n"
    # Keep the scalar fallback for other carriers/empty symbolic extents.
    # Current bank callers use these four byte-addressable scalar types.
    item_bytes = {"i8": 1, "i32": 4, "f32": 4, "f16": 2}.get(kind)
    if item_bytes and isinstance(size, int) and size > 0:
        return (
            text
            + f"""  %copy_byte_count_{destination} = index.constant {size*item_bytes} : offset
  buffer.copy %bank_{destination}[%origin_{destination}], %{destination}[{target_origin}], %copy_byte_count_{destination}
"""
        )
    return (
        text
        + f"""  scf.for %i_{destination} = [%zero_{destination} to %size_{destination} step %one_{destination}] {{
    %v_{destination} = view.load %src_{destination}[%i_{destination}] : view<{size}x{kind}> -> {kind}
    view.store %v_{destination}, %dst_{destination}[%i_{destination}] : {kind}, view<{size}x{kind}>
  }}
"""
    )


def counted_packets():
    out = [
        "template.decl @llm.projection.prepare_canonical_prefix(%T:index,%K:index,%count:buffer,%input:buffer,%packed:buffer)\n"
    ]
    cases = [(width, count) for width in (128, 160, 192, 224) for count in (0, 2)]
    cases.extend((160, count) for count in (-2147483648, -1, 3, 4, 2147483647))
    rows = 3
    for width, count in cases:
        suffix = str(count).replace("-", "m")
        name = f"counted_packets_k{width}_n{suffix}"
        active = count if 0 <= count <= rows else rows
        values = [
            input_row(row, width) if row < active else [math.nan] * width
            for row in range(rows)
        ]
        reference = bytearray()
        per_row = (width + 127) // 128
        for row in range(rows):
            for packet in range(per_row):
                metadata, codes = bytearray(), bytearray()
                for inner in range(4):
                    block = packet * 4 + inner
                    if row < active and block < width // 32:
                        scale = (row % 3 + 1) * 2.0 ** (block % 3 - 7)
                        quantized = [
                            round(v / scale)
                            for v in values[row][block * 32 : (block + 1) * 32]
                        ]
                        metadata.extend(
                            struct.pack("<ee", scale, sum(quantized) * scale)
                        )
                        codes.extend(code & 255 for code in quantized)
                    else:
                        metadata.extend(bytes(4))
                        codes.extend(bytes(32))
                reference.extend(metadata + codes)
        size = len(reference)
        out += [
            bank(
                name + ".input",
                b"".join(struct.pack("<f", x) for row in values for x in row),
            ),
            bank(name + ".gold", reference),
            f"func.def @{name}.init(%input:buffer,%count:buffer) {{\n"
            + copy_body(name + ".input", "input", rows * width, "f32")
            + """  %o = index.constant 0 : offset
  %one = index.constant 1 : index
  %two = index.constant 2 : index
  %first = scalar.constant -997 : i32
  %second = scalar.constant 19 : i32
  %packet = buffer.view %count[%o] : buffer -> view<3xi32>
  view.store %first, %packet[%one] : i32, view<3xi32>
  view.store %second, %packet[%two] : i32, view<3xi32>
  func.return
}
""",
            f"func.def @{name}.expected(%count:buffer,%input:buffer,%output:buffer) {{\n"
            + copy_body(name + ".gold", "output", size, "i8")
            + "  func.return\n}\n",
            f"""command.def @{name}.actual() launch(%count:buffer,%input:buffer,%output:buffer) {{
  %T = index.constant {rows} : index
  %K = index.constant {width} : index
  template.apply<@llm.projection.prepare_canonical_prefix>(%T,%K,%count,%input,%output) : (index,index,buffer,buffer,buffer)
  command.return
}}
check.scenario @{name} {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %count = check.generate.fill value({count}) : tensor<3xi32>
    %source = check.generate.fill value(-777.0) : tensor<{rows*width+8}xf32>
    %input = check.tensor.view %source offset(16) : tensor<{rows*width+8}xf32> -> tensor<{rows*width}xf32>
    %owner = check.generate.fill value(-99) : tensor<{size+32}xi8>
    %output = check.tensor.view %owner offset(16) : tensor<{size+32}xi8> -> tensor<{size}xi8>
    check.generate<@{name}.init>(%input,%count) : (tensor<{rows*width}xf32>,tensor<3xi32>) -> ()
    check.compare<@{name}.actual,@{name}.expected>(%count,%input,%output) : (tensor<3xi32>,tensor<{rows*width}xf32>,tensor<{size}xi8>) -> () {{
      check.expect.bitwise actual(%owner) expected(%owner) : tensor<{size+32}xi8>
      check.expect.bitwise actual(%source) expected(%source) : tensor<{rows*width+8}xf32>
      check.expect.bitwise actual(%count) expected(%count) : tensor<3xi32>
    }}
  }}
  check.return
}}
""",
        ]
    return out


def emit(destination, tails=False):
    out = ["// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n"]
    out.append(
        "template.decl @llm.projection.matrix(%T: index,%K: index,%N: index,%tag: index,%bytes: index,%count: buffer,%input: buffer,%weight: view<[%bytes]xi8>,%output: buffer)\n"
    )
    out.append(fixture_config(tokens=512))
    # Both bounded T1 and T17 witnesses passed centrally before this expansion.
    cases = [
        (8, t, a, 256, n)
        for t, a, n in (
            (1, 1, 64),
            (8, 0, 1),
            (8, 1, 1),
            (8, 8, 1),
            (16, 16, 1),
            (17, 0, 1),
            (17, 1, 1),
            (17, 17, 1),
            (64, 64, 1),
        )
    ]
    cases += [
        (tag, t, a, 256, 1)
        for tag in (6, 13)
        for t, a in ((1, 1), (17, 0), (17, 1), (17, 17), (64, 1))
    ]
    # Q8 short-batch schedule boundaries: minimum, partial-active interior,
    # and maximum. Existing T1, narrow-N, and non-K256 cases remain fallbacks.
    cases += [
        (8, 2, 2, 1024, 512),
        (8, 5, 3, 1024, 1024),
        (8, 8, 8, 1024, 1024),
    ]
    if tails:
        out.extend(counted_packets())
        cases = [
            (tag, t, a, k, 3)
            for tag in (6, 8)
            for k in (160, 224, 2880)
            for t, a in ((1, 1), (17, 0), (17, 1), (17, 17))
        ]
    for tag, rows, active, width, columns in cases:
        name = f"canonical_q{tag}_t{rows}_a{active}_k{width}_n{columns}"
        padded = rows if rows <= 16 else (rows + 63) // 64 * 64
        weight, logical = encoded_weight(tag, width, columns)
        inputs = [
            input_row(row, width) if row < active else [math.nan] * width
            for row in range(rows)
        ]
        if tails:
            # Exact-dyadic nonzero prefix and real tail expose logical truncation.
            inputs = [
                (
                    [v if k < 32 or k >= width - 64 else 0.0 for k, v in enumerate(row)]
                    if ri < active
                    else row
                )
                for ri, row in enumerate(inputs)
            ]
        anchors = [
            (
                f32(math.fsum(x * w for x, w in zip(inputs[row], channel)))
                if row < active
                else 0.0
            )
            for row in range(rows)
            for channel in logical
        ]
        if tails and active:
            boundary = width // 128 * 128
            for row in range(active):
                dropped = [
                    f32(
                        math.fsum(
                            x * w
                            for x, w in zip(inputs[row][:boundary], channel[:boundary])
                        )
                    )
                    for channel in logical
                ]
                assert any(
                    abs(value - anchors[row * columns + column])
                    > 1e-5 + 1e-5 * abs(anchors[row * columns + column])
                    for column, value in enumerate(dropped)
                )
            if active > 1:
                padded_k = (width + 127) // 128 * 128
                decoded = [
                    value
                    for row in inputs[:active]
                    for value in row + [0.0] * (padded_k - width)
                ]
                old_stride = width // 128 * 128
                wrong = decoded[old_stride : old_stride + width]
                assert any(
                    abs(
                        f32(math.fsum(x * w for x, w in zip(wrong, channel)))
                        - anchors[columns + col]
                    )
                    > 1e-5 + 1e-5 * abs(anchors[columns + col])
                    for col, channel in enumerate(logical)
                )
        wb = len(weight)
        tail_views, tail_checks = "", ""
        for tail, start, size in (
            ("inactive", active * columns, (rows - active) * columns),
            ("padding", rows * columns, (padded - rows) * columns),
        ):
            if size:
                tail_views += f"    %{tail} = check.tensor.view %output offset({start*4}) : tensor<{padded*columns}xf32> -> tensor<{size}xf32>\n"
                tail_checks += f"      check.expect.bitwise actual(%{tail}) expected(%{tail}) : tensor<{size}xf32>\n"
        out += [
            bank(
                name + ".input",
                b"".join(struct.pack("<f", x) for row in inputs for x in row),
            ),
            bank(name + ".weight", weight),
            bank(
                name + ".expected_data", b"".join(struct.pack("<f", x) for x in anchors)
            ),
        ]
        out.append(
            f"func.def @{name}.init(%input: buffer,%weight: buffer) {{\n"
            + copy_body(name + ".input", "input", rows * width, "f32")
            + copy_body(name + ".weight", "weight", wb, "i8")
            + "  func.return\n}\n"
        )
        out.append(
            f"func.def @{name}.expected(%count: buffer,%input: buffer,%weight: buffer,%output: buffer) {{\n"
            + copy_body(name + ".expected_data", "output", rows * columns, "f32")
            + "  func.return\n}\n"
        )
        out.append(
            f"""command.def @{name}.actual() launch(%count: buffer,%input: buffer,%weight: buffer,%output: buffer) {{
  %T = index.constant {rows} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %tag = index.constant {tag} : index
  %bytes = index.constant {wb} : index
  %origin = index.constant 0 : offset
  %w = buffer.view %weight[%origin] : buffer -> view<[%bytes]xi8>
  template.apply<@llm.projection.matrix>(%T,%K,%N,%tag,%bytes,%count,%input,%w,%output) : (index,index,index,index,index,buffer,buffer,view<[%bytes]xi8>,buffer)
  command.return
}}
check.scenario @{name}.witness {{
  check.trial[1](%trial: index,%entropy: check.entropy) {{
    %count = check.generate.fill value({active}) : tensor<3xi32>
    %input_owner = check.generate.fill value(-777.0) : tensor<{rows*width+8}xf32>
    %input = check.tensor.view %input_owner offset(16) : tensor<{rows*width+8}xf32> -> tensor<{rows*width}xf32>
    %weight_owner = check.generate.fill value(-23) : tensor<{wb+512}xi8>
    %weight = check.tensor.view %weight_owner offset(256) : tensor<{wb+512}xi8> -> tensor<{wb}xi8>
    check.generate<@{name}.init>(%input,%weight) : (tensor<{rows*width}xf32>,tensor<{wb}xi8>) -> ()
    %owner = check.generate.fill value(-99.0) : tensor<{padded*columns+8}xf32>
    %output = check.tensor.view %owner offset(16) : tensor<{padded*columns+8}xf32> -> tensor<{padded*columns}xf32>
    %prefix = check.tensor.view %owner offset(0) : tensor<{padded*columns+8}xf32> -> tensor<4xf32>
    %suffix = check.tensor.view %owner offset({(padded*columns+4)*4}) : tensor<{padded*columns+8}xf32> -> tensor<4xf32>
{tail_views}
    check.compare<@{name}.actual,@{name}.expected>(%count,%input,%weight,%output) : (tensor<3xi32>,tensor<{rows*width}xf32>,tensor<{wb}xi8>,tensor<{padded*columns}xf32>) -> () {{
      check.expect.approximate actual(%owner) expected(%owner) atol(0.00001) rtol(0.00001) nan(same) : tensor<{padded*columns+8}xf32>,tensor<{padded*columns+8}xf32>
      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>
      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>
      check.expect.bitwise actual(%count) expected(%count) : tensor<3xi32>
      check.expect.bitwise actual(%input_owner) expected(%input_owner) : tensor<{rows*width+8}xf32>
      check.expect.bitwise actual(%weight_owner) expected(%weight_owner) : tensor<{wb+512}xi8>
{tail_checks}
    }}
  }}
  check.return
}}
"""
        )
    if tails:
        out += padding_cases()
    Path(destination).write_text("".join(out))


def padding_cases():
    # Directly test the production adapter, since matmul ignores padded lanes.
    out = [
        "kernel.decl @llm.projection.pad_f32_rows(%T:index,%K:index,%P:index) launch(%T:index,%K:index,%P:index,%input:buffer,%output:buffer)\n"
    ]
    for rows in (1, 17):
        for width in (160, 224, 2880):
            padded = (width + 127) // 128 * 128
            name = f"pad_rows_t{rows}_k{width}"
            inputs = [input_row(row, width) for row in range(rows)]
            expected = [v for row in inputs for v in row + [0.0] * (padded - width)]
            out += [
                bank(
                    name + ".input",
                    struct.pack(
                        "<" + "f" * (rows * width), *(v for row in inputs for v in row)
                    ),
                ),
                bank(name + ".gold", struct.pack("<" + "f" * len(expected), *expected)),
            ]
            out.append(
                f"func.def @{name}.init(%input:buffer) {{\n"
                + copy_body(name + ".input", "input", rows * width, "f32")
                + "  func.return\n}\n"
            )
            out.append(
                f"func.def @{name}.expected(%input:buffer,%output:buffer) {{\n"
                + copy_body(name + ".gold", "output", rows * padded, "f32")
                + "  func.return\n}\n"
            )
            out.append(
                f"""command.def @{name}.actual() launch(%input:buffer,%output:buffer) {{
  %T=index.constant {rows}:index
  %K=index.constant {width}:index
  %P=index.constant {padded}:index
  kernel.launch @llm.projection.pad_f32_rows[%T,%K,%P](%T,%K,%P,%input,%output):[index,index,index](index,index,index,buffer,buffer)
  command.return
}}
check.scenario @{name}.witness {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %source=check.generate.fill value(-777.0):tensor<{rows*width+8}xf32>
    %input=check.tensor.view %source offset(16):tensor<{rows*width+8}xf32> -> tensor<{rows*width}xf32>
    %destination=check.generate.fill value(-99.0):tensor<{rows*padded+8}xf32>
    %output=check.tensor.view %destination offset(16):tensor<{rows*padded+8}xf32> -> tensor<{rows*padded}xf32>
    check.generate<@{name}.init>(%input):(tensor<{rows*width}xf32>) -> ()
    check.compare<@{name}.actual,@{name}.expected>(%input,%output):(tensor<{rows*width}xf32>,tensor<{rows*padded}xf32>) -> () {{
      check.expect.bitwise actual(%destination) expected(%destination):tensor<{rows*padded+8}xf32>
      check.expect.bitwise actual(%source) expected(%source):tensor<{rows*width+8}xf32>
    }}
  }}
  check.return
}}
"""
            )
    return out


if __name__ == "__main__":
    emit(sys.argv[1], tails=len(sys.argv) > 2 and sys.argv[2] == "tails")
