#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Raw-half projection witnesses; no production decoder or captured GPU oracle.

Logical half bits cover negative/zero/subnormal weights and cancellation. F32
activations deliberately contain values lost by F16 or Q8 activation rounding.
Expected products and sums are rounded independently by the host IEEE F32 packer.
"""

from pathlib import Path
import struct
import sys


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def half_dot(activations, wire):
    """Independent IEEE-half decode and ascending-K F32 multiply then add."""
    if len(wire) != len(activations) * 2:
        raise ValueError("one complete raw-half row is required")
    total = 0.0
    for activation, (weight,) in zip(activations, struct.iter_unpack("<e", wire)):
        total = f32(total + f32(f32(activation) * weight))
    return total


def bf16_dot(activations, wire):
    """Independent BF16 word extension and ascending-K F32 multiply then add."""
    if len(wire) != len(activations) * 2:
        raise ValueError("one complete raw-BF16 row is required")
    total = 0.0
    for activation, (word,) in zip(activations, struct.iter_unpack("<H", wire)):
        weight = struct.unpack("<f", struct.pack("<I", word << 16))[0]
        total = f32(total + f32(f32(activation) * weight))
    return total


HALF_BITS = (0x3C00, 0xBC00, 0x3800, 0x0001, 0x8000, 0xC100)
ACTIVATIONS = (1 + 1 / 4096, 1.0, -3 / 8, 1024.0, -0.25, 0.125)


def expected(row, column, bits=HALF_BITS, activations=ACTIVATIONS, tag=1):
    if tag == 0:
        total = 0.0
        for slot, value in enumerate(activations):
            weight = struct.unpack(
                "<f", struct.pack("<I", bits[(slot + column) % len(bits)])
            )[0]
            total = f32(total + f32(f32((row + 1) * value) * weight))
        return total
    wire = b"".join(
        struct.pack("<H", bits[(slot + column) % len(bits)])
        for slot in range(len(activations))
    )
    values = [f32((row + 1) * value) for value in activations]
    if tag == 1:
        return half_dot(values, wire)
    return bf16_dot(values, wire)


def fixture(
    rows,
    width,
    columns,
    active,
    capacity=None,
    route="adapter",
    tag=1,
    bits=HALF_BITS,
    activations=ACTIVATIONS,
):
    capacity = capacity or rows
    key = f"{ {0: 'f32', 1: 'f16', 30: 'bf16'}[tag] }_{route}_r{rows}_k{width}_n{columns}_c{active}_p{capacity}".replace(
        "-", "m"
    )
    wire_type = {0: "f32", 1: "f16", 30: "i16"}[tag]
    zero_wire = "0.0" if tag in (0, 1) else "0"
    guard_wire = "-555.0" if tag in (0, 1) else "-555"
    size = (4 if tag == 0 else 2) * width * columns
    live = active if 0 < active <= rows else 0
    indexes = (0, 1, 2, 3, 4, width - 1)
    out = [f"func.def @{key}.init(%input:buffer,%weight:buffer) {{\n"]
    out.append(f"""  %origin = index.constant 0 : offset
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %zero_f = scalar.constant 0.0 : f32
  %zero_h = scalar.constant {zero_wire} : {wire_type}
  %P = index.constant {capacity} : index
  %nan_bits = scalar.constant 2143289344 : i32
  %nan = scalar.bitcast %nan_bits : i32 to f32
  %x = buffer.view %input[%origin] : buffer -> view<{capacity}x{width}xf32>
  %w = buffer.view %weight[%origin] : buffer -> view<{columns}x{width}x{wire_type}>
  scf.for %r = [%zero to %P step %one] {{ scf.for %k = [%zero to %K step %one] {{ view.store %nan,%x[%r,%k] : f32,view<{capacity}x{width}xf32> }} }}
""")
    for row in range(live):
        out.append(
            f"  scf.for %k = [%zero to %K step %one] {{ view.store %zero_f,%x[{row},%k] : f32,view<{capacity}x{width}xf32> }}\n"
        )
        for slot, index in enumerate(indexes):
            out.append(
                f"  %x{row}_{slot} = scalar.constant {f32((row + 1) * activations[slot])!r} : f32\n  view.store %x{row}_{slot},%x[{row},{index}] : f32,view<{capacity}x{width}xf32>\n"
            )
    out.append(
        f"  scf.for %c = [%zero to %N step %one] {{ scf.for %k = [%zero to %K step %one] {{ view.store %zero_h,%w[%c,%k] : {wire_type},view<{columns}x{width}x{wire_type}> }} }}\n"
    )
    for slot, word in enumerate(bits):
        signed = word if word < 32768 else word - 65536
        if tag == 0:
            value = struct.unpack("<f", struct.pack("<I", word))[0]
            out.append(f"  %h{slot} = scalar.constant {value!r} : f32\n")
        elif tag == 1:
            out.append(
                f"  %bits{slot} = scalar.constant {signed} : i16\n  %h{slot} = scalar.bitcast %bits{slot} : i16 to f16\n"
            )
        else:
            out.append(f"  %h{slot} = scalar.constant {signed} : i16\n")
    for column in range(columns):
        for slot, index in enumerate(indexes):
            out.append(
                f"  view.store %h{(slot + column) % 6},%w[{column},{index}] : {wire_type},view<{columns}x{width}x{wire_type}>\n"
            )
    out.append("  func.return\n}\n")
    count_setup = ""
    if route in ("offset", "cooperative"):
        out.append(f"""func.def @{key}.count_init(%count:buffer) {{
  %origin = index.constant 4 : offset
  %value = scalar.constant {active} : i32
  %word = buffer.view %count[%origin] : buffer -> view<1xi32>
  view.store %value,%word[0] : i32,view<1xi32>
  func.return
}}
""")
        count_setup = (
            f"check.generate<@{key}.count_init>(%count) : (tensor<3xi32>) -> ()"
        )
    args = "%input:buffer,%weight:buffer,%count:buffer,%packed:buffer,%output:buffer"
    out.append(f"""command.def @{key}.actual() launch({args}) {{
  %R = index.constant {rows} : index
  %C = index.constant {capacity} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %B = index.constant {size} : index
  %tag = index.constant {tag} : index
  %origin = index.constant 0 : offset
  %w = buffer.view %weight[%origin] : buffer -> view<[%B]xi8>
""")
    if route == "matrix":
        out.append(
            "  template.apply<@llm.projection.matrix>(%R,%K,%N,%tag,%B,%count,%input,%w,%output) : (index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)\n"
        )
    elif route == "rows":
        out.append("  %profile = index.constant 0 : index\n")
        out.append(
            "  template.apply<@llm.projection.policy_rows>(%profile,%R,%K,%N,%tag,%B,%count,%input,%w,%output) : (index,index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)\n"
        )
    elif route == "cooperative":
        out.append(
            "  %fixed = scalar.constant -1 : i32\n  %count_origin = index.constant 4 : offset\n"
        )
        out.append(
            "  kernel.launch @llm.projection.raw_singleton_f16[%N](%K,%N,%fixed,%count_origin,%count,%input,%w,%output) : [index](index,index,i32,offset,buffer,buffer,view<[%B]xi8>,buffer)\n"
        )
    elif route in ("fixed", "offset"):
        out.append(
            f"  %policy = index.constant 2 : index\n  %fixed = scalar.constant {-1 if route == 'offset' else 1} : i32\n  %count_origin = index.constant {4 if route == 'offset' else 0} : offset\n"
        )
        out.append(
            "  template.apply<@llm.projection.project_prepared>(%policy,%R,%C,%K,%N,%tag,%B,%fixed,%count_origin,%count,%input,%packed,%w,%output) : (index,index,index,index,index,index,index,i32,offset,buffer,buffer,buffer,view<[%B]xi8>,buffer)\n"
        )
    else:
        out.append(
            "  template.apply<@llm.projection.canonical_rows_prepacked>(%R,%C,%K,%N,%tag,%B,%count,%input,%packed,%w,%output) : (index,index,index,index,index,index,buffer,buffer,buffer,view<[%B]xi8>,buffer)\n"
        )
    out.append(f"""  command.return
}}
func.def @{key}.expected({args}) {{
  %origin = index.constant 0 : offset
  %y = buffer.view %output[%origin] : buffer -> view<{rows}x{columns}xf32>
""")
    for row in range(rows):
        for column in range(columns):
            value = expected(row, column, bits, activations, tag) if row < live else 0.0
            out.append(
                f"  %v{row}_{column} = scalar.constant {value!r} : f32\n  view.store %v{row}_{column},%y[{row},{column}] : f32,view<{rows}x{columns}xf32>\n"
            )
    out.append(f"""  func.return
}}
check.scenario @{key}.witness {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %input_owner = check.generate.fill value(-777.0) : tensor<{capacity * width + 8}xf32>
    %input = check.tensor.view %input_owner offset(16) : tensor<{capacity * width + 8}xf32> -> tensor<{capacity * width}xf32>
    %weight_owner = check.generate.fill value({guard_wire}) : tensor<{width * columns + 16}x{wire_type}>
    %weight = check.tensor.view %weight_owner offset(16) : tensor<{width * columns + 16}x{wire_type}> -> tensor<{width * columns}x{wire_type}>
    %count = check.generate.fill value({-999 if route in ('fixed', 'offset', 'cooperative') else active}) : tensor<3xi32>
    {count_setup}
    %packed = check.generate.fill value(-99) : tensor<16xi8>
    %output_owner = check.generate.fill value(-888.0) : tensor<{capacity * columns + 8}xf32>
    %output = check.tensor.view %output_owner offset(16) : tensor<{capacity * columns + 8}xf32> -> tensor<{capacity * columns}xf32>
    check.generate<@{key}.init>(%input,%weight) : (tensor<{capacity * width}xf32>,tensor<{width * columns}x{wire_type}>) -> ()
    check.compare<@{key}.actual,@{key}.expected>(%input,%weight,%count,%packed,%output) : (tensor<{capacity * width}xf32>,tensor<{width * columns}x{wire_type}>,tensor<3xi32>,tensor<16xi8>,tensor<{capacity * columns}xf32>) -> () {{
      check.expect.bitwise actual(%output_owner) expected(%output_owner) : tensor<{capacity * columns + 8}xf32>
      check.expect.bitwise actual(%input_owner) expected(%input_owner) : tensor<{capacity * width + 8}xf32>
      check.expect.bitwise actual(%weight_owner) expected(%weight_owner) : tensor<{width * columns + 16}x{wire_type}>
      check.expect.bitwise actual(%count) expected(%count) : tensor<3xi32>
      check.expect.bitwise actual(%packed) expected(%packed) : tensor<16xi8>
    }}
  }}
  check.return
}}
""")
    return "".join(out)


def main(destination):
    declaration = "template.decl @llm.projection.canonical_rows_prepacked(%rows:index,%capacity:index,%width:index,%columns:index,%tag:index,%bytes:index,%count:buffer,%input:buffer,%packed:buffer,%weight:view<[%bytes]xi8>,%output:buffer)\n"
    declaration += "template.decl @llm.projection.policy_rows(%profile:index,%rows:index,%width:index,%columns:index,%tag:index,%bytes:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)\n"
    declaration += "template.decl @llm.projection.project_prepared(%policy:index,%rows:index,%capacity:index,%width:index,%columns:index,%tag:index,%bytes:index,%fixed:i32,%origin:offset,%count:buffer,%input:buffer,%packed:buffer,%weight:view<[%bytes]xi8>,%output:buffer)\n"
    declaration += "kernel.decl @llm.projection.raw_singleton_f16(%N:index) launch(%K:index,%N:index,%fixed:i32,%origin:offset,%count:buffer,%input:buffer,%weight:buffer,%output:buffer)\n"
    cases = [
        (r, 1024, 16, n)
        for r in (1, 8, 16, 17)
        for n in sorted({-1, 0, 1, r // 2, r, r + 1})
    ]
    text = declaration + "".join(fixture(*case) for case in cases)
    text += fixture(1, 7, 257, 1)
    text += fixture(8, 7, 3, 1, capacity=17)
    for rows in (1, 8, 17, 64):
        for active in sorted({0, 1, rows // 2, rows, rows + 1}):
            text += fixture(rows, 128, 7, active, route="rows")
    text += fixture(1, 7, 7, 1, route="fixed")
    text += fixture(8, 128, 7, 3, route="offset")
    for active in (-1, 0, 1, 2):
        text += fixture(1, 64, 67, active, route="cooperative")
    text += fixture(1, 2048, 64, 1, route="cooperative")
    Path(destination).write_text(text)


if __name__ == "__main__":
    main(sys.argv[1])
