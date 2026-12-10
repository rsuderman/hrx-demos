#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Observable preparation subjects; expectations are independent logical bytes.

Q8 anchors have known integer codes, exact dyadic scales and a residual safely
away from code/half-metadata rounding boundaries. Native reciprocal estimates
are deliberately not simulated with CPU division. MMQ's original-value sum is
observable and differs from canonical/MMVQ's scaled integer sum.
"""

import math
from pathlib import Path
import struct
import sys

from canonical_fixtures import bank, copy_body, f32, fixture_config

HEADER = """// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
template.decl @llm.projection.pack_input(%policy:index,%launch:index,%capacity:index,%width:index,%row_origin:index,%fixed:i32,%count_origin:offset,%count:buffer,%input:buffer,%packed:buffer)
kernel.decl @llm.projection.prepare_f32_prefix(%capacity:index,%width:index) launch(%capacity:index,%width:index,%count:buffer,%input:buffer,%output:buffer)
kernel.decl @llm.projection.prepare_scaled_f16(%capacity:index,%padded:index,%width:index) launch(%capacity:index,%padded:index,%width:index,%origin:offset,%count:buffer,%input:buffer,%scales:buffer,%output:buffer)
template.decl @llm.projection.scaled_f16_store(%tag:index,%rows:index,%width:index,%columns:index,%bytes:index,%count:buffer,%prepared:buffer,%scales:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
template.decl @llm.projection.project_packed(%policy:index,%tag:index,%launch:index,%capacity:index,%width:index,%columns:index,%bytes:index,%row_origin:index,%fixed:i32,%count_origin:offset,%count:buffer,%packed:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
"""


def bytes_of(values, kind):
    return struct.pack("<" + kind * len(values), *values)


def scenario(
    name,
    buffers,
    inputs,
    outputs,
    command,
    benchmark=False,
    approximate=(),
    inactive=0,
    inactive_numeric_zero=False,
    tolerances=None,
    initializers="",
    unchecked=(),
    expected_initializers="",
):
    """Build checks with disjoint nonzero-origin views and whole-owner assertions.

    buffers: (name, element type, size, initial fill). Input and expected output
    banks are authored on the host, never captured from the subject.
    tolerances optionally maps approximate output roles to (atol, rtol).
    initializers adds setup calls for compact generated banks.
    """
    text = []
    init, expected = "", ""
    for role, data in inputs.items():
        text.append(bank(name + ".input_" + role, data))
        kind, size = next((k, n) for r, k, n, _ in buffers if r == role)
        init += copy_body(name + ".input_" + role, role, size, kind)
    for role, data in outputs.items():
        text.append(bank(name + ".gold_" + role, data))
        kind, size = next((k, n) for r, k, n, _ in buffers if r == role)
        expected += copy_body(name + ".gold_" + role, role, size, kind)
    args = ",".join(f"%{r}:buffer" for r, _, _, _ in buffers)
    types = ",".join(f"tensor<{n}x{k}>" for _, k, n, _ in buffers)
    operands = ",".join("%" + r for r, _, _, _ in buffers)
    text.append(
        f"func.def @{name}.init({args}) {{\n{init}{initializers}  func.return\n}}\n"
    )
    text.append(
        f"func.def @{name}.expected({args}) {{\n{expected_initializers}{expected}  func.return\n}}\n"
    )
    text.append(
        f"command.def @{name}.actual() launch({args}) {{\n{command}  command.return\n}}\n"
    )
    text.append(
        f"check.scenario @{name} {{\n  check.trial[1](%trial:index,%entropy:check.entropy) {{\n"
    )
    for role, kind, size, fill in buffers:
        item = {"i8": 1, "i32": 4, "f32": 4, "f16": 2}[kind]
        guard = 16 // item
        text.append(
            f"    %{role}_owner = check.generate.fill value({fill}) : tensor<{size+2*guard}x{kind}>\n"
        )
        text.append(
            f"    %{role} = check.tensor.view %{role}_owner offset(16) : tensor<{size+2*guard}x{kind}> -> tensor<{size}x{kind}>\n"
        )
        if role in approximate or role in unchecked:
            text.append(
                f"    %{role}_head = check.tensor.view %{role}_owner offset(0) : tensor<{size+2*guard}x{kind}> -> tensor<{guard}x{kind}>\n"
            )
            text.append(
                f"    %{role}_tail = check.tensor.view %{role}_owner offset({16+size*item}) : tensor<{size+2*guard}x{kind}> -> tensor<{guard}x{kind}>\n"
            )
    if inactive:
        size = next(n for r, k, n, _ in buffers if r == "product")
        text.append(
            f"    %product_inactive = check.tensor.view %product offset({4*(size-inactive)}) : tensor<{size}xf32> -> tensor<{inactive}xf32>\n"
        )
    text.append(f"    check.generate<@{name}.init>({operands}) : ({types}) -> ()\n")
    text.append(
        f"    check.compare<@{name}.actual,@{name}.expected>({operands}) : ({types}) -> () {{\n"
    )
    for role, kind, size, _ in buffers:
        guard = 16 // {"i8": 1, "i32": 4, "f32": 4, "f16": 2}[kind]
        if role in unchecked:
            # A separate exact comparison witness checks this complete payload.
            # Keep allocation guards independent from that witness.
            for edge in ("head", "tail"):
                text.append(
                    f"      check.expect.bitwise actual(%{role}_{edge}) expected(%{role}_{edge}) : tensor<{guard}x{kind}>\n"
                )
            continue
        if role in approximate:
            atol, rtol = (tolerances or {}).get(role, (0.0001, 0.0005))
            text.append(
                f"      check.expect.approximate actual(%{role}) expected(%{role}) atol({atol}) rtol({rtol}) nan(same) : tensor<{size}x{kind}>,tensor<{size}x{kind}>\n"
            )
            text.append(
                f"      check.expect.bitwise actual(%{role}_head) expected(%{role}_head) : tensor<{guard}x{kind}>\n"
            )
            text.append(
                f"      check.expect.bitwise actual(%{role}_tail) expected(%{role}_tail) : tensor<{guard}x{kind}>\n"
            )
        else:
            text.append(
                f"      check.expect.bitwise actual(%{role}_owner) expected(%{role}_owner) : tensor<{size+2*guard}x{kind}>\n"
            )
    if inactive:
        if inactive_numeric_zero:
            # Arithmetic marked nsz defines zero value, not its sign bit.
            text.append(
                f"      check.expect.approximate actual(%product_inactive) expected(%product_inactive) atol(0.0) rtol(0.0) nan(same) : tensor<{inactive}xf32>,tensor<{inactive}xf32>\n"
            )
        else:
            text.append(
                f"      check.expect.bitwise actual(%product_inactive) expected(%product_inactive) : tensor<{inactive}xf32>\n"
            )
    text.append("    }\n  }\n  check.return\n}\n")
    if benchmark:
        text.append(f"check.benchmark<@{name}> @bench_{name}\n")
    return "".join(text)


def bitwise_equal_kernel(name):
    """GPU byte comparison with one exact witness per lane."""
    return """kernel.def @fixture.bitwise_equal(%bytes:index) {
  %one = index.constant 1 : index
  %threads = index.constant 256 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%threads,%one,%one) : index
} launch(%bytes:index,%a:buffer,%b:buffer,%flags:buffer) {
  %o = index.constant 0 : offset
  %zero = index.constant 0 : index
  %step = index.constant 256 : index
  %lane = kernel.workitem.id<x> : index
  %av = buffer.view %a[%o] : buffer -> view<[%bytes]xi8>
  %bv = buffer.view %b[%o] : buffer -> view<[%bytes]xi8>
  %yes = scalar.constant true : i1
  %same = scf.for %i = [%lane to %bytes step %step](%equal = %yes : i1) -> (i1) {
    %x = view.load %av[%i] : view<[%bytes]xi8> -> i8
    %y = view.load %bv[%i] : view<[%bytes]xi8> -> i8
    %match = scalar.cmpi eq, %x, %y : i8
    %next = scalar.andi %equal, %match : i1
    scf.yield %next : i1
  }
  %one32 = scalar.constant 1 : i32
  %zero32 = scalar.constant 0 : i32
  %result = scf.select %same, %one32, %zero32 : i32
  %out = buffer.view %flags[%o] : buffer -> view<256xi32>
  view.store %result, %out[%lane] : i32, view<256xi32>
  kernel.return
}
""".replace("@fixture.bitwise_equal", "@" + name)


def q8_row(row, width):
    # Four different 32-value groups, including exactly zero, signed extrema,
    # nonuniform codes and an original-value-sum-sensitive group.
    factor = (-1 if row % 2 else 1) * 2.0 ** (row % 3)
    values, codes = [], []
    for block in range(width // 32):
        if block % 4 == 0:
            group, quantized = [0.0] * 32, [0] * 32
        elif block % 4 == 1:
            group = [
                factor * v for v in (127 / 128, 321 / 1024, -28 / 128, -56 / 128)
            ] * 8
            quantized = [
                int(math.copysign(1, factor)) * q for q in (127, 40, -28, -56)
            ] * 8
        else:
            quantized = [
                ((j * 17 + block * 3 + row * 5) % 255) - 127 for j in range(32)
            ]
            quantized[0] = 127
            group = [q * abs(factor) / 128 for q in quantized]
        values.extend(group)
        codes.extend(quantized)
    return values, codes


def packet_bytes(values, codes, mmq):
    """Encode wire metadata from known codes/scales, not a reciprocal emulator."""
    out = bytearray()
    for start in range(0, len(values), 128):
        payload, metadata = bytearray(), bytearray()
        for block in range(4):
            begin = start + block * 32
            v, q = values[begin : begin + 32], codes[begin : begin + 32]
            if not v:
                v, q = [0.0] * 32, [0] * 32
            # All nonzero extrema are exactly 127 times a dyadic scale. This
            # division reconstructs that independently chosen exact scale only.
            d = max(map(abs, v)) / 127
            assert d == 0 or math.frexp(d)[0] == 0.5
            s = math.fsum(v) if mmq else sum(q) * d
            metadata.extend(struct.pack("<ee", d, s))
            payload.extend(x & 255 for x in q)
        out.extend(metadata + payload)
    return bytes(out)


def q8_case(policy, capacity, active, width, fixed=False, row_origin=0, consumer=0):
    count_origin = 4 if policy == 0 else 0
    name = f"prepare_{'compatible' if policy == 0 else 'canonical'}_c{capacity}_a{active}_k{width}_o{row_origin}_{'fixed' if fixed else 'dynamic'}"
    if consumer:
        name += f"_q{consumer}_complete"
    packed_size = capacity * ((width + 127) // 128) * 144
    inputs, prefix, gold = [], [], bytearray()
    for row in range(capacity):
        live = row_origin <= row < row_origin + active
        v, q = q8_row(row, width)
        inputs.extend(v if live else [math.nan] * width)
        prefix.extend(v if live else [0.0] * width)
        if not live and policy == 0:
            gold.extend(bytes([91]) * (width // 128 * 144))
        else:
            gold.extend(
                packet_bytes(
                    v if live else [0.0] * width,
                    q if live else [0] * width,
                    policy == 0 and active > 8,
                )
            )
    counts = [2, active, 7, 11] if count_origin else [active, 7, 11, 13]
    if fixed:
        counts[1] = 0  # Must be ignored by the fixed-count interface.
    buffers = [
        ("input", "f32", capacity * width, -777.0),
        ("count", "i32", 4, -19),
        ("prefix", "f32", capacity * width, -991.0),
        ("packed", "i8", packed_size, 91),
    ]
    command = f"""  %policy = index.constant {policy} : index
  %C = index.constant {capacity} : index
  %K = index.constant {width} : index
  %row_origin = index.constant {row_origin} : index
  %fixed = scalar.constant {active if fixed else -1} : i32
  %origin = index.constant {count_origin} : offset
"""
    source = "%input"
    outputs = {"packed": bytes(gold)}
    if policy == 1:
        command += "  kernel.launch @llm.projection.prepare_f32_prefix[%C,%K](%C,%K,%count,%input,%prefix) : [index,index](index,index,buffer,buffer,buffer)\n"
        source = "%prefix"
        outputs["prefix"] = bytes_of(prefix, "f")
    command += f"  template.apply<@llm.projection.pack_input>(%policy,%C,%C,%K,%row_origin,%fixed,%origin,%count,{source},%packed) : (index,index,index,index,index,i32,offset,buffer,buffer,buffer)\n"
    initial = {"input": bytes_of(inputs, "f"), "count": bytes_of(counts, "i")}
    if consumer:
        weight, coefficient, correction = consumer_weight(consumer)
        buffers += [
            ("weight", "i8", len(weight), 19),
            ("product", "f32", capacity * 64, -991.0),
        ]
        initial["weight"] = weight
        products = []
        for row in range(capacity):
            if row_origin <= row < row_origin + active:
                v, q = q8_row(row, width)
                dot = 0.0
                for block in range(width // 32):
                    begin = block * 32
                    values, codes = v[begin : begin + 32], q[begin : begin + 32]
                    scale = max(map(abs, values)) / 127
                    stored_sum = (
                        math.fsum(values)
                        if policy == 0 and active > 8
                        else sum(codes) * scale
                    )
                    dot += coefficient * sum(codes) * scale - correction * stored_sum
                products.extend([f32(dot)] * 64)
            else:
                products.extend([-991.0 if policy == 0 else 0.0] * 64)
        outputs["product"] = bytes_of(products, "f")
        command += consumer_constants(consumer, len(weight))
        command += "  template.apply<@llm.projection.project_packed>(%policy,%tag,%C,%C,%K,%N,%bytes,%row_origin,%fixed,%origin,%count,%packed,%weights,%product) : (index,index,index,index,index,index,index,index,i32,offset,buffer,buffer,view<[%bytes]xi8>,buffer)\n"
    return scenario(
        name,
        buffers,
        initial,
        outputs,
        command,
        benchmark=(
            capacity == 17 and active == (9 if policy == 0 else 17) and width == 256
        )
        or (fixed and active in (1, 3)),
        approximate=("product",) if consumer else (),
        inactive=(capacity - active) * 64 if consumer else 0,
    )


def scaled_case(capacity, padded, active, width, consumer=0):
    name = f"prepare_scaled_c{capacity}_p{padded}_a{active}_k{width}"
    if consumer:
        name += f"_q{consumer}_complete"
    inputs, halves, factors = [], [], []
    for row in range(padded):
        if row < active:
            maximum = [16383.9990234375, 16384.0, 32768.0, 65536.0, 0.0][row % 5]
            exponent = (
                max(0, min(100, math.frexp(maximum)[1] - 1 - 13)) if maximum else 0
            )
            scale, inverse = 2.0**-exponent, 2.0**exponent
            # Both even/odd F16 ties, signs, zero and exponent boundaries.
            pattern = (
                [
                    maximum,
                    -maximum / 2,
                    inverse * 1.00048828125,
                    -inverse * 1.00146484375,
                    0.0,
                    inverse * 0.333251953125,
                ]
                if maximum
                else [0.0] * 6
            )
            values = [f32(pattern[k % len(pattern)]) for k in range(width)]
            factors.extend((scale, inverse))
            halves.extend(f32(v * scale) for v in values)
            inputs.extend(values)
        else:
            factors.extend((0.0, 0.0))
            halves.extend([0.0] * width)
            if row < capacity:
                inputs.extend([math.nan] * width)
    buffers = [
        ("input", "f32", capacity * width, -777.0),
        ("count", "i32", 5, -19),
        ("scales", "f32", padded * 2, -991.0),
        ("output", "f16", padded * width, -991.0),
    ]
    command = f"""  %C = index.constant {capacity} : index
  %P = index.constant {padded} : index
  %K = index.constant {width} : index
  %origin = index.constant 4 : offset
  kernel.launch @llm.projection.prepare_scaled_f16[%C,%P,%K](%C,%P,%K,%origin,%count,%input,%scales,%output) : [index,index,index](index,index,index,offset,buffer,buffer,buffer,buffer)
"""
    initial = {
        "input": bytes_of(inputs, "f"),
        "count": bytes_of([0, active, 7, 11, 13], "i"),
    }
    outputs = {"scales": bytes_of(factors, "f"), "output": bytes_of(halves, "e")}
    if consumer:
        weight, coefficient, correction = consumer_weight(consumer)
        buffers += [
            ("weight", "i8", len(weight), 19),
            ("product", "f32", padded * 64, -991.0),
            ("consumer_count", "i32", 3, -19),
        ]
        initial["weight"] = weight
        initial["consumer_count"] = bytes_of([active, 7, 11], "i")
        rounded = struct.unpack("<" + "e" * len(halves), bytes_of(halves, "e"))
        products = []
        for row in range(padded):
            value = (
                f32(
                    math.fsum(rounded[row * width : (row + 1) * width])
                    * (coefficient - correction)
                    * factors[row * 2 + 1]
                )
                if row < active
                else 0.0
            )
            products.extend([value] * 64)
        outputs["product"] = bytes_of(products, "f")
        command += consumer_constants(consumer, len(weight))
        command += "  template.apply<@llm.projection.scaled_f16_store>(%tag,%P,%K,%N,%bytes,%consumer_count,%output,%scales,%weights,%product) : (index,index,index,index,index,buffer,buffer,buffer,view<[%bytes]xi8>,buffer)\n"
    return scenario(
        name,
        buffers,
        initial,
        outputs,
        command,
        benchmark=(capacity == 17 and active == 17 and width == 256),
        approximate=("product",) if consumer else (),
        inactive=(padded - active) * 64 if consumer else 0,
    )


def consumer_weight(tag):
    # Uniform logical coefficient, independently encoded in the real wire
    # formats. Q4 min correction consumes and exposes the policy sum metadata.
    if tag == 12:
        block = (
            struct.pack("<ee", 1 / 1024, 1 / 2048)
            + bytes([1] * 8 + [17] * 4)
            + bytes([17] * 128)
        )
        return block * 64, 1 / 1024, 1 / 2048
    assert tag == 14
    unsigned = 35
    block = (
        bytes([(unsigned & 15) * 17] * 128)
        + bytes([(unsigned >> 4) * 85] * 64)
        + bytes([1] * 16)
        + struct.pack("<e", 1 / 1024)
    )
    return block * 64, 3 / 1024, 0.0


def consumer_constants(tag, size):
    return f"""  %tag = index.constant {tag} : index
  %N = index.constant 64 : index
  %bytes = index.constant {size} : index
  %weight_origin = index.constant 0 : offset
  %weights = buffer.view %weight[%weight_origin] : buffer -> view<[%bytes]xi8>
"""


def emit():
    text = [HEADER, fixture_config(tokens=512, groups=4096)]
    for c, p, active, k in (
        [(17, 64, a, 256) for a in (0, 1, 17)]
        + [(128, 128, a, 256) for a in (63, 64, 65)]
        + [(1, 1, a, 256) for a in (0, 1)]
        + [(17, 64, 17, 1024)]
    ):
        text.append(scaled_case(c, p, active, k))
    for c in (1, 17):
        for k in (128, 160, 256):
            for active in sorted({0, 1, c}):
                text.append(q8_case(1, c, active, k))
    for active in (0, 1, 2, 3, 4, 8, 9, 17):
        text.append(q8_case(0, 17, active, 256))
    for active in (1, 3, 9):
        for fixed in (False, True):
            text.append(q8_case(0, 17, active, 256, fixed, 2))
    for tag in (12, 14):
        text.append(scaled_case(17, 64, 17, 256, tag))
        text.append(q8_case(1, 17, 17, 256, consumer=tag))
        for active in (1, 3, 9):
            text.append(q8_case(0, 17, active, 256, consumer=tag))
    return "".join(text)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(emit())
