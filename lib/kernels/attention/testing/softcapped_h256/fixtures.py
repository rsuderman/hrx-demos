# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent FP64 softcapped reference over a permuted F16 cache."""

import math
from pathlib import Path
import struct
import sys

CAPACITY = 128
STRIDE = 4096
KEY_ORIGIN = 64
VALUE_ORIGIN = KEY_ORIGIN + CAPACITY * STRIDE
CACHE_BYTES = VALUE_ORIGIN + CAPACITY * STRIDE + 64
MAP = (1, 0)
Q_OFFSET = 0.125
Q_STEP = 2**-14
SCALE = 0.125
CAP = 1.25

DECLARATIONS = """kernel.decl @llm.attention.softcapped_h256(%x:index,%y:index) launch(%rows:index,%parts:index,%capacity:index,%window:index,%pool:index,%ko:offset,%vo:offset,%mo:offset,%co:offset,%cap:f32,%scale:f32,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%out:buffer,%partials:buffer)
kernel.decl @llm.attention.softcapped_h256_merge() launch(%parts:index,%partials:buffer,%out:buffer)
"""


def key(token, head, column):
    return ((7 * token + 3 * head) % 17 - 8) / 64 + (column % 7 - 3) / 256


def value(token, head, column):
    return ((5 * token + 3 * head + column % 7) % 13 - 6) / 8


def kv_cache():
    data = bytearray([0xFF]) * CACHE_BYTES
    for token in range(CAPACITY):
        for head in range(8):
            offset = token * STRIDE + head * 512
            struct.pack_into(
                "<256e",
                data,
                KEY_ORIGIN + offset,
                *[key(token, head, d) for d in range(256)],
            )
            columns = [value(token, head, d) for d in range(256)]
            struct.pack_into("<256e", data, VALUE_ORIGIN + offset, *columns)
    return data


def expected(rows, count, base, window, paged):
    result = []
    for row in range(rows):
        end = base + row + 1
        if row >= count or not 0 < end <= CAPACITY:
            result.extend([0.0] * 4096)
            continue
        begin = max(0, end - window) if window else 0
        logical = range(begin, end)
        tokens = [MAP[i // 64] * 64 + i % 64 if paged else i for i in logical]
        for query_head in range(16):
            head = query_head // 2
            q = [
                Q_OFFSET + (row * 4096 + query_head * 256 + d) * Q_STEP
                for d in range(256)
            ]
            logits = [
                CAP
                * math.tanh(
                    math.fsum(q[d] * key(t, head, d) for d in range(256)) * SCALE / CAP
                )
                for t in tokens
            ]
            peak = max(logits)
            weights = [math.exp(logit - peak) for logit in logits]
            total = math.fsum(weights)
            result.extend(
                math.fsum(p * value(t, head, d) for t, p in zip(tokens, weights))
                / total
                for d in range(256)
            )
    return struct.pack(f"<{len(result)}f", *result)


def data(name, payload):
    return f'global.rodata.def @{name} = bytes("{payload.hex()}")\n'


def fixture(name, rows, count, base, window, paged, parts):
    size = rows * 4096
    signature = "%control: buffer, %map: buffer, %query: buffer, %cache: buffer, %output: buffer"
    tensors = f"tensor<9xi32>, tensor<6xi32>, tensor<{size}xf32>, tensor<{CACHE_BYTES}xi8>, tensor<{size}xf32>"
    buffers = "%control, %map, %query, %cache, %output"
    control = struct.pack("<9i", 77, 77, count, base, 0, 0, 0, 77, 77)
    result = [
        data(f"{name}.control", control),
        data(f"{name}.result", expected(rows, count, base, window, paged)),
        f"""
func.def @{name}.init({signature}) {{
  %zero = index.constant 0 : offset
  %cb = index.constant 36 : offset
  %mb = index.constant 24 : offset
  %kb = index.constant {CACHE_BYTES} : offset
  %c = global.load @{name}.control : buffer
  %m = global.load @capped.test.map : buffer
  %k = global.load @capped.test.cache : buffer
  buffer.copy %c[%zero], %control[%zero], %cb
  buffer.copy %m[%zero], %map[%zero], %mb
  buffer.copy %k[%zero], %cache[%zero], %kb
  func.return
}}
func.def @{name}.expected({signature}) {{
  %zero = index.constant 0 : offset
  %bytes = index.constant {size * 4} : offset
  %expected = global.load @{name}.result : buffer
  buffer.copy %expected[%zero], %output[%zero], %bytes
  func.return
}}
command.def @{name}.actual() launch({signature}) {{
  %rows = index.constant {rows} : index
  %parts = index.constant {parts} : index
  %capacity = index.constant {CAPACITY} : index
  %window = index.constant {window} : index
  %pool = index.constant {CAPACITY if paged else 0} : index
  %ko = index.constant {KEY_ORIGIN} : offset
  %vo = index.constant {VALUE_ORIGIN} : offset
  %mo = index.constant 8 : offset
  %co = index.constant 8 : offset
  %cap = scalar.constant {CAP} : f32
  %scale = scalar.constant {SCALE} : f32
  %bytes = index.constant {16 * parts * 264 * 4 if parts > 1 else 16} : offset
  %partial = buffer.alloca<global> align(256) %bytes : buffer
  kernel.launch @llm.attention.softcapped_h256[%rows, %parts](%rows, %parts, %capacity, %window, %pool, %ko, %vo, %mo, %co, %cap, %scale, %control, %map, %query, %cache, %output, %partial) : [index, index](index, index, index, index, index, offset, offset, offset, offset, f32, f32, buffer, buffer, buffer, buffer, buffer, buffer)
""",
    ]
    if parts > 1:
        result.append(
            "  kernel.launch @llm.attention.softcapped_h256_merge[](%parts, %partial, %output) : [](index, buffer, buffer)\n"
        )
    inactive = max(rows - count, 0) * 4096
    inactive_view = (
        f"    %inactive = check.tensor.view %output offset({(size - inactive) * 4}) : tensor<{size}xf32> -> tensor<{inactive}xf32>\n"
        if inactive
        else ""
    )
    inactive_check = (
        f"      check.expect.bitwise actual(%inactive) expected(%inactive) : tensor<{inactive}xf32>\n"
        if inactive
        else ""
    )
    result.append(f"""  command.return
}}
check.scenario @{name} {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %control = check.generate.fill value(0) : tensor<9xi32>
    %map = check.generate.fill value(0) : tensor<6xi32>
    %query = check.generate.iota offset({Q_OFFSET}) step({Q_STEP}) : tensor<{size}xf32>
    %cache = check.generate.fill value(0) : tensor<{CACHE_BYTES}xi8>
    %owner = check.generate.fill value(77.0) : tensor<{size + 8}xf32>
    %output = check.tensor.view %owner offset(16) : tensor<{size + 8}xf32> -> tensor<{size}xf32>
    %before = check.tensor.view %owner offset(0) : tensor<{size + 8}xf32> -> tensor<4xf32>
    %after = check.tensor.view %owner offset({(size + 4) * 4}) : tensor<{size + 8}xf32> -> tensor<4xf32>
{inactive_view}    check.generate<@{name}.init>({buffers}) : ({tensors}) -> ()
    check.compare<@{name}.actual, @{name}.expected>({buffers}) : ({tensors}) -> () {{
      check.expect.approximate actual(%output) expected(%output) atol(0.00003) rtol(0.0) nan(same) : tensor<{size}xf32>, tensor<{size}xf32>
{inactive_check}      check.expect.bitwise actual(%before) expected(%before) : tensor<4xf32>
      check.expect.bitwise actual(%after) expected(%after) : tensor<4xf32>
      check.expect.bitwise actual(%control) expected(%control) : tensor<9xi32>
      check.expect.bitwise actual(%map) expected(%map) : tensor<6xi32>
      check.expect.bitwise actual(%query) expected(%query) : tensor<{size}xf32>
      check.expect.bitwise actual(%cache) expected(%cache) : tensor<{CACHE_BYTES}xi8>
    }}
  }}
  check.return
}}
""")
    return "".join(result)


def emit(path):
    cases = [
        ("capped.prefill_paged_window", 3, 2, 63, 5, True, 1),
        ("capped.prefill_dense_global", 2, 2, 63, 0, False, 1),
        ("capped.decode_paged_window", 1, 1, 66, 65, True, 8),
        ("capped.decode_dense_global", 1, 1, 127, 0, False, 8),
        ("capped.decode_short_window", 1, 1, 64, 3, True, 8),
        ("capped.decode_inactive", 1, 0, 80, 0, True, 8),
    ]
    path.write_text(
        DECLARATIONS
        + data("capped.test.cache", kv_cache())
        + data("capped.test.map", struct.pack("<6i", 77, 77, *MAP, 77, 77))
        + "".join(fixture(*case) for case in cases)
    )


if __name__ == "__main__":
    emit(Path(sys.argv[1]))
