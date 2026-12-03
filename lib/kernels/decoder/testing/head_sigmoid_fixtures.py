#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""First complete gated prefill case, using the maintained F64 attention oracle."""

import math
from pathlib import Path
import struct
import sys

from attention_reference import history_key, history_value
from h128_wave32_fixtures import dense_coefficients, oracle
from reference import f32


def emit_case(
    prefix,
    rows,
    capacity,
    base,
    count,
    kh,
    pool=0,
    page_map=(),
    fill_all=False,
    selected=False,
    window=0,
):
    heads, width = 4 * kh, 128
    size = rows * heads * width
    scale = f32(1 / math.sqrt(width))
    valid = (
        max(0, min(count, capacity - base)) if 0 < count <= rows and base >= 0 else 0
    )
    means, _ = oracle(rows, capacity, base, count, kh, "g4_dense", 4, window=window)
    query = [
        value
        for row in range(rows)
        for head in range(heads)
        for value in (
            dense_coefficients(head, row) if row < valid else [math.nan] * width
        )
    ]
    logits = [
        (-80.0, -3.0, 0.0, 1.5, 80.0)[(row + 2 * head) % 5] if row < valid else math.nan
        for row in range(rows)
        for head in range(heads)
    ]
    physical = pool or capacity
    stride = kh * width
    # Poison only truly unread rows/pages. Every shared live prefix key is staged.
    cache = [-77.0] * 8 + [math.nan] * (2 * physical * stride) + [-77.0] * 8
    end = capacity if fill_all else (base + valid if valid else 0)
    first_key = max(0, base + 1 - window) if window and valid else 0
    for token in range(first_key, end):
        position = page_map[token // 64] * 64 + token % 64 if pool else token
        assert 0 <= position < physical
        for head in range(kh):
            for lane in range(width):
                at = 8 + position * stride + head * width + lane
                cache[at] = history_key(token, head, lane)
                cache[at + physical * stride] = history_value(token, head, lane)
    expected = [
        (
            f32(
                (means[row * heads + head] + lane % 7 / 32)
                / (1 + math.exp(-logits[row * heads + head]))
            )
            if row < valid
            else 0.0
        )
        for row in range(rows)
        for head in range(heads)
        for lane in range(width)
    ]
    epoch = [-77, -77, -77, count, base, 0, 0, 0, -77, -77]
    maps = len(page_map) + 2 if pool else 1
    payloads = {
        "epoch": ("i", epoch),
        "q": ("f", query),
        "gate": ("f", logits),
        "cache": ("e", cache),
        "gold": ("f", expected),
    }
    if pool:
        assert len(page_map) == (capacity + 63) // 64
        payloads["map"] = ("i", [-77, *page_map, -77])
    out = ["// Independent F64 attention plus head sigmoid; no observed-output gold.\n"]
    out += [
        "kernel.decl @llm.attention.gated_window_rows_h128(%R:index,%QH:index,%KH:index) launch(%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%window:index,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%gate:buffer,%cache:buffer,%out:buffer)\n",
        "kernel.decl @llm.platform.attention.flash_prefill_h128_gqa4_sigmoid_bulk(%R:index,%launch_kh:index) launch(%R:index,%KH:index,%C:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%go:offset,%epoch:buffer,%map:buffer,%q:buffer,%gate:buffer,%cache:buffer,%out:buffer)\n",
    ]
    if window:
        out[-1] = (
            out[-1]
            .replace(
                "flash_prefill_h128_gqa4_sigmoid_bulk(",
                "flash_prefill_h128_gqa4_sigmoid_window_bulk(",
            )
            .replace("%out:buffer)\n", "%out:buffer,%window:index)\n")
        )
    if selected:
        out.append(
            "template.decl @llm.attention.decode_gated_rows(%kind:index,%H:index,%rows:index,%qh:index,%kh:index,%layer:index,%layers:index,%C:index,%W:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%gate:buffer,%cache:buffer,%out:buffer)\n"
        )
    declaration_count = len(out)
    for name, (code, values) in payloads.items():
        data = b"".join(struct.pack("<" + code, value) for value in values)
        out.append(f'global.rodata.def @head_sigmoid.{name} = bytes("{data.hex()}")\n')
    out.append(
        "func.def @head_sigmoid.init(%epoch:buffer,%map:buffer,%q:buffer,%gate:buffer,%cache:buffer) {\n  %origin=index.constant 0:offset\n"
    )
    for name in ("epoch", "q", "gate", "cache") + (("map",) if pool else ()):
        code, values = payloads[name]
        byte_length = struct.calcsize("<" + code) * len(values)
        out.append(
            f"  %{name}_source=global.load @head_sigmoid.{name}:buffer\n  %{name}_bytes=index.constant {byte_length}:offset\n  buffer.copy %{name}_source[%origin],%{name}[%origin],%{name}_bytes\n"
        )
    out.append("  func.return\n}\n")
    signature = (
        "%epoch:buffer,%map:buffer,%q:buffer,%gate:buffer,%cache:buffer,%out:buffer"
    )
    out.append(
        f"func.def @head_sigmoid.expected({signature}) {{\n  %origin=index.constant 0:offset\n  %size=index.constant {size * 4}:offset\n  %source=global.load @head_sigmoid.gold:buffer\n  buffer.copy %source[%origin],%out[%origin],%size\n  func.return\n}}\n"
    )
    for arm in (("selected",) if selected else ("native", "candidate")):
        out.append(f"command.def @head_sigmoid.{arm}() launch({signature}) {{\n")
        for name, value, typ in (
            ("R", rows, "index"),
            ("QH", heads, "index"),
            ("KH", kh, "index"),
            ("C", capacity, "index"),
            ("P", pool, "index"),
            ("zero", 0, "index"),
            ("one", 1, "index"),
            ("cb", 16, "offset"),
            ("co", 12, "offset"),
            ("origin", 0, "offset"),
            ("mo", 4 if pool else 0, "offset"),
            ("stride", 2 * stride, "offset"),
            ("vo", 16 + physical * 2 * stride, "offset"),
        ):
            out.append(f"  %{name}=index.constant {value}:{typ}\n")
        out.append(f"  %scale=scalar.constant {scale!r}:f32\n")
        if window:
            out.append(f"  %window=index.constant {window}:index\n")
        if arm == "selected":
            out.append(
                "  %H=index.constant 128:index\n  template.apply<@llm.attention.decode_gated_rows>(%zero,%H,%R,%QH,%KH,%zero,%one,%C,%zero,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%gate,%cache,%out):(index,index,index,index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\n"
            )
        elif arm == "native":
            out.append(
                "  kernel.launch @llm.attention.gated_window_rows_h128[%R,%QH,%KH](%KH,%zero,%one,%C,%P,%scale,%zero,%cb,%co,%mo,%epoch,%map,%q,%gate,%cache,%out):[index,index,index](index,index,index,index,index,f32,index,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\n"
            )
        else:
            out.append(
                "  kernel.launch @llm.platform.attention.flash_prefill_h128_gqa4_sigmoid_bulk[%R,%KH](%R,%KH,%C,%P,%scale,%stride,%cb,%vo,%mo,%co,%origin,%origin,%origin,%epoch,%map,%q,%gate,%cache,%out):[index,index](index,index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\n"
            )
        if window:
            if arm == "native":
                out[-1] = out[-1].replace("%scale,%zero,%cb", "%scale,%window,%cb")
            elif arm == "selected":
                out[-1] = out[-1].replace("%C,%zero,%P,%scale", "%C,%window,%P,%scale")
            else:
                out[-1] = (
                    out[-1]
                    .replace(
                        "flash_prefill_h128_gqa4_sigmoid_bulk[",
                        "flash_prefill_h128_gqa4_sigmoid_window_bulk[",
                    )
                    .replace("%cache,%out):", "%cache,%out,%window):")
                    .replace("buffer,buffer,buffer)\n", "buffer,buffer,buffer,index)\n")
                )
        out.append("  command.return\n}\n")
        inactive = (
            f"    %inactive=check.tensor.view %out offset({valid * heads * width * 4}):tensor<{size}xf32> -> tensor<{(rows-valid)*heads*width}xf32>\n"
            if valid < rows
            else ""
        )
        out.append(f"""check.scenario @head_sigmoid.{arm}.case {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %epoch=check.generate.fill value(-77):tensor<10xi32>
    %map=check.generate.fill value(-77):tensor<{maps}xi32>
    %qowner=check.generate.fill value(-77.0):tensor<{size + 2}xf32>
    %q=check.tensor.view %qowner offset(4):tensor<{size + 2}xf32> -> tensor<{size}xf32>
    %gowner=check.generate.fill value(-77.0):tensor<{rows * heads + 2}xf32>
    %gate=check.tensor.view %gowner offset(4):tensor<{rows * heads + 2}xf32> -> tensor<{rows * heads}xf32>
    %cache=check.generate.fill value(nan):tensor<{len(cache)}xf16>
    %owner=check.generate.fill value(-991.0):tensor<{size + 2}xf32>
    %out=check.tensor.view %owner offset(4):tensor<{size + 2}xf32> -> tensor<{size}xf32>
    %prefix=check.tensor.view %owner offset(0):tensor<{size + 2}xf32> -> tensor<1xf32>
    %suffix=check.tensor.view %owner offset({(size + 1) * 4}):tensor<{size + 2}xf32> -> tensor<1xf32>
    check.generate<@head_sigmoid.init>(%epoch,%map,%q,%gate,%cache):(tensor<10xi32>,tensor<{maps}xi32>,tensor<{size}xf32>,tensor<{rows * heads}xf32>,tensor<{len(cache)}xf16>) -> ()
{inactive}    check.compare<@head_sigmoid.{arm},@head_sigmoid.expected>(%epoch,%map,%q,%gate,%cache,%out):(tensor<10xi32>,tensor<{maps}xi32>,tensor<{size}xf32>,tensor<{rows * heads}xf32>,tensor<{len(cache)}xf16>,tensor<{size}xf32>) -> () {{
      check.expect.approximate actual(%out) expected(%out) atol(0.00001) rtol(0.0) nan(same):tensor<{size}xf32>,tensor<{size}xf32>
""")
        if valid < rows:
            out.append(
                f"      check.expect.bitwise actual(%inactive) expected(%inactive):tensor<{(rows-valid)*heads*width}xf32>\n"
            )
        for name, typ in (
            ("epoch", "10xi32"),
            ("map", f"{maps}xi32"),
            ("qowner", f"{size + 2}xf32"),
            ("gowner", f"{rows * heads + 2}xf32"),
            ("cache", f"{len(cache)}xf16"),
            ("prefix", "1xf32"),
            ("suffix", "1xf32"),
        ):
            out.append(
                f"      check.expect.bitwise actual(%{name}) expected(%{name}):tensor<{typ}>\n"
            )
        out.append("    }\n  }\n  check.return\n}\n")
    return "".join(out[:declaration_count]), "".join(out[declaration_count:]).replace(
        "@head_sigmoid.", "@" + prefix + "."
    )


def emit(path, guards=False, selected=False, window_first=False, window_guards=False):
    cases = [
        ("head_sigmoid", 32, 512, 256, 32, 1, 0, (), True),
    ]
    if guards or selected:
        cases = (cases if selected else []) + [
            (
                "head_sigmoid_paged_full",
                32,
                256,
                64,
                32,
                4,
                384,
                (3, 1, -77, -77),
                False,
            ),
            ("head_sigmoid_paged_partial", 32, 128, 63, 17, 1, 256, (2, 0), False),
            ("head_sigmoid_zero", 32, 128, 63, 0, 1, 256, (-77, -77), False),
            ("head_sigmoid_negative_base", 32, 128, -1, 32, 1, 256, (-77, -77), False),
            ("head_sigmoid_excess_count", 32, 128, 0, 33, 1, 256, (-77, -77), False),
            ("head_sigmoid_clipped", 32, 128, 127, 32, 1, 256, (2, 0), False),
        ]
    if window_first:
        assert not guards and not selected
        page_map = [-77] * 16
        for logical, physical in zip(range(4, 9), (10, 2, 15, 5, 11)):
            page_map[logical] = physical
        cases = [
            (
                "head_sigmoid_window_first",
                32,
                1024,
                512,
                32,
                4,
                1152,
                tuple(page_map),
                False,
            )
        ]
    windows = {}
    if window_guards:
        assert not guards and not window_first
        one_key_map = [-77] * 16
        one_key_map[8] = 11
        cases = [
            (
                "head_sigmoid_window_one",
                32,
                1024,
                512,
                32,
                4,
                1152,
                tuple(one_key_map),
                False,
            ),
            ("head_sigmoid_window_shifted", 32, 128, 63, 32, 1, 256, (2, 0), False),
            ("head_sigmoid_window_fresh", 32, 128, 0, 32, 1, 0, (), False),
            ("head_sigmoid_window_oversized", 32, 128, 63, 32, 1, 256, (2, 0), False),
            ("head_sigmoid_window_partial", 32, 128, 63, 17, 1, 256, (2, 0), False),
            ("head_sigmoid_window_zero", 32, 128, 63, 0, 1, 256, (-77, -77), False),
            (
                "head_sigmoid_window_negative_base",
                32,
                128,
                -1,
                32,
                1,
                256,
                (-77, -77),
                False,
            ),
            (
                "head_sigmoid_window_excess_count",
                32,
                128,
                0,
                33,
                1,
                256,
                (-77, -77),
                False,
            ),
            ("head_sigmoid_window_clipped", 32, 128, 127, 32, 1, 256, (2, 0), False),
        ]
        windows = {case[0]: 31 for case in cases}
        windows.update(
            head_sigmoid_window_one=1,
            head_sigmoid_window_fresh=256,
            head_sigmoid_window_oversized=257,
        )
    declarations = ""
    bodies = []
    for case in cases:
        declarations, body = emit_case(
            *case,
            selected=selected,
            window=windows.get(case[0], 256 if window_first else 0),
        )
        bodies.append(body)
    Path(path).write_text(declarations + "".join(bodies))


if __name__ == "__main__":
    emit(
        sys.argv[-1],
        "--guards" in sys.argv[1:-1],
        "--selected" in sys.argv[1:-1],
        "--window-first" in sys.argv[1:-1],
        "--window-guards" in sys.argv[1:-1],
    )
