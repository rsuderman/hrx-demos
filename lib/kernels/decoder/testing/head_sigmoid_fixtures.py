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
    group=4,
    head_sigmoid=True,
    zero_grid=False,
    softplus=False,
    prepared_element=False,
    benchmark=False,
):
    heads, width = group * kh, 128
    size = rows * heads * width
    scale = f32(1 / math.sqrt(width))
    valid = (
        max(0, min(count, capacity - base)) if 0 < count <= rows and base >= 0 else 0
    )
    means, _ = oracle(rows, capacity, base, count, kh, "g4_dense", group, window=window)
    query = [
        value
        for row in range(rows)
        for head in range(heads)
        for value in (
            dense_coefficients(head, row) if row < valid else [math.nan] * width
        )
    ]
    logits = [
        (
            (-80.0, -3.0, 0.0, 1.5, 80.0)[(row + 2 * head) % 5]
            if row < valid and head_sigmoid
            else math.nan
        )
        for row in range(rows)
        for head in range(heads)
    ]
    if prepared_element:
        assert (group == 16 or selected) and head_sigmoid and not softplus
        logits = [
            (
                f32(
                    (0.0, 1.0, 1 / (1 + math.exp(3)), 0.5, 1 / (1 + math.exp(-1.5)))[
                        (row + 2 * head + lane) % 5
                    ]
                )
                if row < valid
                else math.nan
            )
            for row in range(rows)
            for head in range(heads)
            for lane in range(width)
        ]
    gate_elements = len(logits)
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
                / ((1 + math.exp(-logits[row * heads + head])) if head_sigmoid else 1)
            )
            if row < valid
            else 0.0
        )
        for row in range(rows)
        for head in range(heads)
        for lane in range(width)
    ]
    if softplus:
        assert head_sigmoid and group in (6, 8)
        expected = [
            (
                f32(
                    (means[row * heads + head] + lane % 7 / 32)
                    * math.log1p(math.exp(logits[row * heads + head]))
                )
                if row < valid
                else 0.0
            )
            for row in range(rows)
            for head in range(heads)
            for lane in range(width)
        ]
    if prepared_element:
        expected = [
            (
                f32(
                    (means[row * heads + head] + lane % 7 / 32)
                    * logits[(row * heads + head) * width + lane]
                )
                if row < valid
                else 0.0
            )
            for row in range(rows)
            for head in range(heads)
            for lane in range(width)
        ]
    if zero_grid:
        assert (not head_sigmoid or softplus or prepared_element) and not selected
        expected = [-991.0] * size
        query = [math.nan] * size
        cache = [math.nan] * len(cache)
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
    if window and head_sigmoid and not softplus and not prepared_element:
        out[-1] = (
            out[-1]
            .replace(
                "flash_prefill_h128_gqa4_sigmoid_bulk(",
                "flash_prefill_h128_gqa4_sigmoid_window_bulk(",
            )
            .replace("%out:buffer)\n", "%out:buffer,%window:index)\n")
        )
    if not head_sigmoid:
        assert group in (6, 8) or selected
        out = [
            "// Independent F64 nongated Mellum window attention; no observed-output gold.\n",
            "kernel.decl @mellum.attention_rows_h128(%R:index,%QH:index,%KH:index) launch(%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)\n",
            "kernel.decl @llm.platform.attention.flash_prefill_h128_gqa8_window_bulk(%R:index,%launch_kh:index) launch(%R:index,%KH:index,%C:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer,%window:index)\n",
            f"func.def pure @loomify.config.layer_window(%layer:index) -> (index,index) {{\n  %window=index.constant {window}:index\n  %local=index.constant {int(window != 0)}:index\n  func.return %window,%local:index,index\n}}\n",
        ]
    if not head_sigmoid and group == 6:
        assert not selected and window == 0
        out[2] = (
            out[2]
            .replace(
                "gqa8_window_bulk(%R:index,%launch_kh:index)",
                "gqa6_precise_bulk(%R:index,%launch_kh:index,%prefix_limit:index)",
            )
            .replace(
                "launch(%R:index,%KH:index,%C:index",
                "launch(%R:index,%KH:index,%prefix_limit:index,%C:index",
            )
            .replace("%out:buffer,%window:index)", "%out:buffer)")
        )
    if softplus:
        out = [
            "// Independent F64 Laguna window attention and head softplus; no observed-output gold.\n",
            "kernel.decl @laguna.attention_rows_h128(%R:index,%QH:index,%KH:index) launch(%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%gate:buffer,%cache:buffer,%out:buffer)\n",
            "kernel.decl @llm.platform.attention.flash_prefill_h128_gqa8_softplus_window_bulk(%R:index,%launch_kh:index) launch(%R:index,%KH:index,%C:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%go:offset,%epoch:buffer,%map:buffer,%q:buffer,%gate:buffer,%cache:buffer,%out:buffer,%window:index)\n",
            f"func.def pure @loomify.config.layer_info(%layer:index) -> (index,index,index,index) {{\n  %qh=index.constant {heads}:index\n  %width=index.constant {heads * width}:index\n  %window=index.constant {window}:index\n  %local=index.constant {int(window != 0)}:index\n  func.return %qh,%width,%window,%local:index,index,index,index\n}}\n",
        ]
    if softplus and group == 6:
        out = [
            line.replace("gqa8_softplus_window_bulk", "gqa6_softplus_window_bulk")
            for line in out
        ]
    if prepared_element:
        out = [
            "// Independent F64 Muse attention times prepared element factors.\n",
            "kernel.decl @muse_glimmer.attention_rows_h128(%R:index,%QH:index,%KH:index) launch(%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%gate:buffer,%cache:buffer,%out:buffer)\n",
            "kernel.decl @llm.platform.attention.flash_prefill_h128_gqa16_element_window_bulk(%R:index,%launch_kh:index) launch(%R:index,%KH:index,%C:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%go:offset,%epoch:buffer,%map:buffer,%q:buffer,%gate:buffer,%cache:buffer,%out:buffer,%window:index)\n",
            f"func.def pure @loomify.config.layer_window(%layer:index) -> (index,index) {{\n  %window=index.constant {window}:index\n  %local=index.constant {int(window != 0)}:index\n  func.return %window,%local:index,index\n}}\n",
        ]
    if selected and head_sigmoid:
        out.append(
            "template.decl @llm.attention.decode_gated_rows(%kind:index,%H:index,%rows:index,%qh:index,%kh:index,%layer:index,%layers:index,%C:index,%W:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%gate:buffer,%cache:buffer,%out:buffer)\n"
        )
    if selected and not head_sigmoid:
        out.append(
            "template.decl @llm.attention.decode_window_rows(%H:index,%rows:index,%qh:index,%kh:index,%layer:index,%layers:index,%C:index,%W:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%query:buffer,%cache:buffer,%out:buffer)\n"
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
    for arm in (
        ("native", "candidate")
        if zero_grid and prepared_element
        else (
            ("zero_grid",)
            if zero_grid
            else (
                ("native", "selected")
                if selected and (not head_sigmoid or softplus or prepared_element)
                else ("selected",) if selected else ("native", "candidate")
            )
        )
    ):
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
        if window or not head_sigmoid or softplus or prepared_element:
            out.append(f"  %window=index.constant {window}:index\n")
        if prepared_element:
            if arm == "selected":
                out.append(
                    "  %kind=index.constant 2:index\n  %H=index.constant 128:index\n  template.apply<@llm.attention.decode_gated_rows>(%kind,%H,%R,%QH,%KH,%zero,%one,%C,%window,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%gate,%cache,%out):(index,index,index,index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\n"
                )
            elif arm == "native":
                out.append(
                    "  kernel.launch @muse_glimmer.attention_rows_h128[%R,%QH,%KH](%KH,%zero,%one,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%gate,%cache,%out):[index,index,index](index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\n"
                )
            else:
                out.append(
                    "  kernel.launch @llm.platform.attention.flash_prefill_h128_gqa16_element_window_bulk[%R,%KH](%R,%KH,%C,%P,%scale,%stride,%cb,%vo,%mo,%co,%origin,%origin,%origin,%epoch,%map,%q,%gate,%cache,%out,%window):[index,index](index,index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer,index)\n"
                )
        elif softplus:
            if arm == "selected":
                out.append(
                    "  %H=index.constant 128:index\n  template.apply<@llm.attention.decode_gated_rows>(%one,%H,%R,%QH,%KH,%zero,%one,%C,%window,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%gate,%cache,%out):(index,index,index,index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\n"
                )
            elif arm in ("native", "zero_grid"):
                out.append(
                    "  kernel.launch @laguna.attention_rows_h128[%R,%QH,%KH](%KH,%zero,%one,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%gate,%cache,%out):[index,index,index](index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\n"
                )
            else:
                out.append(
                    "  kernel.launch @llm.platform.attention.flash_prefill_h128_gqa8_softplus_window_bulk[%R,%KH](%R,%KH,%C,%P,%scale,%stride,%cb,%vo,%mo,%co,%origin,%origin,%origin,%epoch,%map,%q,%gate,%cache,%out,%window):[index,index](index,index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer,index)\n"
                )
        elif not head_sigmoid:
            if arm in ("native", "zero_grid"):
                out.append(
                    "  kernel.launch @mellum.attention_rows_h128[%R,%QH,%KH](%KH,%zero,%one,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%out):[index,index,index](index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                )
            elif arm == "selected":
                out.append(
                    "  %H=index.constant 128:index\n  template.apply<@llm.attention.decode_window_rows>(%H,%R,%QH,%KH,%zero,%one,%C,%window,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%out):(index,index,index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                )
            else:
                out.append(
                    "  kernel.launch @llm.platform.attention.flash_prefill_h128_gqa8_window_bulk[%R,%KH](%R,%KH,%C,%P,%scale,%stride,%cb,%vo,%mo,%co,%origin,%origin,%epoch,%map,%q,%cache,%out,%window):[index,index](index,index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,index)\n"
                )
        elif arm == "selected":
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
        if group == 6 and arm == "candidate":
            if softplus:
                out[-1] = out[-1].replace(
                    "gqa8_softplus_window_bulk", "gqa6_softplus_window_bulk"
                )
            else:
                out[-1] = (
                    out[-1]
                    .replace(
                        "gqa8_window_bulk[%R,%KH](%R,%KH,%C",
                        "gqa6_precise_bulk[%R,%KH,%zero](%R,%KH,%zero,%C",
                    )
                    .replace("%out,%window):", "%out):")
                    .replace(
                        ":[index,index](index,index,index,index,f32",
                        ":[index,index,index](index,index,index,index,index,f32",
                    )
                    .replace("buffer,buffer,buffer,index)\n", "buffer,buffer,buffer)\n")
                )
        if zero_grid:
            out[-1] = out[-1].replace(
                "attention_rows_h128[%R,", "attention_rows_h128[%zero,"
            )
            if prepared_element:
                out[-1] = out[-1].replace(
                    "element_window_bulk[%R,%KH]", "element_window_bulk[%R,%zero]"
                )
        if window and head_sigmoid and not softplus and not prepared_element:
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
    %gowner=check.generate.fill value(-77.0):tensor<{gate_elements + 2}xf32>
    %gate=check.tensor.view %gowner offset(4):tensor<{gate_elements + 2}xf32> -> tensor<{gate_elements}xf32>
    %cache=check.generate.fill value(nan):tensor<{len(cache)}xf16>
    %owner=check.generate.fill value(-991.0):tensor<{size + 2}xf32>
    %out=check.tensor.view %owner offset(4):tensor<{size + 2}xf32> -> tensor<{size}xf32>
    %prefix=check.tensor.view %owner offset(0):tensor<{size + 2}xf32> -> tensor<1xf32>
    %suffix=check.tensor.view %owner offset({(size + 1) * 4}):tensor<{size + 2}xf32> -> tensor<1xf32>
    check.generate<@head_sigmoid.init>(%epoch,%map,%q,%gate,%cache):(tensor<10xi32>,tensor<{maps}xi32>,tensor<{size}xf32>,tensor<{gate_elements}xf32>,tensor<{len(cache)}xf16>) -> ()
{inactive}    check.compare<@head_sigmoid.{arm},@head_sigmoid.expected>(%epoch,%map,%q,%gate,%cache,%out):(tensor<10xi32>,tensor<{maps}xi32>,tensor<{size}xf32>,tensor<{gate_elements}xf32>,tensor<{len(cache)}xf16>,tensor<{size}xf32>) -> () {{
      check.expect.approximate actual(%out) expected(%out) atol(0.00001) rtol(0.0) nan(same):tensor<{size}xf32>,tensor<{size}xf32>
""")
        if zero_grid:
            out[-1] = out[-1].replace(
                "check.expect.approximate actual(%out) expected(%out) atol(0.00001) rtol(0.0) nan(same)",
                "check.expect.bitwise actual(%out) expected(%out)",
            )
            out[-1] = out[-1].replace(
                f"expected(%out):tensor<{size}xf32>,tensor<{size}xf32>",
                f"expected(%out):tensor<{size}xf32>",
            )
        if valid < rows:
            out.append(
                f"      check.expect.bitwise actual(%inactive) expected(%inactive):tensor<{(rows-valid)*heads*width}xf32>\n"
            )
        for name, typ in (
            ("epoch", "10xi32"),
            ("map", f"{maps}xi32"),
            ("qowner", f"{size + 2}xf32"),
            ("gowner", f"{gate_elements + 2}xf32"),
            ("cache", f"{len(cache)}xf16"),
            ("prefix", "1xf32"),
            ("suffix", "1xf32"),
        ):
            out.append(
                f"      check.expect.bitwise actual(%{name}) expected(%{name}):tensor<{typ}>\n"
            )
        out.append("    }\n  }\n  check.return\n}\n")
        if benchmark:
            out.append(
                f"check.benchmark<@head_sigmoid.{arm}.case> @bench_muse_element_dense_{arm}\n"
            )
            if arm == "native":
                out.append(
                    "check.benchmark<@head_sigmoid.native.case> @bench_muse_element_dense_native_control\n"
                )
    return "".join(out[:declaration_count]), "".join(out[declaration_count:]).replace(
        "@head_sigmoid.", "@" + prefix + "."
    )


def emit(
    path,
    guards=False,
    selected=False,
    window_first=False,
    window_guards=False,
    mellum_first=False,
    mellum_zero=False,
    mellum_selected=False,
    mellum_global=False,
    laguna_first=False,
    muse_element_first=False,
    muse_element_selected=False,
    muse_element_window=False,
    muse_element_zero=False,
    muse_element_benchmark=False,
    muse_element_fresh=False,
):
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
    if mellum_first or mellum_zero:
        assert not any((guards, selected, window_first, window_guards))
        page_map = [-77] * 32
        for logical in range(1, 18):
            page_map[logical] = (5 * logical + 7) % 33
        cases = [
            ("mellum_window_first", 32, 2048, 1088, 32, 4, 2112, tuple(page_map), False)
        ]
        windows = {"mellum_window_first": 1024}
        if mellum_zero:
            assert not mellum_first
            cases = [("mellum_window_zero", 17, 64, 0, 17, 4, 0, (), False)]
            windows = {"mellum_window_zero": 1024}

    mellum = mellum_first or mellum_zero or mellum_selected or mellum_global
    assert (
        sum(
            bool(flag)
            for flag in (mellum_first, mellum_zero, mellum_selected, mellum_global)
        )
        <= 1
    )
    groups = {}
    if mellum_selected or mellum_global:
        assert not any((guards, selected, window_first, window_guards))
        if mellum_global:
            raw_cases = [
                ("mellum_global_dense", 32, 512, 576, 256, 32, 4),
                ("mellum_global_partial17", 32, 512, 576, 63, 17, 1),
                ("mellum_global_short16", 32, 512, 576, 63, 16, 1),
            ]
            selected_window = 0
        else:
            raw_cases = [
                ("mellum_window_dense", 32, 2048, 2112, 1088, 32, 4),
                ("mellum_window_fresh", 32, 64, 128, 0, 32, 1),
                ("mellum_window_partial17", 32, 2048, 2112, 1088, 17, 4),
                ("mellum_window_short16", 32, 2048, 2112, 1088, 16, 4),
                ("mellum_window_zero", 32, 128, 256, 0, 0, 1),
                ("mellum_window_negative_base", 32, 128, 256, -1, 17, 1),
                ("mellum_window_negative_count", 32, 128, 256, 0, -1, 1),
                ("mellum_window_excess_count", 32, 128, 256, 0, 33, 1),
                ("mellum_window_out_of_context", 32, 128, 256, 128, 17, 1),
                ("mellum_window_clipped17", 32, 17, 64, 0, 32, 1),
                ("mellum_window_clipped16", 32, 16, 64, 0, 32, 1),
                ("mellum_window_maxheads", 17, 64, 128, 31, 17, 16),
                ("mellum_window_dense_cache", 32, 512, 0, 256, 32, 1),
                ("mellum_window_smaller_pool", 32, 2048, 1984, 1088, 32, 1),
                ("mellum_window_group4", 32, 128, 256, 63, 32, 2),
            ]
            selected_window = 1024
            groups["mellum_window_group4"] = 4
        cases = []
        for tag, R, C, P, base, count, kh in raw_cases:
            mapping = [-77] * ((C + 63) // 64) if P else []
            active = max(0, min(count, C - base)) if 0 < count <= R and base >= 0 else 0
            first = (
                max(0, base + 1 - selected_window) if selected_window and active else 0
            )
            for page in range(first // 64, (base + active + 63) // 64 if active else 0):
                if P:
                    mapping[page] = (5 * page + 7) % (P // 64)
            cases.append((tag, R, C, base, count, kh, P, tuple(mapping), False))
        windows = {case[0]: selected_window for case in cases}
    if laguna_first:
        assert not any((guards, selected, window_first, window_guards, mellum))
        mapping = [-77] * 16
        for page in range(1, 10):
            mapping[page] = (5 * page + 7) % 17
        cases = [
            ("laguna_window_first", 32, 1024, 576, 32, 8, 1088, tuple(mapping), False)
        ]
        windows = {"laguna_window_first": 512}
    if muse_element_first:
        assert not any(
            (guards, selected, window_first, window_guards, mellum, laguna_first)
        )
        cases = [
            (
                "muse_element_global",
                32,
                512,
                256,
                32,
                2,
                576,
                (7, 1, 4, 0, 6, -77, -77, -77),
                False,
            ),
            ("muse_element_partial", 32, 128, 63, 17, 2, 256, (2, 0), False),
        ]
        groups = {case[0]: 16 for case in cases}
        windows = {}
    if (
        muse_element_selected
        or muse_element_window
        or muse_element_zero
        or muse_element_benchmark
        or muse_element_fresh
    ):
        assert not any(
            (
                guards,
                selected,
                window_first,
                window_guards,
                mellum,
                laguna_first,
                muse_element_first,
            )
        )
        assert (
            sum(
                (
                    muse_element_selected,
                    muse_element_window,
                    muse_element_zero,
                    muse_element_benchmark,
                    muse_element_fresh,
                )
            )
            == 1
        )
        groups = {}
        if muse_element_window:
            raw = [("muse_element_window_edge", 17, 2112, 2176, 2040, 17, 2)]
            selected_window = 2048
        elif muse_element_zero:
            raw = [("muse_element_zero_grid", 32, 128, 256, 63, 17, 2)]
            selected_window = 0
        elif muse_element_fresh:
            raw = [("muse_element_fresh", 32, 128, 256, 0, 32, 2)]
            selected_window = 0
        else:
            raw = [
                ("muse_element_selected_dense", 32, 512, 576, 256, 32, 2),
                ("muse_element_selected_partial", 32, 128, 256, 63, 17, 2),
                ("muse_element_selected_short", 32, 128, 256, 63, 16, 2),
                ("muse_element_selected_zero", 32, 128, 256, 0, 0, 2),
                ("muse_element_selected_negative_count", 32, 128, 256, 0, -1, 2),
                ("muse_element_selected_negative_base", 32, 128, 256, -1, 32, 2),
                ("muse_element_selected_excess", 32, 128, 256, 0, 33, 2),
                ("muse_element_selected_clipped", 32, 128, 256, 120, 32, 2),
                ("muse_element_selected_minrows", 17, 128, 256, 63, 17, 1),
                ("muse_element_selected_maxheads", 17, 64, 128, 31, 17, 8),
                ("muse_element_selected_dense_cache", 32, 128, 0, 63, 32, 2),
                ("muse_element_selected_smallpool", 32, 512, 448, 63, 32, 2),
                ("muse_element_selected_group8", 32, 128, 256, 63, 32, 2),
            ]
            selected_window = 0
            groups["muse_element_selected_group8"] = 8
        if muse_element_benchmark:
            raw = raw[:1]
        cases = []
        for tag, R, C, P, base, count, kh in raw:
            mapping = [-77] * ((C + 63) // 64) if P else []
            active = max(0, min(count, C - base)) if 0 < count <= R and base >= 0 else 0
            first = (
                max(0, base + 1 - selected_window) if selected_window and active else 0
            )
            for page in range(first // 64, (base + active + 63) // 64 if active else 0):
                if P:
                    mapping[page] = (5 * page + 7) % (P // 64)
            cases.append((tag, R, C, base, count, kh, P, tuple(mapping), False))
            groups.setdefault(tag, 16)
        windows = {case[0]: selected_window for case in cases}
    declarations = ""
    bodies = []
    for case in cases:
        declarations, body = emit_case(
            *case,
            selected=selected
            or mellum_selected
            or mellum_global
            or muse_element_selected
            or muse_element_window
            or muse_element_benchmark
            or muse_element_fresh,
            window=windows.get(case[0], 256 if window_first else 0),
            group=groups.get(case[0], 8 if mellum or laguna_first else 4),
            head_sigmoid=not mellum,
            zero_grid=mellum_zero or muse_element_zero,
            softplus=laguna_first,
            prepared_element=muse_element_first
            or muse_element_selected
            or muse_element_window
            or muse_element_zero
            or muse_element_benchmark
            or muse_element_fresh,
            benchmark=muse_element_benchmark,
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
        "--mellum-window-first" in sys.argv[1:-1],
        "--mellum-window-zero" in sys.argv[1:-1],
        "--mellum-window-selected" in sys.argv[1:-1],
        "--mellum-global-selected" in sys.argv[1:-1],
        "--laguna-window-first" in sys.argv[1:-1],
        "--muse-element-first" in sys.argv[1:-1],
        "--muse-element-selected" in sys.argv[1:-1],
        "--muse-element-window" in sys.argv[1:-1],
        "--muse-element-zero" in sys.argv[1:-1],
        "--muse-element-benchmark" in sys.argv[1:-1],
        "--muse-element-fresh" in sys.argv[1:-1],
    )
