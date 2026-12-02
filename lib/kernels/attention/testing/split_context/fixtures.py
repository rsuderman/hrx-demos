#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Independent F64 split/merge anchors, adapted from checkpoint 96fb4fdd.

The added lane0 key bias gives unequal partition maxima. Every input value is
exactly representable in F16 where required; expected math remains independent
of the GPU reduction and page-mapping implementation.
"""

from functools import lru_cache
import math
from pathlib import Path
import struct
import sys

SCALE = struct.unpack("<f", struct.pack("<f", 1 / math.sqrt(128)))[0]
NEGATIVE = -3.4028234663852886e38
# tag, capacity, physical pool (0=dense), position, count, KV heads, dirty reuse,
# optional GQA (existing cases retain2).
CASES = [
    ("small127", 8192, 8192, 126, 1, 8, False),
    ("small128", 8192, 8192, 127, 1, 8, False),
    ("small129", 8192, 8192, 128, 1, 8, False),
    ("small255", 8192, 8192, 254, 1, 8, False),
    ("small256", 8192, 8192, 255, 1, 8, False),
    ("small257", 8192, 8192, 256, 1, 8, False),
    ("dirty_small128", 8192, 8192, 126, 1, 8, True),
    ("dirty_small256", 8192, 8192, 254, 1, 8, True),
    ("small128_pool", 2048, 4096, 127, 1, 8, False),
    ("small256_dense", 2048, 0, 255, 1, 8, False),
    ("parity_gqa3_2k", 4096, 4096, 2047, 1, 8, False, 3),
    ("parity_gqa6_2k", 4096, 4096, 2047, 1, 2, False, 6),
    ("parity_gqa3_zero", 4096, 4096, 0, 0, 8, False, 3),
    ("parity_gqa6_dirty", 4096, 4096, 2046, 1, 2, True, 6),
    ("parity_gqa3_invalid_count", 4096, 4096, 0, 2, 8, False, 3),
    ("parity_gqa6_invalid_base", 4096, 4096, 4096, 1, 2, False, 6),
    ("parity_gqa3_before", 4096, 4096, 2046, 1, 8, False, 3),
    ("parity_gqa3_after", 4096, 4096, 2048, 1, 8, False, 3),
    ("parity_gqa6_before", 4096, 4096, 2046, 1, 2, False, 6),
    ("parity_gqa6_after", 4096, 4096, 2048, 1, 2, False, 6),
    ("parity_gqa3_tail", 4096, 4096, 4095, 1, 8, False, 3),
    ("parity_gqa6_tail", 4096, 4096, 4095, 1, 2, False, 6),
    ("parity_gqa3_dirty", 4096, 4096, 2046, 1, 8, True, 3),
    ("parity_gqa6_dense", 4096, 0, 2047, 1, 2, False, 6),
    ("parity_gqa6_pool", 4096, 8192, 2047, 1, 2, False, 6),
    ("parity_gqa6_short", 4096, 4096, 31, 1, 2, False, 6),
    ("parity_gqa3_legacy_short", 4096, 4096, 1, 1, 8, False, 3),
    ("parity_gqa3_negative_count", 4096, 4096, 0, -1, 8, False, 3),
    ("parity_gqa6_negative_base", 4096, 4096, -1, 1, 2, False, 6),
    ("threshold_before", 8192, 8192, 510, 1, 8, False),
    ("threshold_at", 8192, 8192, 511, 1, 8, False),
    ("threshold_after", 8192, 8192, 512, 1, 8, False),
    ("dirty_threshold", 8192, 8192, 510, 1, 8, True),
    ("route_negative_base", 8192, 8192, -1, 1, 8, False),
    ("route_negative_count", 8192, 8192, 0, -1, 8, False),
    ("route_excess_count", 8192, 8192, 0, 2, 8, False),
    ("route_capacity_tail", 8192, 8192, 8192, 1, 8, False),
    ("route_one", 8192, 8192, 0, 1, 8, False),
    ("route_before", 8192, 8192, 1352, 1, 8, False),
    ("route_at", 8192, 8192, 1353, 1, 8, False),
    ("route_long", 8192, 8192, 8191, 1, 8, False),
    ("route_after", 8192, 8192, 1354, 1, 8, False),
    ("route_pool", 2048, 4096, 1353, 1, 8, False),
    ("route_dense", 2048, 0, 1353, 1, 8, False),
    ("dirty_context", 8192, 8192, 1352, 1, 8, True),
    ("cross32", 8192, 8192, 31, 1, 8, False),
    ("cross128", 8192, 8192, 127, 1, 8, False),
    ("cross512", 8192, 8192, 511, 1, 8, False),
    ("short", 8192, 8192, 1353, 1, 8, False),
    ("long", 8192, 8192, 8191, 1, 8, False),
    *[
        (f"visible{n}", 128, 256, n - 1, 1, 8, False)
        for n in (1, 31, 32, 33, 63, 64, 65)
    ],
    ("dense", 128, 0, 64, 1, 8, False),
    ("kh4", 128, 256, 64, 1, 4, False),
    ("zero", 128, 256, 0, 0, 8, False),
    ("negative_base", 128, 256, -1, 1, 8, False),
    ("negative_count", 128, 256, 0, -1, 8, False),
    ("excess_count", 128, 256, 0, 2, 8, False),
    ("capacity_tail", 128, 256, 128, 1, 8, False),
    ("dirty_append_reset", 128, 256, 63, 1, 8, True),
    # Short allocated contexts exercise the production template's own bounded
    # scratch, separately from the direct adaptive arm's 64-slot test buffer.
    ("adaptive_c127_tail", 127, 0, 126, 1, 8, False),
    ("adaptive_c128_tail", 128, 0, 127, 1, 8, False),
    ("adaptive_c512_short32", 512, 512, 31, 1, 8, False),
    ("adaptive_c512_before", 512, 512, 126, 1, 8, False),
    ("adaptive_c512_at", 512, 512, 127, 1, 8, False),
    ("adaptive_c512_after", 512, 512, 128, 1, 8, False),
    ("adaptive_c512_v256", 512, 512, 255, 1, 8, False),
    ("adaptive_c512_v257", 512, 512, 256, 1, 8, False),
    ("adaptive_c512_tail", 512, 0, 511, 1, 8, False),
    ("adaptive_c512_pool", 512, 1024, 256, 1, 8, False),
    ("adaptive_c2048_v257", 2048, 2048, 256, 1, 8, False),
    ("adaptive_c512_zero", 512, 512, 0, 0, 8, False),
    ("adaptive_c512_negative_count", 512, 512, 127, -1, 8, False),
    ("adaptive_c512_negative_base", 512, 512, -1, 1, 8, False),
    ("adaptive_c512_excess_count", 512, 512, 127, 2, 8, False),
    ("adaptive_c512_invalid_base", 512, 512, 512, 1, 8, False),
    ("adaptive_c512_dirty", 512, 1024, 126, 1, 8, True),
    ("adaptive_short32", 4096, 4096, 31, 1, 8, False),
    ("adaptive_control256", 4096, 4096, 255, 1, 8, False),
    ("adaptive_parts9", 4096, 4096, 256, 1, 8, False),
    ("adaptive_parts63", 4096, 4096, 2015, 1, 8, False),
    ("adaptive_parts64", 4096, 4096, 2016, 1, 8, False),
    ("adaptive_empty64", 4096, 4096, 2048, 1, 8, False),
    ("adaptive_target2176", 4096, 4096, 2175, 1, 8, False),
    ("adaptive_tail", 4096, 4096, 4095, 1, 8, False),
    ("adaptive_dense", 4096, 0, 2175, 1, 8, False),
    ("adaptive_pool", 4096, 8192, 2175, 1, 8, False),
    ("adaptive_zero", 4096, 4096, 0, 0, 8, False),
    ("adaptive_negative_count", 4096, 4096, 0, -1, 8, False),
    ("adaptive_negative_base", 4096, 4096, -1, 1, 8, False),
    ("adaptive_excess_count", 4096, 4096, 0, 2, 8, False),
    ("adaptive_invalid_base", 4096, 4096, 4096, 1, 8, False),
    ("adaptive_dirty", 4096, 4096, 255, 1, 8, True),
]


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def query(head, lane):
    return (head % 5 - 2) / 32 + (lane % 11 - 5) / 64


def key(token, head, lane):
    return ((token + head * 3 + lane) % 17 - 8) / 64 + (
        (token // 32) / 64 if lane == 0 else 0
    )


def common_value(token, head):
    return (token % 13 - 6) / 8 + (head % 5) / 16


@lru_cache(maxsize=None)
def anchors(length, kh, gqa=2, maximum_parts=8):
    """F64 full and independent max-rescaled partition anchors."""
    output, workspace, empty = [], [], []
    requested = min(maximum_parts, (length + 31) // 32) if length else 1
    slots = 8 if maximum_parts == 8 else max(8, requested)
    per = (length + requested - 1) // requested
    maxima_differ = False
    for head in range(kh * gqa):
        kv = head // gqa
        # Dyadic terms make this period decomposition exact in F64. It avoids
        # regenerating the same 128-column sum for every logical cache token.
        periodic = [
            sum(
                query(head, lane) * ((t + kv * 3 + lane) % 17 - 8) / 64
                for lane in range(128)
            )
            for t in range(17)
        ]
        scores = [
            (periodic[t % 17] + query(head, 0) * (t // 32) / 64) * SCALE
            for t in range(length)
        ]
        if length:
            maximum = max(scores)
            weights = [math.exp(s - maximum) for s in scores]
            denom = sum(weights)
            mean = sum(w * common_value(t, kv) for t, w in enumerate(weights)) / denom
            output.extend(f32(mean + (lane % 7) / 32) for lane in range(128))
        else:
            output.extend([0.0] * 128)
        maxima = []
        for part in range(slots):
            start, end = part * per, min((part + 1) * per, length)
            if start >= end:
                workspace.extend([NEGATIVE, 0.0] + [0.0] * 128)
                empty.append((head * slots + part) * 130)
                continue
            maximum = max(scores[start:end])
            maxima.append(maximum)
            weights = [math.exp(scores[t] - maximum) for t in range(start, end)]
            denom = sum(weights)
            numerator = sum(
                w * common_value(t, kv) for t, w in zip(range(start, end), weights)
            )
            workspace.extend([f32(maximum), f32(denom)])
            workspace.extend(
                f32(numerator + denom * (lane % 7) / 32) for lane in range(128)
            )
        maxima_differ |= bool(maxima and max(maxima) - min(maxima) > 0.0001)
    if length in (128, 129, 256, 257, 512, 513, 1353, 1354, 2048, 8192):
        assert maxima_differ, "Data must exercise unequal partition maxima"
    return output, workspace, empty


def bank(name, values):
    return (
        f'global.rodata.def @{name} = bytes("'
        + b"".join(struct.pack("<f", v) for v in values).hex()
        + '")\n'
    )


def fixtures():
    lines = [
        "// Generated independent F64 anchors.\n",
        f"""config.def @loomify.model.query_heads = 24 : index
config.def @loomify.model.kv_heads = 8 : index
config.def @loomify.model.head_size = 128 : index
config.def @loomify.model.kv_size = 1024 : index
config.def @loomify.model.layer_count = 2 : index
config.def @loomify.model.attention_scale = {SCALE!r} : f32
config.def @loomify.attention.cache_capacity = 4096 : index
config.def @loomify.attention.pool_capacity = 4096 : index
""",
        """
template.decl @loomify.llama.attend_rows(%layer:index,%phase:index,%rows:index,%co:offset,%cb:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
kernel.decl @llama32_attention_rows(%R:index) launch(%layer:index,%cb:offset,%phase:index,%co:offset,%begin:index,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
func.decl readonly @llm.attention.h128_split_counts(%capacity:index,%rows:index,%heads:index,%minimum:index,%origin:offset,%epoch:buffer) -> (index,index)
template.decl @llm.decoder.attend_h128(%rows: index, %qh: index, %kh: index, %layer: index, %layers: index, %capacity: index, %pool: index, %scale: f32, %cache_base: offset, %control_origin: offset, %map_origin: offset, %epoch: buffer, %map: buffer, %query: buffer, %cache: buffer, %output: buffer)
func.decl readonly @llm.decoder.h128_context_counts(%capacity:index,%qh:index,%kh:index,%origin:offset,%epoch:buffer) -> (index,index)

kernel.decl @llm.platform.attention.h128_gqa2_rows(%R:index,%K:index) launch(%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
kernel.decl @llm.decoder.attention_rows_h128(%R:index,%QH:index,%KH:index) launch(%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
kernel.decl @llm.attention.split_context_h128(%R:index,%QH:index) launch(%R:index,%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%workspace:buffer)
kernel.decl @llm.attention.split_context_h128_adaptive(%R:index,%QH:index,%slots:index) launch(%R:index,%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%workspace:buffer)
kernel.decl @llm.attention.combine_context_h128_adaptive(%R:index,%QH:index) launch(%C:index,%co:offset,%epoch:buffer,%workspace:buffer,%out:buffer)
func.decl readonly @llm.decoder.h128_adaptive_counts(%capacity:index,%qh:index,%kh:index,%origin:offset,%epoch:buffer) -> (index,index,index)
kernel.decl @llm.attention.combine_context_h128(%R:index,%QH:index) launch(%C:index,%co:offset,%epoch:buffer,%workspace:buffer,%out:buffer)
""",
    ]
    for case in CASES:
        tag, C, P, position, count, kh, dirty = case[:7]
        gqa = case[7] if len(case) == 8 else 2
        n = "context_" + tag
        adaptive = tag.startswith("adaptive_")
        maximum_parts = 64 if adaptive else 8
        qh = gqa * kh
        width = qh * 128
        kvwidth = kh * 128
        physical = P or C
        mo = 2048
        cb = 1284
        cachehalves = cb // 2 + 4 * physical * kvwidth + 8
        maps = mo // 4 + (C + 63) // 64 + 4
        scratch = qh * maximum_parts * 130
        stages = (
            (
                {
                    "adaptive_dirty": [(255, 1), (256, 1), (0, 0), (2175, 1)],
                    "adaptive_c512_dirty": [(126, 1), (127, 1), (0, 0), (128, 1)],
                    "dirty_context": [(1352, 1), (1353, 1), (0, 0), (1354, 1)],
                    "dirty_threshold": [(510, 1), (511, 1), (0, 0), (512, 1)],
                    "dirty_small128": [(126, 1), (127, 1), (0, 0), (128, 1)],
                    "dirty_small256": [(254, 1), (255, 1), (0, 0), (256, 1)],
                    "parity_gqa3_dirty": [(2046, 1), (2047, 1), (0, 0), (2048, 1)],
                    "parity_gqa6_dirty": [(2046, 1), (2047, 1), (0, 0), (2048, 1)],
                }.get(tag, [(63, 1), (64, 1), (0, 0), (0, 1)])
            )
            if dirty
            else [(position, count)]
        )
        ordered = stages[-1:] + stages[:-1] if dirty else stages
        # This case tests scratch packing across a large descriptor jump. All
        # referenced cache tokens are initialized; existing dirty cases retain
        # their separate one-token publication/reset checks.
        initial_length = (
            max(base + 1 for base, active in stages if active == 1)
            if tag == "adaptive_dirty"
            else position + 1 if count == 1 and 0 <= position < C else 0
        )
        outs, partials, empties = [], [], []
        carried = [math.nan] * scratch
        snapshots = []
        for base, active in stages:
            length = base + 1 if active == 1 and 0 <= base < C else 0
            out, work, empty = anchors(length, kh, gqa, maximum_parts)
            carried[: len(work)] = work
            snapshots.append((out, carried.copy(), empty))
        if dirty:
            snapshots = snapshots[-1:] + snapshots[:-1]
        for out, work, empty in snapshots:
            outs.extend(out)
            partials.extend(work)
            empties.append(empty)
        banks = len(stages)
        outsize = banks * width
        worksize = banks * scratch
        lines.extend(
            [
                bank(n + ".output", outs),
                bank(n + ".partial", partials),
                bank(
                    n + ".query", [query(h, i) for h in range(qh) for i in range(128)]
                ),
            ]
        )
        lines.append(f"""
func.def @{n}.physical(%logical:index) -> (index) {{
  %P = index.constant {P} : index
  %zero = index.constant 0 : index
  %paged = index.cmp ne,%P,%zero : index
  %answer = scf.if %paged -> (index) {{
    %page = index.constant 64 : index
    %five = index.constant 5 : index
    %seven = index.constant 7 : index
    %blocks = index.div %P,%page : index
    %lp = index.div %logical,%page : index
    %inside = index.rem %logical,%page : index
    %a = index.mul %lp,%five : index
    %b = index.add %a,%seven : index
    %block = index.rem %b,%blocks : index
    %start = index.mul %block,%page : index
    %p = index.add %start,%inside : index
    scf.yield %p : index
  }} else {{ scf.yield %logical : index }}
  func.return %answer : index
}}
func.def @{n}.epoch(%base:index,%count:i32,%epoch:buffer) {{
  %co = index.constant 12 : offset
  %base32 = index.cast %base : index to i32
  %zero = scalar.constant 0 : i32
  %words = buffer.view %epoch[%co] : buffer -> view<5xi32>
  view.store %count,%words[0] : i32,view<5xi32>
  view.store %base32,%words[1] : i32,view<5xi32>
  %unused = scalar.constant {2047 if tag == "parity_gqa3_legacy_short" else 0} : i32
  view.store %unused,%words[2] : i32,view<5xi32>
  view.store %zero,%words[3] : i32,view<5xi32>
  view.store %zero,%words[4] : i32,view<5xi32>
  func.return
}}
func.def @{n}.fill_token(%logical:index,%cache:buffer) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %H = index.constant 128 : index
  %KH = index.constant {kh} : index
  %p = func.call @{n}.physical(%logical) : (index) -> (index)
  %ko = index.constant {cb+4*physical*kvwidth} : offset
  %vo = index.constant {cb+6*physical*kvwidth} : offset
  %keys = buffer.view %cache[%ko] : buffer -> view<{physical}x{kvwidth}xf16>
  %values = buffer.view %cache[%vo] : buffer -> view<{physical}x{kvwidth}xf16>
  %three = index.constant 3 : index
  %seventeen = index.constant 17 : index
  %thirteen = index.constant 13 : index
  %five = index.constant 5 : index
  %seven = index.constant 7 : index
  %thirtytwo = index.constant 32 : index
  %eight_i = scalar.constant 8 : i32
  %six_i = scalar.constant 6 : i32
  %s64 = scalar.constant 0.015625 : f32
  %s8 = scalar.constant 0.125 : f32
  %s16 = scalar.constant 0.0625 : f32
  %s32 = scalar.constant 0.03125 : f32
  %zf = scalar.constant 0.0 : f32
  %segment = index.div %logical,%thirtytwo : index
  %segment_i = index.cast %segment : index to i32
  %segment_f = scalar.uitofp %segment_i : i32 to f32
  %bias = scalar.mulf %segment_f,%s64 : f32
  scf.for %h = [%zero to %KH step %one] {{
    %h3 = index.mul %h,%three : index
    %lh = index.add %logical,%h3 : index
    %hb = index.mul %h,%H : index
    %hm = index.rem %h,%five : index
    %hi = index.cast %hm : index to i32
    %hf = scalar.uitofp %hi : i32 to f32
    %hp = scalar.mulf %hf,%s16 : f32
    %tm = index.rem %logical,%thirteen : index
    %ti = index.cast %tm : index to i32
    %ts = scalar.subi %ti,%six_i : i32
    %tf = scalar.sitofp %ts : i32 to f32
    %tp = scalar.mulf %tf,%s8 : f32
    %common = scalar.addf %tp,%hp : f32
    scf.for %lane = [%zero to %H step %one] {{
      %code = index.add %lh,%lane : index
      %rem = index.rem %code,%seventeen : index
      %ki = index.cast %rem : index to i32
      %ks = scalar.subi %ki,%eight_i : i32
      %kf = scalar.sitofp %ks : i32 to f32
      %base_key = scalar.mulf %kf,%s64 : f32
      %first = index.cmp eq,%lane,%zero : index
      %extra = scf.select %first,%bias,%zf : f32
      %key = scalar.addf %base_key,%extra : f32
      %lm = index.rem %lane,%seven : index
      %li = index.cast %lm : index to i32
      %lf = scalar.sitofp %li : i32 to f32
      %lp = scalar.mulf %lf,%s32 : f32
      %value = scalar.addf %common,%lp : f32
      %k16 = scalar.fptrunc %key : f32 to f16
      %v16 = scalar.fptrunc %value : f32 to f16
      %col = index.add %hb,%lane : index
      view.store %k16,%keys[%p,%col] : f16,view<{physical}x{kvwidth}xf16>
      view.store %v16,%values[%p,%col] : f16,view<{physical}x{kvwidth}xf16>
    }}
  }}
  func.return
}}
func.def @{n}.init(%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %base = index.constant {position} : index
  %count = scalar.constant {count} : i32
  func.call @{n}.epoch(%base,%count,%epoch) : (index,i32,buffer)
  %mo = index.constant {mo} : offset
  %origin = index.constant 0 : offset
  %map_count = index.constant {(C+63)//64 if P else 0} : index
  %pages = buffer.view %map[%mo] : buffer -> view<{(C+63)//64}xi32>
  %five = index.constant 5 : index
  %seven = index.constant 7 : index
  %blocks = index.constant {max(1,physical//64)} : index
  scf.for %page = [%zero to %map_count step %one] {{
    %a = index.mul %page,%five : index
    %b = index.add %a,%seven : index
    %p = index.rem %b,%blocks : index
    %p32 = index.cast %p : index to i32
    view.store %p32,%pages[%page] : i32,view<{(C+63)//64}xi32>
  }}
  %length = index.constant {initial_length} : index
  scf.for %token = [%zero to %length step %one] {{
    func.call @{n}.fill_token(%token,%cache) : (index,buffer)
  }}
  %qs = index.constant {width if count==1 and 0<=position<C else 0} : index
  %bank = global.load @{n}.query : buffer
  %source = buffer.view %bank[%origin] : buffer -> view<{width}xf32>
  %output = buffer.view %q[%origin] : buffer -> view<{width}xf32>
  scf.for %i = [%zero to %qs step %one] {{
    %v = view.load %source[%i] : view<{width}xf32> -> f32
    view.store %v,%output[%i] : f32,view<{width}xf32>
  }}
  func.return
}}
""")
        if dirty:
            lines.append(f"""
func.def @{n}.step(%base:index,%count:i32,%append:i1,%epoch:buffer,%cache:buffer) {{
  func.call @{n}.epoch(%base,%count,%epoch) : (index,i32,buffer)
  scf.if %append {{ func.call @{n}.fill_token(%base,%cache) : (index,buffer) }}
  func.return
}}
kernel.def @{n}.advance() {{
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
}} launch(%base:index,%count:i32,%append:i1,%epoch:buffer,%cache:buffer) {{
  func.call @{n}.step(%base,%count,%append,%epoch,%cache) : (index,i32,i1,buffer,buffer)
  kernel.return
}}
kernel.def @{n}.snapshot() {{
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
}} launch(%bank:index,%out:buffer,%work:buffer) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %O = index.constant {width} : index
  %W = index.constant {scratch} : index
  %origin = index.constant 0 : offset
  %output = buffer.view %out[%origin] : buffer -> view<{outsize}xf32>
  %workspace = buffer.view %work[%origin] : buffer -> view<{worksize}xf32>
  %obase = index.mul %bank,%O : index
  %wbase = index.mul %bank,%W : index
  scf.for %i = [%zero to %O step %one] {{
    %v = view.load %output[%i] : view<{outsize}xf32> -> f32
    %dest = index.add %obase,%i : index
    view.store %v,%output[%dest] : f32,view<{outsize}xf32>
  }}
  scf.for %i = [%zero to %W step %one] {{
    %v = view.load %workspace[%i] : view<{worksize}xf32> -> f32
    %dest = index.add %wbase,%i : index
    view.store %v,%workspace[%dest] : f32,view<{worksize}xf32>
  }}
  kernel.return
}}
""")
        args = "%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%workspace:buffer,%out:buffer"
        types = f"tensor<10xi32>,tensor<{maps}xi32>,tensor<{width}xf32>,tensor<{cachehalves}xf16>,tensor<{worksize}xf32>,tensor<{outsize}xf32>"
        baseline = "wave32" if gqa == 2 else "scalar"
        arms = [baseline, "split", "selected"]
        if adaptive:
            arms.append("fixed8")
        if gqa == 3 and C == 4096 and P == 4096 and (position >= 256 or count != 1):
            arms.append("llama")
        for arm in arms:
            lines.append(f"""command.def @{n}.{arm}() launch({args}) {{
  %R = index.constant 1 : index
  %QH = index.constant {qh} : index
  %KH = index.constant {kh} : index
  %C = index.constant {C} : index
  %P = index.constant {P} : index
  %layer = index.constant 1 : index
  %layers = index.constant 2 : index
  %cb = index.constant {cb} : offset
  %co = index.constant 12 : offset
  %mo = index.constant {mo} : offset
  %scale = scalar.constant {SCALE!r} : f32
""")
            if arm == "llama":
                lines.append("  %phase0 = index.constant 0 : index\n")
            for stage in range(banks):
                if stage:
                    base, active = stages[stage]
                    lines.append(
                        f"  %b{stage} = index.constant {base} : index\n  %c{stage} = scalar.constant {active} : i32\n  %a{stage} = scalar.constant {'true' if stage==1 or (tag in ('dirty_context', 'dirty_threshold', 'dirty_small128', 'dirty_small256', 'parity_gqa3_dirty', 'parity_gqa6_dirty', 'adaptive_c512_dirty') and stage==3) else 'false'} : i1\n  kernel.launch @{n}.advance(%b{stage},%c{stage},%a{stage},%epoch,%cache) : (index,i32,i1,buffer,buffer)\n"
                    )
                if arm == "scalar":
                    lines.append(
                        "  kernel.launch @llm.decoder.attention_rows_h128[%R,%QH,%KH](%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%out) : [index,index,index](index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                elif arm == "wave32":
                    lines.append(
                        "  kernel.launch @llm.platform.attention.h128_gqa2_rows[%R,%KH](%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%out) : [index,index](index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                elif arm == "split":
                    if adaptive:
                        base, active = stages[stage]
                        used = (
                            max(8, min(64, (base + 32) // 32))
                            if active == 1 and 0 <= base < C
                            else 8
                        )
                        lines.append(
                            f"  %slots{stage} = index.constant {used} : index\n"
                        )
                        lines.append(
                            f"  kernel.launch @llm.attention.split_context_h128_adaptive[%R,%QH,%slots{stage}](%R,%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%workspace) : [index,index,index](index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n  kernel.launch @llm.attention.combine_context_h128_adaptive[%R,%QH](%C,%co,%epoch,%workspace,%out) : [index,index](index,offset,buffer,buffer,buffer)\n"
                        )
                    else:
                        lines.append(
                            "  kernel.launch @llm.attention.split_context_h128[%R,%QH](%R,%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%workspace) : [index,index](index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n  kernel.launch @llm.attention.combine_context_h128[%R,%QH](%C,%co,%epoch,%workspace,%out) : [index,index](index,offset,buffer,buffer,buffer)\n"
                        )
                elif arm == "fixed8":
                    # Exact fixed-eight closed schedule, retaining its count,
                    # no-work fallback launches and private scratch allocation.
                    lines.append(
                        f"  %wave{stage},%heads{stage} = func.call readonly @llm.decoder.h128_context_counts(%C,%QH,%KH,%co,%epoch) : (index,index,index,offset,buffer) -> (index,index)\n  %bytes{stage} = index.constant 66560 : offset\n  %fixed{stage} = buffer.alloca<global> align(256) %bytes{stage} : buffer\n  kernel.launch @llm.platform.attention.h128_gqa2_rows[%R,%wave{stage}](%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%out) : [index,index](index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n  kernel.launch @llm.attention.split_context_h128[%R,%heads{stage}](%R,%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%fixed{stage}) : [index,index](index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n  kernel.launch @llm.attention.combine_context_h128[%R,%heads{stage}](%C,%co,%epoch,%fixed{stage},%out) : [index,index](index,offset,buffer,buffer,buffer)\n"
                    )
                elif arm == "llama":
                    lines.append(
                        "  template.apply<@loomify.llama.attend_rows>(%layer,%phase0,%R,%co,%cb,%mo,%epoch,%map,%q,%cache,%out) : (index,index,index,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                else:
                    lines.append(
                        "  template.apply<@llm.decoder.attend_h128>(%R,%QH,%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%out) : (index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                if dirty and stage < banks - 1:
                    lines.append(
                        f"  %bank{stage} = index.constant {stage+1} : index\n  kernel.launch @{n}.snapshot(%bank{stage},%out,%workspace) : (index,buffer,buffer)\n"
                    )
            lines.append("  command.return\n}\n")
            lines.append(f"""func.def @{n}.expected_{arm}({args}) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %origin = index.constant 0 : offset
  %O = index.constant {outsize} : index
  %obank = global.load @{n}.output : buffer
  %expected = buffer.view %obank[%origin] : buffer -> view<{outsize}xf32>
  %output = buffer.view %out[%origin] : buffer -> view<{outsize}xf32>
  scf.for %i = [%zero to %O step %one] {{
    %v = view.load %expected[%i] : view<{outsize}xf32> -> f32
    view.store %v,%output[%i] : f32,view<{outsize}xf32>
  }}
""")
            if arm == "split":
                lines.append(f"""  %W = index.constant {worksize} : index
  %wbank = global.load @{n}.partial : buffer
  %wexpected = buffer.view %wbank[%origin] : buffer -> view<{worksize}xf32>
  %work = buffer.view %workspace[%origin] : buffer -> view<{worksize}xf32>
  scf.for %i = [%zero to %W step %one] {{
    %v = view.load %wexpected[%i] : view<{worksize}xf32> -> f32
    view.store %v,%work[%i] : f32,view<{worksize}xf32>
  }}
""")
            if dirty:
                for stage, (base, active) in enumerate(stages[1:], 1):
                    lines.append(
                        f"  %b{stage} = index.constant {base} : index\n  %c{stage} = scalar.constant {active} : i32\n  %a{stage} = scalar.constant {'true' if stage==1 or (tag in ('dirty_context', 'dirty_threshold', 'dirty_small128', 'dirty_small256', 'parity_gqa3_dirty', 'parity_gqa6_dirty', 'adaptive_c512_dirty') and stage==3) else 'false'} : i1\n  func.call @{n}.step(%b{stage},%c{stage},%a{stage},%epoch,%cache) : (index,i32,i1,buffer,buffer)\n"
                    )
            lines.append("  func.return\n}\n")
            lines.append(f"""check.scenario @{n}.{arm}.case {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %eowner = check.generate.fill value(-77) : tensor<12xi32>
    %epoch = check.tensor.view %eowner offset(4) : tensor<12xi32> -> tensor<10xi32>
    %mowner = check.generate.fill value(-77) : tensor<{maps+2}xi32>
    %map = check.tensor.view %mowner offset(4) : tensor<{maps+2}xi32> -> tensor<{maps}xi32>
    %qowner = check.generate.fill value(nan) : tensor<{width+2}xf32>
    %q = check.tensor.view %qowner offset(4) : tensor<{width+2}xf32> -> tensor<{width}xf32>
    %cache = check.generate.fill value(nan) : tensor<{cachehalves}xf16>
    %wowner = check.generate.fill value(nan) : tensor<{worksize+2}xf32>
    %workspace = check.tensor.view %wowner offset(4) : tensor<{worksize+2}xf32> -> tensor<{worksize}xf32>
    %wprefix = check.tensor.view %wowner offset(0) : tensor<{worksize+2}xf32> -> tensor<1xf32>
    %wsuffix = check.tensor.view %wowner offset({4*(worksize+1)}) : tensor<{worksize+2}xf32> -> tensor<1xf32>
    %owner = check.generate.fill value(-991.0) : tensor<{outsize+2}xf32>
    %out = check.tensor.view %owner offset(4) : tensor<{outsize+2}xf32> -> tensor<{outsize}xf32>
    %prefix = check.tensor.view %owner offset(0) : tensor<{outsize+2}xf32> -> tensor<1xf32>
    %suffix = check.tensor.view %owner offset({4*(outsize+1)}) : tensor<{outsize+2}xf32> -> tensor<1xf32>
    check.generate<@{n}.init>(%epoch,%map,%q,%cache) : (tensor<10xi32>,tensor<{maps}xi32>,tensor<{width}xf32>,tensor<{cachehalves}xf16>) -> ()
""")
            for bank_id, (base, active) in enumerate(ordered):
                if not (active == 1 and 0 <= base < C):
                    lines.append(
                        f"    %inactive{bank_id} = check.tensor.view %out offset({bank_id*width*4}) : tensor<{outsize}xf32> -> tensor<{width}xf32>\n"
                    )
                if arm == "split":
                    for j, start in enumerate(empties[bank_id]):
                        lines.append(
                            f"    %empty{bank_id}_{j} = check.tensor.view %workspace offset({4*(bank_id*scratch+start)}) : tensor<{worksize}xf32> -> tensor<130xf32>\n"
                        )
            lines.append(
                f"    check.compare<@{n}.{arm},@{n}.expected_{arm}>(%epoch,%map,%q,%cache,%workspace,%out) : ({types}) -> () {{\n      check.expect.approximate actual(%out) expected(%out) atol(0.00001) rtol(0.0) nan(same) : tensor<{outsize}xf32>,tensor<{outsize}xf32>\n"
            )
            if arm == "split":
                lines.append(
                    f"      check.expect.approximate actual(%workspace) expected(%workspace) atol(0.002) rtol(0.002) nan(same) : tensor<{worksize}xf32>,tensor<{worksize}xf32>\n"
                )
            else:
                lines.append(
                    f"      check.expect.bitwise actual(%wowner) expected(%wowner) : tensor<{worksize+2}xf32>\n"
                )
            for v, typ in [
                ("prefix", "1xf32"),
                ("suffix", "1xf32"),
                ("wprefix", "1xf32"),
                ("wsuffix", "1xf32"),
                ("eowner", "12xi32"),
                ("mowner", f"{maps+2}xi32"),
                ("qowner", f"{width+2}xf32"),
                ("cache", f"{cachehalves}xf16"),
            ]:
                lines.append(
                    f"      check.expect.bitwise actual(%{v}) expected(%{v}) : tensor<{typ}>\n"
                )
            for bank_id, (base, active) in enumerate(ordered):
                if not (active == 1 and 0 <= base < C):
                    lines.append(
                        f"      check.expect.bitwise actual(%inactive{bank_id}) expected(%inactive{bank_id}) : tensor<{width}xf32>\n"
                    )
                if arm == "split":
                    for j in range(len(empties[bank_id])):
                        lines.append(
                            f"      check.expect.bitwise actual(%empty{bank_id}_{j}) expected(%empty{bank_id}_{j}) : tensor<130xf32>\n"
                        )
            lines.append("    }\n  }\n  check.return\n}\n")
            if (tag.startswith("parity_") and tag.endswith("_2k")) or tag in (
                "adaptive_c512_short32",
                "adaptive_c512_at",
                "adaptive_c512_v257",
                "adaptive_c512_tail",
                "adaptive_c2048_v257",
                "adaptive_short32",
                "adaptive_control256",
                "adaptive_target2176",
                "short",
                "long",
                "cross32",
                "cross128",
                "cross512",
                "route_one",
                "route_before",
                "route_at",
                "route_long",
                "threshold_at",
                "small128",
                "small256",
            ):
                lines.append(f"check.benchmark<@{n}.{arm}.case> @bench_{tag}_{arm}\n")
                if tag == "adaptive_c512_v257" and arm == "wave32":
                    lines.append(
                        f"check.benchmark<@{n}.{arm}.case> @bench_{tag}_{arm}_alias\n"
                    )
    lines.append("""
kernel.def @context.selector_probe() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
} launch(%capacity:index,%origin:offset,%epoch:buffer,%out:buffer) {
  %qh = index.constant 16 : index
  %kh = index.constant 8 : index
  %zero = index.constant 0 : offset
  %wave,%parts = func.call readonly @llm.decoder.h128_context_counts(%capacity,%qh,%kh,%origin,%epoch) : (index,index,index,offset,buffer) -> (index,index)
  %w32 = index.cast %wave : index to i32
  %s32 = index.cast %parts : index to i32
  %v = buffer.view %out[%zero] : buffer -> view<2xi32>
  view.store %w32,%v[0] : i32,view<2xi32>
  view.store %s32,%v[1] : i32,view<2xi32>
  kernel.return
}
""")
    for case in CASES:
        # The production count selector below remains the existing GQA2 probe.
        if len(case) != 7:
            continue
        tag, C, P, base, count, kh, dirty = case
        n = "context_" + tag
        selected = count == 1 and 127 <= base < C
        lines.append(f"""
func.def @{n}.probe_init(%epoch:buffer) {{
  %base = index.constant {base} : index
  %count = scalar.constant {count} : i32
  func.call @{n}.epoch(%base,%count,%epoch) : (index,i32,buffer)
  func.return
}}
command.def @{n}.probe_actual() launch(%epoch:buffer,%out:buffer) {{
  %C = index.constant {C} : index
  %origin = index.constant 12 : offset
  kernel.launch @context.selector_probe(%C,%origin,%epoch,%out) : (index,offset,buffer,buffer)
  command.return
}}
func.def @{n}.probe_expected(%epoch:buffer,%out:buffer) {{
  %zero = index.constant 0 : offset
  %w = scalar.constant {0 if selected else 8} : i32
  %s = scalar.constant {16 if selected else 0} : i32
  %v = buffer.view %out[%zero] : buffer -> view<2xi32>
  view.store %w,%v[0] : i32,view<2xi32>
  view.store %s,%v[1] : i32,view<2xi32>
  func.return
}}
check.scenario @{n}.counts.case {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %eowner = check.generate.fill value(-77) : tensor<12xi32>
    %epoch = check.tensor.view %eowner offset(4) : tensor<12xi32> -> tensor<10xi32>
    %owner = check.generate.fill value(-99) : tensor<4xi32>
    %out = check.tensor.view %owner offset(4) : tensor<4xi32> -> tensor<2xi32>
    check.generate<@{n}.probe_init>(%epoch) : (tensor<10xi32>) -> ()
    check.compare<@{n}.probe_actual,@{n}.probe_expected>(%epoch,%out) : (tensor<10xi32>,tensor<2xi32>) -> () {{
      check.expect.bitwise actual(%owner) expected(%owner) : tensor<4xi32>
      check.expect.bitwise actual(%eowner) expected(%eowner) : tensor<12xi32>
    }}
  }}
  check.return
}}
""")
    lines.append(route_controls())
    lines.append(adaptive_counts())
    return "".join(lines)


def route_controls():
    lines = ["""
kernel.def @context.qualified_counts() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
} launch(%C:index,%QH:index,%epoch:buffer,%out:buffer) {
  %one = index.constant 1 : index
  %minimum = index.constant 2048 : index
  %origin = index.constant 12 : offset
  %zero = index.constant 0 : offset
  %rows,%heads = func.call readonly @llm.attention.h128_split_counts(%C,%one,%QH,%minimum,%origin,%epoch) : (index,index,index,index,offset,buffer) -> (index,index)
  %r = index.cast %rows : index to i32
  %h = index.cast %heads : index to i32
  %v = buffer.view %out[%zero] : buffer -> view<2xi32>
  view.store %r,%v[0] : i32,view<2xi32>
  view.store %h,%v[1] : i32,view<2xi32>
  kernel.return
}
"""]
    split_cases = {
        "parity_gqa3_2k",
        "parity_gqa6_2k",
        "parity_gqa3_after",
        "parity_gqa6_after",
        "parity_gqa3_tail",
        "parity_gqa6_tail",
        "parity_gqa6_dense",
        "parity_gqa6_pool",
    }
    for case in CASES:
        if len(case) != 8:
            continue
        tag, capacity, _, base, count, kh, _, gqa = case
        heads = kh * gqa
        selected = tag in split_cases
        n = "context_" + tag
        lines.append(f"""
func.def @{n}.counts_init(%epoch:buffer) {{
  %base = index.constant {base} : index
  %count = scalar.constant {count} : i32
  func.call @{n}.epoch(%base,%count,%epoch) : (index,i32,buffer)
  func.return
}}
command.def @{n}.qualified_actual() launch(%epoch:buffer,%out:buffer) {{
  %C = index.constant {capacity} : index
  %QH = index.constant {heads} : index
  kernel.launch @context.qualified_counts(%C,%QH,%epoch,%out) : (index,index,buffer,buffer)
  command.return
}}
func.def @{n}.qualified_expected(%epoch:buffer,%out:buffer) {{
  %zero = index.constant 0 : offset
  %rows = scalar.constant {0 if selected else 1} : i32
  %heads = scalar.constant {heads if selected else 0} : i32
  %v = buffer.view %out[%zero] : buffer -> view<2xi32>
  view.store %rows,%v[0] : i32,view<2xi32>
  view.store %heads,%v[1] : i32,view<2xi32>
  func.return
}}
check.scenario @{n}.qualified_counts.case {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %eowner = check.generate.fill value(-77) : tensor<12xi32>
    %epoch = check.tensor.view %eowner offset(4) : tensor<12xi32> -> tensor<10xi32>
    %owner = check.generate.fill value(-99) : tensor<4xi32>
    %out = check.tensor.view %owner offset(4) : tensor<4xi32> -> tensor<2xi32>
    %prefix = check.tensor.view %owner offset(0) : tensor<4xi32> -> tensor<1xi32>
    %suffix = check.tensor.view %owner offset(12) : tensor<4xi32> -> tensor<1xi32>
    check.generate<@{n}.counts_init>(%epoch) : (tensor<10xi32>) -> ()
    check.compare<@{n}.qualified_actual,@{n}.qualified_expected>(%epoch,%out) : (tensor<10xi32>,tensor<2xi32>) -> () {{
      check.expect.bitwise actual(%out) expected(%out) : tensor<2xi32>
      check.expect.bitwise actual(%eowner) expected(%eowner) : tensor<12xi32>
      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<1xi32>
      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<1xi32>
    }}
  }}
  check.return
}}
""")
    # Supplement independent long-context F64 checks with exact preservation of
    # the existing short-prefix math and legacy phase1 packet (position word0).
    n = "context_parity_gqa3_legacy_short"
    width = 24 * 128
    maps = 2048 // 4 + 4096 // 64 + 4
    cachehalves = 1284 // 2 + 4 * 4096 * 1024 + 8
    lines.append(f"""
kernel.def @context.llama_route_equal() {{
  %one = index.constant 1 : index
  %threads = index.constant 256 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%threads,%one,%one) : index
}} launch(%lhs:buffer,%rhs:buffer,%flags:buffer) {{
  %zero = index.constant 0 : offset
  %step = index.constant 256 : index
  %end = index.constant {width} : index
  %lane = kernel.workitem.id<x> : index
  %a = buffer.view %lhs[%zero] : buffer -> view<{width}xi32>
  %b = buffer.view %rhs[%zero] : buffer -> view<{width}xi32>
  %f = buffer.view %flags[%zero] : buffer -> view<{width}xi32>
  scf.for %i = [%lane to %end step %step] {{
    %x = view.load %a[%i] : view<{width}xi32> -> i32
    %y = view.load %b[%i] : view<{width}xi32> -> i32
    %ne = scalar.cmpi ne,%x,%y : i32
    %v = scalar.extui %ne : i1 to i32
    view.store %v,%f[%i] : i32,view<{width}xi32>
  }}
  kernel.return
}}
""")
    for phase in (0, 1):
        co = 12 if phase == 0 else 16
        name = f"context.llama_short_phase{phase}"
        args = "%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer,%flags:buffer"
        types = f"tensor<10xi32>,tensor<{maps}xi32>,tensor<{width}xf32>,tensor<{cachehalves}xf16>,tensor<{width}xf32>,tensor<{width}xi32>"
        lines.append(f"""
command.def @{name}.actual() launch({args}) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %phase = index.constant {phase} : index
  %co = index.constant {co} : offset
  %cb = index.constant 1284 : offset
  %mo = index.constant 2048 : offset
  %bytes = index.constant {width*4} : offset
  %reference = buffer.alloca<global> align(256) %bytes : buffer
  template.apply<@loomify.llama.attend_rows>(%one,%phase,%one,%co,%cb,%mo,%epoch,%map,%q,%cache,%out) : (index,index,index,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)
  kernel.launch @llama32_attention_rows[%one](%one,%cb,%phase,%co,%zero,%mo,%epoch,%map,%q,%cache,%reference) : [index](index,offset,index,offset,index,offset,buffer,buffer,buffer,buffer,buffer)
  kernel.launch @context.llama_route_equal(%out,%reference,%flags) : (buffer,buffer,buffer)
  command.return
}}
func.def @{name}.expected({args}) {{
  %zero = index.constant 0 : offset
  %one = index.constant 1 : index
  %begin = index.constant 0 : index
  %end = index.constant {width} : index
  %value = scalar.constant 0 : i32
  %f = buffer.view %flags[%zero] : buffer -> view<{width}xi32>
  scf.for %i = [%begin to %end step %one] {{
    view.store %value,%f[%i] : i32,view<{width}xi32>
  }}
  func.return
}}
check.scenario @{name}.case {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %epoch = check.generate.fill value(-77) : tensor<10xi32>
    %map = check.generate.fill value(-99) : tensor<{maps}xi32>
    %q = check.generate.fill value(-41.0) : tensor<{width}xf32>
    %cache = check.generate.fill value(-77.0) : tensor<{cachehalves}xf16>
    %owner = check.generate.fill value(-99.0) : tensor<{width+2}xf32>
    %out = check.tensor.view %owner offset(4) : tensor<{width+2}xf32> -> tensor<{width}xf32>
    %flags_owner = check.generate.fill value(-1) : tensor<{width+2}xi32>
    %flags = check.tensor.view %flags_owner offset(4) : tensor<{width+2}xi32> -> tensor<{width}xi32>
    %prefix = check.tensor.view %owner offset(0) : tensor<{width+2}xf32> -> tensor<1xf32>
    %suffix = check.tensor.view %owner offset({(width+1)*4}) : tensor<{width+2}xf32> -> tensor<1xf32>
    %fprefix = check.tensor.view %flags_owner offset(0) : tensor<{width+2}xi32> -> tensor<1xi32>
    %fsuffix = check.tensor.view %flags_owner offset({(width+1)*4}) : tensor<{width+2}xi32> -> tensor<1xi32>
    check.generate<@{n}.init>(%epoch,%map,%q,%cache) : (tensor<10xi32>,tensor<{maps}xi32>,tensor<{width}xf32>,tensor<{cachehalves}xf16>) -> ()
    check.compare<@{name}.actual,@{name}.expected>(%epoch,%map,%q,%cache,%out,%flags) : ({types}) -> () {{
      check.expect.bitwise actual(%flags) expected(%flags) : tensor<{width}xi32>
      check.expect.bitwise actual(%epoch) expected(%epoch) : tensor<10xi32>
      check.expect.bitwise actual(%map) expected(%map) : tensor<{maps}xi32>
      check.expect.bitwise actual(%q) expected(%q) : tensor<{width}xf32>
      check.expect.bitwise actual(%cache) expected(%cache) : tensor<{cachehalves}xf16>
      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<1xf32>
      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<1xf32>
      check.expect.bitwise actual(%fprefix) expected(%fprefix) : tensor<1xi32>
      check.expect.bitwise actual(%fsuffix) expected(%fsuffix) : tensor<1xi32>
    }}
  }}
  check.return
}}
""")
    return "".join(lines)


def adaptive_counts():
    lines = ["""
kernel.def @context.adaptive_probe() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
} launch(%C:index,%epoch:buffer,%out:buffer) {
  %qh = index.constant 16 : index
  %kh = index.constant 8 : index
  %origin = index.constant 12 : offset
  %zero = index.constant 0 : offset
  %wave,%heads,%parts = func.call readonly @llm.decoder.h128_adaptive_counts(%C,%qh,%kh,%origin,%epoch) : (index,index,index,offset,buffer) -> (index,index,index)
  %w = index.cast %wave : index to i32
  %h = index.cast %heads : index to i32
  %p = index.cast %parts : index to i32
  %v = buffer.view %out[%zero] : buffer -> view<3xi32>
  view.store %w,%v[0] : i32,view<3xi32>
  view.store %h,%v[1] : i32,view<3xi32>
  view.store %p,%v[2] : i32,view<3xi32>
  kernel.return
}
"""]
    for tag, capacity, _, base, count, _, _ in [
        c for c in CASES if c[0].startswith("adaptive_")
    ]:
        name = "context_" + tag
        selected = count == 1 and 127 <= base < capacity
        parts = max(8, min(64, (base + 32) // 32)) if selected else 0
        lines.append(f"""
func.def @{name}.adaptive_init(%epoch:buffer) {{
  %base = index.constant {base} : index
  %count = scalar.constant {count} : i32
  func.call @{name}.epoch(%base,%count,%epoch) : (index,i32,buffer)
  func.return
}}
command.def @{name}.adaptive_actual() launch(%epoch:buffer,%out:buffer) {{
  %C = index.constant {capacity} : index
  kernel.launch @context.adaptive_probe(%C,%epoch,%out) : (index,buffer,buffer)
  command.return
}}
func.def @{name}.adaptive_expected(%epoch:buffer,%out:buffer) {{
  %zero = index.constant 0 : offset
  %w = scalar.constant {0 if selected else 8} : i32
  %h = scalar.constant {16 if selected else 0} : i32
  %p = scalar.constant {parts} : i32
  %v = buffer.view %out[%zero] : buffer -> view<3xi32>
  view.store %w,%v[0] : i32,view<3xi32>
  view.store %h,%v[1] : i32,view<3xi32>
  view.store %p,%v[2] : i32,view<3xi32>
  func.return
}}
check.scenario @{name}.adaptive_counts.case {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %eowner = check.generate.fill value(-77) : tensor<12xi32>
    %epoch = check.tensor.view %eowner offset(4) : tensor<12xi32> -> tensor<10xi32>
    %owner = check.generate.fill value(-99) : tensor<5xi32>
    %out = check.tensor.view %owner offset(4) : tensor<5xi32> -> tensor<3xi32>
    check.generate<@{name}.adaptive_init>(%epoch) : (tensor<10xi32>) -> ()
    check.compare<@{name}.adaptive_actual,@{name}.adaptive_expected>(%epoch,%out) : (tensor<10xi32>,tensor<3xi32>) -> () {{
      check.expect.bitwise actual(%owner) expected(%owner) : tensor<5xi32>
      check.expect.bitwise actual(%eowner) expected(%eowner) : tensor<12xi32>
    }}
  }}
  check.return
}}
""")
    return "".join(lines)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(fixtures())
