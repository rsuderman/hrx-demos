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
# tag, capacity, physical pool (0=dense), position, count, KV heads, dirty reuse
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
def anchors(length, kh):
    """F64 full and independent max-rescaled partition anchors."""
    output, workspace, empty = [], [], []
    requested = min(8, (length + 31) // 32) if length else 1
    per = (length + requested - 1) // requested
    maxima_differ = False
    for head in range(kh * 2):
        kv = head // 2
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
        for part in range(8):
            start, end = part * per, min((part + 1) * per, length)
            if start >= end:
                workspace.extend([NEGATIVE, 0.0] + [0.0] * 128)
                empty.append((head * 8 + part) * 130)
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
    if length in (128, 129, 256, 257, 512, 513, 1353, 1354, 8192):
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
        """
template.decl @llm.decoder.attend_h128(%rows: index, %qh: index, %kh: index, %layer: index, %layers: index, %capacity: index, %pool: index, %scale: f32, %cache_base: offset, %control_origin: offset, %map_origin: offset, %epoch: buffer, %map: buffer, %query: buffer, %cache: buffer, %output: buffer)
func.decl readonly @llm.decoder.h128_context_counts(%capacity:index,%qh:index,%kh:index,%origin:offset,%epoch:buffer) -> (index,index)

kernel.decl @llm.platform.attention.h128_gqa2_rows(%R:index,%K:index) launch(%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
kernel.decl @llm.attention.split_context_h128(%R:index,%QH:index) launch(%R:index,%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%workspace:buffer)
kernel.decl @llm.attention.combine_context_h128(%R:index,%QH:index) launch(%C:index,%co:offset,%epoch:buffer,%workspace:buffer,%out:buffer)
""",
    ]
    for tag, C, P, position, count, kh, dirty in CASES:
        n = "context_" + tag
        qh = 2 * kh
        width = qh * 128
        kvwidth = kh * 128
        physical = P or C
        mo = 2048
        cb = 1284
        cachehalves = cb // 2 + 4 * physical * kvwidth + 8
        maps = mo // 4 + (C + 63) // 64 + 4
        scratch = qh * 8 * 130
        stages = (
            (
                {
                    "dirty_context": [(1352, 1), (1353, 1), (0, 0), (1354, 1)],
                    "dirty_threshold": [(510, 1), (511, 1), (0, 0), (512, 1)],
                    "dirty_small128": [(126, 1), (127, 1), (0, 0), (128, 1)],
                    "dirty_small256": [(254, 1), (255, 1), (0, 0), (256, 1)],
                }.get(tag, [(63, 1), (64, 1), (0, 0), (0, 1)])
            )
            if dirty
            else [(position, count)]
        )
        ordered = stages[-1:] + stages[:-1] if dirty else stages
        outs, partials, empties = [], [], []
        for base, active in ordered:
            length = base + 1 if active == 1 and 0 <= base < C else 0
            out, work, empty = anchors(length, kh)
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
  view.store %zero,%words[2] : i32,view<5xi32>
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
  %length = index.constant {position+1 if count==1 and 0<=position<C else 0} : index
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
        for arm in ("wave32", "split", "selected"):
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
            for stage in range(banks):
                if stage:
                    base, active = stages[stage]
                    lines.append(
                        f"  %b{stage} = index.constant {base} : index\n  %c{stage} = scalar.constant {active} : i32\n  %a{stage} = scalar.constant {'true' if stage==1 or (tag in ('dirty_context', 'dirty_threshold', 'dirty_small128', 'dirty_small256') and stage==3) else 'false'} : i1\n  kernel.launch @{n}.advance(%b{stage},%c{stage},%a{stage},%epoch,%cache) : (index,i32,i1,buffer,buffer)\n"
                    )
                if arm == "wave32":
                    lines.append(
                        "  kernel.launch @llm.platform.attention.h128_gqa2_rows[%R,%KH](%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%out) : [index,index](index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                elif arm == "split":
                    lines.append(
                        "  kernel.launch @llm.attention.split_context_h128[%R,%QH](%R,%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%workspace) : [index,index](index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n  kernel.launch @llm.attention.combine_context_h128[%R,%QH](%C,%co,%epoch,%workspace,%out) : [index,index](index,offset,buffer,buffer,buffer)\n"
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
                        f"  %b{stage} = index.constant {base} : index\n  %c{stage} = scalar.constant {active} : i32\n  %a{stage} = scalar.constant {'true' if stage==1 or (tag in ('dirty_context', 'dirty_threshold', 'dirty_small128', 'dirty_small256') and stage==3) else 'false'} : i1\n  func.call @{n}.step(%b{stage},%c{stage},%a{stage},%epoch,%cache) : (index,i32,i1,buffer,buffer)\n"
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
            if tag in (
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
    for tag, C, P, base, count, kh, dirty in CASES:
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
    return "".join(lines)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(fixtures())
