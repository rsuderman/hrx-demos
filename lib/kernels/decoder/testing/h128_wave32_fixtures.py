#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Prepared attention: existing independent F64 recipes, not a GPU differential."""

import math
from pathlib import Path
import struct
import sys
from attention_reference import history_key, history_value
from reference import f32

COLUMNS = (0, 1, 31, 32, 63, 64, 95, 127)
SCALE = f32(1 / math.sqrt(128))
# Qwen3-VL text-path fixture geometry for unconditional platform selection.
CASES = [
    ("op_t17_c512", 17, 512, 512, 0, 17, 8, False),
    ("op_t1_c512_short", 1, 512, 512, 31, 1, 8, False),
    ("op_t1_c512_long", 1, 512, 512, 256, 1, 8, False),
    ("full", 128, 4096, 4096, 1024, 128, 8, False),
    ("tail", 128, 4096, 4096, 1280, 73, 8, False),
    ("decode", 128, 4096, 4096, 1353, 1, 8, False),
    ("singleton", 1, 4096, 4096, 1353, 1, 8, False),
    ("one", 128, 128, 256, 63, 1, 8, False),
    ("zero", 128, 128, 256, 0, 0, 8, False),
    ("page", 3, 128, 256, 63, 2, 8, False),
    ("dense", 3, 128, 0, 63, 2, 8, False),
    ("negative_base", 3, 128, 256, -1, 2, 8, False),
    ("negative_count", 3, 128, 256, 0, -1, 8, False),
    ("excess_count", 3, 128, 256, 0, 4, 8, False),
    ("context_tail", 3, 128, 256, 127, 2, 8, False),
    ("second_gqa2", 3, 128, 256, 63, 2, 4, False),
    ("append_reset", 3, 128, 256, 63, 1, 8, True),
]
CASES += [
    ("cancellation", 2, 2, 0, 0, 2, 1, False),
    ("pair2", 2, 128, 256, 0, 2, 8, False),
    ("pair3", 3, 128, 256, 62, 3, 8, False),
    ("pair127", 127, 256, 384, 64, 127, 8, False),
    ("pair128_odd_active", 128, 256, 384, 64, 127, 8, False),
    ("pair63", 3, 128, 256, 60, 3, 8, False),
    ("pair64", 3, 128, 256, 61, 3, 8, False),
    ("pair65", 3, 128, 256, 62, 3, 8, False),
    ("invalid_base", 3, 128, 256, 128, 3, 8, False),
    ("op_initial", 128, 4096, 4096, 0, 128, 8, False),
    ("op_long", 128, 4096, 4096, 1920, 128, 8, False),
]


def coefficients(head, row):
    return [f32(((head + 1) * (j + 2) + row % 5 - 7) / 64) for j in range(8)]


def oracle(rows, context, base, count, kh, kind=""):
    """F64 stable softmax and F64 value mean; Q/K are independently staged."""
    means, mask = [], []
    memo = {}
    for row in range(rows):
        valid = 0 < count <= rows and base >= 0 and row < count and base + row < context
        mask.append(int(valid))
        for head in range(kh * 2):
            if not valid:
                means.append(0.0)
                continue
            position = base + row
            if kind == "cancellation":
                score = (f32(2.0001) - 2.0) * 32768 * SCALE
                means.append(
                    f32(
                        1.0
                        if position == 0
                        else math.exp(score) / (math.exp(score) + 1)
                    )
                )
                continue
            key = (head, row % 5, position)
            if key not in memo:
                q = coefficients(head, row)
                scores = [
                    sum(
                        float(a) * history_key(t, head // 2, col)
                        for a, col in zip(q, COLUMNS)
                    )
                    * SCALE
                    for t in range(position + 1)
                ]
                maximum = max(scores)
                weights = [math.exp(s - maximum) for s in scores]
                # V(token,head,lane) is exactly separable in binary. Lane0's
                # value is the common term; the expected function adds lane%7/32.
                memo[key] = f32(
                    sum(
                        w * history_value(t, head // 2, 0)
                        for t, w in enumerate(weights)
                    )
                    / sum(weights)
                )
            means.append(memo[key])
    return means, mask


def emit(path):
    o = ["""// Generated independent prepared H128/GQA2 fixtures.
kernel.decl @llm.decoder.attention_rows_h128(%R:index,%Q:index,%K:index) launch(%K:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
kernel.decl @llm.platform.attention.h128_gqa2_rows(%R:index,%K:index) launch(%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
kernel.decl @llm.platform.attention.h128_gqa2_rows_pair(%R:index,%K:index) launch(%R:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
template.decl @llm.decoder.attend_h128(%R:index,%QH:index,%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
"""]
    for tag, R, C, P, base, active, kh, state in CASES:
        qh = 2 * kh
        Q = qh * 128
        K = kh * 128
        physical = P or C
        mo = 2048
        cb = 1284
        cachehalves = cb // 2 + 4 * physical * K + 8
        maps = mo // 4 + (C + 63) // 64 + 4
        stages = [(63, 1), (64, 1), (0, 1)] if state else [(base, active)]
        means = []
        mask = []
        for b, n in (stages[-1:] + stages[:-1] if state else stages):
            m, k = oracle(R, C, b, n, kh, tag)
            means += m
            mask += k
        encoded = b"".join(struct.pack("<f", v) for v in means).hex()
        maskhex = b"".join(struct.pack("<i", v) for v in mask).hex()
        name = "wave32_" + tag
        outsize = len(stages) * R * Q
        o.append(
            f'global.rodata.def @{name}.means = bytes("{encoded}")\nglobal.rodata.def @{name}.mask = bytes("{maskhex}")\n'
        )
        cancellation = ""
        key_arg, value_arg = "%key", "%value"
        if tag == "cancellation":
            cancellation = """      %first = index.cmp eq,%logical,%zero : index
      %key_lane = index.cmp ule,%lane,%one : index
      %both = scalar.andi %first,%key_lane : i1
      %large = scalar.constant 32768.0 : f32
      %z = scalar.constant 0.0 : f32
      %unit = scalar.constant 1.0 : f32
      %cancel_key = scf.select %both,%large,%z : f32
      %token_value = scf.select %first,%unit,%z : f32
      %cancel_value = scalar.addf %token_value,%lp : f32
"""
            key_arg, value_arg = "%cancel_key", "%cancel_value"
        o.append(f"""func.def @{name}.physical(%logical:index) -> (index) {{
  %C = index.constant {C} : index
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
func.def @{name}.fill_token(%logical:index,%cache:buffer) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %H = index.constant 128 : index
  %KH = index.constant {kh} : index
  %K = index.constant {K} : index
  %p = func.call @{name}.physical(%logical) : (index) -> (index)
  %ko = index.constant {cb+2*physical*K*2} : offset
  %vo = index.constant {cb+3*physical*K*2} : offset
  %keys = buffer.view %cache[%ko] : buffer -> view<{physical}x{K}xf16>
  %values = buffer.view %cache[%vo] : buffer -> view<{physical}x{K}xf16>
  %three = index.constant 3 : index
  %seventeen = index.constant 17 : index
  %thirteen = index.constant 13 : index
  %five = index.constant 5 : index
  %seven = index.constant 7 : index
  %eight_i = scalar.constant 8 : i32
  %six_i = scalar.constant 6 : i32
  %s64 = scalar.constant 0.015625 : f32
  %s8 = scalar.constant 0.125 : f32
  %s16 = scalar.constant 0.0625 : f32
  %s32 = scalar.constant 0.03125 : f32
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
      %key = scalar.mulf %kf,%s64 : f32
      %lm = index.rem %lane,%seven : index
      %li = index.cast %lm : index to i32
      %lf = scalar.uitofp %li : i32 to f32
      %lp = scalar.mulf %lf,%s32 : f32
      %value = scalar.addf %common,%lp : f32
{cancellation}      %k16 = scalar.fptrunc {key_arg} : f32 to f16
      %v16 = scalar.fptrunc {value_arg} : f32 to f16
      %col = index.add %hb,%lane : index
      view.store %k16,%keys[%p,%col] : f16,view<{physical}x{K}xf16>
      view.store %v16,%values[%p,%col] : f16,view<{physical}x{K}xf16>
    }}
  }}
  func.return
}}
func.def @{name}.epoch(%base:index,%epoch:buffer) {{
  %origin = index.constant 12 : offset
  %e = buffer.view %epoch[%origin] : buffer -> view<5xi32>
  %active = scalar.constant {active} : i32
  %b = index.cast %base : index to i32
  %zero = scalar.constant 0 : i32
  view.store %active,%e[0] : i32,view<5xi32>
  view.store %b,%e[1] : i32,view<5xi32>
  view.store %zero,%e[2] : i32,view<5xi32>
  view.store %zero,%e[3] : i32,view<5xi32>
  view.store %zero,%e[4] : i32,view<5xi32>
  func.return
}}
func.def @{name}.init(%epoch:buffer,%map:buffer,%query:buffer,%cache:buffer) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %R = index.constant {R} : index
  %QH = index.constant {qh} : index
  %H = index.constant 128 : index
  %b = index.constant {max(base,0)} : index
  func.call @{name}.epoch(%b,%epoch) : (index,buffer)
""")
        if base < 0:
            o.append(
                "  %off = index.constant 12 : offset\n  %desc = buffer.view %epoch[%off] : buffer -> view<5xi32>\n  %neg = scalar.constant -1 : i32\n  view.store %neg,%desc[1] : i32,view<5xi32>\n"
            )
        if P:
            o.append(f"""  %pages = index.constant {(C+63)//64} : index
  %sixtyfour = index.constant 64 : index
  %mo = index.constant {mo} : offset
  %table = buffer.view %map[%mo] : buffer -> view<{(C+63)//64}xi32>
  scf.for %page = [%zero to %pages step %one] {{
    %logical = index.mul %page,%sixtyfour : index
    %physical = func.call @{name}.physical(%logical) : (index) -> (index)
    %block = index.div %physical,%sixtyfour : index
    %word = index.cast %block : index to i32
    view.store %word,%table[%page] : i32,view<{(C+63)//64}xi32>
  }}
""")
        validrows = (
            max(0, min(active, R, C - base)) if 0 < active <= R and base >= 0 else 0
        )
        maxkey = (base + validrows) if validrows else 0
        o.append(f"""  %end = index.constant {maxkey} : index
  scf.for %logical = [%zero to %end step %one] {{
    func.call @{name}.fill_token(%logical,%cache) : (index,buffer)
  }}
  %validrows = index.constant {validrows} : index
  %off0 = index.constant 0 : offset
  %q = buffer.view %query[%off0] : buffer -> view<{R}x{Q}xf32>
  %five = index.constant 5 : index
  %seven_i = scalar.constant 7 : i32
  %s64 = scalar.constant 0.015625 : f32
  %zf = scalar.constant 0.0 : f32
  scf.for %r = [%zero to %validrows step %one] {{
    %rp = index.rem %r,%five : index
    %ri = index.cast %rp : index to i32
    scf.for %h = [%zero to %QH step %one] {{
      %h1 = index.add %h,%one : index
      %hi = index.cast %h1 : index to i32
      %hb = index.mul %h,%H : index
      scf.for %lane = [%zero to %H step %one] {{
""")
        prev = "%zf"
        for j, col in enumerate(COLUMNS):
            coef = f"%coef{j} = scalar.mulf %float{j},%s64 : f32"
            if tag == "cancellation":
                coef = f"%coef{j} = scalar.constant {f32(2.0001) if j == 0 else -2.0 if j == 1 else 0.0} : f32"
            o.append(f"""        %lane{j} = index.constant {col} : index
        %match{j} = index.cmp eq,%lane,%lane{j} : index
        %factor{j} = scalar.constant {j+2} : i32
        %product{j} = scalar.muli %hi,%factor{j} : i32
        %sum{j} = scalar.addi %product{j},%ri : i32
        %shift{j} = scalar.subi %sum{j},%seven_i : i32
        %float{j} = scalar.sitofp %shift{j} : i32 to f32
        {coef}
        %sel{j} = scf.select %match{j},%coef{j},{prev} : f32
""")
            prev = f"%sel{j}"
        o.append(f"""        %column = index.add %hb,%lane : index
        view.store {prev},%q[%r,%column] : f32,view<{R}x{Q}xf32>
      }}
    }}
  }}
  func.return
}}
""")
        if state:
            o.append(
                f"""func.def @{name}.step(%b:index,%append:i32,%epoch:buffer,%cache:buffer) {{
  func.call @{name}.epoch(%b,%epoch) : (index,buffer)
  %zero = scalar.constant 0 : i32
  %yes = scalar.cmpi ne,%append,%zero : i32
  scf.if %yes {{ func.call @{name}.fill_token(%b,%cache) : (index,buffer) }}
  func.return
}}
kernel.def @{name}.advance() {{
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
}} launch(%b:index,%append:i32,%epoch:buffer,%cache:buffer) {{
  func.call @{name}.step(%b,%append,%epoch,%cache) : (index,i32,buffer,buffer)
  kernel.return
}}
"""
            )
        if state:
            o.append(f"""kernel.def @{name}.snapshot() {{
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
}} launch(%bank:index,%out:buffer) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %size = index.constant {R*Q} : index
  %origin = index.constant 0 : offset
  %v = buffer.view %out[%origin] : buffer -> view<{outsize}xf32>
  scf.for %i = [%zero to %size step %one] {{
    %value = view.load %v[%i] : view<{outsize}xf32> -> f32
    %j = index.add %bank,%i : index
    view.store %value,%v[%j] : f32,view<{outsize}xf32>
  }}
  kernel.return
}}
""")
        for arm in ("baseline", "wave_control", "paired", "selected"):
            o.append(
                f"""command.def @{name}.{arm}.actual() launch(%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer) {{
  %R = index.constant {R} : index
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
"""
            )
            for bank in range(len(stages)):
                if bank:
                    b, n = stages[bank]
                    o.append(
                        f"  %b{bank} = index.constant {b} : index\n  %append{bank} = scalar.constant {1 if bank==1 else 0} : i32\n  kernel.launch @{name}.advance(%b{bank},%append{bank},%epoch,%cache) : (index,i32,buffer,buffer)\n"
                    )
                dest = "%out"
                if arm == "baseline":
                    o.append(
                        f"  kernel.launch @llm.decoder.attention_rows_h128[%R,%QH,%KH](%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,{dest}) : [index,index,index](index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                elif arm == "paired":
                    o.append(
                        f"  kernel.launch @llm.platform.attention.h128_gqa2_rows_pair[%R,%KH](%R,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,{dest}) : [index,index](index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                elif arm == "selected":
                    o.append(
                        f"  template.apply<@llm.decoder.attend_h128>(%R,%QH,%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,{dest}) : (index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                else:
                    o.append(
                        f"  kernel.launch @llm.platform.attention.h128_gqa2_rows[%R,%KH](%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,{dest}) : [index,index](index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                if state and bank < 2:
                    o.append(
                        f"  %bank{bank} = index.constant {(bank+1)*R*Q} : index\n  kernel.launch @{name}.snapshot(%bank{bank},%out) : (index,buffer)\n"
                    )
            o.append("  command.return\n}\n")
        o.append(
            f"""func.def @{name}.expected(%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %size = index.constant {outsize} : index
  %H = index.constant 128 : index
  %QH = index.constant {qh} : index
  %seven = index.constant 7 : index
  %origin = index.constant 0 : offset
  %source = global.load @{name}.means : buffer
  %valids = global.load @{name}.mask : buffer
  %means = buffer.view %source[%origin] : buffer -> view<{len(means)}xf32>
  %mask = buffer.view %valids[%origin] : buffer -> view<{len(mask)}xi32>
  %output = buffer.view %out[%origin] : buffer -> view<{outsize}xf32>
  %zi = scalar.constant 0 : i32
  %zf = scalar.constant 0.0 : f32
  %s32 = scalar.constant 0.03125 : f32
  scf.for %i = [%zero to %size step %one] {{
    %rh = index.div %i,%H : index
    %r = index.div %rh,%QH : index
    %flag = view.load %mask[%r] : view<{len(mask)}xi32> -> i32
    %live = scalar.cmpi ne,%flag,%zi : i32
    %mean = view.load %means[%rh] : view<{len(means)}xf32> -> f32
    %lane = index.rem %i,%H : index
    %lm = index.rem %lane,%seven : index
    %li = index.cast %lm : index to i32
    %lf = scalar.uitofp %li : i32 to f32
    %lp = scalar.mulf %lf,%s32 : f32
    %result = scalar.addf %mean,%lp : f32
    %value = scf.select %live,%result,%zf : f32
    view.store %value,%output[%i] : f32,view<{outsize}xf32>
  }}
"""
        )
        if state:
            o.append(
                f"  %next = index.constant 64 : index\n  %reset = index.constant 0 : index\n  %yes = scalar.constant 1 : i32\n  %no = scalar.constant 0 : i32\n  func.call @{name}.step(%next,%yes,%epoch,%cache) : (index,i32,buffer,buffer)\n  func.call @{name}.step(%reset,%no,%epoch,%cache) : (index,i32,buffer,buffer)\n"
            )
        o.append("  func.return\n}\n")
        for arm in ("baseline", "wave_control", "paired", "selected"):
            o.append(f"""check.scenario @{name}.{arm}.case {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %eowner = check.generate.fill value(-77) : tensor<12xi32>
    %epoch = check.tensor.view %eowner offset(4) : tensor<12xi32> -> tensor<10xi32>
    %mowner = check.generate.fill value(-77) : tensor<{maps+2}xi32>
    %map = check.tensor.view %mowner offset(4) : tensor<{maps+2}xi32> -> tensor<{maps}xi32>
    %qowner = check.generate.fill value(nan) : tensor<{R*Q+2}xf32>
    %query = check.tensor.view %qowner offset(4) : tensor<{R*Q+2}xf32> -> tensor<{R*Q}xf32>
    %cache = check.generate.fill value(nan) : tensor<{cachehalves}xf16>
    %owner = check.generate.fill value(-991.0) : tensor<{outsize+2}xf32>
    %out = check.tensor.view %owner offset(4) : tensor<{outsize+2}xf32> -> tensor<{outsize}xf32>
    %prefix = check.tensor.view %owner offset(0) : tensor<{outsize+2}xf32> -> tensor<1xf32>
    %suffix = check.tensor.view %owner offset({(outsize+1)*4}) : tensor<{outsize+2}xf32> -> tensor<1xf32>
    check.generate<@{name}.init>(%epoch,%map,%query,%cache) : (tensor<10xi32>,tensor<{maps}xi32>,tensor<{R*Q}xf32>,tensor<{cachehalves}xf16>) -> ()
""")
            for bank, (b, n) in enumerate(stages):
                valid = max(0, min(n, R, C - b)) if 0 < n <= R and b >= 0 else 0
                if valid < R:
                    o.append(
                        f"    %inactive{bank} = check.tensor.view %out offset({(bank*R+valid)*Q*4}) : tensor<{outsize}xf32> -> tensor<{(R-valid)*Q}xf32>\n"
                    )
            o.append(
                f"    check.compare<@{name}.{arm}.actual,@{name}.expected>(%epoch,%map,%query,%cache,%out) : (tensor<10xi32>,tensor<{maps}xi32>,tensor<{R*Q}xf32>,tensor<{cachehalves}xf16>,tensor<{outsize}xf32>) -> () {{\n"
            )
            # Preserve the original cancellation witness's budget (32a79d),
            # including its F32 multiply-then-scale roundoff. Existing normal
            # cases retain their strict independent F64 1e-5 absolute bound.
            atol, rtol = (0.0006, 0.003) if tag == "cancellation" else (0.00001, 0.0)
            o.append(
                f"      check.expect.approximate actual(%out) expected(%out) atol({atol}) rtol({rtol}) nan(same) : tensor<{outsize}xf32>,tensor<{outsize}xf32>\n"
            )
            for v, typ in [
                ("prefix", "1xf32"),
                ("suffix", "1xf32"),
                ("eowner", "12xi32"),
                ("mowner", f"{maps+2}xi32"),
                ("qowner", f"{R*Q+2}xf32"),
                ("cache", f"{cachehalves}xf16"),
            ]:
                o.append(
                    f"      check.expect.bitwise actual(%{v}) expected(%{v}) : tensor<{typ}>\n"
                )
            for bank, (b, n) in enumerate(stages):
                valid = max(0, min(n, R, C - b)) if 0 < n <= R and b >= 0 else 0
                if valid < R:
                    o.append(
                        f"      check.expect.bitwise actual(%inactive{bank}) expected(%inactive{bank}) : tensor<{(R-valid)*Q}xf32>\n"
                    )
            o.append("    }\n  }\n  check.return\n}\n")
            if tag.startswith("op_"):
                o.append(f"check.benchmark<@{name}.{arm}.case> @bench_{tag}_{arm}\n")
                if tag.startswith("op_t") and arm == "baseline":
                    o.append(
                        f"check.benchmark<@{name}.{arm}.case> @bench_{tag}_{arm}_control\n"
                    )
    Path(path).write_text("".join(o))


if __name__ == "__main__":
    emit(sys.argv[1])
