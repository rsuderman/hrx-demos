#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Wide M/D/N ABI checks using the existing independent F64 attention oracle.

No selector or model-performance claim. Dyadic Q/K/V are exactly representable;
raw partial records and final output are checked separately, with dirty padding.
"""

import importlib.util
from pathlib import Path
import sys
import math


def main():
    helper, destination, head, *mode = sys.argv[1:]
    owners = bool(mode and mode[0] == "owners")
    if owners:
        _, qh, kh, model_width, owner_window = mode
        qh, kh, model_width, owner_window = map(
            int, (qh, kh, model_width, owner_window)
        )
        mode = ["caller"]
    assert mode in (
        [],
        ["regions"],
        ["caller"],
        ["caller-long"],
        ["caller-short-hot"],
        ["caller-short-streaming"],
    )
    caller = bool(mode and mode[0].startswith("caller"))
    caller_checks = mode == ["caller"]
    regions = mode == ["regions"] or caller
    spec = importlib.util.spec_from_file_location("independent_split_oracle", helper)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    H = int(head)
    assert H in (256, 512)
    assert owners or not caller or H == 256
    QH, KH = 16, 2
    lines = [f"""// Generated wide component checks; independent F64 oracle.
func.decl readonly @llm.attention.decode_counts(%capacity:index,%window:index,%heads:index,%slots:index,%co:offset,%control:buffer) -> (index,index)
kernel.decl @llm.platform.attention.decode_wide_h{H}_state(%QH:index,%KH:index,%parts:index) launch(%QH:index,%KH:index,%capacity:index,%window:index,%pool:index,%slots:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%co:offset,%mo:offset,%qo:offset,%so:offset,%oo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%state:buffer,%output:buffer)
kernel.decl @llm.platform.attention.combine_decode_wide_state(%heads:index) launch(%H:index,%QH:index,%capacity:index,%window:index,%slots:index,%co:offset,%so:offset,%oo:offset,%control:buffer,%state:buffer,%output:buffer)
"""]
    if regions:
        lines.append(
            """template.decl @llm.attention.padded_evaluate(%C:index,%H:index,%QH:index,%KH:index,%M:index,%capacity:index,%pool:index,%window:index,%map_count:index,%cache_bytes:index,%key_origin:index,%value_origin:index,%control:view<5xi32>,%map:view<[%map_count]xi32>,%query:view<[%C]x[%QH]x[%H]xf32>,%cache:view<[%cache_bytes]xi8>,%output:view<[%C]x[%QH]x[%H]xf32>)
template.decl @llm.attention.attend_h256(%C:index,%heads:index,%kh:index,%capacity:index,%window:index,%scale:f32,%pool:index,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer,%strict_count:i1,%head_gate:i1,%gate_origin:offset,%gate:buffer)
"""
        )
    if caller and not owners:
        lines.append(
            """template.decl @llm.attention.decode_wide_global_h256(%heads:index,%kh:index,%capacity:index,%scale:f32,%pool:index,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer)
"""
        )
    # tag, capacity, pool, base, signed count, storage slots. All are global,
    # nongated. A1's descriptor and A3's narrow entries are never widened.
    cases = [
        ("one", 130, 192, 0, 1, 4),
        ("one_slot", 130, 0, 64, 1, 1),
        ("p1_end", 130, 192, 31, 1, 4),
        ("p2_begin", 130, 192, 32, 1, 4),
        ("page_before", 130, 192, 63, 1, 4),
        ("page_after", 130, 192, 64, 1, 4),
        ("capacity_tail", 130, 192, 129, 1, 4),
        ("empty_last", 2050, 2112, 2048, 1, 64),
        ("zero", 130, 192, 0, 0, 4),
        ("negative_count", 130, 192, 0, -1, 4),
        ("excess_count", 130, 192, 0, 2, 4),
        ("negative_base", 130, 192, -1, 1, 4),
        ("outside", 130, 192, 130, 1, 4),
    ]
    # Wide sharing obligations: non-quartet GQA tails, window addressing,
    # actual scaled Gemma3 geometry and nontrivial F32-product rounding/logits.
    cases += [
        ("gqa3", 130, 192, 64, 1, 4, 6, 2, 0, 1.0, 1.0),
        ("gqa6", 130, 192, 64, 1, 4, 12, 2, 0, 1.0, 1.0),
        ("gqa7", 130, 192, 64, 1, 4, 14, 2, 0, 1.0, 1.0),
        ("window128", 2050, 2112, 2048, 1, 64, 16, 2, 128, 1.0, 1.0),
        ("window512", 2050, 2112, 2048, 1, 64, 16, 2, 512, 1.0, 1.0),
        ("scaled_logits", 130, 192, 129, 1, 4, 16, 2, 0, 4.0, ref.f32(3.1415927)),
    ]
    if H == 256:
        cases.append(("gemma3_12b", 2050, 2112, 2048, 1, 64, 16, 8, 0, 0.0625, 1.0))
    if regions:
        cases = [
            (
                "gemma4" if H == 512 else "gemma3",
                4096,
                4096,
                2048,
                1,
                64,
                16,
                2 if H == 512 else 8,
                0,
                1.0 if H == 512 else 0.0625,
                1.0,
            )
        ]
    if caller:
        if caller_checks:
            inputs = [
                ("b" + str(b), 4096, b, 1) for b in (0, 31, 32, 2046, 2047, 2048, 4095)
            ]
            inputs += [
                ("zero", 4096, 64, 0),
                ("negative_count", 4096, 64, -1),
                ("loose_count", 4096, 64, 2),
                ("negative_base", 4096, -1, 1),
                ("outside", 4096, 4096, 1),
            ]
        else:
            capacity = 128 if mode == ["caller-short-streaming"] else 4096
            base = 2048 if mode == ["caller-long"] else 32
            inputs = [(mode[0], capacity, base, 1)]
        cases = [
            (tag, cap, cap, base, n, 64, 16, 8, 0, 0.0625, 1.0)
            for tag, cap, base, n in inputs
        ]
    if owners:
        inputs = [
            ("one", 0, 1, 1),
            ("p1end", 31, 1, 1),
            ("p2", 32, 1, 1),
            ("long", 2048, 1, 1),
            ("largeC", 64, 1, 128),
            ("zero", 64, 0, 128),
            ("negative", 64, -1, 1),
            ("multi", 64, 2, 128),
            ("outside", 2112, 1, 128),
            ("loose", 64, 2, 1),
        ]
        cases = [
            (
                tag,
                2112,
                2176,
                base,
                count,
                64,
                qh,
                kh,
                owner_window,
                0.0625 if H == 256 and owner_window == 0 else 1.0,
                ref.f32(3.1415927) if tag == "p2" else 1.0,
                C,
                not (H == 256 and owner_window == 0),
                False,
            )
            for tag, base, count, C in inputs
        ]
        if (H, qh, kh) not in ((256, 16, 8), (512, 16, 2)):
            cases = [case for case in cases if case[0] in ("p2", "largeC")]
        if H == 256 and qh == 16 and kh == 8:
            cases += [
                (
                    "spark_gate",
                    2112,
                    2176,
                    2048,
                    1,
                    64,
                    qh,
                    kh,
                    owner_window,
                    0.0625,
                    1.0,
                    128,
                    True,
                    True,
                ),
                (
                    "spark_excess",
                    2112,
                    2176,
                    64,
                    129,
                    64,
                    qh,
                    kh,
                    owner_window,
                    0.0625,
                    1.0,
                    128,
                    True,
                    True,
                ),
            ]
    for case in cases:
        tag, capacity, pool, base, count, slots = case[:6]
        QH, KH, window, scale, query_scale = (
            case[6:11] if len(case) > 6 else (16, 2, 0, 1.0, 1.0)
        )
        C, strict, gated = case[11:] if owners else (1, False, False)
        name = f"wide_h{H}_q{QH}_k{KH}_{tag}"
        if caller:
            name = "caller_" + name.replace("-", "_")
        valid = (count > 0 if caller else count == 1) and 0 <= base < capacity
        if owners:
            valid = count > 0 and (not strict or count <= C) and 0 <= base < capacity
        active = min(count, C, capacity - base) if valid else 0
        length = base + active if owners and valid else base + 1 if valid else 0
        out, parts, empties = ref.anchors(
            (base + 1 if valid else 0) if owners else length,
            KH,
            QH // KH,
            slots,
            slots,
            H,
            window=window,
            score_scale=scale,
            query_scale=query_scale,
        )
        if owners:
            out = []
            for row in range(C):
                if row < active:
                    values, _, _ = ref.anchors(
                        base + row + 1,
                        KH,
                        QH // KH,
                        slots,
                        slots,
                        H,
                        window=window,
                        score_scale=scale,
                        query_scale=query_scale,
                    )
                    if gated:
                        values = [
                            ref.f32(
                                v * ref.f32(1 / (1 + math.exp(-((i // H) % 3 - 1))))
                            )
                            for i, v in enumerate(values)
                        ]
                    out.extend(values)
                else:
                    out.extend([0.0] * (QH * H))
        assert len(parts) == QH * slots * (H + 2)
        if tag == "empty_last":
            assert len(empties) == QH
        physical = pool or capacity
        width, kvwidth = QH * H, KH * H
        row_halves = model_width if owners else 2048 if regions else kvwidth + 8
        # Nontrivial independent origins, stride and gap between planes.
        ko, vo = 64, 64 + 2 * physical * row_halves + (0 if regions else 20)
        cachehalves = (vo + 2 * physical * row_halves + 16) // 2
        maps = 5 + (capacity + 63) // 64 + 3
        scratch = len(parts) + 5
        qwords, owords = (
            (C * width + 3 + C * QH + 3, C * width + 7)
            if owners
            else (width + 3, width + 7)
        )
        lines += [
            ref.bank(
                name + ".query",
                [
                    ref.f32(ref.query(h, d) * query_scale)
                    for h in range(QH)
                    for d in range(H)
                ],
            ),
            ref.bank(name + ".out", [-991.0] * 7 + out),
            (
                ref.bank(name + ".parts", [float("nan")] * 5 + parts)
                if not regions
                else ""
            ),
        ]
        # Input construction uses direct formulas, not production address helpers.
        lines.append(f"""
func.def @{name}.physical(%logical:index) -> (index) {{
  %page=index.constant 64:index
  %blocks=index.constant {max(1, physical//64)}:index
  %last=index.constant {max(0, physical//64-1)}:index
  %paged=scalar.constant {'true' if pool else 'false'}:i1
  %result=scf.if %paged -> (index) {{
    %p=index.div %logical,%page:index
    %inside=index.rem %logical,%page:index
    %reverse=index.sub %last,%p:index
    %block=index.mul %reverse,%page:index
    %mapped=index.add %block,%inside:index
    scf.yield %mapped:index
  }} else {{ scf.yield %logical:index }}
  func.return %result:index
}}
func.def @{name}.init(%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer) {{
  %zero=index.constant 0:index
  %one=index.constant 1:index
  %co=index.constant 12:offset
  %mo=index.constant 20:offset
  %qo=index.constant 12:offset
  %origin=index.constant 0:offset
  %packet=buffer.view %epoch[%co]:buffer -> view<5xi32>
  %count=scalar.constant {count}:i32
  %base=scalar.constant {base}:i32
  view.store %count,%packet[0]:i32,view<5xi32>
  view.store %base,%packet[1]:i32,view<5xi32>
  %pages=buffer.view %map[%mo]:buffer -> view<{(capacity+63)//64}xi32>
  %page_count=index.constant {(capacity+63)//64 if pool and valid else 0}:index
  %last=index.constant {max(0,physical//64-1)}:index
  scf.for %p=[%zero to %page_count step %one] {{
    %reverse=index.sub %last,%p:index
    %v=index.cast %reverse:index to i32
    view.store %v,%pages[%p]:i32,view<{(capacity+63)//64}xi32>
  }}
  %source=global.load @{name}.query:buffer
  %input=buffer.view %source[%origin]:buffer -> view<{width}xf32>
  %query=buffer.view %q[%qo]:buffer -> view<{C * width if owners else width}xf32>
  %qend=index.constant {active * width if owners else width if valid else 0}:index
  scf.for %i=[%zero to %qend step %one] {{
    %query_width=index.constant {width}:index
    %at=index.rem %i,%query_width:index
    %v=view.load %input[%at]:view<{width}xf32> -> f32
    view.store %v,%query[%i]:f32,view<{C * width if owners else width}xf32>
  }}
  %go=index.constant {4 * (3 + C * width)}:offset
  %gates=buffer.view %q[%go]:buffer -> view<{C * QH if owners else QH}xf32>
  %gate_count=index.constant {QH if owners and gated and valid else 0}:index
  %gate_three=index.constant 3:index
  %gate_one=scalar.constant 1.0:f32
  scf.for %g=[%zero to %gate_count step %one] {{
    %gm=index.rem %g,%gate_three:index
    %gi=index.cast %gm:index to i32
    %gf=scalar.uitofp %gi:i32 to f32
    %logit=scalar.subf %gf,%gate_one:f32
    view.store %logit,%gates[%g]:f32,view<{C * QH if owners else QH}xf32>
  }}
  %ko=index.constant {ko}:offset
  %vo=index.constant {vo}:offset
  %keys=buffer.view %cache[%ko]:buffer -> view<{physical}x{row_halves}xf16>
  %values=buffer.view %cache[%vo]:buffer -> view<{physical}x{row_halves}xf16>
  %H=index.constant {H}:index
  %KH=index.constant {KH}:index
  %length=index.constant {length}:index
  %three=index.constant 3:index
  %five=index.constant 5:index
  %seven=index.constant 7:index
  %thirteen=index.constant 13:index
  %seventeen=index.constant 17:index
  %thirtytwo=index.constant 32:index
  %eight=scalar.constant 8:i32
  %six=scalar.constant 6:i32
  %s64=scalar.constant 0.015625:f32
  %s8=scalar.constant 0.125:f32
  %s16=scalar.constant 0.0625:f32
  %s32=scalar.constant 0.03125:f32
  %zf=scalar.constant 0.0:f32
  scf.for %t=[%zero to %length step %one] {{
    %p=func.call @{name}.physical(%t):(index)->(index)
    %segment=index.div %t,%thirtytwo:index
    %segment_i=index.cast %segment:index to i32
    %segment_f=scalar.uitofp %segment_i:i32 to f32
    %bias=scalar.mulf %segment_f,%s64:f32
    scf.for %h=[%zero to %KH step %one] {{
      %h3=index.mul %h,%three:index
      %lh=index.add %t,%h3:index
      %hb=index.mul %h,%H:index
      %hm=index.rem %h,%five:index
      %hi=index.cast %hm:index to i32
      %hf=scalar.uitofp %hi:i32 to f32
      %hp=scalar.mulf %hf,%s16:f32
      %tm=index.rem %t,%thirteen:index
      %ti=index.cast %tm:index to i32
      %ts=scalar.subi %ti,%six:i32
      %tf=scalar.sitofp %ts:i32 to f32
      %tp=scalar.mulf %tf,%s8:f32
      %common=scalar.addf %tp,%hp:f32
      scf.for %d=[%zero to %H step %one] {{
        %code=index.add %lh,%d:index
        %rem=index.rem %code,%seventeen:index
        %ki=index.cast %rem:index to i32
        %ks=scalar.subi %ki,%eight:i32
        %kf=scalar.sitofp %ks:i32 to f32
        %base_key=scalar.mulf %kf,%s64:f32
        %first=index.cmp eq,%d,%zero:index
        %extra=scf.select %first,%bias,%zf:f32
        %key=scalar.addf %base_key,%extra:f32
        %dm=index.rem %d,%seven:index
        %di=index.cast %dm:index to i32
        %df=scalar.uitofp %di:i32 to f32
        %dp=scalar.mulf %df,%s32:f32
        %value=scalar.addf %common,%dp:f32
        %k16=scalar.fptrunc %key:f32 to f16
        %v16=scalar.fptrunc %value:f32 to f16
        %col=index.add %hb,%d:index
        view.store %k16,%keys[%p,%col]:f16,view<{physical}x{row_halves}xf16>
        view.store %v16,%values[%p,%col]:f16,view<{physical}x{row_halves}xf16>
      }}
    }}
  }}
  func.return
}}
""")
        for arm in (
            ("candidate",)
            if caller_checks
            else ("candidate", "baseline") if regions else ("component",)
        ):
            run_name = name + ("_" + arm if regions else "")
            lines.append(
                f"""command.def @{run_name}.actual() launch(%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%state:buffer,%out:buffer) {{
  %H=index.constant {H}:index
  %QH=index.constant {QH}:index
  %KH=index.constant {KH}:index
  %capacity=index.constant {capacity}:index
  %window=index.constant {window}:index
  %pool=index.constant {pool}:index
  %slots=index.constant {slots}:index
  %scale=scalar.constant {scale!r}:f32
  %stride=index.constant {row_halves*2}:offset
  %ko=index.constant {ko}:offset
  %vo=index.constant {vo}:offset
  %co=index.constant 12:offset
  %mo=index.constant 20:offset
  %qo=index.constant 12:offset
  %so=index.constant {0 if regions else 20}:offset
  %oo=index.constant 28:offset
"""
            )
            if arm == "baseline":
                if H == 512:
                    lines.append(f"""  %C=index.constant 1:index
  %M=index.constant 2048:index
  %map_count=index.constant {(capacity+63)//64}:index
  %cache_bytes=index.constant {2*cachehalves}:index
  %key_origin=index.constant {ko}:index
  %value_origin=index.constant {vo}:index
  %origin=index.constant 0:offset
  %cv=buffer.view %epoch[%co]:buffer -> view<5xi32>
  %mv=buffer.view %map[%mo]:buffer -> view<{(capacity+63)//64}xi32>
  %qv=buffer.view %q[%qo]:buffer -> view<1x{QH}x{H}xf32>
  %ov=buffer.view %out[%oo]:buffer -> view<1x{QH}x{H}xf32>
  %cachev=buffer.view %cache[%origin]:buffer -> view<{2*cachehalves}xi8>
  template.apply<@llm.attention.padded_evaluate>(%C,%H,%QH,%KH,%M,%capacity,%pool,%window,%map_count,%cache_bytes,%key_origin,%value_origin,%cv,%mv,%qv,%cachev,%ov):(index,index,index,index,index,index,index,index,index,index,index,index,view<5xi32>,view<{(capacity+63)//64}xi32>,view<1x{QH}x{H}xf32>,view<{2*cachehalves}xi8>,view<1x{QH}x{H}xf32>)
""")
                else:
                    lines.append("""  %C=index.constant 1:index
  %no=scalar.constant false:i1
  %origin=index.constant 0:offset
  template.apply<@llm.attention.attend_h256>(%C,%QH,%KH,%capacity,%window,%scale,%pool,%stride,%ko,%vo,%mo,%co,%qo,%oo,%epoch,%map,%q,%cache,%out,%no,%no,%origin,%q):(index,index,index,index,index,f32,index,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,i1,i1,offset,buffer)
""")
            elif caller:
                if owners:
                    lines.append(f"""  %C=index.constant {C}:index
  %strict=scalar.constant {'true' if strict else 'false'}:i1
  %gated=scalar.constant {'true' if gated else 'false'}:i1
  %go=index.constant {4*(3+C*width)}:offset
""")
                    if H == 256 and (window == 0 or gated):
                        lines.append(
                            """  template.apply<@llm.attention.attend_h256>(%C,%QH,%KH,%capacity,%window,%scale,%pool,%stride,%ko,%vo,%mo,%co,%qo,%oo,%epoch,%map,%q,%cache,%out,%strict,%gated,%go,%q):(index,index,index,index,index,f32,index,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,i1,i1,offset,buffer)
"""
                        )
                    else:
                        lines.append(f"""  %M=index.constant {model_width}:index
  %map_count=index.constant {(capacity+63)//64}:index
  %cache_bytes=index.constant {2*cachehalves}:index
  %key_origin=index.constant {ko}:index
  %value_origin=index.constant {vo}:index
  %origin=index.constant 0:offset
  %cv=buffer.view %epoch[%co]:buffer -> view<5xi32>
  %mv=buffer.view %map[%mo]:buffer -> view<{(capacity+63)//64}xi32>
  %qv=buffer.view %q[%qo]:buffer -> view<{C}x{QH}x{H}xf32>
  %ov=buffer.view %out[%oo]:buffer -> view<{C}x{QH}x{H}xf32>
  %cachev=buffer.view %cache[%origin]:buffer -> view<{2*cachehalves}xi8>
  template.apply<@llm.attention.padded_evaluate>(%C,%H,%QH,%KH,%M,%capacity,%pool,%window,%map_count,%cache_bytes,%key_origin,%value_origin,%cv,%mv,%qv,%cachev,%ov):(index,index,index,index,index,index,index,index,index,index,index,index,view<5xi32>,view<{(capacity+63)//64}xi32>,view<{C}x{QH}x{H}xf32>,view<{2*cachehalves}xi8>,view<{C}x{QH}x{H}xf32>)
""")
                else:
                    lines.append(
                        """  template.apply<@llm.attention.decode_wide_global_h256>(%QH,%KH,%capacity,%scale,%pool,%stride,%ko,%vo,%mo,%co,%qo,%oo,%epoch,%map,%q,%cache,%out):(index,index,index,f32,index,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)
"""
                    )
            else:
                if regions:
                    lines.append(
                        f"""  %scratch_bytes=index.constant {QH*slots*(H+2)*4}:offset
  %private=buffer.alloca<global> align(256) %scratch_bytes:buffer
"""
                    )
                lines.append(
                    f"""  %parts,%combine=func.call readonly @llm.attention.decode_counts(%capacity,%window,%QH,%slots,%co,%epoch):(index,index,index,index,offset,buffer)->(index,index)
  kernel.launch @llm.platform.attention.decode_wide_h{H}_state[%QH,%KH,%parts](%QH,%KH,%capacity,%window,%pool,%slots,%scale,%stride,%ko,%vo,%co,%mo,%qo,%so,%oo,%epoch,%map,%q,%cache,{"%private" if regions else "%state"},%out):[index,index,index](index,index,index,index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)
  kernel.launch @llm.platform.attention.combine_decode_wide_state[%combine](%H,%QH,%capacity,%window,%slots,%co,%so,%oo,%epoch,{"%private" if regions else "%state"},%out):[index](index,index,index,index,index,offset,offset,offset,buffer,buffer,buffer)
"""
                )
            lines.append(f"""  command.return
}}
func.def @{run_name}.expected(%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%state:buffer,%out:buffer) {{
  %zero=index.constant 0:index
  %one=index.constant 1:index
  %origin=index.constant 0:offset
    """)
            for target, key, size in (
                (("out", "out", owords),)
                if regions
                else (("out", "out", owords), ("state", "parts", scratch))
            ):
                lines.append(f"""  %{target}_bank=global.load @{name}.{key}:buffer
  %{target}_src=buffer.view %{target}_bank[%origin]:buffer -> view<{size}xf32>
  %{target}_dst=buffer.view %{target}[%origin]:buffer -> view<{size}xf32>
  %{target}_end=index.constant {size}:index
  scf.for %{target}_i=[%zero to %{target}_end step %one] {{
    %{target}_v=view.load %{target}_src[%{target}_i]:view<{size}xf32> -> f32
    view.store %{target}_v,%{target}_dst[%{target}_i]:f32,view<{size}xf32>
  }}
    """)
            lines.append(f"""  func.return
}}
check.scenario @{run_name} {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %epoch=check.generate.fill value(-77):tensor<10xi32>
    %map=check.generate.fill value(-99):tensor<{maps}xi32>
    %q=check.generate.fill value(nan):tensor<{qwords}xf32>
    %cache=check.generate.fill value(nan):tensor<{cachehalves}xf16>
    %sowner=check.generate.fill value(nan):tensor<{scratch+2}xf32>
    %state=check.tensor.view %sowner offset(4):tensor<{scratch+2}xf32> -> tensor<{scratch}xf32>
    %sprefix=check.tensor.view %sowner offset(0):tensor<{scratch+2}xf32> -> tensor<1xf32>
    %ssuffix=check.tensor.view %sowner offset({4*(scratch+1)}):tensor<{scratch+2}xf32> -> tensor<1xf32>
    %oowner=check.generate.fill value(-991.0):tensor<{owords+2}xf32>
    %out=check.tensor.view %oowner offset(4):tensor<{owords+2}xf32> -> tensor<{owords}xf32>
    %oprefix=check.tensor.view %oowner offset(0):tensor<{owords+2}xf32> -> tensor<1xf32>
    %osuffix=check.tensor.view %oowner offset({4*(owords+1)}):tensor<{owords+2}xf32> -> tensor<1xf32>
    check.generate<@{name}.init>(%epoch,%map,%q,%cache):(tensor<10xi32>,tensor<{maps}xi32>,tensor<{qwords}xf32>,tensor<{cachehalves}xf16>)->()
    """)
            exact_views = []
            for i, start in enumerate(empties if not regions else []):
                key = f"empty{i}"
                lines.append(
                    f"    %{key}=check.tensor.view %state offset({4*(5+start)}):tensor<{scratch}xf32> -> tensor<{H+2}xf32>\n"
                )
                exact_views.append((key, H + 2))
            visible = min(length, window) if window else length
            used = min((visible + 31) // 32, slots) if valid else 1
            if used < slots and not regions:
                for h in range(QH):
                    key = f"padding{h}"
                    size = (slots - used) * (H + 2)
                    at = 5 + (h * slots + used) * (H + 2)
                    lines.append(
                        f"    %{key}=check.tensor.view %state offset({4*at}):tensor<{scratch}xf32> -> tensor<{size}xf32>\n"
                    )
                    exact_views.append((key, size))
            lines.append(
                f"""    check.compare<@{run_name}.actual,@{run_name}.expected>(%epoch,%map,%q,%cache,%state,%out):(tensor<10xi32>,tensor<{maps}xi32>,tensor<{qwords}xf32>,tensor<{cachehalves}xf16>,tensor<{scratch}xf32>,tensor<{owords}xf32>)->() {{
      check.expect.approximate actual(%out) expected(%out) atol(0.00001) rtol(0.0) nan(same):tensor<{owords}xf32>,tensor<{owords}xf32>
      check.expect.approximate actual(%state) expected(%state) atol(0.002) rtol(0.002) nan(same):tensor<{scratch}xf32>,tensor<{scratch}xf32>
    """
            )
            if regions:
                lines.append(
                    f"      check.expect.bitwise actual(%state) expected(%state):tensor<{scratch}xf32>\n"
                )
            for var, typ in (
                ("epoch", "10xi32"),
                ("map", f"{maps}xi32"),
                ("q", f"{qwords}xf32"),
                ("cache", f"{cachehalves}xf16"),
                ("sprefix", "1xf32"),
                ("ssuffix", "1xf32"),
                ("oprefix", "1xf32"),
                ("osuffix", "1xf32"),
            ):
                lines.append(
                    f"      check.expect.bitwise actual(%{var}) expected(%{var}):tensor<{typ}>\n"
                )
            for key, size in exact_views:
                lines.append(
                    f"      check.expect.bitwise actual(%{key}) expected(%{key}):tensor<{size}xf32>\n"
                )
            if not valid:
                lines.append(
                    f"      check.expect.bitwise actual(%state) expected(%state):tensor<{scratch}xf32>\n"
                    f"      check.expect.bitwise actual(%out) expected(%out):tensor<{owords}xf32>\n"
                )
            lines.append("    }\n  }\n  check.return\n}\n")
            if regions and not caller_checks:
                lines.append(f"check.benchmark<@{run_name}> @bench_{run_name}\n")
                if arm == "baseline":
                    lines.append(
                        f"check.benchmark<@{run_name}> @bench_{run_name}_control\n"
                    )
    if owners and H == 512 and qh == 16 and kh == 2:
        lines.append("""
func.decl pure @llm.attention.wide_domain(%H:index,%heads:index,%kh:index,%stride:offset,%ko:offset,%vo:offset,%co:offset,%mo:offset,%qo:offset,%oo:offset)->(i1)
func.def @wide_domain_negative(%out:buffer) {
 %zero=index.constant 0:offset
 %H=index.constant 512:index
 %heads=index.constant 128:index
 %kh=index.constant 128:index
 %stride=index.constant 131072:offset
 %bad=func.call pure @llm.attention.wide_domain(%H,%heads,%kh,%stride,%zero,%zero,%zero,%zero,%zero,%zero):(index,index,index,offset,offset,offset,offset,offset,offset,offset)->(i1)
 %kh2=index.constant 2:index
 %odd=index.constant 4097:offset
 %bad_stride=func.call pure @llm.attention.wide_domain(%H,%heads,%kh2,%odd,%zero,%zero,%zero,%zero,%zero,%zero):(index,index,index,offset,offset,offset,offset,offset,offset,offset)->(i1)
 %a=scalar.extui %bad:i1 to i32
 %b=scalar.extui %bad_stride:i1 to i32
 %v=buffer.view %out[%zero]:buffer -> view<2xi32>
 view.store %a,%v[0]:i32,view<2xi32>
 view.store %b,%v[1]:i32,view<2xi32>
 func.return
}
func.def @wide_domain_expected(%out:buffer) {
 %zero=index.constant 0:offset
 %v=buffer.view %out[%zero]:buffer -> view<2xi32>
 %n=scalar.constant 0:i32
 view.store %n,%v[0]:i32,view<2xi32>
 view.store %n,%v[1]:i32,view<2xi32>
 func.return
}
check.scenario @wide_domain_rejects_unsupported {
 check.trial[1](%trial:index,%entropy:check.entropy) {
  %out=check.generate.fill value(-1):tensor<2xi32>
  check.compare<@wide_domain_negative,@wide_domain_expected>(%out):(tensor<2xi32>)->() {
   check.expect.bitwise actual(%out) expected(%out):tensor<2xi32>
  }
 }
 check.return
}
""")
    Path(destination).write_text("".join(lines))


if __name__ == "__main__":
    main()
