#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent logical inputs for actual Qwen singleton span components.

Prepared F32 factors are multiplied once after the existing F64 softmax oracle.
All cache address packing is fixture-owned; no production address/math helper is
used to manufacture expected state. Bulk row copies use existing Loom buffer.copy.
"""

import importlib.util
from pathlib import Path
import struct
import sys


def generate(helper, destination, heads, mode, scope="component", kv_heads=2):
    if scope == "comparison":
        baseline = generate(helper, None, heads, mode, "baseline", kv_heads)
        candidate = generate(helper, None, heads, mode, "candidate", kv_heads)
        # One shared configuration/declaration prelude, two matched scenarios.
        candidate = candidate[candidate.index("global.rodata.def @") :]
        control = f"\ncheck.benchmark<@qwen_prepared_q{heads}_{mode}_baseline> @bench_qwen_prepared_q{heads}_{mode}_baseline_control\n"
        Path(destination).write_text(baseline + control + candidate)
        return
    spec = importlib.util.spec_from_file_location("independent_wide_oracle", helper)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    assert scope in ("component", "evaluator", "baseline", "candidate", "native")
    complete = scope != "component"
    performance = scope in ("baseline", "candidate")
    guard = 64 if performance else 1
    QH, KH, H, C = int(heads), int(kv_heads), 256, 1
    assert 1 <= QH <= 32 and 1 <= KH <= 4 and QH % KH == 0
    assert mode in (
        "paged",
        "adversarial",
        "dense",
        "long",
        "short_hot",
        "short_single",
        "short_streaming",
    )
    capacity = (
        4096
        if mode in ("long", "adversarial", "short_hot", "short_single")
        else (65 if mode == "dense" else 128)
    )
    pool = 0 if mode == "dense" else (192 if mode == "paged" else capacity)
    physical, slots, width, stride = (
        pool or capacity,
        64 if capacity == 4096 else 4,
        QH * H,
        KH * H * 2,
    )
    layer = 0 if performance else 4 * physical * stride  # Component ordinal2.
    # All supported C1 packets: no gapped compact activation is possible.
    if mode in ("long", "adversarial"):
        cases = [(mode, 2048, 0, 1, 7, 1, 1)]
    elif mode == "dense":
        cases = [("dense", 64, 0, 1, 7, 1, 1)]
    else:
        cases = [
            ("boundary_" + str(v), v - 1, 0, 1, 7, 1, 1)
            for v in (1, 15, 16, 17, 31, 32, 33, 63, 64, 65)
        ]
        cases += [
            ("reverse_r3", 64, 0, 1, 3, 1, 1),
            ("tail", 127, 0, 1, 7, 1, 1),
            ("empty", 0, 0, 0, 7, 0, 0),
            ("empty_span", 0, 0, 0, 7, 0, 1),
        ]
        if not complete:
            cases += [
                ("two_spans", 60, 0, 1, 3, 1, 2),
                ("two_tokens", 63, 0, 1, 7, 2, 1),
                ("negative_begin", 64, -1, 1, 7, 1, 1),
                ("outside_begin", 64, 1, 1, 7, 1, 1),
                ("negative_base", -1, 0, 1, 7, 1, 1),
                ("outside_base", 128, 0, 1, 7, 1, 1),
                ("outside_resident", 64, 0, 1, 64, 1, 1),
                ("outside_extent", 64, 0, 2, 7, 1, 1),
                ("short_verify", 63, 1, 3, 3, 2, 1),
            ]
    if scope == "native":
        assert (QH, KH) == (24, 2) and mode == "paged"
        cases = [("boundary_1", 0, 0, 1, 7, 1, 1)]
    if performance:
        assert (QH, KH) == (8, 2) and mode in (
            "long",
            "short_hot",
            "short_single",
            "short_streaming",
        )
        cases = [
            (
                "region",
                2048 if mode == "long" else (31 if mode == "short_single" else 32),
                0,
                1,
                0,
                1,
                1,
            )
        ]
    lines = [f"""// Generated Qwen span/gate component checks; not a full caller.
config.def @loomify.model.query_heads = {QH} : index
config.def @loomify.model.kv_heads = {KH} : index
config.def @qwen.model.kv_plane_token_bytes = {stride} : index
config.def @loomify.model.query_size = {width} : index
config.def @loomify.model.attention_scale = 0.0625 : f32
config.def @loomify.attention.cache_capacity = {capacity} : index
config.def @loomify.attention.pool_capacity = {pool} : index
kernel.decl @llm.platform.attention.qwen_per_head_split(%slots:index,%tokens:index) launch(%slots:index,%tokens:index,%layer:offset,%epoch:buffer,%rows:buffer,%query:buffer,%cache:buffer,%state:buffer)
kernel.decl @llm.platform.attention.qwen_per_head_combine(%slots:index,%tokens:index) launch(%slots:index,%tokens:index,%epoch:buffer,%state:buffer,%factor:buffer,%out:buffer)
kernel.decl @qwen38_attention_clear_attended(%C:index) launch(%C:index,%output:buffer)
"""]

    if complete:
        lines.append(f"""config.def @loomify.model.head_size = 256 : index
config.def @loomify.model.kv_size = {KH*H} : index
template.decl @llm.attention.decode_qwen(%C:index,%spans:index,%layer:offset,%epoch:buffer,%rows:buffer,%query:buffer,%factor:buffer,%cache:buffer,%out:buffer)
kernel.decl @qwen38_attention_spans_f16_wmma(%C:index,%spans:index) launch(%epoch:buffer,%rows:buffer,%layer:offset,%query:buffer,%factor:buffer,%cache:buffer,%out:buffer)
""")

    def raw_bank(name, data):
        lines.append(f'global.rodata.def @{name} = bytes("{data.hex()}")\n')

    def floats(values):
        return b"".join(struct.pack("<f", x) for x in values)

    for tag, base, begin, extent, resident, count, spans in cases:
        short_verify = tag == "short_verify"
        C = 4 if short_verify else 1
        name = f"qwen_{'evaluator' if complete else 'wide'}_q{QH}_{mode}_{tag}"
        if performance:
            name = f"qwen_prepared_q{QH}_{mode}_{scope}"
        valid = tag.startswith("boundary_") or tag in (
            "region",
            "adversarial",
            "long",
            "dense",
            "one",
            "p1_end",
            "gapped",
            "reverse_r3",
            "tail",
        )
        valid |= short_verify
        length = base + count if valid else 0
        qscale = ref.f32(3.1415927) if tag == "boundary_32" else 1.0
        if tag == "adversarial":
            qscale = 16384.0
        if performance:
            qscale = 0.0
        if performance:
            # Q=0 and temporally constant, nonuniform dyadic V: mean(V)=V.
            # This is an analytic prepared workload, not the numerical gate.
            ideal = [
                2.0 ** (-6 + (h // (QH // KH) + d) % 4)
                for h in range(QH)
                for d in range(H)
            ]
            parts, empties = [], []
        else:
            ideal, parts, empties = ref.anchors(
                length,
                KH,
                QH // KH,
                slots,
                slots,
                H,
                score_scale=0.0625,
                query_scale=qscale,
            )
        if not valid:
            parts = [float("nan")] * (QH * slots * (H + 2))
        output = [0.0] * (C * width)
        query = [float("nan")] * (C * width) if valid else [float("nan")]
        factors = query.copy()
        if valid:
            for h in range(QH):
                for d in range(H):
                    i = h * H + d
                    factor = (
                        0.0
                        if d % 17 == 0
                        else (
                            1.0
                            if d % 19 == 0
                            else ref.f32((h % 7 + 1) / 8 + (d % 5) / 64)
                        )
                    )
                    for row in range(begin, begin + count):
                        at = row * width + i
                        row_scale = 1.0 + (row - begin) / 16
                        query[at] = ref.f32(ref.query(h, d) * qscale * row_scale)
                        factors[at] = factor / row_scale
                        output[at] = ref.f32(ideal[i] * factor)
        header_only = tag in ("empty", "empty_span", "outside_extent")
        words = (
            [extent, spans, 0]
            if header_only
            else [extent, spans, 0, count, base, begin, resident, -1]
        )
        if tag == "two_spans":
            words += [3, 0, 5, 7, -1]
        if short_verify:
            for relative in range(count):
                words += [1, 1, 0, 1, base + relative, 0, resident, -1]
        packet = struct.pack("<" + "i" * len(words), *words)
        raw_bank(name + ".epoch", packet)
        raw_bank(name + ".query", floats(query))
        raw_bank(name + ".factor", floats(factors))
        raw_bank(name + ".output", floats(output))
        if not performance:
            raw_bank(
                name + ".parts",
                floats([-3.0e38 if x == ref.NEGATIVE else x for x in parts]),
            )
        pages = (capacity + 63) // 64
        if valid:
            row_bytes = 2048 + 64 * pages * 4
            rows = bytearray(b"\xa5" * row_bytes)
            record = (
                (256, 4489472, 256, 60)
                if resident == 3
                else (8978688, 13467904, 1048832, 0)
            )
            if performance:
                record = (0, 0, 256, 0)
            struct.pack_into("<4q", rows, resident * 32, *record)
            mapping = (
                list(reversed(range(physical // 64)))
                if resident == 3
                else list(range(physical // 64))
            )
            if pool:
                for p, page in enumerate(mapping[:pages]):
                    struct.pack_into(
                        "<i", rows, 2048 + resident * 4 * pages + p * 4, page
                    )
            ko, vo = record[2] + layer, record[2] + layer + physical * stride
            cache_halves = (vo + physical * stride + 64) // 2
            keys, values = bytearray(), bytearray()
            for t in range(length):
                for h in range(KH):
                    for d in range(H):
                        keys.extend(struct.pack("<e", ref.key(t, h, d)))
                        values.extend(
                            struct.pack(
                                "<e",
                                (
                                    2.0 ** (-6 + (h + d) % 4)
                                    if performance
                                    else ref.common_value(t, h) + (d % 7) / 32
                                ),
                            )
                        )
            raw_bank(name + ".keys", keys)
            raw_bank(name + ".values", values)
            assert len(keys) == len(values) == length * stride
        else:
            rows, cache_halves, ko, vo = bytearray(b"\xa5" * 8), 1, 0, 0
        raw_bank(name + ".rows", rows)
        state_words = 1 if performance else C * QH * slots * (H + 2)
        lines.append(
            f"""func.def @{name}.init(%epoch:buffer,%rows:buffer,%query:buffer,%factor:buffer,%cache:buffer) {{
  %origin=index.constant 0:offset
"""
        )
        for dest, data in [
            ("epoch", packet),
            ("rows", rows),
            ("query", floats(query)),
            ("factor", floats(factors)),
        ]:
            lines.append(f"""  %{dest}_source=global.load @{name}.{dest}:buffer
  %{dest}_bytes=index.constant {len(data)}:offset
  buffer.copy %{dest}_source[%origin],%{dest}[%origin],%{dest}_bytes
""")
        if valid:
            lines.append(f"""  %keys=global.load @{name}.keys:buffer
  %values=global.load @{name}.values:buffer
  %zero=index.constant 0:index
  %one=index.constant 1:index
  %length=index.constant {length}:index
  %stride=index.constant {stride}:offset
  %ko=index.constant {ko}:offset
  %vo=index.constant {vo}:offset
  %page=index.constant 64:index
  %last=index.constant {physical//64-1}:index
  scf.for %t=[%zero to %length step %one] {{
""")
            if pool and resident == 3:
                lines.append("""    %p=index.div %t,%page:index
    %within=index.rem %t,%page:index
    %reverse=index.sub %last,%p:index
    %block=index.mul %reverse,%page:index
    %physical=index.add %block,%within:index
""")
            else:
                lines.append("    %physical=index.add %t,%zero:index\n")
            lines.append("""    %source_at=index.scale %t,%stride:index,offset -> offset
    %relative=index.scale %physical,%stride:index,offset -> offset
    %key_at=index.add %ko,%relative:offset
    %value_at=index.add %vo,%relative:offset
    buffer.copy %keys[%source_at],%cache[%key_at],%stride
    buffer.copy %values[%source_at],%cache[%value_at],%stride
  }
""")
        lines.append(f"""  func.return
}}
command.def @{name}.actual() launch(%epoch:buffer,%rows:buffer,%query:buffer,%factor:buffer,%cache:buffer,%state:buffer,%out:buffer) {{
  %C=index.constant {C}:index
  %capacity=index.constant {capacity}:index
  %heads=index.constant {QH}:index
  %slots=index.constant {slots}:index
  %layer=index.constant {layer}:offset
""")
        if short_verify:
            lines.append(f"""  %state_count=index.constant {state_words}:index
  %out_count=index.constant {len(output)}:index
  %state_extent=index.constant {state_words * 4}:offset
  %out_extent=index.constant {len(output) * 4}:offset
  %expected_state=buffer.alloca<global> align(256) %state_extent:buffer
  %expected_out=buffer.alloca<global> align(256) %out_extent:buffer
  %copy=scalar.constant false:i1
  %compare=scalar.constant true:i1
  kernel.launch @{name}.bits[%state_count](%state_count,%copy,%state,%expected_state):[index](index,i1,buffer,buffer)
""")
        if scope in ("baseline", "component"):
            lines.append(
                """  kernel.launch @qwen38_attention_clear_attended[%C](%C,%out):[index](index,buffer)
"""
            )
        if scope == "baseline":
            lines.append("""  %spans=index.constant 1:index
  kernel.launch @qwen38_attention_spans_f16_wmma[%C,%spans](%epoch,%rows,%layer,%query,%factor,%cache,%out):[index,index](buffer,buffer,offset,buffer,buffer,buffer,buffer)
""")
        elif complete:
            lines.append("""  %spans=index.constant 1:index
  template.apply<@llm.attention.decode_qwen>(%C,%spans,%layer,%epoch,%rows,%query,%factor,%cache,%out):(index,index,offset,buffer,buffer,buffer,buffer,buffer,buffer)
""")
        else:
            lines.append(
                """  kernel.launch @llm.platform.attention.qwen_per_head_split[%slots,%C](%slots,%C,%layer,%epoch,%rows,%query,%cache,%state):[index,index](index,index,offset,buffer,buffer,buffer,buffer,buffer)
  kernel.launch @llm.platform.attention.qwen_per_head_combine[%slots,%C](%slots,%C,%epoch,%state,%factor,%out):[index,index](index,index,buffer,buffer,buffer,buffer)
"""
            )
        if short_verify:
            lines.append(
                f"""  command.launch @{name}.reference(%epoch,%rows,%query,%factor,%cache,%expected_state,%expected_out):(buffer,buffer,buffer,buffer,buffer,buffer,buffer)
  kernel.launch @{name}.bits[%state_count](%state_count,%compare,%expected_state,%state):[index](index,i1,buffer,buffer)
  kernel.launch @{name}.bits[%out_count](%out_count,%compare,%expected_out,%out):[index](index,i1,buffer,buffer)
"""
            )
        lines.append("  command.return\n}\n")
        if short_verify:
            # Run each active row independently with the trusted singleton
            # command, preserving its causal position while rebasing its
            # packed input and output row to zero.
            state_row = state_words // C
            lines.append(
                f"""command.def @{name}.reference() launch(%epoch:buffer,%rows:buffer,%query:buffer,%factor:buffer,%cache:buffer,%state:buffer,%out:buffer) {{
  %one=index.constant 1:index
  %C=index.constant {C}:index
  %slots=index.constant {slots}:index
  %layer=index.constant {layer}:offset
  kernel.launch @qwen38_attention_clear_attended[%C](%C,%out):[index](index,buffer)
"""
            )
            for relative in range(count):
                row = begin + relative
                lines.append(
                    f"""  %meta_at{row}=index.constant {(1 + relative) * 32}:offset
  %row_at{row}=index.constant {row * width * 4}:offset
  %state_at{row}=index.constant {row * state_row * 4}:offset
  %meta{row}=buffer.view %epoch[%meta_at{row}]:buffer -> view<8xi32>
  %q{row}=buffer.view %query[%row_at{row}]:buffer -> view<{width}xf32>
  %factor{row}=buffer.view %factor[%row_at{row}]:buffer -> view<{width}xf32>
  %out{row}=buffer.view %out[%row_at{row}]:buffer -> view<{width}xf32>
  %state{row}=buffer.view %state[%state_at{row}]:buffer -> view<{state_row}xf32>
  kernel.launch @llm.platform.attention.qwen_per_head_split[%slots,%one](%slots,%one,%layer,%meta{row},%rows,%q{row},%cache,%state{row}):[index,index](index,index,offset,view<8xi32>,buffer,view<{width}xf32>,buffer,view<{state_row}xf32>)
  kernel.launch @llm.platform.attention.qwen_per_head_combine[%slots,%one](%slots,%one,%meta{row},%state{row},%factor{row},%out{row}):[index,index](index,index,view<8xi32>,view<{state_row}xf32>,view<{width}xf32>,view<{width}xf32>)
"""
                )
            lines.append(f"""  command.return
}}
kernel.def @{name}.bits(%words:index) {{
  %threads=index.constant 64:index
  %padding=index.constant 63:index
  %rounded=index.add %words,%padding:index
  %groups=index.div %rounded,%threads:index
  %one=index.constant 1:index
  kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one):index
}} launch(%words:index,%compare:i1,%source:buffer,%target:buffer) {{
  %block=kernel.workgroup.id<x>:index
  %thread=kernel.workitem.id<x>:index
  %threads=index.constant 64:index
  %index=index.madd %block,%threads,%thread:index
  %live=index.cmp ult,%index,%words:index
  scf.if %live {{
    %i=index.assume %index [ge(%index,0),lt(%index,%words)]:index
    %origin=index.constant 0:offset
    %expected=buffer.view %source[%origin]:buffer -> view<[%words]xi32>
    %actual=buffer.view %target[%origin]:buffer -> view<[%words]xi32>
    %bits=view.load %expected[%i]:view<[%words]xi32> -> i32
    %result=scf.if %compare -> (i32) {{
      %observed=view.load %actual[%i]:view<[%words]xi32> -> i32
      %difference=scalar.xori %observed,%bits:i32
      scf.yield %difference:i32
    }} else {{
      scf.yield %bits:i32
    }}
    view.store %result,%actual[%i]:i32,view<[%words]xi32>
  }}
  kernel.return
}}
func.def @{name}.expected(%epoch:buffer,%rows:buffer,%query:buffer,%factor:buffer,%cache:buffer,%state:buffer,%out:buffer) {{
  %origin=index.constant 0:offset
  %zero=scalar.constant 0:i32
  %state_extent=index.constant {state_words * 4}:offset
  %out_extent=index.constant {len(output) * 4}:offset
  buffer.fill %zero,%state[%origin],%state_extent:i32
  buffer.fill %zero,%out[%origin],%out_extent:i32
  func.return
}}
""")
        else:
            lines.append(
                f"""func.def @{name}.expected(%epoch:buffer,%rows:buffer,%query:buffer,%factor:buffer,%cache:buffer,%state:buffer,%out:buffer) {{
  %origin=index.constant 0:offset
  %out_source=global.load @{name}.output:buffer
  %out_bytes=index.constant {len(output)*4}:offset
  buffer.copy %out_source[%origin],%out[%origin],%out_bytes
"""
            )
            if valid and not complete:
                lines.append(f"""  %state_source=global.load @{name}.parts:buffer
  %state_bytes=index.constant {len(parts)*4}:offset
  buffer.copy %state_source[%origin],%state[%origin],%state_bytes
""")
            lines.append("  func.return\n}\n")
        lines.append(f"""check.scenario @{name} {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %epoch=check.generate.fill value(-77):tensor<{len(packet)//4}xi32>
    %rows=check.generate.fill value(-77):tensor<{len(rows)//8}xi64>
    %query=check.generate.fill value(nan):tensor<{len(query)}xf32>
    %factor=check.generate.fill value(nan):tensor<{len(factors)}xf32>
    %cache=check.generate.fill value(nan):tensor<{cache_halves}xf16>
    %state_owner=check.generate.fill value(nan):tensor<{state_words+2*guard}xf32>
    %state=check.tensor.view %state_owner offset({guard*4}):tensor<{state_words+2*guard}xf32> -> tensor<{state_words}xf32>
    %state_prefix=check.tensor.view %state_owner offset(0):tensor<{state_words+2*guard}xf32> -> tensor<{guard}xf32>
    %state_suffix=check.tensor.view %state_owner offset({4*(state_words+guard)}):tensor<{state_words+2*guard}xf32> -> tensor<{guard}xf32>
    %out_owner=check.generate.fill value(-991.0):tensor<{len(output)+2*guard}xf32>
    %out=check.tensor.view %out_owner offset({guard*4}):tensor<{len(output)+2*guard}xf32> -> tensor<{len(output)}xf32>
    %out_prefix=check.tensor.view %out_owner offset(0):tensor<{len(output)+2*guard}xf32> -> tensor<{guard}xf32>
    %out_suffix=check.tensor.view %out_owner offset({4*(len(output)+guard)}):tensor<{len(output)+2*guard}xf32> -> tensor<{guard}xf32>
    check.generate<@{name}.init>(%epoch,%rows,%query,%factor,%cache):(tensor<{len(packet)//4}xi32>,tensor<{len(rows)//8}xi64>,tensor<{len(query)}xf32>,tensor<{len(factors)}xf32>,tensor<{cache_halves}xf16>)->()
""")
        exact = []
        if valid and not complete and not short_verify:
            used = min((length + 31) // 32, slots)
            for h in range(QH):
                if used < slots:
                    size = (slots - used) * (H + 2)
                    exact.append(
                        (f"padding{h}", "state", (h * slots + used) * (H + 2), size)
                    )
            for i, at in enumerate(empties):
                exact.append((f"empty{i}", "state", at, H + 2))
            if begin:
                exact.append(("holes", "out", 0, begin * width))
            if begin + 1 < C:
                exact.append(
                    ("tail", "out", (begin + 1) * width, (C - begin - 1) * width)
                )
        for var, owner, at, size in exact:
            total = state_words if owner == "state" else len(output)
            lines.append(
                f"    %{var}=check.tensor.view %{owner} offset({at*4}):tensor<{total}xf32> -> tensor<{size}xf32>\n"
            )
        types = f"tensor<{len(packet)//4}xi32>,tensor<{len(rows)//8}xi64>,tensor<{len(query)}xf32>,tensor<{len(factors)}xf32>,tensor<{cache_halves}xf16>,tensor<{state_words}xf32>,tensor<{len(output)}xf32>"
        atol, rtol = (
            (0.002, 0.002) if scope in ("baseline", "native") else (0.00001, 0.0)
        )
        lines.append(
            f"""    check.compare<@{name}.actual,@{name}.expected>(%epoch,%rows,%query,%factor,%cache,%state,%out):({types})->() {{
      check.expect.approximate actual(%out) expected(%out) atol({atol:.5f}) rtol({rtol}) nan(same):tensor<{len(output)}xf32>,tensor<{len(output)}xf32>
      check.expect.approximate actual(%state) expected(%state) atol(0.002) rtol(0.002) nan(same):tensor<{state_words}xf32>,tensor<{state_words}xf32>
"""
        )
        for var, kind in [
            ("epoch", f"{len(packet)//4}xi32"),
            ("rows", f"{len(rows)//8}xi64"),
            ("query", f"{len(query)}xf32"),
            ("factor", f"{len(factors)}xf32"),
            ("cache", f"{cache_halves}xf16"),
            ("state_prefix", f"{guard}xf32"),
            ("state_suffix", f"{guard}xf32"),
            ("out_prefix", f"{guard}xf32"),
            ("out_suffix", f"{guard}xf32"),
        ]:
            lines.append(
                f"      check.expect.bitwise actual(%{var}) expected(%{var}):tensor<{kind}>\n"
            )
        for var, owner, at, size in exact:
            lines.append(
                f"      check.expect.bitwise actual(%{var}) expected(%{var}):tensor<{size}xf32>\n"
            )
        if short_verify or (not valid and not complete):
            lines.append(
                f"      check.expect.bitwise actual(%out) expected(%out):tensor<{len(output)}xf32>\n      check.expect.bitwise actual(%state) expected(%state):tensor<{state_words}xf32>\n"
            )
        lines.append("    }\n  }\n  check.return\n}\n")
        if performance or tag == "long" or (complete and QH == 16):
            lines.append(f"check.benchmark<@{name}> @bench_{name}\n")
    result = "".join(lines)
    if destination is None:
        return result
    Path(destination).write_text(result)


def native_fixtures(source, destination):
    """Keep the existing native finite oracle/budgets; exercise static fallback.

    Split count3 into adjacent spans on distinct read-only resident records. Causal
    positions and all prepared Q/G/V bytes are unchanged; the scalar oracle is
    still the original per-token computation, not a production address helper.
    """
    text = Path(source).read_text()
    before = "  kernel.launch @qwen38_attention_spans_f16_wmma[%capacity, %spans](%epoch, %rows, %layer, %query, %gate, %arena, %output) : [index, index](buffer, buffer, offset, buffer, buffer, buffer, buffer)"
    assert text.count(before) == 4
    text = text.replace(
        before,
        "  template.apply<@llm.attention.decode_qwen>(%capacity, %spans, %layer, %epoch, %rows, %query, %gate, %arena, %output) : (index, index, offset, buffer, buffer, buffer, buffer, buffer, buffer)",
    )
    before = "  view.store %one32, %e[%one] : i32, view<1048xi32>"
    assert text.count(before) == 1
    text = text.replace(
        before,
        """  %split = index.cmp eq, %count, %three : index
  %two32 = scalar.constant 2 : i32
  %span_count32 = scf.select %split, %two32, %one32 : i32
  view.store %span_count32, %e[%one] : i32, view<1048xi32>""",
    )
    before = "  view.store %count32, %e[%three] : i32, view<1048xi32>"
    assert text.count(before) == 1
    text = text.replace(
        before,
        """  %first_count32 = scf.select %split, %two32, %count32 : i32
  view.store %first_count32, %e[%three] : i32, view<1048xi32>
  scf.if %split {
    %descriptor_index = index.constant 8 : index
    %nine = index.constant 9 : index
    %ten = index.constant 10 : index
    %eleven = index.constant 11 : index
    %twelve = index.constant 12 : index
    %second_base = index.add %position, %two : index
    %second_base32 = index.cast %second_base : index to i32
    view.store %one32, %e[%descriptor_index] : i32, view<1048xi32>
    view.store %second_base32, %e[%nine] : i32, view<1048xi32>
    view.store %two32, %e[%ten] : i32, view<1048xi32>
    view.store %one32, %e[%eleven] : i32, view<1048xi32>
    view.store %minus_one32, %e[%twelve] : i32, view<1048xi32>
  }""",
    )
    # The original resident0 cache pages are read-only here. A distinct row1
    # record shares those pages without changing the independent token oracle.
    before = "  view.store %minus_one32, %e[%seven] : i32, view<1048xi32>"
    assert text.count(before) == 1
    text = text.replace(
        before,
        before + """
  scf.if %split {
    %row1_at = index.constant 32 : offset
    %row1 = buffer.view %rows[%row1_at] : buffer -> view<4xi64>
    %shared_kv = scalar.constant 64 : i64
    view.store %shared_kv, %row1[%two] : i64, view<4xi64>
    %row1_map = index.constant 2056 : offset
    // Original map initialization follows this point; publish its known [1,0].
    %map1 = buffer.view %rows[%row1_map] : buffer -> view<2xi32>
    view.store %one32, %map1[%zero] : i32, view<2xi32>
    view.store %zero32, %map1[%one] : i32, view<2xi32>
  }""",
    )
    # Complete evaluator owns inactive-row zeroing; retain the original active
    # finite oracle and its budget, independently zeroing only the tail rows.
    before = "  %out = buffer.view %output[%origin] : buffer -> view<4x2048xf32>"
    assert text.count(before) == 1
    text = text.replace(
        before,
        before + """
  %clear_rows = index.constant 4 : index
  %clear_cols = index.constant 2048 : index
  %clear_one = index.constant 1 : index
  %clear_zero = index.constant 0 : index
  %clear_value = scalar.constant 0.0 : f32
  scf.for %clear_r = [%count to %clear_rows step %clear_one] {
    scf.for %clear_c = [%clear_zero to %clear_cols step %clear_one] {
      view.store %clear_value, %out[%clear_r, %clear_c] : f32, view<4x2048xf32>
    }
  }""",
    )
    # Preserve the newly maintained exact negative PV witness as well. Its
    # first three rows remain exact; complete operation publication zeros row3.
    before = "  %out = buffer.view %output[%origin] : buffer -> view<4x[%width]xf32>"
    assert text.count(before) == 1
    text = text.replace(
        before,
        before + """
  %inactive_zero = scalar.constant 0.0 : f32
  scf.for %column = [%zero to %width step %one] {
    view.store %inactive_zero, %out[%three, %column] : f32, view<4x[%width]xf32>
  }""",
    )
    decl = "template.decl @llm.attention.decode_qwen(%C:index,%spans:index,%layer:offset,%epoch:buffer,%rows:buffer,%query:buffer,%factor:buffer,%cache:buffer,%out:buffer)\n"
    text += "\ncheck.benchmark<@wmma_n3_p63_q1> @bench_qwen_evaluator_native_c4\n"
    Path(destination).write_text(decl + text)


if __name__ == "__main__":
    if sys.argv[1] == "native":
        native_fixtures(*sys.argv[2:])
    else:
        generate(*sys.argv[1:])
