#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Actual attention-command checks with independently assigned sparse weights.

Configuration comes from the existing admitted model descriptor fixtures. All
query/key coefficients are zero; V/O unit coefficients make the full command's
cache, gating, projection, normalization and residual outputs tractable without
checkpoint bytes or a reference model. Direct nonuniform-score tests separately
cover WMMA numerical policy.
"""

import json
import math
from pathlib import Path
import re
import struct
import sys

F = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
HALF = lambda x: struct.unpack("<e", struct.pack("<e", x))[0]


def canonical_q8(values):
    """Logical 32-value blocks: canonical F32 scale/round, stored half scale."""
    result = []
    for start in range(0, len(values), 32):
        block = values[start : start + 32]
        scale = F(max(map(abs, block)) / 127)
        inverse = F(1.0 / scale) if scale else 0.0
        stored = HALF(scale)
        for x in block:
            product = F(x * inverse)
            q = int(math.copysign(math.floor(abs(product) + 0.5), product))
            assert -127 <= q <= 127
            result.append(F(stored * q))
    return result


def emit(helper, configuration, family, output):
    sys.path.insert(0, str(Path(helper).parent))
    import preparation_subjects_fixtures as prep

    source = Path(configuration).read_text()
    config_prefix = "loomify"

    def fact(key):
        return int(
            re.search(
                r"config.def @" + re.escape(config_prefix + "." + key) + r" = (\d+) :",
                source,
            )[1]
        )

    E, Q, KV = (
        fact("model." + key) for key in ("hidden_size", "query_size", "kv_size")
    )
    layers = fact("model.layer_count")
    qh, kh, H, C, capacity, base = Q // 256, KV // 256, 256, 17, 640, 575
    # The direct Spark attention command exposes its typed matrix product;
    # unlike Gemma's residual command, its output owner must cover P(C).
    P = ((C + 63) // 64) * 64 if family == "spark2_5" else C
    cache_base = fact("attention.cache_base")
    cache_bytes = cache_base + 2 * layers * capacity * KV * 2 + 64
    bank = 67108864
    mapping = [(p * 3 + 1) % 10 for p in range(10)]
    text = ["// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n"]
    text.append("""kernel.def @attention_fixture.fill(%n:index) {
 %one=index.constant 1:index
 %groups=index.constant 64:index
 %threads=index.constant 256:index
 kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one):index
} launch(%n0:index,%value:i32,%destination:buffer) {
 %n=index.assume %n0 [range(%n0,1,16777216)]:index
 %group=kernel.workgroup.id<x>:index
 %lane=kernel.workitem.id<x>:index
 %width=index.constant 256:index
 %step=index.constant 16384:index
 %base=index.mul %group,%width:index
 %first=index.add %base,%lane:index
 %o=index.constant 0:offset
 %dst=buffer.view %destination[%o]:buffer -> view<[%n]xi32>
 scf.for %i=[%first to %n step %step] {
  view.store %value,%dst[%i]:i32,view<[%n]xi32>
 }
 kernel.return
}
kernel.def @attention_fixture.sparse(%n:index) {
 %one=index.constant 1:index
 %threads=index.constant 256:index
 %tail=index.constant 255:index
 %round=index.add %n,%tail:index
 %groups=index.div %round,%threads:index
 kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one):index
} launch(%n0:index,%width0:index,%head_count:index,%value_prefix:index,%output_matrix:i1,%encoded_q8:i1,%destination:buffer) {
 %n=index.assume %n0 [range(%n0,1,32768)]:index
 %width=index.assume %width0 [range(%width0,1,32768)]:index
 %group=kernel.workgroup.id<x>:index
 %lane=kernel.workitem.id<x>:index
 %threads=index.constant 256:index
 %g=index.mul %group,%threads:index
 %r=index.add %g,%lane:index
 %inside=index.cmp ult,%r,%n:index
 scf.if %inside {
  %row=index.assume %r [range(%r,0,32767),lt(%r,%n)]:index
  %zero=index.constant 0:index
  %two=index.constant 2:index
  %three=index.constant 3:index
  %sixteen=index.constant 16:index
  %H=index.constant 256:index
  %column,%coefficient=scf.if %output_matrix -> (index,f32) {
   %head=index.rem %row,%head_count:index
   %dim=index.rem %row,%sixteen:index
   %headbase=index.mul %head,%H:index
   %col=index.add %headbase,%dim:index
   %parity=index.rem %row,%two:index
   %odd=index.cmp ne,%parity,%zero:index
   %a=scalar.constant -0.5:f32
   %b=scalar.constant 1.0:f32
   %v=scf.select %odd,%a,%b:f32
   scf.yield %col,%v:index,f32
  } else {
   %is_value=index.cmp uge,%row,%value_prefix:index
   %local0=index.sub %row,%value_prefix:index
   %nonnegative=scf.select %is_value,%local0,%zero:index
   %local=index.assume %nonnegative [range(%nonnegative,0,32767)]:index
   %head=index.div %local,%H:index
   %dim=index.rem %local,%H:index
   %p=index.rem %dim,%three:index
   %h=index.rem %head,%two:index
   %p32=index.cast %p:index to i32
   %h32=index.cast %h:index to i32
   %pf=scalar.uitofp %p32:i32 to f32
   %hf=scalar.uitofp %h32:i32 to f32
   %eighth=scalar.constant 0.125:f32
   %sixteenth=scalar.constant 0.0625:f32
   %one=scalar.constant 1.0:f32
   %z=scalar.constant 0.0:f32
   %a=scalar.mulf %pf,%eighth:f32
   %b=scalar.mulf %hf,%sixteenth:f32
   %ab=scalar.addf %a,%b:f32
   %v0=scalar.addf %one,%ab:f32
   %v=scf.select %is_value,%v0,%z:f32
   scf.yield %zero,%v:index,f32
  }
  %col=index.assume %column [range(%column,0,32767),lt(%column,%width)]:index
  scf.if %encoded_q8 {
   %block_width=index.constant 32:index
   %packet=index.constant 34:offset
   %two_bytes=index.constant 2:offset
   %blocks=index.div %width,%block_width:index
   %row_stride=index.scale %blocks,%packet:index,offset -> offset
   %row_at=index.scale %row,%row_stride:index,offset -> offset
   %block=index.div %col,%block_width:index
   %block_at=index.scale %block,%packet:index,offset -> offset
   %at=index.add %row_at,%block_at:offset
   %code_at=index.add %at,%two_bytes:offset
   %code_index0=index.rem %col,%block_width:index
   %code_index=index.assume %code_index0 [range(%code_index0,0,31)]:index
   %scale=scalar.absf %coefficient:f32
   %half=scalar.fptrunc %scale:f32 to f16
   %header=buffer.view %destination[%at]:buffer -> view<1xf16>
   view.store %half,%header[0]:f16,view<1xf16>
   %zero_f=scalar.constant 0.0:f32
   %negative=scalar.cmpf olt,%coefficient,%zero_f:f32
   %minus=scalar.constant -1:i8
   %plus=scalar.constant 1:i8
   %code=scf.select %negative,%minus,%plus:i8
   %codes=buffer.view %destination[%code_at]:buffer -> view<32xi8>
   view.store %code,%codes[%code_index]:i8,view<32xi8>
  } else {
   %half=scalar.fptrunc %coefficient:f32 to bf16
   %o=index.constant 0:offset
   %dst=buffer.view %destination[%o]:buffer -> view<[%n]x[%width]xbf16>
   view.store %half,%dst[%row,%col]:bf16,view<[%n]x[%width]xbf16>
  }
 }
 kernel.return
}
""")
    text.append("""kernel.def @attention_fixture.cache_equal() {
 %one=index.constant 1:index
 %threads=index.constant 256:index
 kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%threads,%one,%one):index
} launch(%n0:index,%actual:buffer,%expected:buffer,%mask:buffer,%flags:buffer) {
 %n=index.assume %n0 [range(%n0,1,4194304)]:index
 %lane0=kernel.workitem.id<x>:index
 %lane=index.assume %lane0 [range(%lane0,0,255)]:index
 %step=index.constant 256:index
 %o=index.constant 0:offset
 %a=buffer.view %actual[%o]:buffer -> view<[%n]xi32>
 %b=buffer.view %expected[%o]:buffer -> view<[%n]xi32>
 %m=buffer.view %mask[%o]:buffer -> view<[%n]xi32>
 %out=buffer.view %flags[%o]:buffer -> view<256xi32>
 %true=scalar.constant true:i1
 %zero=scalar.constant 0:i32
 %same=scf.for %i=[%lane to %n step %step](%ok=%true:i1) -> (i1) {
  %x=view.load %a[%i]:view<[%n]xi32> -> i32
  %y=view.load %b[%i]:view<[%n]xi32> -> i32
  %bits=view.load %m[%i]:view<[%n]xi32> -> i32
  %difference=scalar.xori %x,%y:i32
  %defined=scalar.andi %difference,%bits:i32
  %equal=scalar.cmpi eq,%defined,%zero:i32
  %next=scalar.andi %ok,%equal:i1
  scf.yield %next:i1
 }
 %result=scalar.extui %same:i1 to i32
 view.store %result,%out[%lane]:i32,view<256xi32>
 kernel.return
}
""")
    # Parameter immutability uses the maintained operation-owned byte oracle.
    text.append(prep.bitwise_equal_kernel("attention_fixture.equal"))
    text.append(
        f"command.decl @loomify.{family}.attention(%layer:index,"
        + ("%phase:index," if family == "gemma3" else "")
        + "%C:index,%co:offset) launch(%parameters:buffer,%normalized:buffer,"
        + (
            "%residual:buffer,%count:buffer,%epoch:buffer,%map:buffer,%cache:buffer)\n"
            if family == "gemma3"
            else "%count:buffer,%epoch:buffer,%map:buffer,%cache:buffer,%output:buffer)\n"
        )
    )

    def new_value(head, dim):
        coefficient = 1 + (dim % 3) / 8 + (head % 2) / 16
        return HALF(coefficient * (127 / 128 if family == "spark2_5" else 1.0))

    summaries = []
    for layer, window in (
        [(1, 512), (5, 0)] if family == "gemma3" else [(1, 0), (2, 512)]
    ):
        for count, steps in ((17, 1), (1, 1), (0, 1), (1, 2)):
            name = f"actual_attention_{family}_l{layer}_n{count}"
            if steps == 2:
                name += "_feedback_reset"
            ko = cache_base + 2 * layer * capacity * KV * 2
            vo = ko + capacity * KV * 2
            cache = bytearray([99]) * cache_bytes
            for t in range(capacity):
                physical = mapping[t // 64] * 64 + t % 64
                for head in range(kh):
                    for d in range(H):
                        at = (physical * KV + head * H + d) * 2
                        if t < base:
                            value = new_value(head, d) + (
                                0.5 if t < 64 and d % 2 == 0 else 0
                            )
                            struct.pack_into("<e", cache, ko + at, 0)
                            struct.pack_into("<e", cache, vo + at, value)
                        else:
                            struct.pack_into("<H", cache, ko + at, 0x7E05)
                            struct.pack_into("<H", cache, vo + at, 0x7E05)
            gold_cache = bytearray(cache)
            cache_mask = bytearray([255]) * cache_bytes
            for r in range(count * steps):
                physical = mapping[(base + r) // 64] * 64 + (base + r) % 64
                for head in range(kh):
                    for d in range(H):
                        at = (physical * KV + head * H + d) * 2
                        struct.pack_into("<e", gold_cache, ko + at, 0)
                        # Existing rotary has nsz: zero magnitude is fixed,
                        # while its F16 zero sign is not. No other bit is masked.
                        cache_mask[ko + at + 1] = 0x7F
                        struct.pack_into("<e", gold_cache, vo + at, new_value(head, d))
            initial = [
                F(0.25 if i % 2 == 0 else -0.25) for _ in range(C) for i in range(E)
            ]
            gold = []
            for r in range(C):
                if r >= count:
                    gold += (
                        initial[r * E : (r + 1) * E]
                        if family == "gemma3"
                        else [0.0] * E
                    )
                    continue
                row_gold = initial[r * E : (r + 1) * E]
                for step in range(steps):
                    first = max(0, base + r + step + 1 - window) if window else 0
                    length = base + r + step + 1 - first
                    old_high = max(0, min(64, base) - first)
                    attended = []
                    for query_head in range(qh):
                        head = query_head // (qh // kh)
                        for d in range(H):
                            value = F(
                                new_value(head, d)
                                + (0.5 * old_high / length if d % 2 == 0 else 0)
                            )
                            attended.append(
                                F(value * 0.5) if family == "spark2_5" else value
                            )
                    if family == "spark2_5":
                        # Retain the independent legacy Q8 numerical anchor and
                        # its original budget. The current wide output stages half;
                        # this publication-only repair does not change live golds.
                        attended = canonical_q8(attended)
                    projected = [
                        F(attended[(i % qh) * H + i % 16] * (-0.5 if i % 2 else 1.0))
                        for i in range(E)
                    ]
                    if family == "gemma3":
                        inverse = F(
                            1.0
                            / math.sqrt(
                                F(math.fsum(v * v for v in projected) / E) + F(1e-6)
                            )
                        )
                        row_gold = [
                            F(row_gold[i] + F(v * inverse))
                            for i, v in enumerate(projected)
                        ]
                    else:
                        row_gold = projected
                gold += row_gold
            product_initial = initial + [99.0] * ((P - C) * E)
            gold += [0.0] * ((P - C) * E)
            buffers = [
                ("root", "i8", bank, 77),
                ("root_copy", "i8", bank, -11),
                ("normalized", "f32", C * E, 0.0),
                ("product", "f32", P * E, 99.0),
                ("count", "i32", 3, 99),
                ("epoch", "i32", 13, 99),
                ("map", "i32", 18, 99),
                ("cache", "i32", cache_bytes // 4, 99),
                ("flags", "i32", 256, 0),
                ("gold_cache", "i32", cache_bytes // 4, 99),
                ("cache_mask", "i32", cache_bytes // 4, -1),
                ("cache_flags", "i32", 256, 0),
            ]
            normalized = [
                (127 / 128 if family == "spark2_5" else 1.0) if i == 0 else 0.0
                for _ in range(C)
                for i in range(E)
            ]
            inputs = dict(
                normalized=prep.bytes_of(normalized, "f"),
                product=prep.bytes_of(product_initial, "f"),
                count=prep.bytes_of([count, 0, 0], "i"),
                epoch=prep.bytes_of(
                    [99] * 4 + [count, base, 31, 37, 41] + [99] * 4, "i"
                ),
                map=prep.bytes_of([99] * 4 + mapping + [99] * 4, "i"),
                cache=bytes(cache),
                gold_cache=bytes(gold_cache),
                cache_mask=bytes(cache_mask),
            )
            outputs = dict(
                product=prep.bytes_of(gold, "f"),
                cache_flags=prep.bytes_of([1] * 256, "i"),
                flags=prep.bytes_of([1] * 256, "i"),
            )
            if steps == 2:
                outputs["epoch"] = prep.bytes_of(
                    [99] * 4 + [count, base + 1, 31, 37, 41] + [99] * 4, "i"
                )
            command = f"  %L=index.constant {layer}:index\n  %C=index.constant {C}:index\n  %co=index.constant 16:offset\n  %zero=scalar.constant 0:i32\n  %onebits=scalar.constant 1065353216:i32\n  %z=index.constant 0:index\n  %o=index.constant 0:offset\n  %qh=index.constant {qh}:index\n  %out_matrix=scalar.constant true:i1\n  %value_matrix=scalar.constant false:i1\n"
            command += (
                f"  %encoded_q8=scalar.constant {str(family=='spark2_5').lower()}:i1\n"
            )
            roles = (
                [
                    ("q", "attn_q.weight", Q, E, False),
                    ("k", "attn_k.weight", KV, E, False),
                    ("v", "attn_v.weight", KV, E, True),
                ]
                if family == "gemma3"
                else [("qkv", "attn_qkv.weight", Q + 2 * KV, E, True)]
            ) + [("out", "attn_output.weight", E, Q, True)]
            for role, tensor, n, width, sparse in roles:
                size = n * width * 2 if family == "gemma3" else n * (width // 32) * 34
                command += f'  %{role}=command.parameter %root,"blk.{{}}.{tensor}"[%L]:view<{size}xi8>\n  %{role}_words=index.constant {size//4}:index\n  kernel.launch @attention_fixture.fill[%{role}_words](%{role}_words,%zero,%{role}):[index](index,i32,view<{size}xi8>)\n'
                if sparse:
                    prefix = Q + KV if role == "qkv" else 0
                    command += f"  %{role}_n=index.constant {n}:index\n  %{role}_width=index.constant {width}:index\n  %{role}_prefix=index.constant {prefix}:index\n  kernel.launch @attention_fixture.sparse[%{role}_n](%{role}_n,%{role}_width,%qh,%{role}_prefix,%{'out_matrix' if role=='out' else 'value_matrix'},%encoded_q8,%{role}):[index](index,index,index,index,i1,i1,view<{size}xi8>)\n"
            norms = (
                [
                    "attn_q_norm.weight",
                    "attn_k_norm.weight",
                    "post_attention_norm.weight",
                ]
                if family == "gemma3"
                else ["attn_gate.weight"]
            )
            for j, tensor in enumerate(norms):
                elements = (E if j == 2 else H) if family == "gemma3" else E * qh
                command += f'  %norm{j}=command.parameter %root,"blk.{{}}.{tensor}"[%L]:view<{elements}xf32>\n  %norm{j}_n=index.constant {elements}:index\n  kernel.launch @attention_fixture.fill[%norm{j}_n](%norm{j}_n,%{"onebits" if family=="gemma3" else "zero"},%norm{j}):[index](index,i32,view<{elements}xf32>)\n'
            command += f"  %bank=index.constant {bank}:index\n"
            # GPU copy is setup only; the measured evaluator suites do not include it.
            command += "  kernel.launch @attention_fixture.copy[%bank](%bank,%root,%root_copy):[index](index,buffer,buffer)\n"
            if family == "gemma3":
                command += "  %phase=index.constant 0:index\n"
            for step in range(steps):
                if step:
                    command += f"  %next_base=scalar.constant {base + step}:i32\n  kernel.launch @attention_fixture.advance[](%epoch,%next_base):[](buffer,i32)\n"
                if family == "gemma3":
                    command += "  command.launch @loomify.gemma3.attention[%L,%phase,%C,%co](%root,%normalized,%product,%count,%epoch,%map,%cache):[index,index,index,offset](buffer,buffer,buffer,buffer,buffer,buffer,buffer)\n"
                else:
                    command += "  command.launch @loomify.spark2_5.attention[%L,%C,%co](%root,%normalized,%count,%epoch,%map,%cache,%product):[index,index,offset](buffer,buffer,buffer,buffer,buffer,buffer,buffer)\n"
            command += "  kernel.launch @attention_fixture.equal[%bank](%bank,%root,%root_copy,%flags):[index](index,buffer,buffer,buffer)\n"
            command += f"  %cache_words=index.constant {cache_bytes//4}:index\n  kernel.launch @attention_fixture.cache_equal[](%cache_words,%cache,%gold_cache,%cache_mask,%cache_flags):[](index,buffer,buffer,buffer,buffer)\n"
            scenario = prep.scenario(
                name,
                buffers,
                inputs,
                outputs,
                command,
                approximate=["product"],
                inactive=(P - count) * E if family == "spark2_5" else 0,
                inactive_numeric_zero=True,
                tolerances={"product": (0.002, 0.002)},
                unchecked=["root", "root_copy", "cache"],
            )
            if steps == 2:
                scenario = scenario.replace("check.trial[1]", "check.trial[2]")
            text.append(scenario)
            summaries.append(
                dict(
                    name=name,
                    layer=layer,
                    window=window,
                    count=count,
                    dependent_steps=steps,
                    reset_trials=2 if steps == 2 else 1,
                    logical_rows=C,
                    output_storage_rows=P,
                    inactive_zero_rows=P - count if family == "spark2_5" else 0,
                    head_size=H,
                    query_heads=qh,
                    kv_heads=kh,
                    parameter_storage="admitted sparse BF16 Gemma3 / Q8_0 Spark coefficients, zero Q/K, varied old V; F32 norm/gate",
                    oracle="independent uniform attention -> sparse projection -> optional sigmoid or RMS/residual",
                    absolute_tolerance=0.002,
                    relative_tolerance=0.002,
                    cache_exact="all bits except NSZ sign of newly published zero K; zero magnitude, V, history, unpublished storage and guards exact",
                    masked_zero_sign_bits=sum(8 - b.bit_count() for b in cache_mask),
                )
            )
    # A setup-only byte copy avoids host interpretation of a 64MiB parameter bank.
    copy = """kernel.def @attention_fixture.copy(%n:index) {
 %one=index.constant 1:index
 %groups=index.constant 64:index
 %threads=index.constant 256:index
 kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one):index
} launch(%n0:index,%source:buffer,%destination:buffer) {
 %n=index.assume %n0 [range(%n0,1,67108864),multiple_of(%n0,4)]:index
 %group=kernel.workgroup.id<x>:index
 %lane=kernel.workitem.id<x>:index
 %width=index.constant 256:index
 %step=index.constant 16384:index
 %four=index.constant 4:index
 %words=index.div %n,%four:index
 %base=index.mul %group,%width:index
 %first=index.add %base,%lane:index
 %o=index.constant 0:offset
 %src=buffer.view %source[%o]:buffer -> view<[%words]xi32>
 %dst=buffer.view %destination[%o]:buffer -> view<[%words]xi32>
 scf.for %i=[%first to %words step %step] {
  %v=view.load %src[%i]:view<[%words]xi32> -> i32
  view.store %v,%dst[%i]:i32,view<[%words]xi32>
 }
 kernel.return
}
"""
    advance = """kernel.def @attention_fixture.advance() {
 %one=index.constant 1:index
 kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one):index
} launch(%epoch:buffer,%next:i32) {
 %co=index.constant 16:offset
 %packet=buffer.view %epoch[%co]:buffer -> view<5xi32>
 view.store %next,%packet[1]:i32,view<5xi32>
 kernel.return
}
"""
    text.insert(1, advance)
    text.insert(1, copy)
    Path(output).write_text("".join(text))
    Path(output + ".oracle.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    emit(
        next(
            p
            for p in sys.argv[1:-3]
            if Path(p).name == "preparation_subjects_fixtures.py"
        ),
        *sys.argv[-3:],
    )
