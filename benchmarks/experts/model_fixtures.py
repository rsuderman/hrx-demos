#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Bounded actual generated FFN wiring, independent residual/state expectations."""

from pathlib import Path
import math
import struct
import sys


def generate(helper, profile, destination):
    sys.path.insert(0, str(Path(helper).parent))
    import preparation_subjects_fixtures as prep

    gpt = profile == "gptoss"
    swiglu = profile in ("qwen3moe", "mellum")
    capacity = 256 if swiglu else 64
    active_counts = (256, 129, 0, 256) if swiglu else (64, 16, 0, 64)
    width = (
        (2048 if profile == "qwen3moe" else 2304) if swiglu else (2880 if gpt else 2816)
    )
    bank = 536870912 if gpt or swiglu else 805306368
    layer = (
        (1 if profile == "qwen3moe" else 2)
        if swiglu
        else (3 if profile == "gemma4_q5" else 0)
    )
    down_tag = (14 if profile == "qwen3moe" else 6) if swiglu else (6 if layer else 8)
    expert_width, experts = (
        ((768, 128) if profile == "qwen3moe" else (896, 64)) if swiglu else (0, 0)
    )
    f32 = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
    half = lambda x: struct.unpack("<e", struct.pack("<e", x))[0]
    epsilon = f32(9.999999974752427e-7)
    name = "generated_ffn_" + profile
    # Kernels only initialize/check/copy data; production owns all FFN arithmetic.
    text = [prep.bitwise_equal_kernel(name + ".equal")]
    # Rename because the shared helper intentionally uses one stable kernel name.
    text[0] = text[0].replace("@fixture.bitwise_equal", "@" + name + ".equal")
    text.append("""kernel.def @model_fixture.fill(%n:index) {
  %one=index.constant 1:index
  %groups=index.constant 1024:index
  %threads=index.constant 256:index
  kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one):index
} launch(%n_arg:index,%value:i8,%destination:buffer) {
  %n=index.assume %n_arg [range(%n_arg,1,1073741824)]:index
  %group=kernel.workgroup.id<x>:index
  %lane=kernel.workitem.id<x>:index
  %threads=index.constant 256:index
  %step=index.constant 262144:index
  %base=index.mul %group,%threads:index
  %start=index.add %base,%lane:index
  %o=index.constant 0:offset
  %v=buffer.view %destination[%o]:buffer -> view<[%n]xi8>
  scf.for %i=[%start to %n step %step] {
    view.store %value,%v[%i]:i8,view<[%n]xi8>
  }
  kernel.return
}
kernel.def @model_fixture.copy(%n:index) {
  %one=index.constant 1:index
  %groups=index.constant 1024:index
  %threads=index.constant 256:index
  kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one):index
} launch(%n_arg:index,%source:buffer,%destination:buffer) {
  %n=index.assume %n_arg [range(%n_arg,1,1073741824)]:index
  %group=kernel.workgroup.id<x>:index
  %lane=kernel.workitem.id<x>:index
  %threads=index.constant 256:index
  %step=index.constant 262144:index
  %base=index.mul %group,%threads:index
  %start=index.add %base,%lane:index
  %o=index.constant 0:offset
  %src=buffer.view %source[%o]:buffer -> view<[%n]xi8>
  %dst=buffer.view %destination[%o]:buffer -> view<[%n]xi8>
  scf.for %i=[%start to %n step %step] {
    %value=view.load %src[%i]:view<[%n]xi8> -> i8
    view.store %value,%dst[%i]:i8,view<[%n]xi8>
  }
  kernel.return
}
kernel.def @model_fixture.fill_f32(%n:index) {
  %one=index.constant 1:index
  %groups=index.constant 64:index
  %threads=index.constant 256:index
  kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one):index
} launch(%n_arg:index,%value:f32,%destination:buffer) {
  %n=index.assume %n_arg [range(%n_arg,1,1073741824)]:index
  %group=kernel.workgroup.id<x>:index
  %lane=kernel.workitem.id<x>:index
  %threads=index.constant 256:index
  %step=index.constant 16384:index
  %base=index.mul %group,%threads:index
  %start=index.add %base,%lane:index
  %o=index.constant 0:offset
  %v=buffer.view %destination[%o]:buffer -> view<[%n]xf32>
  scf.for %i=[%start to %n step %step] {
    view.store %value,%v[%i]:f32,view<[%n]xf32>
  }
  kernel.return
}
""")
    buffers = [
        ("root", "i8", bank, 77),
        ("root_copy", "i8", bank, -11),
        ("residual", "f32", capacity * width, -991.0),
        ("count", "i32", 3, -99),
        ("parameter_flags", "i32", 256, -1),
        ("replay_flags", "i32", 256, -1),
    ]
    buffers += [("out" + str(i), "f32", capacity * width, -777.0) for i in range(4)]
    initial = [f32((-1 if r % 2 else 1) * (1 + (r % 3) / 4)) for r in range(capacity)]
    outputs = {
        "count": prep.bytes_of([capacity, 0, 0], "i"),
        "parameter_flags": prep.bytes_of([1] * 256, "i"),
        "replay_flags": prep.bytes_of([1] * 256, "i"),
    }
    # Initial residual is reloaded from an immutable bank before each invocation.
    text.append(
        prep.bank(
            name + ".input",
            prep.bytes_of([v for v in initial for _ in range(width)], "f"),
        )
    )
    command = f"  %L=index.constant {layer}:index\n  %C=index.constant {capacity}:index\n  %o=index.constant 0:offset\n  %zero8=scalar.constant 0:i8\n  %onef=scalar.constant 1.0:f32\n  %halff=scalar.constant 0.5:f32\n"
    roles = (
        [
            ("gamma", "post_attention_norm.weight", "2880xf32", 11520),
            ("router", "ffn_gate_inp.weight", "32x2880xf32", 368640),
            ("rb", "ffn_gate_inp.bias", "32xf32", 128),
        ]
        + [
            (role, "ffn_" + stem + "_exps." + kind, shape, n)
            for role, stem, kind, shape, n in [
                ("gate", "gate", "weight", "141004800xi8", 141004800),
                ("up", "up", "weight", "141004800xi8", 141004800),
                ("down", "down", "weight", "141004800xi8", 141004800),
                ("bg", "gate", "bias", "32x2880xf32", 368640),
                ("bu", "up", "bias", "32x2880xf32", 368640),
                ("bd", "down", "bias", "32x2880xf32", 368640),
            ]
        ]
        if gpt
        else [
            ("pre", "ffn_norm.weight", "2816xf32", 11264),
            ("post", "post_ffw_norm.weight", "2816xf32", 11264),
            ("gate", "ffn_gate.weight", "3345408xi8", 3345408),
            ("up", "ffn_up.weight", "3345408xi8", 3345408),
            (
                "down",
                "ffn_down.weight",
                ("4088832xi8" if down_tag == 6 else "6319104xi8"),
                4088832 if down_tag == 6 else 6319104,
            ),
            ("epre", "pre_ffw_norm_2.weight", "2816xf32", 11264),
            ("rscale", "ffn_gate_inp.scale", "2816xf32", 11264),
            ("router", "ffn_gate_inp.weight", "128x2816xf32", 1441792),
            ("escale", "ffn_down_exps.scale", "128xf32", 512),
            ("egu", "ffn_gate_up_exps.weight", "285474816xi8", 285474816),
            (
                "ed",
                "ffn_down_exps.weight",
                ("174456832xi8" if down_tag == 6 else "269615104xi8"),
                174456832 if down_tag == 6 else 269615104,
            ),
            ("dng", "post_ffw_norm_1.weight", "2816xf32", 11264),
            ("mng", "post_ffw_norm_2.weight", "2816xf32", 11264),
        ]
    )
    if swiglu:

        def wire_bytes(tag, k, n):
            block, size = {12: (256, 144), 13: (256, 176), 14: (256, 210), 6: (32, 22)}[
                tag
            ]
            return experts * n * (k // block) * size

        gate_bytes = wire_bytes(12, width, expert_width)
        up_tag = 12 if profile == "qwen3moe" else 13
        up_bytes = wire_bytes(up_tag, width, expert_width)
        down_bytes = wire_bytes(down_tag, expert_width, width)
        roles = [
            ("gamma", "ffn_norm.weight", f"{width}xf32", width * 4),
            (
                "router",
                "ffn_gate_inp.weight",
                f"{experts}x{width}xf32",
                experts * width * 4,
            ),
            ("eg", "ffn_gate_exps.weight", f"{gate_bytes}xi8", gate_bytes),
            ("eu", "ffn_up_exps.weight", f"{up_bytes}xi8", up_bytes),
            ("ed", "ffn_down_exps.weight", f"{down_bytes}xi8", down_bytes),
        ]
    for role, tensor, shape, nbytes in roles:
        command += f'  %{role}=command.parameter %root,"blk.{{}}.{tensor}"[%L]:view<{shape}>\n  %{role}_n=index.constant {nbytes}:index\n  kernel.launch @model_fixture.fill[%{role}_n](%{role}_n,%zero8,%{role}):[index](index,i8,view<{shape}>)\n'
    ones = (
        ["gamma"]
        if gpt or swiglu
        else ["pre", "epre", "rscale", "escale", "dng", "mng"]
    )
    for role in ones + ([] if gpt or swiglu else ["post"]):
        n = 128 if role == "escale" else width
        command += (
            f"  %{role}_f=index.constant {n}:index\n  kernel.launch @model_fixture.fill_f32[%{role}_f](%{role}_f,%"
            + ("halff" if role == "post" else "onef")
            + f",%{role}):[index](index,f32,view<{n}xf32>)\n"
        )
    if gpt:
        text.append("""kernel.def @model_fixture.bias() {
  %one=index.constant 1:index
  %groups=index.constant 360:index
  %threads=index.constant 256:index
  kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one):index
} launch(%bias:buffer) {
  %group=kernel.workgroup.id<x>:index
  %lane=kernel.workitem.id<x>:index
  %threads=index.constant 256:index
  %base=index.mul %group,%threads:index
  %i=index.add %base,%lane:index
  %width=index.constant 2880:index
  %four=index.constant 4:index
  %expert=index.div %i,%width:index
  %channel=index.rem %i,%four:index
  %e=index.cast %expert:index to i32
  %c=index.cast %channel:index to i32
  %ef=scalar.sitofp %e:i32 to f32
  %cf=scalar.sitofp %c:i32 to f32
  %es=scalar.constant 0.125:f32
  %cs=scalar.constant 0.0625:f32
  %a=scalar.mulf %ef,%es:f32
  %b=scalar.mulf %cf,%cs:f32
  %v=scalar.addf %a,%b:f32
  %o=index.constant 0:offset
  %out=buffer.view %bias[%o]:buffer -> view<92160xf32>
  view.store %v,%out[%i]:f32,view<92160xf32>
  kernel.return
}
""")
        command += "  kernel.launch @model_fixture.bias[](%bd):[](view<32x2880xf32>)\n"
    else:
        # Logical constant +1 times explicit exact half scales; independent of
        # production decoder helpers. Only the eight selected experts are live.
        patterns = [
            ("egu", 144, 285474816 // 16, 20),
            (
                "ed",
                22 if down_tag == 6 else 34,
                (174456832 if down_tag == 6 else 269615104) // 16,
                12,
            ),
        ]
        if swiglu:
            patterns = [
                ("eg", 144, gate_bytes * 8 // experts, 20),
                ("eu", 144 if up_tag == 12 else 176, up_bytes * 8 // experts, 20),
                ("ed", 210 if down_tag == 14 else 22, down_bytes * 8 // experts, 12),
            ]
        for role, period, length, scale_hi in patterns:
            recipe = []
            for i in range(period):
                if swiglu and period == 210:
                    v = (
                        17
                        if i < 128
                        else (
                            170
                            if i < 192
                            else 1 if i < 208 else 0 if i == 208 else scale_hi
                        )
                    )
                elif swiglu and period in (144, 176):
                    v = (
                        scale_hi
                        if i == 1
                        else (
                            1
                            if (4 <= i < 8 or 12 <= i < 16)
                            else 17 if i >= (16 if period == 144 else 48) else 0
                        )
                    )
                elif swiglu and period == 22:
                    v = (
                        scale_hi
                        if i == 1
                        else 255 if 2 <= i < 6 else 17 if i >= 6 else 0
                    )
                elif i == 0:
                    v = 0
                elif i == 1:
                    v = scale_hi
                elif role == "egu":
                    v = 1 if (4 <= i < 8 or 12 <= i < 16) else 17 if i >= 16 else 0
                elif down_tag == 6:
                    v = 255 if i < 6 else 17
                else:
                    v = 1
                recipe.append(v if v < 128 else v - 256)
            text.append(prep.bank(name + "." + role, bytes(v & 255 for v in recipe)))
            text.append(f"""kernel.def @model_fixture.pattern_{role}() {{
  %one=index.constant 1:index
  %groups=index.constant 1024:index
  %threads=index.constant 256:index
  kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one):index
}} launch(%destination:buffer) {{
  %group=kernel.workgroup.id<x>:index
  %lane=kernel.workitem.id<x>:index
  %threads=index.constant 256:index
  %base=index.mul %group,%threads:index
  %start=index.add %base,%lane:index
  %step=index.constant 262144:index
  %n=index.constant {length}:index
  %p=index.constant {period}:index
  %o=index.constant 0:offset
  %bank=global.load @{name}.{role}:buffer
  %src=buffer.view %bank[%o]:buffer -> view<{period}xi8>
  %dst=buffer.view %destination[%o]:buffer -> view<{length}xi8>
  scf.for %i=[%start to %n step %step] {{
    %j=index.rem %i,%p:index
    %v=view.load %src[%j]:view<{period}xi8> -> i8
    view.store %v,%dst[%i]:i8,view<{length}xi8>
  }}
  kernel.return
}}
""")
            shape = next(shape for key, _, shape, _ in roles if key == role)
            command += f"  kernel.launch @model_fixture.pattern_{role}[](%{role}):[](view<{shape}>)\n"
    command += f"  %bank_size=index.constant {bank}:index\n  %row_bytes=index.constant {capacity*width*4}:index\n  kernel.launch @model_fixture.copy[%bank_size](%bank_size,%root,%root_copy):[index](index,buffer,buffer)\n"
    family = (
        ("decoder" if profile == "qwen3moe" else "mellum")
        if swiglu
        else ("decoder" if gpt else "gemma4")
    )
    text.append(
        f"command.decl @loomify.{family}.ffn(%layer:index,"
        + ("%phase:index," if gpt or swiglu else "")
        + "%C:index) launch(%parameters:buffer,%residual:buffer,%count:buffer)\n"
    )
    for step, active in enumerate(active_counts):
        # Typed GPU setup copies deterministic rows and updates the real count packet.
        text.append(f"""kernel.def @model_fixture.reset{step}() {{
  %one=index.constant 1:index
  %groups=index.constant {capacity}:index
  %threads=index.constant 256:index
  kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one):index
}} launch(%residual:buffer,%count:buffer) {{
  %r=kernel.workgroup.id<x>:index
  %lane=kernel.workitem.id<x>:index
  %o=index.constant 0:offset
  %bank=global.load @{name}.input:buffer
  %src=buffer.view %bank[%o]:buffer -> view<{capacity}x{width}xf32>
  %dst=buffer.view %residual[%o]:buffer -> view<{capacity}x{width}xf32>
  %n=index.constant {width}:index
  %stride=index.constant 256:index
  scf.for %c=[%lane to %n step %stride] {{
    %v=view.load %src[%r,%c]:view<{capacity}x{width}xf32> -> f32
    view.store %v,%dst[%r,%c]:f32,view<{capacity}x{width}xf32>
  }}
  %z=index.constant 0:index
  %row0=index.cmp eq,%r,%z:index
  %lane0=index.cmp eq,%lane,%z:index
  %first=scalar.andi %row0,%lane0:i1
  scf.if %first {{
    %packet=buffer.view %count[%o]:buffer -> view<3xi32>
    %actual=scalar.constant {active}:i32
    %zero=scalar.constant 0:i32
    view.store %actual,%packet[0]:i32,view<3xi32>
    view.store %zero,%packet[1]:i32,view<3xi32>
    view.store %zero,%packet[2]:i32,view<3xi32>
  }}
  kernel.return
}}
""")
        command += f"  kernel.launch @model_fixture.reset{step}[](%residual,%count):[](buffer,buffer)\n"
        if gpt or swiglu:
            command += f"  %phase{step}=index.constant 0:index\n  command.launch @loomify.{family}.ffn[%L,%phase{step},%C](%root,%residual,%count):[index,index,index](buffer,buffer,buffer)\n"
        else:
            command += "  command.launch @loomify.gemma4.ffn[%L,%C](%root,%residual,%count):[index,index](buffer,buffer,buffer)\n"
        command += f"  kernel.launch @model_fixture.copy[%row_bytes](%row_bytes,%residual,%out{step}):[index](index,buffer,buffer)\n"
        values = []
        for r, x in enumerate(initial):
            if r >= active:
                row = [x] * 4
            elif swiglu:
                # Uniform logical +1 coefficients times exact half scales.
                # Independent RMS/SwiGLU/F16-stage/down/residual oracle; no GPU values.
                normalized = f32(x / math.sqrt(f32(x * x) + epsilon))
                if active >= 256:
                    normalized = half(normalized)
                gate = f32(normalized * width / 1024)
                sigmoid = f32(1 / (1 + math.exp(-gate)))
                hidden = f32(f32(gate * sigmoid) * gate)
                if active >= 256:
                    hidden = half(hidden)
                routed = f32(hidden * expert_width / 4096)
                row = [f32(x + routed)] * 4
            elif gpt:
                row = [f32(x + 0.1875 + c * 0.0625) for c in range(4)]
            else:
                n = f32(x / math.sqrt(f32(x * x) + epsilon))
                if active >= 64:
                    n = half(n)
                gu = f32(n * width / 1024)
                activated = f32(
                    gu
                    * gu
                    / (1 + math.exp(-1.5957691216057308 * (gu + 0.044715 * gu**3)))
                )
                if active >= 64:
                    activated = half(activated)
                moe = f32(activated * 704 / 4096)
                normalized = f32(moe / math.sqrt(f32(moe * moe) + epsilon))
                post = f32(
                    0.5 * normalized / math.sqrt(f32(normalized * normalized) + epsilon)
                )
                row = [f32(x + post)] * 4
            values.extend(row[c % 4] for c in range(width))
        outputs["out" + str(step)] = prep.bytes_of(values, "f")
        if step == 3:
            outputs["residual"] = outputs["out3"]
    command += f"  kernel.launch @{name}.equal[%bank_size](%bank_size,%root,%root_copy,%parameter_flags):[index](index,buffer,buffer,buffer)\n  kernel.launch @{name}.equal[%row_bytes](%row_bytes,%out0,%out3,%replay_flags):[index](index,buffer,buffer,buffer)\n"
    scenario = prep.scenario(
        name,
        buffers,
        {},
        outputs,
        command,
        approximate=["residual"] + ["out" + str(i) for i in range(4)],
        unchecked=["root", "root_copy"],
    )
    # Exact inactive preservation complements the rounding-aware active oracle.
    for step, active in enumerate(active_counts):
        if active == capacity:
            continue
        n = (capacity - active) * width
        scenario = scenario.replace(
            "    check.compare<",
            f"    %inactive{step}=check.tensor.view %out{step} offset({active*width*4}):tensor<{capacity*width}xf32> -> tensor<{n}xf32>\n    check.compare<",
            1,
        )
        scenario = scenario.replace(
            "    }\n  }\n  check.return",
            f"      check.expect.bitwise actual(%inactive{step}) expected(%inactive{step}):tensor<{n}xf32>\n    }}\n  }}\n  check.return",
            1,
        )
    text.append(scenario)
    Path(destination).write_text("\n".join(text))


if __name__ == "__main__":
    generate(
        next(
            p
            for p in sys.argv[1:-2]
            if Path(p).name == "preparation_subjects_fixtures.py"
        ),
        sys.argv[-2],
        sys.argv[-1],
    )
