#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Bounded actual generated FFN wiring, independent residual/state expectations."""

from pathlib import Path
import struct
import sys


def generate(helper, profile, destination):
    sys.path.insert(0, str(Path(helper).parent))
    import preparation_subjects_fixtures as prep

    assert profile == "gptoss"
    width = 2880
    bank = 536870912
    layer = 0
    f32 = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
    name = "generated_ffn_" + profile
    # Kernels only initialize/check/copy data; production owns all FFN arithmetic.
    text = [prep.bitwise_equal_kernel(name + ".equal")]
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
        ("residual", "f32", 64 * width, -991.0),
        ("count", "i32", 3, -99),
        ("parameter_flags", "i32", 256, -1),
        ("replay_flags", "i32", 256, -1),
    ]
    buffers += [("out" + str(i), "f32", 64 * width, -777.0) for i in range(4)]
    initial = [f32((-1 if r % 2 else 1) * (1 + (r % 3) / 4)) for r in range(64)]
    outputs = {
        "count": prep.bytes_of([64, 0, 0], "i"),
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
    command = f"  %L=index.constant {layer}:index\n  %C=index.constant 64:index\n  %o=index.constant 0:offset\n  %zero8=scalar.constant 0:i8\n  %onef=scalar.constant 1.0:f32\n"
    roles = [
        ("gamma", "post_attention_norm.weight", "2880xf32", 11520),
        ("router", "ffn_gate_inp.weight", "32x2880xf32", 368640),
        ("rb", "ffn_gate_inp.bias", "32xf32", 128),
    ] + [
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
    for role, tensor, shape, nbytes in roles:
        command += f'  %{role}=command.parameter %root,"blk.{{}}.{tensor}"[%L]:view<{shape}>\n  %{role}_n=index.constant {nbytes}:index\n  kernel.launch @model_fixture.fill[%{role}_n](%{role}_n,%zero8,%{role}):[index](index,i8,view<{shape}>)\n'
    command += "  %gamma_f=index.constant 2880:index\n  kernel.launch @model_fixture.fill_f32[%gamma_f](%gamma_f,%onef,%gamma):[index](index,f32,view<2880xf32>)\n"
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
    command += f"  %bank_size=index.constant {bank}:index\n  %row_bytes=index.constant {64*width*4}:index\n  kernel.launch @model_fixture.copy[%bank_size](%bank_size,%root,%root_copy):[index](index,buffer,buffer)\n"
    family = "qwen3"
    text.append(
        f"command.decl @loomify.{family}.ffn(%layer:index,"
        + ("%phase:index,")
        + "%C:index) launch(%parameters:buffer,%residual:buffer,%count:buffer)\n"
    )
    for step, active in enumerate((64, 16, 0, 64)):
        # Typed GPU setup copies deterministic rows and updates the real count packet.
        text.append(f"""kernel.def @model_fixture.reset{step}() {{
  %one=index.constant 1:index
  %groups=index.constant 64:index
  %threads=index.constant 256:index
  kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one):index
}} launch(%residual:buffer,%count:buffer) {{
  %r=kernel.workgroup.id<x>:index
  %lane=kernel.workitem.id<x>:index
  %o=index.constant 0:offset
  %bank=global.load @{name}.input:buffer
  %src=buffer.view %bank[%o]:buffer -> view<64x{width}xf32>
  %dst=buffer.view %residual[%o]:buffer -> view<64x{width}xf32>
  %n=index.constant {width}:index
  %stride=index.constant 256:index
  scf.for %c=[%lane to %n step %stride] {{
    %v=view.load %src[%r,%c]:view<64x{width}xf32> -> f32
    view.store %v,%dst[%r,%c]:f32,view<64x{width}xf32>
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
        command += f"  %phase{step}=index.constant 0:index\n  command.launch @loomify.qwen3.ffn[%L,%phase{step},%C](%root,%residual,%count):[index,index,index](buffer,buffer,buffer)\n"
        command += f"  kernel.launch @model_fixture.copy[%row_bytes](%row_bytes,%residual,%out{step}):[index](index,buffer,buffer)\n"
        values = []
        for r, x in enumerate(initial):
            if r >= active:
                row = [x] * 4
            else:
                row = [f32(x + 0.1875 + c * 0.0625) for c in range(4)]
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
    for step, active in enumerate((64, 16, 0, 64)):
        if active == 64:
            continue
        n = (64 - active) * width
        scenario = scenario.replace(
            "    check.compare<",
            f"    %inactive{step}=check.tensor.view %out{step} offset({active*width*4}):tensor<{64*width}xf32> -> tensor<{n}xf32>\n    check.compare<",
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
