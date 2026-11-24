#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Authored finite state witnesses; measured arithmetic stays in providers.

Recurrence expectations use a closed-form geometric sum, not a translation of
the vector GPU recurrence. Convolution expectations index an immutable causal
sequence, independently of the providers' register histories and commit kernels.
"""

from array import array
import math
from pathlib import Path
import struct
import sys

ROWS = 8
ORIGIN = 256
POISON = -37.0
DECLARATIONS = """kernel.decl @stateful.copy_f32(%n:index) launch(%n:index,%seed:buffer,%state:buffer)
kernel.decl @stateful.gdn.conv(%publish:i1) launch(%publish:i1,%control:buffer,%input:buffer,%weight:buffer,%history:buffer,%output:buffer,%inverse:buffer,%co:offset,%begin:index,%source:offset,%writer:offset)
kernel.decl @stateful.gdn.recurrent(%publish:i1) launch(%publish:i1,%control:buffer,%qkv:buffer,%inverse:buffer,%alpha:buffer,%beta:buffer,%a:buffer,%bias:buffer,%state:buffer,%output:buffer,%co:offset,%begin:index,%source:offset,%writer:offset)
kernel.decl @qwen08_gdn_clear_raw(%rows:index) launch(%rows:index,%raw:buffer)
kernel.decl @qwen38_gdn_norm_gate_prefill(%rows:index) launch(%rows:index,%epsilon:f32,%raw:buffer,%weight:buffer,%z:buffer,%output:buffer)
kernel.decl @llm.convolution.shortconv7(%rows:index,%width:index) launch(%rows:index,%width:index,%ho:offset,%co:offset,%count:buffer,%epoch:buffer,%input:buffer,%weight:buffer,%state:buffer,%output:buffer)
command.decl @llm.convolution.shortconv3(%rows:index,%ho:offset,%co:offset) launch(%count:buffer,%epoch:buffer,%input:buffer,%weight:buffer,%state:buffer,%output:buffer)
"""


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def silu(value):
    return value / (1.0 + math.exp(-value))


def initial(head, column, key):
    return ((head * 3 + column * 5 + key * 7) % 13 - 6) / 256.0


def value_at(token, head, column):
    return (1 + head % 7) / 16.0 + (column % 9 - 4) / 256.0 + token / 32.0


def selected_state(steps, head, column, complete=False, zero_initial=False):
    """Closed form for K=e_(head%16), decay=beta=1/2."""
    values = [value_at(t, head, column) for t in range(steps)]
    if complete:
        values = [silu(v) for v in values]
    return 4.0**-steps * (
        0.0 if zero_initial else initial(head, column, head % 16)
    ) + math.fsum(v * 0.5 * 4.0 ** -(steps - 1 - t) for t, v in enumerate(values))


def bank(name, values, kind="f32"):
    codes = {"f32": "f", "i32": "i", "i64": "q"}
    data = array(codes[kind], values)
    if sys.byteorder != "little":
        data.byteswap()
    return f'global.rodata.def @{name} = bytes("{data.tobytes().hex()}")\n'


def copy(source, target, count, kind="f32"):
    return f"""  %o_{target}=index.constant 0:offset
  %z_{target}=index.constant 0:index
  %one_{target}=index.constant 1:index
  %n_{target}=index.constant {count}:index
  %b_{target}=global.load @{source}:buffer
  %s_{target}=buffer.view %b_{target}[%o_{target}]:buffer -> view<{count}x{kind}>
  %d_{target}=buffer.view %{target}[%o_{target}]:buffer -> view<{count}x{kind}>
  scf.for %i_{target}=[%z_{target} to %n_{target} step %one_{target}] {{
    %v_{target}=view.load %s_{target}[%i_{target}]:view<{count}x{kind}> -> {kind}
    view.store %v_{target},%d_{target}[%i_{target}]:{kind},view<{count}x{kind}>
  }}
"""


def scenario(
    name,
    buffers,
    inputs,
    outputs,
    command,
    *,
    init="",
    oracle="",
    approximate=(),
    exact=(),
    benchmark=False,
):
    """Same operation-owned check.scenario/benchmark convention as other packs."""
    text = []
    setup, expected = init, oracle
    for role, values in inputs.items():
        kind, count = next((k, n) for r, k, n in buffers if r == role)
        text.append(bank(name + ".in_" + role, values, kind))
        setup += copy(name + ".in_" + role, role, count, kind)
    for role, values in outputs.items():
        kind, count = next((k, n) for r, k, n in buffers if r == role)
        text.append(bank(name + ".gold_" + role, values, kind))
        expected += copy(name + ".gold_" + role, role, count, kind)
    args = ",".join(f"%{r}:buffer" for r, _, _ in buffers)
    operands = ",".join(f"%{r}" for r, _, _ in buffers)
    types = ",".join(f"tensor<{n}x{k}>" for _, k, n in buffers)
    text.append(f"func.def @{name}.init({args}) {{\n{setup}  func.return\n}}\n")
    text.append(f"func.def @{name}.expected({args}) {{\n{expected}  func.return\n}}\n")
    text.append(
        f"command.def @{name}.actual() launch({args}) {{\n{command}  command.return\n}}\n"
    )
    text.append(
        f"check.scenario @{name} {{\n  check.trial[1](%trial:index,%entropy:check.entropy) {{\n"
    )
    for role, kind, n in buffers:
        size = {"f32": 4, "i32": 4, "i64": 8}[kind]
        guard = 16 // size
        text.append(
            f"    %{role}_owner=check.generate.fill value({POISON if kind == 'f32' else -7}):tensor<{n+2*guard}x{kind}>\n"
        )
        text.append(
            f"    %{role}=check.tensor.view %{role}_owner offset(16):tensor<{n+2*guard}x{kind}> -> tensor<{n}x{kind}>\n"
        )
        if role in approximate:
            for tag, off in [("prefix", 0), ("suffix", 16 + n * size)]:
                text.append(
                    f"    %{role}_{tag}=check.tensor.view %{role}_owner offset({off}):tensor<{n+2*guard}x{kind}> -> tensor<{guard}x{kind}>\n"
                )
    for i, (role, start, n) in enumerate(exact):
        total = next(size for r, _, size in buffers if r == role)
        text.append(
            f"    %exact{i}=check.tensor.view %{role} offset({start*4}):tensor<{total}xf32> -> tensor<{n}xf32>\n"
        )
    text.append(f"    check.generate<@{name}.init>({operands}):({types}) -> ()\n")
    text.append(
        f"    check.compare<@{name}.actual,@{name}.expected>({operands}):({types}) -> () {{\n"
    )
    for role, kind, n in buffers:
        guard = 16 // {"f32": 4, "i32": 4, "i64": 8}[kind]
        if role in approximate:
            text.append(
                f"      check.expect.approximate actual(%{role}) expected(%{role}) atol(0.00001) rtol(0.00001) nan(same):tensor<{n}x{kind}>,tensor<{n}x{kind}>\n"
            )
            for tag in ["prefix", "suffix"]:
                text.append(
                    f"      check.expect.bitwise actual(%{role}_{tag}) expected(%{role}_{tag}):tensor<{guard}x{kind}>\n"
                )
        else:
            text.append(
                f"      check.expect.bitwise actual(%{role}_owner) expected(%{role}_owner):tensor<{n+2*guard}x{kind}>\n"
            )
    for i, (_, _, n) in enumerate(exact):
        text.append(
            f"      check.expect.bitwise actual(%exact{i}) expected(%exact{i}):tensor<{n}xf32>\n"
        )
    text.append("    }\n  }\n  check.return\n}\n")
    if benchmark:
        text.append(f"check.benchmark<@{name}> @bench_{name}\n")
    return "".join(text)


def state_init(heads, total, zero_initial=False):
    """Nonuniform seed across every state cell; writer/padding remain poison."""
    text = f"""  %o=index.constant {ORIGIN}:offset
  %zero=index.constant 0:index
  %one=index.constant 1:index
  %H=index.constant {heads}:index
  %D=index.constant 128:index
  %p13=index.constant 13:index
  %m3=index.constant 3:index
  %m5=index.constant 5:index
  %m7=index.constant 7:index
  %six=scalar.constant 6:i32
  %unit=scalar.constant 0.00390625:f32
  %s=buffer.view %seed[%o]:buffer -> view<{heads}x128x128xf32>
  scf.for %h=[%zero to %H step %one] {{
    scf.for %c=[%zero to %D step %one] {{
      scf.for %k=[%zero to %D step %one] {{
        %a=index.mul %h,%m3:index
        %b=index.mul %c,%m5:index
        %d=index.mul %k,%m7:index
        %ab=index.add %a,%b:index
        %abc=index.add %ab,%d:index
        %r=index.rem %abc,%p13:index
        %r32=index.cast %r:index to i32
        %signed=scalar.subi %r32,%six:i32
        %v=scalar.sitofp %signed:i32 to f32
        %scaled=scalar.mulf %v,%unit:f32
        view.store %scaled,%s[%h,%c,%k]:f32,view<{heads}x128x128xf32>
      }}
    }}
  }}
"""
    if zero_initial:
        text = text.replace(
            "%unit=scalar.constant 0.00390625:f32", "%unit=scalar.constant 0.0:f32"
        )
        text = text.replace(
            "%scaled=scalar.mulf %v,%unit:f32", "%scaled=scalar.constant 0.0:f32"
        )
    return text


def state_expected(heads, total, steps, publish, complete, name):
    elements = heads * 128 * 128
    # Compact host-derived coefficients: the only key touched is h%16.
    coeffs = []
    for h in range(heads):
        for c in range(128):
            initial_selected = initial(h, c, h % 16)
            coeffs.append(
                f32(
                    selected_state(steps, h, c, complete)
                    - 4.0**-steps * initial_selected
                )
            )
    coefficient_name = name + ".state_coefficients"
    text = bank(coefficient_name, coeffs)
    body = f"""  %zero=index.constant 0:index
  %one=index.constant 1:index
  %total=index.constant {total}:index
  %o0=index.constant 0:offset
  %seedv=buffer.view %seed[%o0]:buffer -> view<{total}xf32>
  %statev=buffer.view %state[%o0]:buffer -> view<{total}xf32>
  scf.for %i=[%zero to %total step %one] {{
    %v=view.load %seedv[%i]:view<{total}xf32> -> f32
    view.store %v,%statev[%i]:f32,view<{total}xf32>
  }}
"""
    if not publish:
        return text, body
    body += f"""  %source=index.constant {ORIGIN}:offset
  %writer=index.constant {ORIGIN + elements*4 + 256}:offset
  %sourcev=buffer.view %seed[%source]:buffer -> view<{heads}x128x128xf32>
  %writerv=buffer.view %state[%writer]:buffer -> view<{heads}x128x128xf32>
  %bank=global.load @{coefficient_name}:buffer
  %coeff=buffer.view %bank[%o0]:buffer -> view<{heads}x128xf32>
  %H=index.constant {heads}:index
  %D=index.constant 128:index
  %K=index.constant 16:index
  %decay=scalar.constant {2.0**-steps}:f32
  %selected_decay=scalar.constant {4.0**-steps}:f32
  scf.for %h=[%zero to %H step %one] {{
    %key=index.rem %h,%K:index
    scf.for %c=[%zero to %D step %one] {{
      %inc=view.load %coeff[%h,%c]:view<{heads}x128xf32> -> f32
      scf.for %k=[%zero to %D step %one] {{
        %old=view.load %sourcev[%h,%c,%k]:view<{heads}x128x128xf32> -> f32
        %selected=index.cmp eq,%k,%key:index
        %d=scf.select %selected,%selected_decay,%decay:f32
        %scaled=scalar.mulf %old,%d:f32
        %corrected=scalar.addf %scaled,%inc:f32
        %v=scf.select %selected,%corrected,%scaled:f32
        view.store %v,%writerv[%h,%c,%k]:f32,view<{heads}x128x128xf32>
      }}
    }}
  }}
"""
    return text, body


def profile(heads):
    assert heads in [16, 48, 64]
    width, qkv = heads * 128, 4096 + heads * 128
    facts = dict(
        gdn_capture_qkv_elements=qkv * 4,
        gdn_column_tiles=32,
        gdn_conv_elements=qkv * 4,
        gdn_convolution_taps=4,
        gdn_gate_row_bytes=heads * 4,
        gdn_head_size=128,
        gdn_history_elements=qkv * 3,
        gdn_history_values=3,
        gdn_inverse_row_bytes=128,
        gdn_key_heads=16,
        gdn_q_channels=2048,
        gdn_qk_norm_elements=32,
        gdn_qkv_size=qkv,
        gdn_state_elements=heads * 16384,
        gdn_v_base=4096,
        gdn_value_channels_per_key_head=width // 16,
        gdn_value_heads=heads,
        gdn_width=width,
        projection_row_bytes=width * 4,
    )
    return (
        "".join(f"config.def @qwen.model.{k} = {v}:index\n" for k, v in facts.items())
        + "config.def @qwen.model.gdn_divisor = 128.0:f32\n"
    )


def recurrence_case(
    heads, steps, publish=True, continuation=False, repeat=1, zero_initial=False
):
    width, qkv_size, elements = heads * 128, 4096 + heads * 128, heads * 16384
    total = 2 * elements + 192
    name = (
        f"gdn{heads}_recurrent_n{steps}_p{int(publish)}_c{int(continuation)}_r{repeat}"
    )
    if zero_initial:
        name += "_zero_reset"
    qkv = [0.0] * (ROWS * qkv_size)
    for t in range(steps):
        row = t + 1
        for h in range(16):
            qkv[row * qkv_size + h * 128 + h] = 1.0
            qkv[row * qkv_size + 2048 + h * 128 + h] = 1.0
        for h in range(heads):
            for c in range(128):
                qkv[row * qkv_size + 4096 + h * 128 + c] = value_at(t, h, c)
    raw = [POISON] * (ROWS * width)
    for t in range(steps):
        for h in range(heads):
            for c in range(128):
                raw[(t + 1) * width + h * 128 + c] = f32(
                    selected_state(t + 1, h, c, zero_initial=zero_initial)
                    / math.sqrt(128)
                )
    control = [-7] * 12
    control[4] = 1 if continuation else steps
    control[8] = steps - 1 if continuation else steps
    inputs = dict(
        control=control,
        qkv=qkv,
        inverse=[1.0] * (ROWS * 32),
        alpha=[0.0] * (ROWS * heads),
        beta=[0.0] * (ROWS * heads),
        a=[-1.0] * heads,
        bias=[0.0] * heads,
    )
    buffers = [(r, "f32", len(v)) for r, v in inputs.items()]
    buffers[0] = ("control", "i32", 12)
    buffers += [
        ("seed", "f32", total),
        ("state", "f32", total),
        ("raw", "f32", ROWS * width),
    ]
    command = f"""  %size=index.constant {total}:index
  %c0=index.constant 16:offset
  %c1=index.constant 32:offset
  %begin=index.constant 1:index
  %begin2=index.constant 2:index
  %source=index.constant {ORIGIN}:offset
  %writer=index.constant {ORIGIN+elements*4+256}:offset
  %publish=scalar.constant {str(publish).lower()}:i1
"""
    call = "  kernel.launch @stateful.copy_f32[%size](%size,%seed,%state):[index](index,buffer,buffer)\n"
    call += "  kernel.launch @stateful.gdn.recurrent[%publish](%publish,%control,%qkv,%inverse,%alpha,%beta,%a,%bias,%state,%raw,%c0,%begin,%source,%writer):[i1](i1,buffer,buffer,buffer,buffer,buffer,buffer,buffer,buffer,buffer,offset,index,offset,offset)\n"
    if continuation:
        call += "  kernel.launch @stateful.gdn.recurrent[%publish](%publish,%control,%qkv,%inverse,%alpha,%beta,%a,%bias,%state,%raw,%c1,%begin2,%writer,%writer):[i1](i1,buffer,buffer,buffer,buffer,buffer,buffer,buffer,buffer,buffer,offset,index,offset,offset)\n"
    command += call * repeat
    constants, oracle = state_expected(heads, total, steps, publish, False, name)
    exact = [
        ("state", 0, elements + 128),
        ("state", 2 * elements + 128, 64),
        ("raw", 0, width),
        ("raw", (steps + 1) * width, (ROWS - steps - 1) * width),
    ]
    if not publish:
        exact = [("state", 0, total)] + exact[2:]
    return constants + scenario(
        name,
        buffers,
        inputs,
        dict(raw=raw),
        command,
        init=state_init(heads, total, zero_initial),
        oracle=oracle,
        approximate=("state", "raw"),
        exact=exact,
        benchmark=steps == 3 and publish and not continuation,
    )


def shortconv_case(taps, width, active, fresh, repeat=1):
    history_rows = taps - 1
    state_size = history_rows * width + 128
    name = f"shortconv{taps}_w{width}_n{active}_f{int(fresh)}_r{repeat}"
    bcx = [((i * 7) % 29 - 14) / 16.0 for i in range(ROWS * 3 * width)]
    weights = [((i * 3) % 11 - 5) / 32.0 for i in range(width * taps)]
    seed = [POISON] * state_size
    for r in range(history_rows):
        for c in range(width):
            seed[64 + r * width + c] = ((r * 5 + c * 3) % 17 - 8) / 8.0
    expected = seed.copy()
    output = [0.0] * (ROWS * width)

    def sample(t, c):
        if t < 0:
            return 0.0 if fresh else seed[64 + (t + history_rows) * width + c]
        return f32(bcx[(t * 3) * width + c] * bcx[(t * 3 + 2) * width + c])

    for t in range(active):
        for c in range(width):
            terms = [
                weights[c * taps + k] * sample(t + k - history_rows, c)
                for k in range(taps)
            ]
            # Dyadic witnesses are exactly representable; this independent causal
            # sum therefore also witnesses the provider's ordered F32 FMA chain.
            output[t * width + c] = f32(bcx[(t * 3 + 1) * width + c] * math.fsum(terms))
    if active:
        for r in range(history_rows):
            for c in range(width):
                expected[64 + r * width + c] = sample(active - history_rows + r, c)
    control = [-7] * 9
    control[4:9] = [active, 0 if fresh else 37, 0, 0, 0]
    inputs = dict(
        count=[active, 0, 0], epoch=control, input=bcx, weight=weights, seed=seed
    )
    buffers = [
        (r, "i32" if r in ["count", "epoch"] else "f32", len(v))
        for r, v in inputs.items()
    ]
    buffers += [("state", "f32", state_size), ("output", "f32", ROWS * width)]
    command = f"""  %size=index.constant {state_size}:index
  %rows=index.constant {ROWS}:index
  %width=index.constant {width}:index
  %ho=index.constant {ORIGIN}:offset
  %co=index.constant 16:offset
"""
    call = "  kernel.launch @stateful.copy_f32[%size](%size,%seed,%state):[index](index,buffer,buffer)\n"
    if taps == 7:
        call += "  kernel.launch @llm.convolution.shortconv7[%rows,%width](%rows,%width,%ho,%co,%count,%epoch,%input,%weight,%state,%output):[index,index](index,index,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\n"
    else:
        call += "  command.launch @llm.convolution.shortconv3[%rows,%ho,%co](%count,%epoch,%input,%weight,%state,%output):[index,offset,offset](buffer,buffer,buffer,buffer,buffer,buffer)\n"
    command += call * repeat
    return scenario(
        name,
        buffers,
        inputs,
        dict(state=expected, output=output),
        command,
        exact=(
            [("output", active * width, (ROWS - active) * width)]
            if active < ROWS
            else []
        ),
        benchmark=active == 3 and not fresh,
    )


def conv_oracle(input_rows, weights, history, steps, qkv_size, publish):
    """Direct chronological indexing, independent of thread/channel ownership."""
    output = [POISON] * (ROWS * qkv_size)
    inverse = [POISON] * (ROWS * 32)
    expected = history.copy()

    def sample(t, c):
        return (
            history[64 + 3 * c + t + 3] if t < 0 else input_rows[(t + 1) * qkv_size + c]
        )

    for t in range(steps):
        for c in range(qkv_size):
            terms = [sample(t + k - 3, c) * weights[c * 4 + k] for k in range(4)]
            convolved = f32(f32(terms[0] + terms[1]) + f32(terms[2] + terms[3]))
            output[(t + 1) * qkv_size + c] = f32(silu(convolved))
        for h in range(16):
            for part in range(2):
                base = (t + 1) * qkv_size + part * 2048 + h * 128
                norm = math.sqrt(math.fsum(v * v for v in output[base : base + 128]))
                inverse[(t + 1) * 32 + h * 2 + part] = f32(1.0 / max(norm, 0.000001))
    if publish:
        writer = qkv_size * 3 + 128
        for c in range(qkv_size):
            for j in range(3):
                expected[writer + 3 * c + j] = sample(steps - 3 + j, c)
    return output, inverse, expected


def conv_case(heads, steps, publish=True, repeat=1):
    qkv_size = 4096 + heads * 128
    history_elements = qkv_size * 3
    total = history_elements * 2 + 192
    name = f"gdn{heads}_conv_n{steps}_p{int(publish)}_r{repeat}"
    inputs = [((i * 7) % 31 - 15) / 16.0 for i in range(ROWS * qkv_size)]
    weights = [((i * 3) % 13 - 6) / 32.0 for i in range(qkv_size * 4)]
    seed = [POISON] * total
    for c in range(qkv_size):
        for j in range(3):
            seed[64 + c * 3 + j] = ((c * 5 + j * 7) % 17 - 8) / 8.0
    output, inverse, history = conv_oracle(
        inputs, weights, seed, steps, qkv_size, publish
    )
    control = [-7] * 8
    control[4] = steps
    ins = dict(control=control, input=inputs, weight=weights, seed=seed)
    buffers = [(r, "i32" if r == "control" else "f32", len(v)) for r, v in ins.items()]
    buffers += [
        ("state", "f32", total),
        ("qkv", "f32", ROWS * qkv_size),
        ("inverse", "f32", ROWS * 32),
    ]
    command = f"""  %n=index.constant {total}:index
  %control_origin=index.constant 16:offset
  %begin=index.constant 1:index
  %source=index.constant {ORIGIN}:offset
  %writer=index.constant {ORIGIN+history_elements*4+256}:offset
  %publish=scalar.constant {str(publish).lower()}:i1
"""
    call = "  kernel.launch @stateful.copy_f32[%n](%n,%seed,%state):[index](index,buffer,buffer)\n"
    call += "  kernel.launch @stateful.gdn.conv[%publish](%publish,%control,%input,%weight,%state,%qkv,%inverse,%control_origin,%begin,%source,%writer):[i1](i1,buffer,buffer,buffer,buffer,buffer,buffer,offset,index,offset,offset)\n"
    exact = [
        ("state", 0, history_elements + 128),
        ("state", 2 * history_elements + 128, 64),
        ("qkv", 0, qkv_size),
        ("qkv", (steps + 1) * qkv_size, (ROWS - steps - 1) * qkv_size),
        ("inverse", 0, 32),
        ("inverse", (steps + 1) * 32, (ROWS - steps - 1) * 32),
    ]
    if not publish:
        exact[0:2] = [("state", 0, total)]
    return scenario(
        name,
        buffers,
        ins,
        dict(state=history, qkv=output, inverse=inverse),
        command + call * repeat,
        approximate=("qkv", "inverse"),
        exact=exact,
        benchmark=steps == 3 and publish,
    )


def complete_case(heads, repeat=1):
    """Complete numerical GDN tail, excluding projections and FFN.

    Last-tap conv admits one-hot normalized Q/K, preserving the independent
    closed form while exercising real conv, inverse norms and norm/gate.
    """
    steps = 3
    width, qkv_size, elements = heads * 128, 4096 + heads * 128, heads * 16384
    total = 2 * elements + 192
    history_size = qkv_size * 6 + 192
    name = f"gdn{heads}_complete_r{repeat}"
    bcx = [0.0] * (ROWS * qkv_size)
    for t in range(steps):
        for h in range(16):
            bcx[(t + 1) * qkv_size + h * 128 + h] = 1.0
            bcx[(t + 1) * qkv_size + 2048 + h * 128 + h] = 1.0
        for h in range(heads):
            for c in range(128):
                bcx[(t + 1) * qkv_size + 4096 + h * 128 + c] = value_at(t, h, c)
    weights = [0.0, 0.0, 0.0, 1.0] * qkv_size
    history_seed = [POISON] * history_size
    # Prepared clean conv state, restored inside every measured invocation.
    history_seed[64 : 64 + qkv_size * 3] = [0.0] * (qkv_size * 3)
    qkv, inverse, history = conv_oracle(
        bcx, weights, history_seed, steps, qkv_size, True
    )
    raw = [0.0] * (ROWS * width)
    for t in range(steps):
        for h in range(heads):
            for c in range(128):
                raw[(t + 1) * width + h * 128 + c] = f32(
                    selected_state(t + 1, h, c, True) / math.sqrt(128)
                )
    gamma = [0.5 + c / 256.0 for c in range(128)]
    z = [0.125] * (ROWS * width)
    output = [0.0] * (ROWS * width)
    for t in range(steps):
        for h in range(heads):
            start = (t + 1) * width + h * 128
            values = raw[start : start + 128]
            rms = math.sqrt(math.fsum(v * v for v in values) / 128.0 + 0.000001)
            for c, v in enumerate(values):
                output[start + c] = f32(v / rms * gamma[c] * silu(0.125))
    control = [-7] * 8
    control[4] = steps
    ins = dict(
        control=control,
        input=bcx,
        conv_weight=weights,
        history_seed=history_seed,
        alpha=[0.0] * (ROWS * heads),
        beta=[0.0] * (ROWS * heads),
        a=[-1.0] * heads,
        bias=[0.0] * heads,
        gamma=gamma,
        z=z,
    )
    buffers = [(r, "i32" if r == "control" else "f32", len(v)) for r, v in ins.items()]
    buffers += [
        ("seed", "f32", total),
        ("state", "f32", total),
        ("history", "f32", history_size),
        ("qkv", "f32", ROWS * qkv_size),
        ("inverse", "f32", ROWS * 32),
        ("raw", "f32", ROWS * width),
        ("output", "f32", ROWS * width),
    ]
    command = f"""  %n=index.constant {total}:index
  %hn=index.constant {history_size}:index
  %rows=index.constant {ROWS}:index
  %co=index.constant 16:offset
  %begin=index.constant 1:index
  %source=index.constant {ORIGIN}:offset
  %writer=index.constant {ORIGIN+elements*4+256}:offset
  %hwriter=index.constant {ORIGIN+qkv_size*12+256}:offset
  %publish=scalar.constant true:i1
  %epsilon=scalar.constant 0.000001:f32
"""
    call = "  kernel.launch @stateful.copy_f32[%n](%n,%seed,%state):[index](index,buffer,buffer)\n"
    call += "  kernel.launch @stateful.copy_f32[%hn](%hn,%history_seed,%history):[index](index,buffer,buffer)\n"
    call += "  kernel.launch @stateful.gdn.conv[%publish](%publish,%control,%input,%conv_weight,%history,%qkv,%inverse,%co,%begin,%source,%hwriter):[i1](i1,buffer,buffer,buffer,buffer,buffer,buffer,offset,index,offset,offset)\n"
    call += "  kernel.launch @qwen08_gdn_clear_raw[%rows](%rows,%raw):[index](index,buffer)\n"
    call += "  kernel.launch @stateful.gdn.recurrent[%publish](%publish,%control,%qkv,%inverse,%alpha,%beta,%a,%bias,%state,%raw,%co,%begin,%source,%writer):[i1](i1,buffer,buffer,buffer,buffer,buffer,buffer,buffer,buffer,buffer,offset,index,offset,offset)\n"
    call += "  kernel.launch @qwen38_gdn_norm_gate_prefill[%rows](%rows,%epsilon,%raw,%gamma,%z,%output):[index](index,f32,buffer,buffer,buffer,buffer)\n"
    constants, oracle = state_expected(heads, total, steps, True, True, name)
    exact = [
        ("state", 0, elements + 128),
        ("state", 2 * elements + 128, 64),
        ("raw", 0, width),
        ("raw", 4 * width, 4 * width),
        ("output", 0, width),
        ("output", 4 * width, 4 * width),
    ]
    return constants + scenario(
        name,
        buffers,
        ins,
        dict(history=history, qkv=qkv, inverse=inverse, raw=raw, output=output),
        command + call * repeat,
        init=state_init(heads, total),
        oracle=oracle,
        approximate=("state", "qkv", "inverse", "raw", "output"),
        exact=exact,
        benchmark=True,
    )


def emit(family):
    text = (
        "// Copyright 2026 AMD ROCm Software\n// SPDX-License-Identifier: MIT\n"
        + DECLARATIONS
    )
    if family.startswith("gdn"):
        heads = int(family[3:])
        text += profile(heads)
        for steps, publish, continuation, repeat in (
            [
                (1, True, False, 1),
                (3, True, False, 1),
                (5, True, True, 1),
                (3, False, False, 1),
                (3, True, False, 2),
            ]
            if heads == 16
            else [(3, True, True, 1)]
        ):
            text += recurrence_case(heads, steps, publish, continuation, repeat)
        text += conv_case(heads, 3)
        if heads == 16:
            text += recurrence_case(heads, 1, zero_initial=True)
            text += conv_case(heads, 1, False)
            text += conv_case(heads, 3, True, 2)
            text += complete_case(heads)
            text += complete_case(heads, 2)
    elif family == "shortconv":
        for taps, width in [(7, 256), (7, 2048), (3, 2048)]:
            for active, fresh, repeat in [
                (0, False, 1),
                (1, True, 1),
                (1, False, 1),
                (3, False, 1),
                (8, True, 1),
                (3, False, 2),
            ]:
                text += shortconv_case(taps, width, active, fresh, repeat)
    else:
        raise ValueError(family)
    return text


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(emit(sys.argv[1]))
