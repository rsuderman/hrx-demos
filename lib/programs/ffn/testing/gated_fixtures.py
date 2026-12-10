#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Canonical paired Q4 dots: independent logical anchors and exact GPU parity."""

import importlib.util
import sys
from pathlib import Path

helper, destination = sys.argv[1:]
spec = importlib.util.spec_from_file_location("fixture_helpers", helper)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
h.out.clear()
h.emit("// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n")
sys.path.insert(0, str(Path(__file__).parents[2] / "projection/testing/matrix"))
from preparation_subjects_fixtures import scenario, bytes_of, bitwise_equal_kernel
from canonical_fixtures import encoded_weight, fixture_config

h.emit(fixture_config(tokens=512, groups=16384))
h.emit(
    """kernel.decl @ggml_quantize_q8_1_x4_f32(%R:index,%K:index) launch(%C:index,%K:index,%input:buffer,%packed:buffer)
kernel.decl @ggml_linear_q4k_q8_1_x4(%R:index,%K:index,%N:index) launch(%C:index,%K:index,%N:index,%packed:buffer,%weight:buffer,%output:buffer)
kernel.decl @llm.projection.q4k_swiglu(%R:index,%K:index,%N:index) launch(%C:index,%K:index,%N:index,%packed:buffer,%gate:buffer,%up:buffer,%output:buffer)
kernel.decl @llm.projection.q4k_swiglu_active(%R:index,%K:index,%N:index) launch(%C:index,%K:index,%N:index,%count:buffer,%packed:buffer,%gate:buffer,%up:buffer,%output:buffer)
kernel.decl @ggml_linear_q5k_q8_1_x4(%R:index,%K:index,%N:index) launch(%C:index,%K:index,%N:index,%packed:buffer,%weight:buffer,%output:buffer)
kernel.decl @ggml_linear_q6k_q8_1_x4(%R:index,%K:index,%N:index) launch(%C:index,%K:index,%N:index,%packed:buffer,%weight:buffer,%output:buffer)
kernel.decl @llm.projection.canonical_swiglu(%gt:index,%ut:index,%R:index,%K:index,%N:index) launch(%gt:index,%ut:index,%C:index,%K:index,%N:index,%packed:buffer,%gate:buffer,%up:buffer,%output:buffer)
kernel.decl @llm_ffn_swiglu_f32_prefill(%R:index,%N:index) launch(%N:index,%C:index,%gate:buffer,%up:buffer,%output:buffer)
"""
)

# Capacity may exceed the launched rows. The untouched tail and both guards
# remain sentinels; non-power-of-two K exercises the dot helper's block tail.
for case, (R, C, K, N, GT, UT) in enumerate(
    [
        (1, 1, 256, 256, 12, 12),
        (1, 1, 1024, 3072, 12, 12),
        (1, 4, 768, 256, 12, 12),
        (4, 4, 1024, 256, 12, 12),
        (16, 16, 2560, 256, 12, 12),
        (1, 512, 1024, 3584, 12, 12),
        (1, 4, 5120, 17408, 12, 12),
        (1, 1, 256, 512, 12, 12),
        (1, 1, 256, 13, 12, 12),
        (1, 1, 256, 256, 13, 13),
        (1, 1, 256, 256, 12, 13),
        (1, 1, 256, 256, 13, 12),
        (1, 1, 256, 256, 12, 14),
        (1, 1, 256, 256, 14, 12),
        (1, 1, 256, 256, 14, 14),
        (1, 1, 1024, 3584, 13, 13),
        (4, 4, 256, 256, 13, 13),
        (3, 4, 256, 256, 13, 12),
        (4, 4, 256, 256, 14, 12),
    ]
):
    name = (
        f"paired_q4_r{R}_c{C}_k{K}_n{N}"
        if GT == UT == 12
        else f"paired_canonical_g{GT}_u{UT}_r{R}_k{K}_n{N}"
    )
    W, P, O = (
        K
        * N
        // 256
        * max({12: 144, 13: 176, 14: 210}[GT], {12: 144, 13: 176, 14: 210}[UT]),
        C * K // 128 * 144,
        C * N,
    )
    args = "%input:buffer,%gate:buffer,%up:buffer,%output:buffer"
    tensor_types = f"tensor<{C*K}xf32>,tensor<{W}xi8>,tensor<{W}xi8>,tensor<{O}xf32>"
    body = h.prefix() + h.input_body(R, K, True).replace(
        "0.9921875", "0.0" if N == 512 else "0.9921875"
    )
    body += h.weight_body(GT, K, "gate", "gate", "g")
    body += h.weight_body(UT, K, "up", "up", "u")
    h.kernel(name + ".init", N, "%input:buffer,%gate:buffer,%up:buffer", body)
    h.reference(
        name + ".init",
        N,
        "%input:buffer,%gate:buffer,%up:buffer",
        f"    func.call @{name}.init.body(%channel,%input,%gate,%up) : (index,buffer,buffer,buffer) -> ()",
    )
    _, anchors, _ = h.ffn_anchors(R, K, N)
    if N == 512:
        anchors = [[0.0] * 4 for _ in range(R)]
    h.kernel(
        "test.expected." + name,
        N,
        "%output:buffer",
        h.prefix() + h.store_pattern(R, N, "output", anchors, "out"),
    )
    h.reference(
        name,
        N,
        args,
        f"    func.call @test.expected.{name}.body(%channel,%output) : (index,buffer) -> ()",
    )
    constants = f"""  %R = index.constant {R} : index
  %C = index.constant {C} : index
  %K = index.constant {K} : index
  %N = index.constant {N} : index
  %pb = index.constant {P} : offset
  %ob = index.constant {O*4} : offset
  %packed = buffer.alloca<global> align(256) %pb : buffer
  kernel.launch @ggml_quantize_q8_1_x4_f32[%R,%K](%C,%K,%input,%packed) : [index,index](index,index,buffer,buffer)
"""
    fused = "  kernel.launch @llm.projection.q4k_swiglu[%R,%K,%N](%C,%K,%N,%packed,%gate,%up,%output) : [index,index,index](index,index,index,buffer,buffer,buffer,buffer)\n"
    separate = f"""  %g = buffer.alloca<global> align(256) %ob : buffer
  %u = buffer.alloca<global> align(256) %ob : buffer
  kernel.launch @ggml_linear_q{ {12:4,13:5,14:6}[GT] }k_q8_1_x4[%R,%K,%N](%C,%K,%N,%packed,%gate,%g) : [index,index,index](index,index,index,buffer,buffer,buffer)
  kernel.launch @ggml_linear_q{ {12:4,13:5,14:6}[UT] }k_q8_1_x4[%R,%K,%N](%C,%K,%N,%packed,%up,%u) : [index,index,index](index,index,index,buffer,buffer,buffer)
  kernel.launch @llm_ffn_swiglu_f32_prefill[%R,%N](%N,%C,%g,%u,%output) : [index,index](index,index,buffer,buffer,buffer)
"""
    if (GT, UT) != (12, 12):
        fused = f"  %gt = index.constant {GT} : index\n  %ut = index.constant {UT} : index\n  kernel.launch @llm.projection.canonical_swiglu[%gt,%ut,%R,%K,%N](%gt,%ut,%C,%K,%N,%packed,%gate,%up,%output) : [index,index,index,index,index](index,index,index,index,index,buffer,buffer,buffer,buffer)\n"
    if GT == UT == 12 and R == C == 1 and K <= 1024 and N % 256 == 0:
        for active in (-1, 0, 1, 2):
            guarded = name + ".count_" + str(active).replace("-", "neg")
            h.emit(f"""command.def @{guarded}() launch({args},%count:buffer) {{
{constants}  kernel.launch @llm.projection.q4k_swiglu_active[%R,%K,%N](%C,%K,%N,%count,%packed,%gate,%up,%output) : [index,index,index](index,index,index,buffer,buffer,buffer,buffer,buffer)
  command.return
}}
func.def @{guarded}.expected({args},%count:buffer) {{
  %o = index.constant 0 : offset
  %zero = index.constant 0 : index
  %cv = buffer.view %count[%o] : buffer -> view<3xi32>
  %n32 = view.load %cv[%zero] : view<3xi32> -> i32
  %n = index.cast %n32 : i32 to index
  %live = index.cmp ult, %zero, %n : index
  scf.if %live {{
    func.call @reference.{name}(%input,%gate,%up,%output) : (buffer,buffer,buffer,buffer) -> ()
  }}
  func.return
}}
check.scenario @{guarded}.check {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %input = check.generate.fill value(-77.0) : tensor<{K}xf32>
    %gate = check.generate.fill value(0) : tensor<{W}xi8>
    %up = check.generate.fill value(0) : tensor<{W}xi8>
    %owner = check.generate.fill value(-991.0) : tensor<{N+8}xf32>
    %output = check.tensor.view %owner offset(16) : tensor<{N+8}xf32> -> tensor<{N}xf32>
    %count = check.generate.fill value({active}) : tensor<3xi32>
    check.generate<@reference.{name}.init>(%input,%gate,%up) : (tensor<{K}xf32>,tensor<{W}xi8>,tensor<{W}xi8>) -> ()
    check.compare<@{guarded},@{guarded}.expected>(%input,%gate,%up,%output,%count) : (tensor<{K}xf32>,tensor<{W}xi8>,tensor<{W}xi8>,tensor<{N}xf32>,tensor<3xi32>) -> () {{
      check.expect.approximate actual(%owner) expected(%owner) atol(0.0001) rtol(0.0001) nan(same) : tensor<{N+8}xf32>,tensor<{N+8}xf32>
      check.expect.bitwise actual(%input) expected(%input) : tensor<{K}xf32>
      check.expect.bitwise actual(%gate) expected(%gate) : tensor<{W}xi8>
      check.expect.bitwise actual(%up) expected(%up) : tensor<{W}xi8>
      check.expect.bitwise actual(%count) expected(%count) : tensor<3xi32>
    }}
  }}
  check.return
}}
""")
    routes = ["fused"] if N == 13 else ["fused", "baseline"]
    for route in routes:
        h.emit(
            f"command.def @{name}.{route}() launch({args}) {{\n"
            + constants
            + (fused if route == "fused" else separate)
            + "  command.return\n}\n"
        )
        h.emit(f"""check.scenario @{name}_{route} {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %input_owner = check.generate.fill value(-77.0) : tensor<{C*K+8}xf32>
    %input = check.tensor.view %input_owner offset(16) : tensor<{C*K+8}xf32> -> tensor<{C*K}xf32>
    %gate_owner = check.generate.fill value(0) : tensor<{W+512}xi8>
    %gate = check.tensor.view %gate_owner offset(256) : tensor<{W+512}xi8> -> tensor<{W}xi8>
    %up_owner = check.generate.fill value(0) : tensor<{W+512}xi8>
    %up = check.tensor.view %up_owner offset(256) : tensor<{W+512}xi8> -> tensor<{W}xi8>
    %owner = check.generate.fill value(-99.0) : tensor<{O+8}xf32>
    %output = check.tensor.view %owner offset(16) : tensor<{O+8}xf32> -> tensor<{O}xf32>
    check.generate<@reference.{name}.init>(%input,%gate,%up) : (tensor<{C*K}xf32>,tensor<{W}xi8>,tensor<{W}xi8>) -> ()
    check.compare<@{name}.{route},@reference.{name}>(%input,%gate,%up,%output) : ({tensor_types}) -> () {{
      check.expect.approximate actual(%owner) expected(%owner) atol(0.0001) rtol(0.0001) nan(same) : tensor<{O+8}xf32>,tensor<{O+8}xf32>
      check.expect.bitwise actual(%input_owner) expected(%input_owner) : tensor<{C*K+8}xf32>
      check.expect.bitwise actual(%gate_owner) expected(%gate_owner) : tensor<{W+512}xi8>
      check.expect.bitwise actual(%up_owner) expected(%up_owner) : tensor<{W+512}xi8>
    }}
  }}
  check.return
}}
check.benchmark<@{name}_{route}> @bench_{name}_{route}
""")
    if N == 13:
        continue
    # Both numerical producers run on the GPU. A separate integer-only checker
    # compares every activated F32 bit; the VM oracle requires zero mismatches.
    h.kernel(
        name + ".compare",
        N,
        "%lhs:buffer,%rhs:buffer,%flags:buffer",
        h.prefix()
        + f"""  %lhs_v = buffer.view %lhs[%origin] : buffer -> view<{R}x{N}xi32>
  %rhs_v = buffer.view %rhs[%origin] : buffer -> view<{R}x{N}xi32>
  %flags_v = buffer.view %flags[%origin] : buffer -> view<{R}x{N}xi32>
  %end = index.constant {R} : index
  scf.for %r = [%zero to %end step %one] {{
    %a = view.load %lhs_v[%r,%channel] : view<{R}x{N}xi32> -> i32
    %b = view.load %rhs_v[%r,%channel] : view<{R}x{N}xi32> -> i32
    %different = scalar.cmpi ne, %a, %b : i32
    %flag = scalar.extui %different : i1 to i32
    view.store %flag, %flags_v[%r,%channel] : i32, view<{R}x{N}xi32>
  }}""",
    )
    h.emit(f"""command.def @{name}.parity() launch({args},%flags:buffer) {{
{constants}  %baseline = buffer.alloca<global> align(256) %ob : buffer
{fused}{separate.replace("%output", "%baseline")}  kernel.launch @{name}.compare(%output,%baseline,%flags) : (buffer,buffer,buffer)
  command.return
}}
func.def @{name}.parity_expected({args},%flags:buffer) {{
  %o = index.constant 0 : offset
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %end = index.constant {R*N} : index
  %z = scalar.constant 0 : i32
  %f = buffer.view %flags[%o] : buffer -> view<{R*N}xi32>
  scf.for %i = [%zero to %end step %one] {{
    view.store %z,%f[%i] : i32,view<{R*N}xi32>
  }}
  func.return
}}
check.scenario @{name}_parity {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %input = check.generate.fill value(-77.0) : tensor<{C*K}xf32>
    %gate = check.generate.fill value(0) : tensor<{W}xi8>
    %up = check.generate.fill value(0) : tensor<{W}xi8>
    %output = check.generate.fill value(-99.0) : tensor<{O}xf32>
    %flags = check.generate.fill value(-1) : tensor<{R*N}xi32>
    check.generate<@reference.{name}.init>(%input,%gate,%up) : (tensor<{C*K}xf32>,tensor<{W}xi8>,tensor<{W}xi8>) -> ()
    check.compare<@{name}.parity,@{name}.parity_expected>(%input,%gate,%up,%output,%flags) : ({tensor_types},tensor<{R*N}xi32>) -> () {{
      check.expect.bitwise actual(%flags) expected(%flags) : tensor<{R*N}xi32>
    }}
  }}
  check.return
}}
""")
# Reuse the existing guarded scenario/witness helpers for caller-contract tests.
h.emit(bitwise_equal_kernel("q5.contract.equal"))
h.emit(
    "template.decl @llm.ffn.swiglu_packed(%policy:index,%R:index,%C:index,%K:index,%N:index,%gt:index,%ut:index,%gb:index,%ub:index,%begin:index,%fixed:i32,%origin:offset,%count:buffer,%packed:buffer,%gate:view<[%gb]xi8>,%up:view<[%ub]xi8>,%output:buffer)\n"
)
for capacity in (1, 512):
    width, columns = 1024, 256
    wire, _ = encoded_weight(13, width, columns)
    for raw in (0, 1, -1, 513):
        for value in (0.0, 1.0):
            label = f"q5_contract_c{capacity}_n{'neg' if raw<0 else raw}_v{int(value)}"
            count_bytes = bytes_of([raw, 0, 0], "i")
            buffers = [
                ("input", "f32", capacity * width, str(value)),
                ("count", "i32", 3, "0"),
                ("gate", "i8", len(wire), "0"),
                ("up", "i8", len(wire), "0"),
                ("candidate", "f32", capacity * columns, "-991.0"),
                ("baseline", "f32", capacity * columns, "-991.0"),
                ("flags", "i32", 256, "0"),
            ]
            command = f"""  %R = index.constant 1 : index
  %C = index.constant {capacity} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %tag = index.constant 13 : index
  %policy = index.constant 1 : index
  %wb = index.constant {len(wire)} : index
  %zero = index.constant 0 : index
  %o = index.constant 0 : offset
  %fixed = scalar.constant -1 : i32
  %pb = index.constant {capacity*width//128*144} : offset
  %ob = index.constant {capacity*columns*4} : offset
  %packed = buffer.alloca<global> align(256) %pb : buffer
  %g = buffer.alloca<global> align(256) %ob : buffer
  %u = buffer.alloca<global> align(256) %ob : buffer
  %gw = buffer.view %gate[%o] : buffer -> view<[%wb]xi8>
  %uw = buffer.view %up[%o] : buffer -> view<[%wb]xi8>
  kernel.launch @ggml_quantize_q8_1_x4_f32[%R,%K](%C,%K,%input,%packed) : [index,index](index,index,buffer,buffer)
  template.apply<@llm.ffn.swiglu_packed>(%policy,%R,%C,%K,%N,%tag,%tag,%wb,%wb,%zero,%fixed,%o,%count,%packed,%gw,%uw,%candidate) : (index,index,index,index,index,index,index,index,index,index,i32,offset,buffer,buffer,view<[%wb]xi8>,view<[%wb]xi8>,buffer)
  kernel.launch @ggml_linear_q5k_q8_1_x4[%R,%K,%N](%C,%K,%N,%packed,%gate,%g) : [index,index,index](index,index,index,buffer,buffer,buffer)
  kernel.launch @ggml_linear_q5k_q8_1_x4[%R,%K,%N](%C,%K,%N,%packed,%up,%u) : [index,index,index](index,index,index,buffer,buffer,buffer)
  kernel.launch @llm_ffn_swiglu_f32_prefill[%R,%N](%N,%C,%g,%u,%baseline) : [index,index](index,index,buffer,buffer,buffer)
  %bytes = index.constant {capacity*columns*4} : index
  kernel.launch @q5.contract.equal[%bytes](%bytes,%candidate,%baseline,%flags) : [index](index,buffer,buffer,buffer)
"""
            h.emit(
                scenario(
                    label,
                    buffers,
                    {"gate": wire, "up": wire, "count": count_bytes},
                    {"flags": bytes_of([1] * 256, "i")},
                    command,
                    unchecked=("candidate", "baseline"),
                )
            )

Path(destination).write_text("".join(h.out))
