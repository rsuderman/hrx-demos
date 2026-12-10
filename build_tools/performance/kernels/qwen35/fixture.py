#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Emit a checked Qwen3.5-0.8B canonical multirow gate/up prefill workload.

This authors a known serving boundary; it does not infer benchmarks from IR.
Generated data is an independent correctness witness, never model performance.
"""

import argparse
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct

ROWS, CAPACITY, K, N = 128, 512, 1024, 3584
WEIGHT_BYTES = K * N // 256 * 144
PACKED_BYTES = CAPACITY * K // 128 * 144
SCENARIO = "qwen35_prefill_r128_c512_k1024_n3584"
ROOT = Path(__file__).resolve().parents[4]


def helpers(path=None):
    path = path or ROOT / "lib/kernels/qwen/testing/common/fixture_helpers.py"
    spec = importlib.util.spec_from_file_location("fixture_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.out.clear()
    return module


def anchors(h):
    # The input's 32-element groups repeat +1,+2,-3,+4,+5,+6,-7,+8.
    # Their mean is exactly2. Per-group canonical Q8 is lossless here:
    # code=+/-127, scale=(row+1)*group/128 (representable in F16).
    # Encoded Q4 gate/up coefficients are (channelmod4+1)/4096 and
    # (4-channelmod4)/8192, respectively. No actual packed bytes are read.
    values = []
    for row in range(ROWS):
        total = (row + 1) * (127 / 128) * K * 2
        channels = []
        for channel in range(4):
            gate = h.f32(total * (channel + 1) / 4096)
            up = h.f32(total * (4 - channel) / 8192)
            channels.append(h.f32(h.f32(gate / (1 + math.exp(-gate))) * up))
        values.append(channels)
    return values


def declarations():
    # Same public authored template as lib/kernels/qwen/ffn/children.loom.
    # Final compilation resolves every config in the merged packed-provider
    # closure, including unused formats, before pruning the selected Q4 route.
    capacities = "".join(
        f"config.def @ggml.linear_{tag}_q8_1_x4.token_capacity = {CAPACITY} : index\n"
        f"config.def @ggml.linear_{tag}_q8_1_x4.output_capacity = {N} : index\n"
        for tag in (
            "q4k",
            "q5k",
            "q6k",
            "q8_0",
            "q5_0",
            "q4_0",
            "q4_1",
            "iq4_xs",
            "iq4_nl",
            "iq3_s",
            "q3k",
        )
    )
    return (
        """// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
// Synthetic correctness witness unless external NPY inputs are explicitly used.
"""
        + capacities
        + """config.def @ggml.quantize_q8_1_x4.group_capacity = 4096 : index

template.decl @llm.ffn.gate_up_prefill(%hidden_size: index, %ffn_size: index, %use_generic_quantized_projections: i1, %use_mmvq_compat: i1, %ffn_gate_is_q4: i1, %ffn_gate_is_q6: i1, %token_count: index, %token_capacity: index, %schedule_token_count: index, %projection_row_origin: index, %projection_count_origin: offset, %uses_m4: i1, %m4_token_count: index, %shape_ffn_capacity_bytes: index, %shape_ffn_gate_weight_bytes: index, %shape_ffn_up_weight_bytes: index, %shape_hidden_q8_capacity_bytes: index, %shape_hidden_q8_depth4_bytes: index, %ffn_gate_weight: view<[%shape_ffn_gate_weight_bytes]xi8>, %ffn_up_weight: view<[%shape_ffn_up_weight_bytes]xi8>, %post_normalized: buffer, %control: buffer, %swiglu: buffer)
"""
    )


def subject():
    return f"""command.def @{SCENARIO}.subject() launch(%input:buffer,%gate:buffer,%up:buffer,%count:buffer,%output:buffer) {{
  %origin = index.constant 0 : offset
  %zero = index.constant 0 : index
  %R = index.constant {ROWS} : index
  %C = index.constant {CAPACITY} : index
  %K = index.constant {K} : index
  %N = index.constant {N} : index
  %ffn_bytes = index.constant {CAPACITY*N*4} : index
  %weight_bytes = index.constant {WEIGHT_BYTES} : index
  %packed_bytes = index.constant {PACKED_BYTES} : index
  %yes = scalar.constant true : i1
  %no = scalar.constant false : i1
  %g = buffer.view %gate[%origin] : buffer -> view<{WEIGHT_BYTES}xi8>
  %u = buffer.view %up[%origin] : buffer -> view<{WEIGHT_BYTES}xi8>
  template.apply<@llm.ffn.gate_up_prefill>(%K,%N,%yes,%no,%yes,%no,%R,%C,%R,%zero,%origin,%no,%R,%ffn_bytes,%weight_bytes,%weight_bytes,%packed_bytes,%packed_bytes,%g,%u,%input,%count,%output) : (index,index,i1,i1,i1,i1,index,index,index,index,offset,i1,index,index,index,index,index,index,view<{WEIGHT_BYTES}xi8>,view<{WEIGHT_BYTES}xi8>,buffer,buffer,buffer)
  command.return
}}
"""


def synthetic(h):
    h.emit(declarations())
    h.kernel(
        SCENARIO + ".init",
        N,
        "%input:buffer,%gate:buffer,%up:buffer",
        h.prefix()
        + h.input_body(ROWS, K, whole=False)
        + h.weight_body(12, K, "gate", "gate", "g")
        + h.weight_body(12, K, "up", "up", "u"),
    )
    h.reference(
        SCENARIO + ".init",
        N,
        "%input:buffer,%gate:buffer,%up:buffer",
        f"    func.call @{SCENARIO}.init.body(%channel,%input,%gate,%up) : (index,buffer,buffer,buffer) -> ()",
    )
    h.kernel(
        "test.expected." + SCENARIO,
        N,
        "%output:buffer",
        h.prefix() + h.store_pattern(ROWS, N, "output", anchors(h), "out"),
    )
    h.reference(
        SCENARIO,
        N,
        "%input:buffer,%gate:buffer,%up:buffer,%count:buffer,%output:buffer",
        f"    func.call @test.expected.{SCENARIO}.body(%channel,%output) : (index,buffer) -> ()",
    )
    h.emit(subject())
    h.emit(scenario(None))
    return "".join(h.out)


def npy_contract(path, dtype, shape):
    """Reject pickle/object, wrong layout, nonfinite floats or truncated data."""
    with path.open("rb") as stream:
        if stream.read(6) != b"\x93NUMPY":
            raise ValueError(f"{path}: not NPY")
        version = stream.read(2)
        if version == b"\x01\x00":
            header_size = struct.unpack("<H", stream.read(2))[0]
        elif version == b"\x02\x00":
            header_size = struct.unpack("<I", stream.read(4))[0]
        else:
            raise ValueError(f"{path}: supported NPY versions are1/2")
        if header_size > 65536:
            raise ValueError(f"{path}: oversized NPY header")
        header = ast.literal_eval(stream.read(header_size).decode("latin1"))
        if (header["descr"], header["shape"], header["fortran_order"]) != (
            dtype,
            shape,
            False,
        ):
            raise ValueError(f"{path}: expected contiguous {dtype}{shape}")
        expected_bytes = math.prod(shape) * (4 if dtype == "<f4" else 1)
        if path.stat().st_size != stream.tell() + expected_bytes:
            raise ValueError(f"{path}: truncated or trailing NPY payload")
        if dtype == "<f4":
            values = [x[0] for x in struct.iter_unpack("<f", stream.read())]
            if not all(math.isfinite(x) for x in values):
                raise ValueError(f"{path}: floats must be finite")
            if path.name == "input.npy" and min(values) == max(values):
                raise ValueError("External activation input must be nonuniform")


def external_inputs(directory):
    directory = directory.resolve()
    metadata = json.loads((directory / "provenance.json").read_text())
    for key in ["source", "oracle", "numeric_policy", "files"]:
        if not metadata.get(key):
            raise ValueError(f"provenance.json requires {key}")
    if metadata["numeric_policy"] != "canonical-q8_1_x4-q4k-f32-swiglu":
        raise ValueError("External oracle must use the canonical Q8 numerical policy")
    for name, dtype, shape in [
        ("input.npy", "<f4", (CAPACITY * K,)),
        ("gate.npy", "|i1", (WEIGHT_BYTES,)),
        ("up.npy", "|i1", (WEIGHT_BYTES,)),
        ("expected.npy", "<f4", (ROWS * N,)),
    ]:
        path = directory / name
        npy_contract(path, dtype, shape)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if metadata["files"].get(name) != digest:
            raise ValueError(f"{name}: provenance SHA256 mismatch")
    return directory


def scenario(directory):
    I, W, O = CAPACITY * K, WEIGHT_BYTES, CAPACITY * N
    tensors = (
        f"tensor<{I}xf32>,tensor<{W}xi8>,tensor<{W}xi8>,tensor<3xi32>,tensor<{O}xf32>"
    )
    setup = f"""    %input_owner = check.generate.fill value(-77.0) : tensor<{I+8}xf32>
    %input = check.tensor.view %input_owner offset(16) : tensor<{I+8}xf32> -> tensor<{I}xf32>
    %gate_owner = check.generate.fill value(0) : tensor<{W+512}xi8>
    %gate = check.tensor.view %gate_owner offset(256) : tensor<{W+512}xi8> -> tensor<{W}xi8>
    %up_owner = check.generate.fill value(0) : tensor<{W+512}xi8>
    %up = check.tensor.view %up_owner offset(256) : tensor<{W+512}xi8> -> tensor<{W}xi8>
"""
    # The real subject ignores count for this canonical fixed128 route; still
    # pass and check the actual three-word control buffer (all words set128).
    setup += f"    %count = check.generate.fill value({ROWS}) : tensor<3xi32>\n"
    if directory is None:
        setup += f"    check.generate<@reference.{SCENARIO}.init>(%input,%gate,%up) : (tensor<{I}xf32>,tensor<{W}xi8>,tensor<{W}xi8>) -> ()\n"
    else:
        # External NPY inputs are immutable owners. Output still has redzones
        # and inactive rows; bitwise input checking uses independent snapshots.
        setup = "".join(
            f'    %{name} = check.file.read.npy path({json.dumps(str(directory / (name + ".npy")))}) : tensor<{size}x{kind}>\n'
            for name, size, kind in [
                ("input", I, "f32"),
                ("gate", W, "i8"),
                ("up", W, "i8"),
                ("expected", ROWS * N, "f32"),
            ]
        )
        setup += f"    %count = check.generate.fill value({ROWS}) : tensor<3xi32>\n"
    setup += f"""    %owner = check.generate.fill value(-99.0) : tensor<{O+8}xf32>
    %output = check.tensor.view %owner offset(16) : tensor<{O+8}xf32> -> tensor<{O}xf32>
    %prefix = check.tensor.view %owner offset(0) : tensor<{O+8}xf32> -> tensor<4xf32>
    %suffix = check.tensor.view %owner offset({(O+4)*4}) : tensor<{O+8}xf32> -> tensor<4xf32>
    %tail = check.tensor.view %output offset({ROWS*N*4}) : tensor<{O}xf32> -> tensor<{(CAPACITY-ROWS)*N}xf32>
"""
    if directory is None:
        check = f"""    check.compare<@{SCENARIO}.subject,@reference.{SCENARIO}>(%input,%gate,%up,%count,%output) : ({tensors}) -> () {{
      check.expect.approximate actual(%owner) expected(%owner) atol(0.0001) rtol(0.0001) nan(same) : tensor<{O+8}xf32>,tensor<{O+8}xf32>
      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>
      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>
      check.expect.bitwise actual(%tail) expected(%tail) : tensor<{(CAPACITY-ROWS)*N}xf32>
      check.expect.bitwise actual(%input_owner) expected(%input_owner) : tensor<{I+8}xf32>
      check.expect.bitwise actual(%gate_owner) expected(%gate_owner) : tensor<{W+512}xi8>
      check.expect.bitwise actual(%up_owner) expected(%up_owner) : tensor<{W+512}xi8>
      check.expect.bitwise actual(%count) expected(%count) : tensor<3xi32>
    }}
"""
    else:
        # The VM oracle copies independent supplied goldens into target-shaped
        # output; it never runs the candidate or reuses its packed data.
        tensors += f",tensor<{ROWS*N}xf32>"
        check = f"""    check.compare<@{SCENARIO}.external,@{SCENARIO}.golden>(%input,%gate,%up,%count,%output,%expected) : ({tensors}) -> () {{
      check.expect.approximate actual(%owner) expected(%owner) atol(0.0001) rtol(0.0001) nan(same) : tensor<{O+8}xf32>,tensor<{O+8}xf32>
      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>
      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>
      check.expect.bitwise actual(%tail) expected(%tail) : tensor<{(CAPACITY-ROWS)*N}xf32>
      check.expect.bitwise actual(%input) expected(%input) : tensor<{I}xf32>
      check.expect.bitwise actual(%gate) expected(%gate) : tensor<{W}xi8>
      check.expect.bitwise actual(%up) expected(%up) : tensor<{W}xi8>
      check.expect.bitwise actual(%count) expected(%count) : tensor<3xi32>
      check.expect.bitwise actual(%expected) expected(%expected) : tensor<{ROWS*N}xf32>
    }}
"""
    return f"""check.scenario @{SCENARIO} {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
{setup}{check}  }}
  check.return
}}
check.benchmark<@{SCENARIO}> @bench_{SCENARIO}
"""


def external(directory):
    directory = external_inputs(directory)
    extra = f"""command.def @{SCENARIO}.external() launch(%input:buffer,%gate:buffer,%up:buffer,%count:buffer,%output:buffer,%expected:buffer) {{
  command.launch @{SCENARIO}.subject(%input,%gate,%up,%count,%output) : (buffer,buffer,buffer,buffer,buffer)
  command.return
}}
func.def @{SCENARIO}.golden(%input:buffer,%gate:buffer,%up:buffer,%count:buffer,%output:buffer,%expected:buffer) {{
  %origin = index.constant 0 : offset
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %end = index.constant {ROWS*N} : index
  %src = buffer.view %expected[%origin] : buffer -> view<{ROWS*N}xf32>
  %dst = buffer.view %output[%origin] : buffer -> view<{CAPACITY*N}xf32>
  scf.for %i = [%zero to %end step %one] {{
    %x = view.load %src[%i] : view<{ROWS*N}xf32> -> f32
    view.store %x,%dst[%i] : f32,view<{CAPACITY*N}xf32>
  }}
  func.return
}}
"""
    return declarations() + subject() + extra + scenario(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Canonical input/gate/up/expected.npy and SHA256 provenance.json",
    )
    parser.add_argument(
        "--helper",
        type=Path,
        help="Declared shared helper input for hermetic Bazel generation",
    )
    args = parser.parse_args()
    args.output.write_text(
        external(args.data_dir) if args.data_dir else synthetic(helpers(args.helper))
    )


if __name__ == "__main__":
    main()
