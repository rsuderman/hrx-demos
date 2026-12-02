# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Manual actual-GGUF composed numerical/state gate; run in an isolated venv.

Uses the maintained independent staged-half golden helpers, current native
parameter reflection and capture runner. Model inputs remain immutable. This is
one actual first-layer engineering fixture, not full-model fidelity evidence.
"""

import argparse
import array
import ast
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import site
import struct
import subprocess
import sys
import time


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def npy_header(size):
    text = repr({"descr": "|i1", "fortran_order": False, "shape": (size,)})
    text += " " * ((64 - (10 + len(text) + 1) % 64) % 64) + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(text)) + text.encode()


def save(path, data):
    path.write_bytes(npy_header(len(data)) + data)


def load(path):
    data = path.read_bytes()
    width = 2 if data[6] == 1 else 4
    size = int.from_bytes(data[8 : 8 + width], "little")
    ast.literal_eval(data[8 + width : 8 + width + size].decode())
    return data[8 + width + size :]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def floats(data):
    values = array.array("f")
    values.frombytes(data)
    return values


def close(actual, expected, name):
    assert len(actual) == len(expected)
    assert all(math.isfinite(x) for x in actual)
    assert all(math.isfinite(x) for x in expected)
    errors = [float(a) - e for a, e in zip(actual, expected)]
    relative = math.sqrt(math.fsum(x * x for x in errors)) / max(
        math.sqrt(math.fsum(float(x) * x for x in expected)), 1e-12
    )
    maximum = max(map(abs, errors), default=0.0)
    result = {
        "name": name,
        "values": len(actual),
        "relative_l2": relative,
        "max_abs": maximum,
        "relative_l2_limit": 0.02,
        "max_abs_limit": 0.03,
    }
    return result, relative <= 0.02 and maximum <= 0.03


def decode_block32(wire, tag, width, outputs):
    """Independent GGUF Q5_0/Q8_0 wire values, with original-F32 scales."""
    import numpy as np

    block_bytes = {6: 22, 8: 34}[tag]
    blocks = np.frombuffer(wire, dtype=np.uint8).reshape(-1, block_bytes)
    scale = blocks[:, :2].copy().view("<f2").astype(np.float32)
    if tag == 8:
        codes = blocks[:, 2:].copy().view(np.int8).astype(np.int32)
    else:
        lane = np.arange(32, dtype=np.uint32)
        high = blocks[:, 2:6].copy().view("<u4")
        low = (blocks[:, 6 + lane % 16] >> (4 * (lane // 16))) & 15
        codes = (low | (((high >> lane) & 1) << 4)).astype(np.int32) - 16
    return (codes.astype(np.float32) * scale).reshape(outputs, width)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("emitted", "gguf", "reflector", "runner", "output", "gpu-lock"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--position", type=int, default=63)
    args = parser.parse_args()
    assert sys.prefix != sys.base_prefix and not site.ENABLE_USER_SITE
    assert not os.environ.get("PYTHONPATH") and not os.environ.get("PYTHONHOME")
    assert sys.byteorder == "little"
    args.output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().parents[4]
    helper = source / "lib/programs/projection/testing/matrix"
    fixture = module("fixtures", helper / "fixtures.py")
    golden = module("qwen3_independent_goldens", helper / "goldens.py")
    f32, f16 = fixture.f32, fixture.f16
    geometry = json.loads((args.emitted / "layout.json").read_text())
    # Bind the FFN oracle to an actually materialized public paired launch,
    # rather than treating a generic codec/tile capability as caller selection.
    paired_ffn = (
        "kernel.launch @llm.platform.paired_projection["
        in (args.emitted / "configured_layer.loom").read_text()
    )
    family = geometry.get("family", "qwen3")
    smol = family == "smollm3"
    layer = geometry.get("layer", 0)
    if smol:
        assert layer in (2, 3) and geometry["layers"] == 36
    tensor_prefix = f"blk.{layer}."
    rotary_enabled = not smol or (layer + 1) % 4 != 0
    phi = geometry.get("family") == "phi3"
    biased_qkv = geometry.get("family") in ("qwen2", "qwen2vl")
    if phi:
        phi_oracle = module(
            "phi_staged_oracle",
            source / "lib/architectures/phi3/testing/staged_oracle.py",
        )
    t, e, h = (geometry[k] for k in ("rows", "hidden", "head"))
    qh, kh = geometry["query_heads"], geometry["kv_heads"]
    yarn_profile = None
    if geometry.get("rope_kind") == "yarn":
        yarn = module(
            "qwen3_layer_yarn",
            source / "lib/kernels/attention/testing/yarn/fixtures.py",
        )
        yarn_facts = dict(
            low=geometry["rope_low"],
            high=geometry["rope_high"],
            amplitude=geometry["rope_amplitude"],
            factor=geometry["rope_factor"],
            step=geometry["rope_log_step"],
        )
        candidates = [
            p
            for p in yarn.PROFILES
            if p.kind == "yarn" and p.head == h and yarn.facts(p) == yarn_facts
        ]
        assert (
            len(candidates) == 1
        ), "actual YaRN facts need an independent selected profile"
        yarn_profile = candidates[0]

    kv = kh * h
    assert (
        t == 17
        and e > 0
        and e % 32 == 0
        and (h == 128 or (biased_qkv and h == 64))
        and qh >= kh > 0
        and qh % kh == 0
    )
    env = dict(os.environ, PYTHONNOUSERSITE="1", PARAMETER_GGUF=str(args.gguf))
    record = {
        "status": "running",
        "geometry": geometry,
        "oracle": "independent raw GGUF decode; selected public paired FFN uses scaled-F16 packet and staged role weights. Unselected tag41/Q4_0 gated-base retains canonical Q8 reconstruction. F64 dot/softmax and explicit F32/F16 boundaries; existing engineering budgets unchanged.",
        "selected_public_paired_ffn": paired_ffn,
        "helpers": {
            str(p.relative_to(source)): digest(p.read_bytes())
            for p in (helper / "fixtures.py", helper / "goldens.py")
        },
        "budget": {"relative_l2": 0.02, "max_abs": 0.03},
        "runs": [],
        "comparisons": [],
        "independent_goldens": {},
    }

    def publish():
        (args.output / "results.json").write_text(json.dumps(record, indent=2) + "\n")

    publish()
    weights, tensors = {}, {}
    with args.gguf.open("rb", buffering=0) as checkpoint:
        for tensor in geometry["tensors"]:
            name = tensor["name"]
            checkpoint.seek(tensor["offset"])
            weights[name] = checkpoint.read(tensor["bytes"])
            assert len(weights[name]) == tensor["bytes"]
            tensors[name] = tensor
    decoded = {}

    def matrix(inputs, suffix):
        name = tensor_prefix + suffix + ".weight"
        fact = tensors[name]
        staged_ffn = paired_ffn and suffix in ("ffn_gate", "ffn_up")
        if phi:
            if name not in decoded:
                print("decode", name, flush=True)
                decoded[name] = phi_oracle.decode(
                    weights[name],
                    fact["tag"],
                    fact["input"],
                    fact["output"],
                    fixture.stage_weight,
                )
            return phi_oracle.matrix(inputs, decoded[name], golden.prepare)
        if fact["tag"] in (6, 8):
            import numpy as np

            if name not in decoded:
                # Independent logical fixture anchors validate every signed and
                # high-bit lane before interpreting actual checkpoint bytes.
                anchors = module(
                    "block32_logical_anchors", helper / "canonical_fixtures.py"
                )
                for tag in (6, 8):
                    wire, logical = anchors.encoded_weight(tag, 128, 2)
                    assert np.array_equal(
                        decode_block32(wire, tag, 128, 2),
                        np.asarray(logical, dtype=np.float32),
                    )
                decoded[name] = decode_block32(
                    weights[name], fact["tag"], fact["input"], fact["output"]
                )
            if staged_ffn:
                packets = [golden.prepare(row) for row in inputs]
                values = np.asarray([p[0] for p in packets], dtype=np.float64)
                inverse = np.asarray([p[2] for p in packets], dtype=np.float32)
                staged = decoded[name].astype(np.float16).astype(np.float64)
                products = (values @ staged.T).astype(np.float32)
                return (products * inverse[:, None]).astype(np.float32).tolist()
            packet = module("block32_canonical_packet", helper / "iq3_s_fixtures.py")
            prepared = np.asarray(
                [packet.canonical(fixture, row) for row in inputs], dtype=np.float64
            )
            return (
                (prepared @ decoded[name].astype(np.float64).T)
                .astype(np.float32)
                .tolist()
            )
        canonical_q4 = (
            fact["tag"] == 2 and suffix in ("ffn_gate", "ffn_up") and not paired_ffn
        )
        if fact["tag"] == 41 or canonical_q4:
            if canonical_q4 and name not in decoded:
                # Gated-base arithmetic0 remains canonical Q8; unlike promoted
                # attention/down rows, its Q4_0 weights retain F32 dequantization.
                decoded[name] = golden.decode_q4_0(
                    weights[name], fact["input"], fact["output"], staged=False
                )
            if name not in decoded:
                wire = weights[name]
                assert fact["input"] % 128 == 0
                stride = fact["input"] // 128 * 18
                assert len(wire) == stride * fact["output"]
                values = []
                for row in range(fact["output"]):
                    logical = array.array("f")
                    for block in range(fact["input"] // 128):
                        origin = row * stride + block * 18
                        scale = struct.unpack_from("<e", wire, origin)[0]
                        logical.extend(
                            (
                                scale
                                if wire[origin + 2 + j // 8] & (1 << (j % 8))
                                else -scale
                            )
                            for j in range(128)
                        )
                    values.append(logical)
                decoded[name] = values
            if staged_ffn:
                packets = [golden.prepare(row) for row in inputs]
                return [
                    [
                        f32(
                            f32(math.fsum(float(x) * w for x, w in zip(values, ws)))
                            * inverse
                        )
                        for ws in decoded[name]
                    ]
                    for values, _, inverse in packets
                ]
            prepared = []
            for row in inputs:
                values = []
                for start in range(0, len(row), 32):
                    group = row[start : start + 32]
                    maximum = max(abs(float(x)) for x in group)
                    scale = f32(maximum / 127)
                    inverse = f32(1 / scale) if scale else 0.0
                    stored = f16(scale)
                    for x in group:
                        scaled = f32(float(x) * inverse)
                        code = (
                            math.floor(scaled + 0.5)
                            if scaled >= 0
                            else math.ceil(scaled - 0.5)
                        )
                        values.append(f32(code * stored))
                prepared.append(values)
            return [
                [
                    f32(math.fsum(float(x) * w for x, w in zip(xs, ws)))
                    for ws in decoded[name]
                ]
                for xs in prepared
            ]
        if name not in decoded:
            print("decode", name, flush=True)
            decoded[name] = [
                array.array("f", row)
                for row in golden.decode_staged(
                    weights[name], fact["tag"], fact["input"], fact["output"]
                )
            ]
        prepared = [golden.prepare(row) for row in inputs]
        return [
            [
                f32(
                    f32(math.fsum(float(x) * w for x, w in zip(values, weight_row)))
                    * inverse
                )
                for weight_row in decoded[name]
            ]
            for values, _, inverse in prepared
        ]

    def gamma(suffix):
        return floats(weights[tensor_prefix + suffix + ".weight"])

    def add(a, b):
        return [
            [f32(x + y) for x, y in zip(a_row, b_row)] for a_row, b_row in zip(a, b)
        ]

    def ffn(inputs):
        normalized = [
            golden.rms(row, gamma("ffn_norm"), geometry["epsilon"]) for row in inputs
        ]
        if phi:
            fused = matrix(normalized, "ffn_up")
            f = geometry["ffn"]
            gate, up = [r[:f] for r in fused], [r[f:] for r in fused]
        else:
            gate, up = matrix(normalized, "ffn_gate"), matrix(normalized, "ffn_up")
        gated = [
            [f32(f32(golden.silu(x)) * y) for x, y in zip(g, u)]
            for g, u in zip(gate, up)
        ]
        return add(inputs, matrix(gated, "ffn_down"))

    base_position = args.position
    assert 0 <= base_position and base_position + 2 < geometry.get(
        "context", geometry["pool"]
    )
    block_map = [1, 0] + list(range(2, geometry["pool"] // 64))

    def physical(position):
        return block_map[position // 64] * 64 + position % 64

    stride = geometry["pool"] * kv * 2
    cache_base = geometry["cache_base"]

    def cache_offset(plane, position):
        return (
            cache_base
            + ((2 * layer if smol else 0) + plane) * stride
            + physical(position) * kv * 2
        )

    def attention(inputs, before, base):
        normalized = [
            golden.rms(row, gamma("attn_norm"), geometry["epsilon"]) for row in inputs
        ]
        if phi:
            fused = matrix(normalized, "attn_qkv")
            q = [r[: qh * h] for r in fused]
            k = [r[qh * h : qh * h + kv] for r in fused]
            v = [r[qh * h + kv :] for r in fused]
        else:
            q, k, v = (
                matrix(normalized, suffix) for suffix in ("attn_q", "attn_k", "attn_v")
            )
        if biased_qkv:
            for rows, suffix in [(q, "attn_q"), (k, "attn_k"), (v, "attn_v")]:
                bias = floats(weights["blk.0." + suffix + ".bias"])
                for row in rows:
                    row[:] = [f32(x + b) for x, b in zip(row, bias)]
        rotated_q, rotated_k = [], []
        for rows, heads, suffix, output in [
            (q, qh, "attn_q_norm", rotated_q),
            (k, kh, "attn_k_norm", rotated_k),
        ]:
            for row, values in enumerate(rows):
                prepared = []
                for head in range(heads):
                    normalized_head = (
                        values[head * h : (head + 1) * h]
                        if smol or phi or biased_qkv
                        else golden.rms(
                            values[head * h : (head + 1) * h],
                            gamma(suffix),
                            geometry["epsilon"],
                        )
                    )
                    if not rotary_enabled:
                        prepared += normalized_head
                    elif phi:
                        factors = floats(
                            weights[
                                (
                                    "rope_factors_long.weight"
                                    if geometry.get("context", geometry["pool"]) > 4096
                                    else "rope_factors_short.weight"
                                )
                            ]
                        )
                        rotated = list(normalized_head)
                        for lane in range(48):
                            frequency = f32(
                                math.exp(f32(lane * geometry["rope_log_step"]))
                            )
                            angle = f32(f32((base + row) * frequency) / factors[lane])
                            c, sn = f32(math.cos(angle)), f32(math.sin(angle))
                            x, y = normalized_head[lane], normalized_head[lane + 48]
                            rotated[lane] = f32(
                                f32(f32(x * c) - f32(y * sn))
                                * geometry["rope_amplitude"]
                            )
                            rotated[lane + 48] = f32(
                                f32(f32(y * c) + f32(x * sn))
                                * geometry["rope_amplitude"]
                            )
                        prepared += rotated
                    elif yarn_profile is not None:
                        prepared += yarn.rotate(
                            normalized_head, base + row, yarn_profile, yarn_facts
                        )[0]
                    else:
                        prepared += golden.neox(
                            normalized_head, base + row, geometry["rope_log_step"]
                        )
                output.append(prepared)
        cache = bytearray(before)
        for row, (keys, values) in enumerate(zip(rotated_k, v)):
            for plane, source_row in [(0, keys), (1, values)]:
                origin = cache_offset(plane, base + row)
                struct.pack_into(
                    "<" + "e" * kv, cache, origin, *(f16(x) for x in source_row)
                )
        attended = []
        for row, query in enumerate(rotated_q):
            result = []
            for head in range(qh):
                key_head = head // (qh // kh)
                if phi:
                    # Independent F64 dots/softmax over the original staged-half
                    # cache; vectorize long histories rather than loop over each
                    # lane in Python. No production attention helper is reused.
                    import numpy as np

                    positions = np.arange(base + row + 1)
                    physical_rows = (
                        np.asarray(block_map)[positions // 64] * 64 + positions % 64
                    )
                    planes = [
                        np.frombuffer(
                            cache,
                            dtype="<f2",
                            count=geometry["pool"] * kv,
                            offset=cache_base + plane * stride,
                        )
                        .reshape(geometry["pool"], kh, h)[physical_rows, key_head]
                        .astype(np.float64)
                        for plane in (0, 1)
                    ]
                    result += phi_oracle.attention(
                        query[head * h : (head + 1) * h],
                        *planes,
                        geometry["attention_scale"],
                    )
                    continue
                key_rows, value_rows, scores = [], [], []
                for position in range(base + row + 1):
                    key_row = struct.unpack_from(
                        "<" + "e" * h,
                        cache,
                        cache_offset(0, position) + key_head * h * 2,
                    )
                    value_row = struct.unpack_from(
                        "<" + "e" * h,
                        cache,
                        cache_offset(1, position) + key_head * h * 2,
                    )
                    key_rows.append(key_row)
                    value_rows.append(value_row)
                    scores.append(
                        f32(
                            math.fsum(
                                float(x) * y
                                for x, y in zip(
                                    query[head * h : (head + 1) * h], key_row
                                )
                            )
                            * geometry["attention_scale"]
                        )
                    )
                peak = max(scores)
                probability = [math.exp(x - peak) for x in scores]
                denominator = math.fsum(probability)
                result += [
                    f32(
                        math.fsum(
                            p * value_row[column]
                            for p, value_row in zip(probability, value_rows)
                        )
                        / denominator
                    )
                    for column in range(h)
                ]
            attended.append(result)
        return add(inputs, matrix(attended, "attn_output")), bytes(cache)

    inputs = [
        [
            f32(0.02 * math.sin(i * 0.17 + row * 0.3) + 0.003 * ((i + row) % 5 - 2))
            for i in range(e)
        ]
        for row in range(2)
    ]
    initial_cache = struct.pack("<e", 0.125) * ((geometry["cache_bytes"] + 256) // 2)
    if phi:
        import numpy as np

        # Independently prepared, nonconstant retained K/V history. Far and early
        # rows both influence attention; these are valid already-rotated keys.
        seeded_cache = bytearray(initial_cache)
        positions = np.arange(geometry["pool"], dtype=np.float32)[:, None]
        lanes = np.arange(kv, dtype=np.float32)[None, :]
        for plane in (0, 1):
            target = np.frombuffer(
                seeded_cache,
                dtype="<f2",
                count=geometry["pool"] * kv,
                offset=cache_base + plane * stride,
            ).reshape(-1, kv)
            # Bound temporary allocations even at131072; no whole-history copy.
            for first in range(0, geometry["pool"], 1024):
                phase = positions[first : first + 1024] * np.float32(
                    0.017 + plane * 0.002
                ) + lanes * np.float32(0.13)
                target[first : first + 1024] = np.sin(phase) * np.float32(0.25)
        del target
        initial_cache = bytes(seeded_cache)
        del seeded_cache

    print("independent FFN", flush=True)
    expected_ffn = ffn(inputs)
    print("independent attention/layer page63", flush=True)
    expected_attention, expected_cache = attention(inputs, initial_cache, base_position)
    expected_layer = ffn(expected_attention)
    decode_inputs = [inputs[1]]
    print("independent dependent decode page65", flush=True)
    decode_attention, decode_cache = attention(
        decode_inputs, expected_cache, base_position + 2
    )
    expected_decode = ffn(decode_attention)
    expected_by_case = {
        "ffn": (expected_ffn, initial_cache),
        "attention": (expected_attention, expected_cache),
        "layer": (expected_layer, expected_cache),
        "poison": (expected_layer, expected_cache),
        "decode": (expected_decode, decode_cache),
    }
    if phi:
        oneshot_attention, oneshot_cache = attention(
            inputs + decode_inputs, initial_cache, base_position
        )
        expected_by_case["oneshot"] = (ffn(oneshot_attention), oneshot_cache)
    sensitivity_inputs = {}
    if phi:
        import numpy as np

        # Perturb disjoint eighths of retained history with bounded half values.
        # A fixed fraction keeps the effect observable at every context without
        # manufacturing enormous V magnitudes as history grows.
        band = base_position // 8
        for label, first in [("early", 0), ("far", base_position - band)]:
            assert band > 0 and first >= 0 and first + band <= base_position
            modified = bytearray(initial_cache)
            pattern = (np.sin(np.arange(kv) * 0.07) * 8).astype(np.float16)
            for position in range(first, first + band):
                offset = cache_offset(1, position)
                values = np.frombuffer(modified, dtype="<f2", count=kv, offset=offset)
                values[:] = values.astype(np.float32) + pattern
            del values
            name = "sensitivity_" + label
            sensitivity_inputs[name] = bytes(modified)
            expected_by_case[name] = attention(inputs, modified, base_position)
            del modified
    for name, (rows, cache) in expected_by_case.items():
        data = array.array("f", (x for row in rows for x in row)).tobytes()
        save(args.output / (name + "-expected-residual.npy"), data)
        record["independent_goldens"][name] = {
            "residual_sha256": digest(data),
            "cache_sha256": digest(cache),
        }
    map_data = bytearray([91]) * (geometry["map_bytes"] + 64)
    for page, block in enumerate(block_map):
        struct.pack_into("<i", map_data, geometry["map_origin"] + page * 4, block)
    map_data = bytes(map_data)
    modules = {
        "source": args.emitted / "configured_layer.loom",
        "bc": args.emitted / "configured_layer.loombc",
    }
    record["modules"] = {
        name: digest(path.read_bytes()) for name, path in modules.items()
    }
    banks = {}
    source_outputs = {}

    def bank(kind, root):
        key = kind, root
        if key in banks:
            return banks[key]
        prefix = args.output / (kind + "-" + root)
        with (
            Path(str(prefix) + ".tsv").open("w") as out,
            Path(str(prefix) + ".log").open("w") as log,
        ):
            subprocess.run(
                [str(args.reflector), root, str(modules[kind])],
                env=env,
                stdout=out,
                stderr=log,
                check=True,
            )
        roots = re.findall(
            r"ROOT (\d+) length=(\d+) alignment=(\d+)",
            Path(str(prefix) + ".log").read_text(),
        )
        assert len(roots) == 1 and roots[0][0] == "0", roots
        size = int(roots[0][1])
        fd = os.memfd_create("qwen3-independent-layer-weights", os.MFD_CLOEXEC)
        header = npy_header(size)
        os.ftruncate(fd, len(header) + size)
        os.pwrite(fd, header, 0)
        bindings = []
        for line in Path(str(prefix) + ".tsv").read_text().splitlines():
            name, offset, length, buffer, source_offset = line.split("\t")
            assert int(buffer) == 0 and name in weights
            assert int(source_offset) == tensors[name]["offset"]
            assert int(length) == len(weights[name])
            assert os.pwrite(fd, weights[name], len(header) + int(offset)) == int(
                length
            )
            bindings.append(
                {
                    "name": name,
                    "offset": int(offset),
                    "bytes": int(length),
                    "source": int(source_offset),
                    "sha256": digest(weights[name]),
                }
            )
        assert (
            len(bindings)
            == (
                {
                    "ffn" + str(layer): 4,
                    "attention" + str(layer): 5,
                    "layer" + str(layer): 9,
                }
                if smol
                else (
                    {"ffn0": 3, "attention0": 4, "layer0": 7}
                    if phi
                    else (
                        {"ffn0": 4, "attention0": 8, "layer0": 12}
                        if biased_qkv
                        else {"ffn0": 4, "attention0": 7, "layer0": 11}
                    )
                )
            )[root.rsplit(".", 1)[1]]
        ), bindings
        banks[key] = fd, size, bindings
        return banks[key]

    continuation, first_output = {}, {}
    cases = ["ffn", "attention", "layer", "poison", "decode"]
    if phi:
        cases.append("oneshot")
        cases.extend(sensitivity_inputs)
    for case in cases:
        n, position = (1, base_position + 2) if case == "decode" else (2, base_position)
        active_inputs = decode_inputs if case == "decode" else inputs
        if case == "oneshot":
            n, active_inputs = 3, inputs + decode_inputs
        payload = array.array("f", (x for row in active_inputs for x in row)).tobytes()
        poison = struct.pack("<I", 0x7FC11223 if case == "poison" else 0x7FC55667)
        residual = payload + poison * ((t - n) * e + 64)
        epoch = bytearray([0x5A]) * 2096
        struct.pack_into("<3i", epoch, 0, 1, 1, 1)
        struct.pack_into("<5i", epoch, 12, n, position, 0, 0, 0)
        epoch = bytes(epoch)
        root = (
            "validated."
            + (
                "smollm3"
                if smol
                else "phi3" if phi else "qwen2" if biased_qkv else "qwen3"
            )
            + "."
            + (
                "layer0"
                if case in ("layer", "poison", "decode", "oneshot")
                else "attention0" if case.startswith("sensitivity_") else case + "0"
            )
        )
        if smol:
            stem = "layer" if case in ("layer", "poison", "decode") else case
            root = "validated.smollm3." + stem + str(layer)
        expected_rows, expected_state = expected_by_case[case]
        expected_flat = [x for row in expected_rows for x in row]
        for kind, path in modules.items():
            before = (
                continuation[kind]
                if case == "decode"
                else sensitivity_inputs.get(case, initial_cache)
            )
            work = args.output / (case + "-" + kind)
            work.mkdir(exist_ok=True)
            fd, length, bindings = bank(kind, root)
            for name, data in [
                ("residual", residual),
                ("epoch", epoch),
                ("map", map_data),
                ("cache", before),
            ]:
                save(work / (name + ".npy"), data)
            test = work / "check.loom"
            test.write_text(
                f"""command.decl @{root}() launch(%p:buffer,%r:buffer,%c:buffer,%m:buffer,%k:buffer)
func.def @noop(%p:buffer,%r:buffer,%c:buffer,%m:buffer,%k:buffer) {{ func.return }}
check.scenario @independent_layer {{
 check.trial[1](%trial:index,%entropy:check.entropy) {{
  %p = check.file.read.npy path("/proc/self/fd/{fd}") : tensor<{length}xi8>
  %r = check.file.read.npy path("{work/'residual.npy'}") : tensor<{len(residual)}xi8>
  %c = check.file.read.npy path("{work/'epoch.npy'}") : tensor<{len(epoch)}xi8>
  %m = check.file.read.npy path("{work/'map.npy'}") : tensor<{len(map_data)}xi8>
  %k = check.file.read.npy path("{work/'cache.npy'}") : tensor<{len(before)}xi8>
  check.compare<@{root},@noop>(%p,%r,%c,%m,%k) : (tensor<{length}xi8>,tensor<{len(residual)}xi8>,tensor<{len(epoch)}xi8>,tensor<{len(map_data)}xi8>,tensor<{len(before)}xi8>) -> () {{
   check.expect.bitwise actual(%p) expected(%p) : tensor<{length}xi8>
   check.expect.bitwise actual(%c) expected(%c) : tensor<{len(epoch)}xi8>
   check.expect.bitwise actual(%m) expected(%m) : tensor<{len(map_data)}xi8>
   check.file.write.npy value(%r) path("product0_call0_after_arg1.npy") mode(always) : tensor<{len(residual)}xi8>
   check.file.write.npy value(%k) path("product0_call0_after_arg4.npy") mode(always) : tensor<{len(before)}xi8>
  }}
 }}
 check.return
}}
"""
            )
            capture = work / "capture"
            capture.mkdir(exist_ok=True)
            command = [
                str(args.runner),
                str(test),
                "--library=" + str(path),
                "--case=@independent_layer",
                "--device=amdgpu",
                "--file-output-root=" + str(capture.resolve()),
            ]
            start = time.monotonic()
            with (
                args.gpu_lock.open("a") as lock,
                (work / "execution.log").open("w") as log,
            ):
                fcntl.flock(lock, fcntl.LOCK_EX)
                result = subprocess.run(
                    command,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    pass_fds=(fd,),
                )
            record["runs"].append(
                {
                    "case": case,
                    "format": kind,
                    "command": command,
                    "exit": result.returncode,
                    "seconds": time.monotonic() - start,
                    "parameter_bindings": bindings,
                }
            )
            publish()
            assert result.returncode == 0, (case, kind, work / "execution.log")
            # check.file.write namespaces compare observations by subject.
            # This scenario has exactly one configuration and trial; consume
            # only the target's actual state, never the noop expected snapshot.
            observed = (
                capture / "scenario-independent_layer/configuration-0/trial-0-0/actual"
            )
            actual = load(observed / "product0_call0_after_arg1.npy")
            actual_cache = load(observed / "product0_call0_after_arg4.npy")
            assert actual[n * e * 4 :] == residual[n * e * 4 :], (
                case,
                kind,
                "inactive residual/guard",
            )
            comparison, passed = close(
                floats(actual[: n * e * 4]),
                expected_flat,
                case + "-" + kind + "-residual",
            )
            record["comparisons"].append(comparison)
            publish()
            assert passed, comparison
            intervals = []
            if case != "ffn":
                for plane in (0, 1):
                    for pos in range(position, position + n):
                        begin = cache_offset(plane, pos)
                        intervals.append((begin, begin + kv * 2))
                a, b = [], []
                for begin, end in intervals:
                    a += list(struct.unpack("<" + "e" * kv, actual_cache[begin:end]))
                    b += list(struct.unpack("<" + "e" * kv, expected_state[begin:end]))
                comparison, passed = close(a, b, case + "-" + kind + "-written-cache")
                record["comparisons"].append(comparison)
                publish()
                assert passed, comparison
            cursor = 0
            for begin, end in sorted(intervals):
                assert actual_cache[cursor:begin] == before[cursor:begin], (
                    case,
                    kind,
                    "cache guard",
                    cursor,
                    begin,
                )
                cursor = end
            assert actual_cache[cursor:] == before[cursor:], (
                case,
                kind,
                "cache suffix",
            )
            if kind == "source":
                source_outputs[case] = (actual, actual_cache)
            else:
                assert source_outputs[case] == (actual, actual_cache), (
                    case,
                    "SOURCE/BC mismatch",
                )
            if case == "layer":
                continuation[kind] = actual_cache
                first_output[kind] = actual[: n * e * 4], actual_cache
            if case.startswith("sensitivity_"):
                baseline = floats(source_outputs["attention"][0][: n * e * 4])
                expected_baseline = [
                    x for row in expected_by_case["attention"][0] for x in row
                ]
                actual_delta = [
                    x - y for x, y in zip(floats(actual[: n * e * 4]), baseline)
                ]
                expected_delta = [
                    x - y for x, y in zip(expected_flat, expected_baseline)
                ]
                assert (
                    max(map(abs, expected_delta)) > 0.06
                ), "insensitive oracle witness"
                assert (
                    max(map(abs, actual_delta)) > 0.03
                ), "retained history was ignored"
                comparison, passed = close(
                    actual_delta, expected_delta, case + "-" + kind + "-delta"
                )
                record["comparisons"].append(comparison)
                publish()
                assert passed, comparison
            if case == "oneshot":
                decoded_residual, decoded_cache = source_outputs["decode"]
                assert actual_cache == decoded_cache, "one-shot/append cache mismatch"
                assert (
                    actual[2 * e * 4 : 3 * e * 4] == decoded_residual[: e * 4]
                ), "one-shot/append final residual mismatch"
            if case == "poison":
                assert first_output[kind] == (
                    actual[: n * e * 4],
                    actual_cache,
                ), "poisoned inactive-row influence"
            comparison = {
                "name": case + "-" + kind + "-ownership",
                "passed": True,
                "inactive_residual_guards_exact": True,
                "unwritten_cache_planes_guards_exact": True,
                "output_sha256": digest(actual),
                "cache_sha256": digest(actual_cache),
            }
            record["comparisons"].append(comparison)
            publish()
            save(work / "actual-active-residual.npy", actual[: n * e * 4])
            save(
                work / "actual-written-cache.npy",
                b"".join(actual_cache[begin:end] for begin, end in intervals),
            )
            for captured in capture.rglob("*.npy"):
                captured.unlink()
            for name in ("residual", "epoch", "map", "cache"):
                (work / (name + ".npy")).unlink()
            print(case, kind, "PASS", flush=True)
    for fd, _, _ in banks.values():
        os.close(fd)
    assert record["modules"] == {
        name: digest(path.read_bytes()) for name, path in modules.items()
    }
    assert record["helpers"] == {
        str(p.relative_to(source)): digest(p.read_bytes())
        for p in (helper / "fixtures.py", helper / "goldens.py")
    }
    record["status"] = "passed"
    record["limits"] = (
        "First layer actual fixture/stated arithmetic only; independent fullmodel fidelity and performance not established."
    )
    publish()


if __name__ == "__main__":
    main()
