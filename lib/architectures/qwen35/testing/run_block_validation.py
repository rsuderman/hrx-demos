# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Manual two-block actual-GGUF gate against external CPU callback captures.

Uses maintained numerical roots and reflected immutable GGUF ranges. No model
math, dequantizer, tokenizer, or production reference dependency is introduced.
Run only in the gate's isolated venv; the coordinator schedules the GPU lane.
"""

import argparse
import array
import ast
import fcntl
import hashlib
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

# Declared before executing the actual-weight gate. CPU K-block dot products
# may use Q8_K activation packing; Loom uses canonical per-32 Q8_1_x4 and F16
# WMMA attention. These are finite composition bounds, not bitwise math parity.
RELATIVE_L2_LIMIT = 0.02
ABSOLUTE_FLOOR = 0.05
MAX_RELATIVE_SCALE = 0.02


def digest(data):
    return hashlib.sha256(data).hexdigest()


def npy_header(length):
    text = repr({"descr": "|i1", "fortran_order": False, "shape": (length,)})
    text += " " * ((64 - (10 + len(text) + 1) % 64) % 64) + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(text)) + text.encode()


def save(path, data):
    path.write_bytes(npy_header(len(data)) + data)


def load(path):
    data = path.read_bytes()
    assert data[:6] == b"\x93NUMPY"
    width = 2 if data[6] == 1 else 4
    length = int.from_bytes(data[8 : 8 + width], "little")
    info = ast.literal_eval(data[8 + width : 8 + width + length].decode())
    assert info["descr"] in ("|i1", "<i1", "|u1", "<u1") and not info["fortran_order"]
    return data[8 + width + length :]


def floats(data):
    result = array.array("f")
    result.frombytes(data)
    assert all(math.isfinite(x) for x in result)
    return result


def attention_memory_bytes(geometry, parameter_bytes=0):
    """Validate emitted attention layout before allocating its complete fixture."""
    assert geometry["attention_only"] is True
    assert geometry["pool"] == 128 and geometry["head_size"] == 256
    fields = (
        "pool",
        "hidden",
        "inner_width",
        "query_width",
        "query_heads",
        "kv_heads",
        "head_size",
        "residual_bytes",
        "capture_bytes",
        "plane_token_bytes",
        "state_origin",
        "map_origin",
        "gdn_history_bytes",
        "gdn_recurrent_bytes",
        "gdn_state_bytes",
    )
    assert all(type(geometry[k]) is int and geometry[k] >= 0 for k in fields)
    qh, kh = geometry["query_heads"], geometry["kv_heads"]
    assert 1 <= qh <= 32 and 1 <= kh <= 4 and qh % kh == 0
    assert 1 <= qh // kh <= 8
    assert geometry["hidden"] > 0 and geometry["inner_width"] > 0
    assert geometry["query_width"] == qh * 256
    assert geometry["plane_token_bytes"] == kh * 256 * 2
    assert geometry["residual_bytes"] == 512 * geometry["hidden"] * 4
    assert (
        geometry["capture_bytes"]
        == 512 * max(geometry["query_width"], geometry["inner_width"]) * 4
    )
    assert geometry["gdn_state_bytes"] == (
        geometry["gdn_history_bytes"] + geometry["gdn_recurrent_bytes"]
    )
    assert geometry["state_origin"] == 256 and geometry["map_origin"] == 2048
    assert type(parameter_bytes) is int and parameter_bytes >= 0
    cache_bytes = 256 + 5 * 2 * 128 * geometry["plane_token_bytes"] + 256
    scratch_bytes = geometry["query_heads"] * 4 * (256 + 2) * 4
    admitted_bytes = (
        parameter_bytes
        + geometry["residual_bytes"]
        + 256
        + geometry["capture_bytes"]
        + cache_bytes
        + 4192
        + 2056
        + scratch_bytes
    )
    assert admitted_bytes <= 512 * 1024**2
    return admitted_bytes


def raw_four_billion(args, geometry):
    """Bounded real-weight state/ABI checks; arithmetic oracles are per-op tests."""
    attention_only = args.attention_only
    if attention_only:
        attention_memory_bytes(geometry)
    else:
        assert geometry["hidden"] == 2560 and geometry["pool"] == 64
    env = dict(os.environ, PYTHONNOUSERSITE="1", PARAMETER_GGUF=str(args.gguf))
    record = {"passed": False, "kind": "raw-state-ownership", "runs": []}
    variants = {}
    for form in ("loom", "loombc"):
        module = args.emitted / ("configured_blocks." + form)
        blocks = (
            [("attention19", 19)]
            if attention_only
            else [("gdn0", 0), ("gdn4", 4), ("attention3", 3), ("attention19", 19)]
        )
        for block, layer in blocks:
            root = "validated.qwen." + block
            work = args.output / (block + "-" + form)
            work.mkdir(exist_ok=True)
            reflected = work / "parameters.tsv"
            with reflected.open("w") as out, (work / "reflection.log").open("w") as err:
                subprocess.run(
                    [str(args.reflector), root, str(module)],
                    env=env,
                    stdout=out,
                    stderr=err,
                    check=True,
                )
            roots = re.findall(
                r"ROOT (\d+) length=(\d+) alignment=(\d+)",
                (work / "reflection.log").read_text(),
            )
            assert len(roots) == 1 and roots[0][0] == "0"
            length = int(roots[0][1])
            if attention_only:
                # Reject accidental full expert reflection before any allocation.
                assert 0 < length <= 512 * 1024**2, (
                    root,
                    "attention bank extent",
                    length,
                )
                entries = [
                    line.split("\t") for line in reflected.read_text().splitlines()
                ]
                expected = {
                    f"blk.{layer}.{name}.weight"
                    for name in (
                        "attn_norm",
                        "attn_q",
                        "attn_q_norm",
                        "attn_k",
                        "attn_k_norm",
                        "attn_v",
                        "attn_output",
                    )
                }
                assert (
                    len(entries) == len(expected)
                    and {e[0] for e in entries} == expected
                )
                assert expected <= set(geometry["bindings"][str(layer)])
                end = 0
                for name, offset, size, bank, origin in sorted(
                    entries, key=lambda e: int(e[1])
                ):
                    offset, size, bank, origin = map(int, (offset, size, bank, origin))
                    assert bank == 0 and size > 0 and end <= offset
                    assert offset + size <= length and 0 <= origin
                    assert origin + size <= args.gguf.stat().st_size
                    end = offset + size
                memory = dict(
                    line.split(":", 1)
                    for line in Path("/proc/meminfo").read_text().splitlines()
                )
                available = int(memory["MemAvailable"].split()[0]) * 1024
                # Bound all reflected parameters, explicit buffers and donor
                # scratch before staging weights or allocating host/device data.
                admitted_bytes = attention_memory_bytes(geometry, length)
                assert available >= max(4 * 1024**3, 8 * admitted_bytes)
                record.setdefault("memory_admission", {})[form] = {
                    "parameter_bytes": length,
                    "total_bytes": admitted_bytes,
                    "available_bytes": available,
                }
            fd = os.memfd_create("qwen4-raw-weights", os.MFD_CLOEXEC)
            state_lock, lease_record = None, None
            try:
                header = npy_header(length)
                os.ftruncate(fd, len(header) + length)
                os.pwrite(fd, header, 0)
                names = []
                reflected_sizes = {}
                with args.gguf.open("rb", buffering=0) as source:
                    for line in reflected.read_text().splitlines():
                        name, offset, size, bank, origin = line.split("\t")
                        assert int(bank) == 0
                        names.append(name)
                        reflected_sizes[name] = int(size)
                        source.seek(int(origin))
                        remaining, destination = int(size), len(header) + int(offset)
                        while remaining:
                            data = source.read(min(remaining, 1024 * 1024))
                            assert data and os.pwrite(fd, data, destination) == len(
                                data
                            )
                            remaining -= len(data)
                            destination += len(data)
                if attention_only:
                    expected = {
                        f"blk.{layer}.{name}.weight"
                        for name in (
                            "attn_norm",
                            "attn_q",
                            "attn_q_norm",
                            "attn_k",
                            "attn_k_norm",
                            "attn_v",
                            "attn_output",
                        )
                    }
                    assert set(names) == expected and len(names) == len(expected)
                    assert expected <= set(geometry["bindings"][str(layer)])
                else:
                    assert sorted(names) == sorted(geometry["bindings"][str(layer)])
                    # Actual4B mixed encodings: these byte counts distinguish the
                    # selected Q4/Q6 routes before any state/ABI execution claim.
                    down_block_bytes = 144 if layer in (4, 19) else 210
                    assert reflected_sizes[f"blk.{layer}.ffn_down.weight"] == (
                        9216 // 256 * 2560 * down_block_bytes
                    ), (block, "actual down encoding footprint")
                    if layer in (3, 19):
                        value_block_bytes = 210 if layer == 3 else 144
                        assert reflected_sizes[f"blk.{layer}.attn_v.weight"] == (
                            2560 // 256 * 1024 * value_block_bytes
                        ), (block, "actual V encoding footprint")
                gdn = block.startswith("gdn")
                write_base = geometry["state_origin"]
                payload = (
                    geometry["gdn_state_bytes"]
                    if gdn
                    else 2 * geometry["pool"] * geometry["plane_token_bytes"]
                )
                ordinal = {0: 0, 4: 3, 3: 0, 19: 4}[layer]
                preceding = ordinal * payload
                origin = write_base + preceding
                initial = bytes([91]) * origin + bytes(payload) + bytes([91]) * 256
                # First advance reads the caller-prepared anchor, then publishes
                # to the independent write slot. Position0 does not clear GDN.
                anchor_origin = origin
                if gdn:
                    anchor_origin = len(initial)
                    initial += bytes(preceding + payload) + bytes([91]) * 256
                else:
                    anchor_origin = write_base
                rows = bytearray(geometry["map_origin"] + (8 if attention_only else 4))
                struct.pack_into(
                    "<4q", rows, 0, anchor_origin, write_base, write_base, 0
                )
                if attention_only:
                    struct.pack_into("<2i", rows, geometry["map_origin"], 1, 0)
                else:
                    struct.pack_into("<i", rows, geometry["map_origin"], 0)
                state, first = initial, None
                steps = (
                    [("fresh", 63, 1), ("append", 64, 1), ("reset", 63, 1)]
                    if attention_only
                    else [
                        ("fresh", 0, 1),
                        ("append", 1, 1),
                        ("reset", 0, 1),
                        ("partial", 0, 3),
                    ]
                )
                if attention_only:
                    lease_record = {
                        "path": str(args.gpu_lock),
                        "pid": os.getpid(),
                        "form": form,
                        "root": root,
                        "waiting": time.time(),
                    }
                    record.setdefault("leases", []).append(lease_record)
                    (args.output / "results.json").write_text(
                        json.dumps(record, indent=2) + "\n"
                    )
                    state_lock = args.gpu_lock.open("a")
                    fcntl.flock(state_lock, fcntl.LOCK_EX)
                    lease_record["acquired"] = time.time()
                for step, position, static_rows in steps:
                    if step == "partial":
                        state = initial
                    if step == "reset":
                        # Reset reads the clean anchor and overwrites the dirty write slot.
                        assert state != initial, (block, "dirty reset input")
                    case = work / step
                    case.mkdir(exist_ok=True)
                    # Nonconstant per-channel input, with an explicit512-channel tail.
                    input_row = b"".join(
                        struct.pack("<f", ((c % 29) - 14) / 32 + position / 64)
                        for c in range(geometry["hidden"])
                    )
                    residual = input_row + struct.pack("<f", -31.0) * (
                        (geometry["residual_bytes"] - len(input_row)) // 4 + 64
                    )
                    control = bytearray(4192)
                    struct.pack_into("<8i", control, 0, 1, 1, 0, 1, position, 0, 0, -1)
                    buffers = [
                        residual,
                        state,
                        bytes(control),
                        bytes([83]) * geometry["capture_bytes"],
                        bytes(rows),
                    ]
                    for i, data in enumerate(buffers, 1):
                        save(case / f"arg{i}.npy", data)
                    selected = root + ("_t3" if static_rows == 3 else "")
                    declarations = ",".join(f"%a{i}:buffer" for i in range(6))
                    tensors = ",".join(
                        [f"tensor<{length}xi8>"]
                        + [f"tensor<{len(x)}xi8>" for x in buffers]
                    )
                    fixture = f"command.decl @{selected}() launch({declarations})\nfunc.def @noop({declarations}) {{ func.return }}\ncheck.scenario @actual_block {{\n check.trial[1](%trial:index,%entropy:check.entropy) {{\n"
                    fixture += f'  %a0 = check.file.read.npy path("/proc/self/fd/{fd}") : tensor<{length}xi8>\n'
                    for i, data in enumerate(buffers, 1):
                        fixture += f'  %a{i} = check.file.read.npy path("{case / f"arg{i}.npy"}") : tensor<{len(data)}xi8>\n'
                    fixture += f"  check.compare<@{selected},@noop>(%a0,%a1,%a2,%a3,%a4,%a5) : ({tensors}) -> () {{\n"
                    for i, size in ((0, length), (3, len(control)), (5, len(rows))):
                        fixture += f"   check.expect.bitwise actual(%a{i}) expected(%a{i}) : tensor<{size}xi8>\n"
                    fixture += "  }\n }\n check.return\n}\n"
                    (case / "check.loom").write_text(fixture)
                    capture = case / "capture"
                    capture.mkdir(exist_ok=True)
                    command = [
                        str(args.runner),
                        str(case / "check.loom"),
                        "--library=" + str(module),
                        "--case=@actual_block",
                        "--device=amdgpu",
                    ]
                    if attention_only:
                        command.extend(
                            [
                                "--capture-output-root=" + str(capture.resolve()),
                                *["--capture-argument=" + str(i) for i in (1, 2, 4)],
                            ]
                        )
                    with (
                        args.gpu_lock.open("a") as lock,
                        (case / "execution.log").open("w") as log,
                    ):
                        if not attention_only:
                            fcntl.flock(lock, fcntl.LOCK_EX)
                        result = subprocess.run(
                            command,
                            env=dict(env, LOOM_FFN_CAPTURE_DIR=str(capture)),
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            pass_fds=(fd,),
                        )
                    assert result.returncode == 0, case / "execution.log"
                    output = load(capture / "product0_call0_after_arg1.npy")
                    next_state = load(capture / "product0_call0_after_arg2.npy")
                    active = output[: len(input_row)]
                    floats(active)
                    if attention_only:
                        attended = load(capture / "product0_call0_after_arg4.npy")
                        # Actual H256 complete attended output; all other
                        # caller-owned bytes remain the original sentinel.
                        used = geometry["query_width"] * 4
                        floats(attended[:used])
                        assert any(value != 0 for value in floats(attended[:used]))
                        assert attended[used:] == buffers[3][used:]
                    assert active != input_row, (block, step, "nontrivial residual")
                    # Canonical projections/FFN own all staticT private rows.
                    # Only rows outside staticT are preservation boundaries.
                    static_bytes = static_rows * len(input_row)
                    floats(output[:static_bytes])
                    assert output[static_bytes:] == residual[static_bytes:], (
                        block,
                        step,
                        "outside staticT residual",
                    )
                    assert next_state[:origin] == state[:origin]
                    assert next_state[origin + payload :] == state[origin + payload :]
                    if step != "reset":
                        assert (
                            next_state[origin : origin + payload]
                            != state[origin : origin + payload]
                        )
                    if gdn:
                        floats(next_state[origin : origin + payload])
                    else:
                        cursor = origin
                        for plane in (0, 1):
                            begin = (
                                origin
                                + plane
                                * geometry["pool"]
                                * geometry["plane_token_bytes"]
                                + (
                                    (1 - position // 64) * 64 + position % 64
                                    if attention_only
                                    else position
                                )
                                * geometry["plane_token_bytes"]
                            )
                            end = begin + geometry["plane_token_bytes"]
                            assert next_state[cursor:begin] == state[cursor:begin], (
                                block,
                                step,
                                "cache prefix",
                            )
                            if step != "reset":
                                assert next_state[begin:end] != state[begin:end]
                            else:
                                assert next_state[begin:end] == first[1][begin:end], (
                                    block,
                                    "reset cache row",
                                )
                            cursor = end
                        assert next_state[cursor:] == state[cursor:]
                    if step == "fresh":
                        first = (active, next_state)
                    if step == "reset":
                        assert first[0] == active, (block, "dirty reset replay")
                        if gdn:
                            assert (
                                first[1][origin : origin + payload]
                                == next_state[origin : origin + payload]
                            ), (block, "dirty reset GDN state")
                    if step == "partial":
                        assert first[1] == next_state, (block, "T3/N1 state")
                        assert all(
                            abs(a - b) <= 1e-4 + 1e-4 * abs(b)
                            for a, b in zip(floats(active), floats(first[0]))
                        ), (block, "T3/N1 active")
                    identity = (digest(output), digest(next_state))
                    key = (block, step)
                    if form == "loom":
                        variants[key] = identity
                    else:
                        assert variants[key] == identity, (key, "SOURCE/BC parity")
                    state = next_state
                    record["runs"].append(
                        {
                            "block": block,
                            "compact_ordinal": ordinal,
                            "down_weight_bytes": reflected_sizes.get(
                                f"blk.{layer}.ffn_down.weight"
                            ),
                            "reflected_bank_bytes": length,
                            "attention_only": attention_only,
                            "value_weight_bytes": reflected_sizes.get(
                                f"blk.{layer}.attn_v.weight"
                            ),
                            "form": form,
                            "step": step,
                            "position": position,
                            "static_rows": static_rows,
                            "active_rows": 1,
                            "module_sha256": digest(module.read_bytes()),
                            "output_sha256": identity[0],
                            "state_sha256": identity[1],
                        }
                    )
                    (args.output / "results.json").write_text(
                        json.dumps(record, indent=2) + "\n"
                    )
                    for path in capture.glob("*.npy"):
                        path.unlink()
                    for path in case.glob("arg*.npy"):
                        path.unlink()
            finally:
                if state_lock is not None:
                    state_lock.close()
                    lease_record["released"] = time.time()
                    lease_record["all_owned_children_exited"] = True
                    (args.output / "results.json").write_text(
                        json.dumps(record, indent=2) + "\n"
                    )
                os.close(fd)
    record["passed"] = True
    (args.output / "results.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "emitted",
        "gguf",
        "reflector",
        "runner",
        "output",
        "gpu-lock",
    ):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--raw-four-billion", action="store_true")
    parser.add_argument(
        "--attention-only",
        action="store_true",
        help="Bounded actual Qwen attention state; requires exclusive neutral-FFN test product",
    )
    args = parser.parse_args()
    assert sys.prefix != sys.base_prefix and not site.ENABLE_USER_SITE
    assert sys.byteorder == "little" and not os.environ.get("PYTHONPATH")
    assert not os.environ.get("PYTHONHOME")
    args.output.mkdir(parents=True, exist_ok=True)
    geometry = json.loads((args.emitted / "layout.json").read_text())
    assert not (args.raw_four_billion and args.attention_only)
    if args.raw_four_billion or args.attention_only:
        return raw_four_billion(args, geometry)
    assert args.reference, "--reference is required unless --raw-four-billion"
    reference = json.loads((args.reference / "capture.json").read_text())
    assert Path(reference["model"]).resolve() == args.gguf.resolve()
    assert reference["n_gpu_layers"] == 0 and reference["kv_dtype"] == "f16"
    assert geometry["hidden"] in (1024, 5120) and geometry["pool"] == 64
    assert [(x["step"], x["position"], x["token"]) for x in reference["captures"]] == [
        (0, 0, 100),
        (1, 1, 200),
        ("reset", 0, 100),
    ]
    env = dict(os.environ, PYTHONNOUSERSITE="1", PARAMETER_GGUF=str(args.gguf))
    record = {
        "passed": False,
        "geometry": geometry,
        "reference": reference,
        "criteria": {
            "relative_l2": RELATIVE_L2_LIMIT,
            "residual_delta_relative_l2": RELATIVE_L2_LIMIT,
            "max_absolute_floor": ABSOLUTE_FLOOR,
            "max_relative_scale": MAX_RELATIVE_SCALE,
            "zero_norm_rule": "zero reference norm requires exactly zero error",
        },
        "runs": [],
        "comparisons": [],
    }

    def publish():
        (args.output / "results.json").write_text(json.dumps(record, indent=2) + "\n")

    def reference_tensor(capture, name):
        tensor = capture["tensors"][name]
        assert tensor["dtype"] == "f32" and tensor["shape"] == [geometry["hidden"]]
        path = (args.reference / tensor["path"]).resolve()
        assert path.parent == args.reference.resolve()
        data = path.read_bytes()
        assert len(data) == geometry["hidden"] * 4
        floats(data)
        return data

    banks = []
    variants = {}
    for form in ("loom", "loombc"):
        module = args.emitted / ("configured_blocks." + form)
        for block, layer, input_name, output_name in (
            ("gdn0", 0, "model.input_embed", "l_out-0"),
            ("attention3", 3, "l_out-2", "l_out-3"),
        ):
            root = "validated.qwen." + block
            work = args.output / (block + "-" + form)
            work.mkdir(exist_ok=True)
            reflected = work / "parameters.tsv"
            with reflected.open("w") as out, (work / "reflection.log").open("w") as err:
                subprocess.run(
                    [str(args.reflector), root, str(module)],
                    env=env,
                    stdout=out,
                    stderr=err,
                    check=True,
                )
            roots = re.findall(
                r"ROOT (\d+) length=(\d+) alignment=(\d+)",
                (work / "reflection.log").read_text(),
            )
            assert len(roots) == 1 and roots[0][0] == "0"
            length = int(roots[0][1])
            fd = os.memfd_create("qwen-actual-block-bank", os.MFD_CLOEXEC)
            banks.append(fd)
            header = npy_header(length)
            os.ftruncate(fd, len(header) + length)
            os.pwrite(fd, header, 0)
            payloads = []
            with args.gguf.open("rb", buffering=0) as source:
                for line in reflected.read_text().splitlines():
                    name, offset, size, buffer, origin = line.split("\t")
                    assert int(buffer) == 0
                    source.seek(int(origin))
                    remaining, destination = int(size), len(header) + int(offset)
                    sha = hashlib.sha256()
                    while remaining:
                        data = source.read(min(remaining, 1024 * 1024))
                        assert data
                        sha.update(data)
                        assert os.pwrite(fd, data, destination) == len(data)
                        remaining -= len(data)
                        destination += len(data)
                    payloads.append(
                        {
                            "name": name,
                            "bytes": int(size),
                            "source": int(origin),
                            "sha256": sha.hexdigest(),
                        }
                    )
            assert sorted(x["name"] for x in payloads) == sorted(
                geometry["bindings"][str(layer)]
            )
            record["runs"].append(
                {
                    "block": block,
                    "form": form,
                    "module_sha256": digest(module.read_bytes()),
                    "payloads": payloads,
                }
            )
            payload_size = (
                geometry["gdn_state_bytes"]
                if block == "gdn0"
                else 2 * geometry["pool"] * geometry["plane_token_bytes"]
            )
            state_origin = geometry["state_origin"]
            initial_state = (
                bytes([91]) * state_origin + bytes(payload_size) + bytes([91]) * 256
            )
            rows = bytearray(geometry["map_origin"] + 4)
            struct.pack_into(
                "<4q", rows, 0, state_origin, state_origin, state_origin, 0
            )
            struct.pack_into("<i", rows, geometry["map_origin"], 0)
            state = initial_state
            first = None
            for capture in reference["captures"]:
                step = capture["step"]
                case = work / str(step)
                case.mkdir(exist_ok=True)
                if step == "reset":
                    state = initial_state
                reference_input = reference_tensor(capture, input_name)
                expected = reference_tensor(capture, output_name)
                residual = reference_input + struct.pack("<f", -31.0) * (
                    (geometry["residual_bytes"] - len(reference_input)) // 4 + 64
                )
                control = bytearray(4192)
                struct.pack_into(
                    "<8i", control, 0, 1, 1, 0, 1, capture["position"], 0, 0, -1
                )
                buffers = [
                    residual,
                    state,
                    bytes(control),
                    bytes([83]) * geometry["capture_bytes"],
                    bytes(rows),
                ]
                for i, data in enumerate(buffers, 1):
                    save(case / f"arg{i}.npy", data)
                declarations = ",".join(f"%a{i}:buffer" for i in range(6))
                tensors = ",".join(
                    [f"tensor<{length}xi8>"] + [f"tensor<{len(x)}xi8>" for x in buffers]
                )
                fixture = f"command.decl @{root}() launch({declarations})\nfunc.def @noop({declarations}) {{ func.return }}\ncheck.scenario @actual_block {{\n check.trial[1](%trial:index,%entropy:check.entropy) {{\n"
                fixture += f'  %a0 = check.file.read.npy path("/proc/self/fd/{fd}") : tensor<{length}xi8>\n'
                for i, data in enumerate(buffers, 1):
                    fixture += f'  %a{i} = check.file.read.npy path("{case/f"arg{i}.npy"}") : tensor<{len(data)}xi8>\n'
                fixture += f"  check.compare<@{root},@noop>(%a0,%a1,%a2,%a3,%a4,%a5) : ({tensors}) -> () {{\n"
                for i, size in ((0, length), (3, len(control)), (5, len(rows))):
                    fixture += f"   check.expect.bitwise actual(%a{i}) expected(%a{i}) : tensor<{size}xi8>\n"
                fixture += "  }\n }\n check.return\n}\n"
                (case / "check.loom").write_text(fixture)
                capture_dir = case / "capture"
                capture_dir.mkdir(exist_ok=True)
                command = [
                    str(args.runner),
                    str(case / "check.loom"),
                    "--library=" + str(module),
                    "--case=@actual_block",
                    "--device=amdgpu",
                ]
                with (
                    args.gpu_lock.open("a") as lock,
                    (case / "execution.log").open("w") as log,
                ):
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    result = subprocess.run(
                        command,
                        env=dict(env, LOOM_FFN_CAPTURE_DIR=str(capture_dir)),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        pass_fds=(fd,),
                    )
                assert result.returncode == 0, case / "execution.log"
                output = load(capture_dir / "product0_call0_after_arg1.npy")
                next_state = load(capture_dir / "product0_call0_after_arg2.npy")
                assert (
                    output[len(reference_input) :] == residual[len(reference_input) :]
                ), (block, step, "inactive residual")
                assert next_state[:state_origin] == initial_state[:state_origin]
                assert (
                    next_state[state_origin + payload_size :]
                    == initial_state[state_origin + payload_size :]
                )
                if block == "attention3":
                    cursor = state_origin
                    permitted = [
                        (
                            state_origin
                            + plane * geometry["pool"] * geometry["plane_token_bytes"]
                            + capture["position"] * geometry["plane_token_bytes"],
                            geometry["plane_token_bytes"],
                        )
                        for plane in (0, 1)
                    ]
                    for begin, size in permitted:
                        assert next_state[cursor:begin] == state[cursor:begin]
                        cursor = begin + size
                    assert next_state[cursor:] == state[cursor:]
                actual_f, expected_f = floats(output[: len(expected)]), floats(expected)
                errors = [a - b for a, b in zip(actual_f, expected_f)]
                max_reference = max(abs(x) for x in expected_f)
                error_sum = sum(x * x for x in errors)

                def relative_error(values):
                    norm = sum(x * x for x in values)
                    return (
                        math.sqrt(error_sum / norm)
                        if norm
                        else (0.0 if error_sum == 0 else None)
                    )

                relative_l2 = relative_error(expected_f)
                max_absolute = max(abs(x) for x in errors)
                input_f = floats(reference_input)
                reference_delta = [y - x for x, y in zip(input_f, expected_f)]
                delta_relative_l2 = relative_error(reference_delta)
                max_delta = max(abs(x) for x in reference_delta)
                numerical_ok = (
                    relative_l2 is not None
                    and delta_relative_l2 is not None
                    and relative_l2 <= RELATIVE_L2_LIMIT
                    and delta_relative_l2 <= RELATIVE_L2_LIMIT
                    and max_absolute
                    <= ABSOLUTE_FLOOR + MAX_RELATIVE_SCALE * max_reference
                    and max_absolute <= ABSOLUTE_FLOOR + MAX_RELATIVE_SCALE * max_delta
                )
                item = {
                    "block": block,
                    "form": form,
                    "step": step,
                    "position": capture["position"],
                    "relative_l2": relative_l2,
                    "residual_delta_relative_l2": delta_relative_l2,
                    "max_absolute": max_absolute,
                    "max_reference": max_reference,
                    "max_reference_delta": max_delta,
                    "numerical_pass": numerical_ok,
                    "output_sha256": digest(output),
                    "state_sha256": digest(next_state),
                }
                record["comparisons"].append(item)
                (case / "actual.f32").write_bytes(output[: len(expected)])
                (case / "reference.f32").write_bytes(expected)
                if step == 0:
                    first = (output, next_state)
                if step == "reset":
                    assert first == (output, next_state), (block, form, "reset replay")
                key = (block, step)
                if form == "loom":
                    variants[key] = (digest(output), digest(next_state))
                else:
                    assert variants[key] == (digest(output), digest(next_state)), (
                        block,
                        step,
                        "source/bytecode parity",
                    )
                state = next_state
                publish()
                # Retain small numerical outputs/hashes and logs, not copied banks.
                for path in capture_dir.glob("*.npy"):
                    path.unlink()
                for path in case.glob("arg*.npy"):
                    path.unlink()
                assert numerical_ok, item
                print(block, form, step, "PASS", flush=True)
    for fd in banks:
        os.close(fd)
    record["passed"] = True
    publish()


if __name__ == "__main__":
    main()
