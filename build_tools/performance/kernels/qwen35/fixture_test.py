#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""CPU checks for independent math, guards and external-input rejection."""

import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path
import struct
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    "fixture", Path(__file__).with_name("fixture.py")
)
f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)


def npy(path, dtype, shape, data):
    header = repr({"descr": dtype, "fortran_order": False, "shape": shape}).encode()
    header += b" " * ((-10 - len(header) - 1) % 64) + b"\n"
    path.write_bytes(
        b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + data
    )


class PrefillFixtureTest(unittest.TestCase):
    def test_independent_logical_dot_and_q8_losslessness(self):
        h = f.helpers()
        values = f.anchors(h)
        for row in [0, 19, 63, 127]:
            x = []
            for column in range(f.K):
                group = column // 32
                value = (row + 1) * (group % 8 + 1) * 127 / 128
                x.append(-value if group % 4 == 2 else value)
            self.assertGreater(len(set(x)), 4)
            # Independent quantization of each logical32-value block. All
            # selected codes/scales are exact; no candidate packed data used.
            reconstructed = []
            for begin in range(0, f.K, 32):
                block = x[begin : begin + 32]
                d = h.f16(max(map(abs, block)) / 127)
                codes = [round(value / d) for value in block]
                self.assertEqual({abs(code) for code in codes}, {127})
                reconstructed += [d * code for code in codes]
            self.assertEqual(reconstructed, x)
            for channel in range(4):
                # Scalar mathematical dot, not the closed-form sum in anchors.
                gate = h.f32(sum(value * h.f16((channel + 1) / 4096) for value in x))
                up = h.f32(sum(value * h.f16((4 - channel) / 8192) for value in x))
                expected = h.f32(h.f32(gate / (1 + math.exp(-gate))) * up)
                self.assertEqual(expected, values[row][channel])

    def test_serving_shape_production_route_and_guards(self):
        text = f.synthetic(f.helpers())
        self.assertIn("%R = index.constant 128", text)
        self.assertIn("%C = index.constant 512", text)
        self.assertIn("%packed_bytes = index.constant 589824", text)
        self.assertIn("%ffn_bytes = index.constant 7340032", text)
        self.assertIn("template.apply<@llm.ffn.gate_up_prefill>", text)
        for name in [
            "prefix",
            "suffix",
            "tail",
            "input_owner",
            "gate_owner",
            "up_owner",
            "count",
        ]:
            self.assertIn(f"check.expect.bitwise actual(%{name})", text)
        self.assertEqual(text.count("check.benchmark<"), 1)

    def test_merged_projection_provider_config_closure_is_exact(self):
        # Final compilation resolves even unselected format providers. Read the
        # maintained declaration owners rather than assert one observed error.
        sources = list((f.ROOT / "lib/kernels/projection").glob("*.loom")) + [
            f.ROOT / "lib/programs/projection/projection.loom",
            f.ROOT / "lib/programs/ffn/gate_up.loom",
            *list((f.ROOT / "lib/kernels/quantization").glob("q8_1_x4*.loom")),
        ]
        required = set()
        for source in sources:
            required.update(
                re.findall(r"^config.decl @([^ ]+)", source.read_text(), re.M)
            )
        actual = dict(
            re.findall(
                r"^config.def @([^ ]+) = ([0-9]+) : index", f.declarations(), re.M
            )
        )
        self.assertEqual(set(actual), required)
        for name, value in actual.items():
            expected = (
                4096
                if name.endswith("group_capacity")
                else f.CAPACITY if name.endswith("token_capacity") else f.N
            )
            self.assertEqual(int(value), expected, name)

    def test_npy_contract_rejects_wrong_type_truncation_and_nan(self):
        with tempfile.TemporaryDirectory() as temporary:
            p = Path(temporary) / "input.npy"
            npy(p, "<f4", (2,), struct.pack("<ff", 1, 2))
            f.npy_contract(p, "<f4", (2,))
            with self.assertRaises(ValueError):
                f.npy_contract(p, "|i1", (2,))
            p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                f.npy_contract(p, "<f4", (2,))
            npy(p, "<f4", (2,), struct.pack("<ff", 1, float("nan")))
            with self.assertRaises(ValueError):
                f.npy_contract(p, "<f4", (2,))
            npy(p, "<f4", (2,), struct.pack("<ff", 1, 1))
            with self.assertRaises(ValueError):
                f.npy_contract(p, "<f4", (2,))

    def test_external_requires_independent_policy_and_exact_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            npy(
                directory / "input.npy",
                "<f4",
                (f.CAPACITY * f.K,),
                struct.pack("<ff", 1, -1) * (f.CAPACITY * f.K // 2),
            )
            for name in ["gate", "up"]:
                npy(
                    directory / (name + ".npy"),
                    "|i1",
                    (f.WEIGHT_BYTES,),
                    bytes(range(256)) * (f.WEIGHT_BYTES // 256),
                )
            npy(
                directory / "expected.npy",
                "<f4",
                (f.ROWS * f.N,),
                struct.pack("<f", 0) * (f.ROWS * f.N),
            )
            meta = {
                "source": "CPU contract test only, not model data",
                "oracle": "test-only zeros; no numerical performance claim",
                "numeric_policy": "canonical-q8_1_x4-q4k-f32-swiglu",
                "files": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in directory.glob("*.npy")
                },
            }
            (directory / "provenance.json").write_text(json.dumps(meta))
            text = f.external(directory)
            self.assertIn("check.file.read.npy", text)
            self.assertIn(".golden>", text)
            self.assertIn("check.expect.bitwise actual(%tail)", text)
            meta["numeric_policy"] = "donor-row-scaled-f16"
            (directory / "provenance.json").write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                f.external(directory)
            meta["numeric_policy"] = "canonical-q8_1_x4-q4k-f32-swiglu"
            meta["files"]["gate.npy"] = "0" * 64
            (directory / "provenance.json").write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                f.external(directory)


if __name__ == "__main__":
    unittest.main()
