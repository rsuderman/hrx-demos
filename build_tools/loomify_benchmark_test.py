# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
import contextlib
import json
import sys
import threading
from unittest import mock
import copy
import importlib.util
from pathlib import Path
import unittest
import tempfile

spec = importlib.util.spec_from_file_location(
    "benchmark", Path(__file__).with_name("loomify-benchmark.py")
)
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)


class RatesTest(unittest.TestCase):
    def test_actual_device_full_offload_and_wrong_device_rejection(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            pci = root / "0000:c2:00.0"
            pci.mkdir()
            (pci / "vendor").write_text("0x1002\n")
            (root / "card1").mkdir()
            (root / "card1" / "device").symlink_to(pci, target_is_directory=True)
            status = dict(
                server=dict(
                    resources=dict(
                        devices=[
                            dict(
                                driver="amd",
                                physical_devices=[
                                    dict(name="AMD Radeon 8060S Graphics")
                                ],
                            )
                        ]
                    )
                )
            )
            log = "using device Vulkan0 (Radeon 8060S Graphics (RADV STRIX_HALO)) (0000:c2:00.0)\noffloaded 25/25 layers to GPU\n"
            self.assertEqual(
                b.physical_vulkan_evidence(log, status, root)["pci"], "0000:c2:00.0"
            )
            for wrong in (
                log.replace("25/25", "1/25"),
                log.replace("c2:00.0", "c3:00.0"),
                log.replace("Radeon 8060S", "llvmpipe"),
            ):
                with self.subTest(log=wrong), self.assertRaises(RuntimeError):
                    b.physical_vulkan_evidence(wrong, status, root)

    def records(self):
        return [
            dict(event="admit", request=7),
            dict(event="span", request=7, epoch=1),
            dict(
                event="epoch",
                epoch=1,
                prefill_tokens=256,
                decode_tokens=0,
                model_ns=1_000_000_000,
            ),
            dict(event="span", request=7, epoch=2),
            dict(
                event="epoch",
                epoch=2,
                prefill_tokens=0,
                decode_tokens=63,
                model_ns=2_000_000_000,
            ),
            dict(event="request_end", request=7),
        ]

    def test_phase_units_and_method_counts(self):
        self.assertEqual(
            b.epoch_rates(self.records()), dict(prefill_tps=256, decode_tps=31.5)
        )

    def test_mixed_epoch_not_fractionally_split(self):
        records = self.records()
        records[2]["decode_tokens"] = 1
        self.assertIsNone(b.epoch_rates(records)["prefill_tps"])

    def test_drop_foreign_missing_and_speculation_rejected(self):
        for changed in ("gap", "foreign", "missing", "speculation"):
            records = self.records()
            if changed == "gap":
                records.append(dict(event="gap"))
            if changed == "foreign":
                records[1]["request"] = 9
            if changed == "missing":
                records.pop(1)
            if changed == "speculation":
                records[1]["verification_epochs"] = 1
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                b.epoch_rates(records)

    def test_median_range_and_missing_not_zero(self):
        samples = [dict(rate=x) for x in (20, 30, 10)]
        self.assertEqual(
            b.summarize(samples, "rate"), dict(median=20, minimum=10, maximum=30)
        )
        samples[0]["rate"] = None
        self.assertIsNone(b.summarize(samples, "rate"))


class ProgressTest(unittest.TestCase):
    def test_heartbeat_visible_while_request_is_blocked(self):
        seen = []
        heartbeat = threading.Event()
        value = object()

        def publish(progress):
            seen.append(progress)
            if len(seen) > 1:
                heartbeat.set()

        def action():
            self.assertTrue(heartbeat.wait(3))
            self.assertEqual(seen[-1]["state"], "running")
            return value

        self.assertIs(b.tracked_request(action, publish, "loom", "warmup"), value)
        self.assertEqual(seen[-1]["state"], "complete")
        self.assertGreaterEqual(seen[-1]["elapsed_seconds"], 1)

    def test_cancel_retains_first_sample_and_bounded_runtime_logs(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            report = root / "report.json"
            config = dict(
                llama_server=sys.executable,
                scratch=str(root),
                converter="unused",
                serve="unused",
                gpu_lock="unused",
                selection={"weights": [{"path": "unused"}]},
                accepted_preflight={
                    "loom": {"state": "pass"},
                    "vulkan": {"state": "pass"},
                },
                options=dict(context_capacity=1024, prefill_capacity=256),
            )

            class Session:
                def __init__(self, binary, model, directory, *args):
                    self.directory = directory
                    self.status = {}
                    self.command = ["fake"]
                    self.process = mock.Mock(returncode=0)

                def __enter__(self):
                    self.directory.mkdir()
                    (self.directory / "serve.log").write_text("x" * 9000 + "KEPT")
                    return self

                def __exit__(self, *args):
                    return False

                def count(self, *args):
                    return 240

                def complete(self, *args):
                    return {"request_ms": 100}

            def export(*args):
                package = args[2]
                package.mkdir()
                (package.parent / "export.log").write_text("export kept")
                return package / "model.json"

            calls = []

            def sample(*args):
                calls.append(1)
                if len(calls) == 2:
                    saved = json.loads(report.read_text())
                    self.assertEqual(
                        len(saved["partial_measurements"]["loom"]["samples"]), 1
                    )
                    self.assertEqual(saved["progress"]["sample_index"], 2)
                    raise KeyboardInterrupt
                return dict(request_ms=10, prefill_tps=10, decode_tps=10)

            with (
                mock.patch.object(b.serve, "export_package", side_effect=export),
                mock.patch.object(b.serve, "package_identity", return_value={}),
                mock.patch.object(b.serve, "Session", Session),
                mock.patch.object(
                    b.functional, "gpu_lease", return_value=contextlib.nullcontext()
                ),
                mock.patch.object(b, "sample", side_effect=sample),
            ):
                result = b.run(config, report)
            self.assertEqual(result["phase"], "interrupted")
            self.assertEqual(result["results"]["benchmark"]["state"], "fail")
            partial = result["partial_measurements"]["loom"]
            self.assertEqual(len(partial["samples"]), 1)
            self.assertEqual(partial["state"], "partial")
            self.assertFalse(partial["qualified"])
            self.assertNotIn("prefill", partial)
            self.assertTrue(result["logs"]["loom/serve.log"]["truncated"])
            self.assertTrue(result["logs"]["loom/serve.log"]["tail"].endswith("KEPT"))
            self.assertLessEqual(
                len(result["logs"]["loom/serve.log"]["tail"].encode()), 8000
            )
            self.assertEqual(list(root.iterdir()), [report])


if __name__ == "__main__":
    unittest.main()
