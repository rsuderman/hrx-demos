# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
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


if __name__ == "__main__":
    unittest.main()
