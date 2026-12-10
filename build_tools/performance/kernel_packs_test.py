# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""CPU-only fixture, data validation and command-plumbing checks; no GPU claim."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
PACKS = Path(__file__).with_name("kernels")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class KernelPacksTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="kernel-packs-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_llama_has_only_two_full_cut_scenarios_and_original_oracle(self):
        output = self.root / "llama.loom"
        subprocess.run(
            [sys.executable, str(PACKS / "llama3b/fixture_recipe.py"), str(output)],
            check=True,
        )
        text = output.read_text()
        self.assertEqual(text.count("check.scenario @"), 2)
        self.assertEqual(text.count("check.benchmark<"), 2)
        self.assertNotIn("compatible_pair_", text)
        self.assertNotIn(
            "@compatible_gated.old", (PACKS / "llama3b/programs.loom").read_text()
        )
        for active in (19, 128):
            self.assertIn(f"compatible_cut_r128_k3072_n8192_active{active}", text)
        self.assertIn("check.expect.bitwise actual(%out_inactive)", text)
        # Independent Q8 F16 rounding anchor, not a production dequantizer.
        rounded = struct.unpack("<e", struct.pack("<e", 1 / 127))[0] * 127
        self.assertEqual(rounded, 0.99993896484375)
        self.assertIn(str(rounded), (PACKS / "llama3b/programs.loom").read_text())

    def test_attention_nonuniform_anchor_is_finite_and_preserves_required_clear(self):
        fixture = load("qwen3_fixture", PACKS / "qwen3/fixtures.py")
        for length in (128, 191, 254):
            values = fixture.anchor(length)
            self.assertEqual(len(values), 2048)
            self.assertGreater(max(values) - min(values), 0.01)
        text = fixture.fixtures()
        for length in (128, 191, 254):
            for route in ("baseline", "compact"):
                self.assertIn(f"@bench_ctx{length}_{route}", text)
        self.assertIn("check.expect.bitwise actual(%inactive)", text)
        programs = (PACKS / "qwen3/programs.loom").read_text()
        self.assertIn(
            "kernel.launch @decoder.padding.clear_inactive(%output)", programs
        )
        self.assertIn("command.def public @decoder.padding.baseline", programs)

    def write_npy(self, name, values, dtype="<f4"):
        header = repr(
            {"descr": dtype, "fortran_order": False, "shape": (len(values),)}
        ).encode()
        header += b" " * ((-10 - len(header) - 1) % 64) + b"\n"
        path = self.root / (name + ".npy")
        codes = {"<f4": "f", "<i4": "i"}
        path.write_bytes(
            b"\x93NUMPY\x01\x00"
            + struct.pack("<H", len(header))
            + header
            + struct.pack("<" + codes[dtype] * len(values), *values)
        )
        manifest = {
            "format_version": 1,
            "data_origin": "unit fixture, not model data",
            "oracle": "independent unit literal",
            "files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()},
        }
        (self.root / "provenance.json").write_text(json.dumps(manifest))
        return path

    def test_external_inputs_require_shape_hash_and_finite_oracle(self):
        helper = load("npy_inputs", PACKS / "npy_inputs.py")
        path = self.write_npy("golden", [1.0, 2.0])
        self.assertEqual(
            json.loads(helper.checked_file(self.root, "golden", "<f4", 2, 2)), str(path)
        )
        with self.assertRaisesRegex(ValueError, "expected flat"):
            helper.checked_file(self.root, "golden", "<f4", 3)
        path.write_bytes(path.read_bytes()[:-1] + b"\x01")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            helper.checked_file(self.root, "golden", "<f4", 2)
        self.write_npy("golden", [float("nan"), 2.0])
        with self.assertRaisesRegex(ValueError, "finite"):
            helper.checked_file(self.root, "golden", "<f4", 2, 2)

    def test_external_llama_uses_read_only_golden_and_inactive_guard(self):
        module = load("llama_realistic", PACKS / "llama3b/realistic.py")
        with patch.object(module, "checked_file", return_value='"/external/input.npy"'):
            text = module.module(self.root)
        self.assertEqual(text.count("check.scenario @"), 2)
        self.assertIn("command.def @llama3b.realistic() launch", text)
        self.assertIn("check.expect.bitwise actual(%inactive)", text)
        self.assertIn("check.expect.bitwise actual(%golden)", text)
        self.assertIn(
            "@compatible_gated.complete_cut(%count, %lhs, %rhs, %gamma, %gate, %up, %output)",
            text,
        )
        self.assertNotIn("check.file.write", text)

    def stub_tools(self, model):
        fake_bin = self.root / "bin"
        fake_bin.mkdir()
        module = (
            self.root
            / "built/build_tools/performance/kernels"
            / model
            / "module_text.loom"
        )
        module.parent.mkdir(parents=True)
        module.write_text("// fake native artifact for command-plumbing test only\n")
        log = self.root / "commands.jsonl"
        program = fake_bin / "native"
        program.write_text("""#!/usr/bin/env python3
import json,os,sys
with open(os.environ['COMMAND_LOG'],'a') as s:s.write(json.dumps(sys.argv[1:])+'\\n')
if sys.argv[1:2]==['info']:print(os.environ['FAKE_BAZEL_BIN'])
if any(a.startswith('--case=') for a in sys.argv):
 scenario=next(a.split('=@',1)[1] for a in sys.argv if a.startswith('--case='))
 report=dict(format='loom.test.v0',case_count=0,scenario_count=1,sample_count=0,failed_sample_count=0,failed_trial_count=0,skipped_case_count=0,skipped_scenario_count=0,planning_issue_count=0,xfail_count=0,xpass_count=0,xfail_mismatch_count=0,trial_count=1,trials=[dict(scenario=scenario,passed=True)])
 if os.environ.get('FAKE_SKIP'):report.update(skipped_scenario_count=1,trial_count=0,trials=[])
 print(json.dumps(report))
for x in sys.argv[1:]:
 if x.startswith('--output='):
  from pathlib import Path
  Path(x.split('=',1)[1]).write_text('{}\\n')
""")
        program.chmod(0o755)
        env = dict(
            os.environ,
            BAZEL=str(program),
            LOOM_TEST=str(program),
            LOOM_BENCHMARK=str(program),
            COMMAND_LOG=str(log),
            FAKE_BAZEL_BIN=str(self.root / "built"),
            PYTHONDONTWRITEBYTECODE="1",
        )
        return env, log

    def test_shell_smoke_checks_exact_cases_before_any_timing(self):
        env, log = self.stub_tools("llama3b")
        output = self.root / "out"
        subprocess.run(
            ["bash", str(PACKS / "llama3b/run.sh"), str(output), "smoke"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        commands = [json.loads(s) for s in log.read_text().splitlines()]
        cases = [a for c in commands for a in c if a.startswith("--case=")]
        self.assertEqual(
            cases,
            [
                "--case=@compatible_cut_r128_k3072_n8192_active19",
                "--case=@compatible_cut_r128_k3072_n8192_active128",
            ],
        )
        self.assertFalse(any("--measure=dispatch_complete" in c for c in commands))
        self.assertIn("diagnostic only", (output / "data-policy.txt").read_text())

    def test_benchmark_keeps_checked_complete_boundary_and_hot_label(self):
        env, log = self.stub_tools("qwen3")
        output = self.root / "out"
        subprocess.run(
            ["bash", str(PACKS / "qwen3/run.sh"), str(output), "benchmark"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        commands = [json.loads(s) for s in log.read_text().splitlines()]
        measured = [c for c in commands if "--measure=dispatch_complete" in c]
        self.assertEqual(len(measured), 3)
        self.assertFalse(any("compact" in a for c in measured for a in c))
        for command in measured:
            self.assertIn("--scenario-correctness=true", command)
            self.assertIn("--input-ring-count=1", command)
        self.assertIn("cache-hot", (output / "reuse-policy.txt").read_text())

    def test_success_exit_with_skipped_scenario_never_times(self):
        env, log = self.stub_tools("qwen3")
        env["FAKE_SKIP"] = "1"
        result = subprocess.run(
            ["bash", str(PACKS / "qwen3/run.sh"), str(self.root / "out"), "benchmark"],
            env=env,
            capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        commands = [json.loads(s) for s in log.read_text().splitlines()]
        self.assertFalse(any("--measure=dispatch_complete" in c for c in commands))

    def test_report_rejects_zero_trials_and_wrong_selection(self):
        checker = load("check_report", PACKS / "check_report.py")
        report = dict(
            format="loom.test.v0",
            case_count=0,
            scenario_count=1,
            sample_count=0,
            failed_sample_count=0,
            failed_trial_count=0,
            skipped_case_count=0,
            skipped_scenario_count=0,
            planning_issue_count=0,
            xfail_count=0,
            xpass_count=0,
            xfail_mismatch_count=0,
            trial_count=0,
            trials=[],
        )
        with self.assertRaises(ValueError):
            checker.validate(report, "expected")
        report.update(trial_count=1, trials=[dict(scenario="other", passed=True)])
        with self.assertRaises(ValueError):
            checker.validate(report, "expected")
        report["trials"][0]["scenario"] = "expected"
        checker.validate(report, "expected")

    def test_streaming_request_without_external_data_fails_before_build(self):
        env, log = self.stub_tools("llama3b")
        env["LLAMA3B_RING_MIN_BYTES"] = "67108864"
        result = subprocess.run(
            [
                "bash",
                str(PACKS / "llama3b/run.sh"),
                str(self.root / "out"),
                "benchmark",
            ],
            env=env,
            capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(log.exists())


if __name__ == "__main__":
    unittest.main()
