# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import subprocess
import contextlib
import io
from unittest import mock

spec = importlib.util.spec_from_file_location(
    "model_check", Path(__file__).with_name("model-check.py")
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class CheckTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.weights = self.root / "model.gguf"
        self.weights.write_bytes(b"fixture")
        self.tokenizer = self.root / "tokenizer.json"
        self.tokenizer.write_text("{}")
        self.converter = self.root / "converter"
        self.converter.write_text(
            "#!"
            + sys.executable
            + '\nimport json,sys\nfrom pathlib import Path\nflags=dict(a[2:].split("=",1) for a in sys.argv[1:] if "=" in a)\nPath(flags["check-result"]).write_text(json.dumps(dict(version=1,outcome="compiled",diagnostic="")))\n'
        )
        self.converter.chmod(0o700)
        self.selection = dict(
            weights=[dict(path=str(self.weights))],
            tokenizer=dict(path=str(self.tokenizer)),
        )
        self.options = dict(
            platform="amdgpu:gfx11-generic",
            context_capacity=512,
            prefill_capacity=8,
            timeout=2,
        )

    def tearDown(self):
        self.temp.cleanup()

    def check(self, stage):
        return m.check_stage(
            self.selection,
            stage,
            self.converter,
            self.options,
            threading.Event(),
            self.root,
        )

    def test_independent_stages_and_missing_tokenizer(self):
        self.selection["tokenizer"] = None
        self.assertEqual(self.check("architecture")["state"], "pass")
        self.assertEqual(self.check("control")["reason_code"], "missing_input")

    def test_typed_failure_and_unavailable_tooling(self):
        text = (
            self.converter.read_text().replace(
                'outcome="compiled"', 'outcome="compilation_failed"'
            )
            + "raise SystemExit(1)\n"
        )
        self.converter.write_text(text)
        self.assertEqual(self.check("control")["state"], "fail")
        self.converter.write_text(
            text.replace("compilation_failed", "tooling_unavailable")
        )
        self.assertEqual(self.check("control")["state"], "untested")
        self.assertEqual(self.check("control")["reason_code"], "tooling_unavailable")

    def test_no_report_is_protocol_error(self):
        self.converter.write_text("#!" + sys.executable + "\nraise SystemExit(1)\n")
        with self.assertRaisesRegex(RuntimeError, "typed report"):
            self.check("architecture")

    def test_timeout_is_untested_and_reaped(self):
        self.converter.write_text(
            "#!" + sys.executable + "\nimport time\ntime.sleep(5)\n"
        )
        self.options["timeout"] = 0.05
        self.assertEqual(self.check("architecture")["reason_code"], "timeout")

    def test_serialized_diagnostic_limit(self):
        value = m.result("fail", "compilation_failed", "\x01" * 1000000)
        self.assertLessEqual(len(json.dumps(value).encode()), m.RESULT_LIMIT)
        self.assertTrue(value["diagnostic_truncated"])

    def test_source_changed_during_check(self):
        self.converter.write_text(
            self.converter.read_text()
            + "Path("
            + repr(str(self.weights))
            + ').write_bytes(b"changed")\n'
        )
        self.assertEqual(self.check("architecture")["reason_code"], "input_changed")

    def test_verified_hash_to_compile_guard(self):
        self.selection["weights"][0]["fingerprint"] = m.fingerprint(self.weights)
        self.weights.write_bytes(b"changed after hashing")
        self.assertEqual(self.check("architecture")["reason_code"], "input_changed")

    def test_cli_missing_input_emits_complete_untested_row(self):
        self.weights.unlink()
        selected = dict(
            self.selection,
            selection_key="fixture",
            model_id="fixture",
            display_name="Fixture",
        )
        path = self.root / "selections.json"
        path.write_text(
            json.dumps(
                dict(
                    version=1,
                    run_id="fixture",
                    selections=[selected],
                    options=self.options,
                )
            )
        )
        process = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                str(Path(__file__).with_name("model-check.py")),
                "--selections",
                str(path),
                "--converter",
                str(self.converter),
                "--jsonl",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(process.returncode, 1, process.stderr)
        events = [json.loads(line) for line in process.stdout.splitlines()]
        self.assertEqual(events[-1]["type"], "model_finished")
        self.assertTrue(
            all(v["state"] == "untested" for v in events[-1]["row"].values())
        )

    def test_cli_hash_read_failure_cannot_pass_reappeared_file(self):
        selected = dict(
            self.selection,
            selection_key="fixture",
            model_id="fixture",
            display_name="Fixture",
        )
        path = self.root / "selections.json"
        path.write_text(
            json.dumps(
                dict(
                    version=1,
                    run_id="fixture",
                    selections=[selected],
                    options=self.options,
                )
            )
        )
        output = io.StringIO()
        with (
            mock.patch.object(
                sys,
                "argv",
                [
                    "model-check",
                    "--selections",
                    str(path),
                    "--converter",
                    str(self.converter),
                    "--jsonl",
                ],
            ),
            mock.patch.object(
                m, "digest", side_effect=OSError("Transient read failure")
            ),
            mock.patch.object(m.signal, "signal"),
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(m.main(), 1)
        events = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertTrue(
            all(
                v["state"] == "untested" and v["reason_code"] == "missing_input"
                for v in events[-1]["row"].values()
            )
        )

    def test_explicit_execution_environment(self):
        self.converter.write_text(
            self.converter.read_text()
            + '\nimport os\nassert os.environ.get("MODEL_CHECK_ENV") == "configured"\n'
        )
        value = m.check_stage(
            self.selection,
            "architecture",
            self.converter,
            self.options,
            threading.Event(),
            self.root,
            environment=dict(os.environ, MODEL_CHECK_ENV="configured"),
        )
        self.assertEqual(value["state"], "pass")


if __name__ == "__main__":
    unittest.main()
