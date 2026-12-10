# Copyright 2026 AMD ROCm™ Software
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

    def audit(self, verdict="pass"):
        return dict(
            version=1,
            policy="classified_fallback_v1",
            threshold=17,
            evidence="static_potential_routes",
            coverage="classified_classes_only",
            verdict=verdict,
            visits=1,
            unclassified_launches=0,
            finding_count=int(verdict == "fallback_detected"),
            exemption_count=0,
            unresolved_count=int(verdict == "incomplete"),
            root_count=0,
            findings=[],
            exemptions=[],
            unresolved=[],
            roots=[],
            records_truncated=verdict != "pass",
        )

    def native_audit(self, verdict="pass", outcome="compiled"):
        payload = dict(
            version=1,
            outcome=outcome,
            diagnostic="static policy",
            prefill_audit=self.audit(verdict),
        )
        self.converter.write_text(
            "#!"
            + sys.executable
            + "\nimport json,sys\nfrom pathlib import Path\nflags=dict(a[2:].split('=',1) for a in sys.argv[1:] if '=' in a)\nPath(flags['check-result']).write_text("
            + repr(json.dumps(payload))
            + ")\nraise SystemExit("
            + str(int(outcome != "compiled"))
            + ")\n"
        )

    def test_strict_option_is_architecture_only_and_fingerprinted(self):
        self.native_audit()
        before = self.check("architecture")
        self.options["strict_prefill_audit"] = True
        after = self.check("architecture")
        self.assertIn("--strict-prefill-audit", after["argv"])
        self.assertNotIn("--strict-prefill-audit", self.check("control")["argv"])
        self.assertNotEqual(before["options_sha256"], after["options_sha256"])
        self.assertEqual(after["prefill_audit"]["verdict"], "pass")

    def test_strict_fallback_and_incomplete_are_distinct_nonpass(self):
        self.options["strict_prefill_audit"] = True
        for verdict, outcome, state in (
            ("fallback_detected", "prefill_fallback_detected", "fail"),
            ("incomplete", "prefill_audit_incomplete", "untested"),
        ):
            self.native_audit(verdict, outcome)
            value = self.check("architecture")
            self.assertEqual(value["state"], state)
            self.assertEqual(value["reason_code"], outcome)
            self.assertEqual(value["prefill_audit"]["verdict"], verdict)

    def test_default_report_does_not_enforce_fallback_policy(self):
        self.native_audit("fallback_detected")
        self.assertEqual(self.check("architecture")["state"], "pass")

    def test_strict_missing_mismatched_or_untyped_report_is_protocol_failure(self):
        self.options["strict_prefill_audit"] = True
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            self.check("architecture")
        self.native_audit("fallback_detected")
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            self.check("architecture")
        report = self.audit()
        report["finding_count"] = "unknown"
        with self.assertRaisesRegex(RuntimeError, "counts"):
            m.validate_audit(report)
        self.options["strict_prefill_audit"] = "false"
        with self.assertRaisesRegex(ValueError, "boolean"):
            self.check("architecture")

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

    def split_selection(self):
        first, second = self.root / "cache-a", self.root / "cache-b"
        first.write_bytes(b"first member")
        second.write_bytes(b"second member")
        self.selection["weights"] = [
            dict(path=str(first), logical_name="../../escape.gguf"),
            dict(path=str(second)),
        ]
        return first, second

    def test_split_cache_objects_have_live_format_aliases_in_both_stages(self):
        first, second = self.split_selection()
        record = self.root / "invoked.json"
        self.converter.write_text(
            "#!" + sys.executable + "\nimport json,sys\nfrom pathlib import Path\n"
            "members=[Path(a.split('=',1)[1]) for a in sys.argv[1:] "
            "if a.startswith(('--gguf=','--gguf-part='))]\n"
            f"Path({str(record)!r}).write_text(json.dumps([dict(path=str(p),"
            "target=str(p.resolve()),symlink=p.is_symlink(),"
            "content=p.read_text()) for p in members]))\n"
            "report=next(a.split('=',1)[1] for a in sys.argv if a.startswith('--check-result='))\n"
            "Path(report).write_text(json.dumps(dict(version=1,outcome='compiled',diagnostic='')))\n"
        )
        for stage in ("architecture", "control"):
            with self.subTest(stage=stage):
                value = self.check(stage)
                self.assertEqual(value["state"], "pass", value)
                observed = json.loads(record.read_text())
                self.assertEqual(
                    [p["target"] for p in observed], [str(first), str(second)]
                )
                self.assertEqual(
                    [p["content"] for p in observed], ["first member", "second member"]
                )
                self.assertTrue(
                    all(
                        p["symlink"] and Path(p["path"]).suffix == ".gguf"
                        for p in observed
                    )
                )
                self.assertTrue(all(not Path(p["path"]).exists() for p in observed))
                self.assertFalse(list(self.root.glob("check-*")))
        self.assertEqual(first.read_bytes(), b"first member")
        self.assertEqual(second.read_bytes(), b"second member")

    def test_single_file_keeps_its_original_path(self):
        value = self.check("architecture")
        self.assertEqual(value["state"], "pass")
        self.assertIn("--gguf=" + str(self.weights), value["argv"])

    def test_split_mutation_and_missing_input_check_original_objects(self):
        _, second = self.split_selection()
        self.converter.write_text(
            self.converter.read_text()
            + f"Path({str(second)!r}).write_bytes(b'changed')\n"
        )
        self.assertEqual(self.check("architecture")["reason_code"], "input_changed")
        second.unlink()
        self.assertEqual(self.check("architecture")["reason_code"], "missing_input")
        self.assertFalse(list(self.root.glob("check-*")))

    def test_split_aliases_cleaned_after_failure_timeout_and_cancellation(self):
        self.split_selection()
        original = self.converter.read_text()
        for reason in ("compilation_failed", "timeout", "interrupted"):
            with self.subTest(reason=reason):
                self.converter.write_text(
                    original.replace(
                        'outcome="compiled"', 'outcome="compilation_failed"'
                    )
                    + (
                        "raise SystemExit(1)\n"
                        if reason == "compilation_failed"
                        else "import time\ntime.sleep(5)\n"
                    )
                )
                stop = threading.Event()
                if reason == "interrupted":
                    stop.set()
                value = m.check_stage(
                    self.selection,
                    "architecture",
                    self.converter,
                    dict(self.options, timeout=0.1),
                    stop,
                    self.root,
                )
                self.assertEqual(value["reason_code"], reason, value)
                aliases = [
                    a.split("=", 1)[1]
                    for a in value["argv"]
                    if a.startswith(("--gguf=", "--gguf-part="))
                ]
                self.assertEqual(len(aliases), 2)
                self.assertTrue(all(not Path(p).exists() for p in aliases))
                self.assertFalse(list(self.root.glob("check-*")))

    def test_split_alias_setup_failure_is_not_a_model_failure(self):
        self.split_selection()
        with mock.patch.object(
            Path, "symlink_to", side_effect=PermissionError("aliases denied")
        ):
            value = self.check("architecture")
        self.assertEqual(value["state"], "untested")
        self.assertEqual(value["reason_code"], "tooling_unavailable")
        self.assertIn("aliases denied", value["diagnostic"])
        self.assertFalse(list(self.root.glob("check-*")))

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
