# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
import importlib.util
from pathlib import Path
import unittest
import tempfile
import json
import subprocess
from unittest import mock

spec = importlib.util.spec_from_file_location(
    "functional", Path(__file__).with_name("loomify-functional.py")
)
f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)


class FakeSession:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def count(self, messages, *_):
        # A deterministic tokenizer surrogate for the bounded calibration.
        return 40 + 8 * messages[0]["content"].count("record ")

    def complete(self, messages, limit):
        self.calls.append(messages)
        content = next(self.replies)
        return dict(
            messages=messages,
            message=dict(role="assistant", content=content),
            usage=dict(prompt_tokens=40, completion_tokens=80, total_tokens=120),
        )


class FunctionalTest(unittest.TestCase):
    def test_content_addressed_weight_keeps_private_gguf_alias(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            blob = root / "contenthash"
            blob.write_bytes(b"immutable weights")

            def export(command, **_):
                path = Path(
                    next(v.split("=", 1)[1] for v in command if v.startswith("--gguf="))
                )
                self.assertEqual(path.suffix, ".gguf")
                self.assertTrue(path.is_symlink())
                self.assertEqual(path.read_bytes(), b"immutable weights")
                package = root / "package"
                package.mkdir()
                (package / "model.json").write_text(
                    json.dumps(dict(name="model", definition={}))
                )
                return subprocess.CompletedProcess(command, 0)

            with mock.patch.object(f._serve.subprocess, "run", side_effect=export):
                f.export_package(
                    "converter",
                    dict(
                        weights=[dict(path=str(blob))],
                        tokenizer=dict(path="tokenizer.json"),
                    ),
                    root / "package",
                    {},
                )
            self.assertEqual(blob.read_bytes(), b"immutable weights")
            self.assertTrue((root / "weight-inputs/weights-0.gguf").is_file())

    def test_too_short_executed_decode_is_failure_with_reply(self):
        session = FakeSession([" ".join(map(str, range(1, 33)))])
        original = session.complete

        def short(*args):
            reply = original(*args)
            reply["usage"]["completion_tokens"] = 40
            return reply

        session.complete = short
        with self.assertRaises(f.ProbeFailure) as error:
            f.probe(session, "dependent_decode")
        self.assertEqual(error.exception.replies[0]["usage"]["completion_tokens"], 40)

    def test_nonfitting_workload_does_not_execute(self):
        session = f.Session(
            "unused", "unused", "unused", options={"context_capacity": 128}
        )
        session.count = lambda *_: 100
        with mock.patch.object(f._serve, "request") as request:
            with self.assertRaises(f.WorkloadUnavailable):
                session.complete([f.message("input")], 64)
            request.assert_not_called()

    def test_empty_content_and_bad_accounting_cannot_pass(self):
        session = f.Session(
            "unused", "unused", "unused", options={"context_capacity": 128}
        )
        session.count = lambda *_: 10
        session.base, session.model_id = "unused", "model"
        for content, total in (("", 12), ("4", 13)):
            response = dict(
                choices=[
                    dict(
                        message=dict(role="assistant", content=content),
                        finish_reason="stop",
                    )
                ],
                usage=dict(prompt_tokens=10, completion_tokens=2, total_tokens=total),
            )
            with mock.patch.object(f._serve, "request", return_value=response):
                with self.assertRaises(RuntimeError):
                    session.complete([f.message("input")], 64)

    def test_positive_short_match_only(self):
        for answer in ("4", "4.", " 4! "):
            self.assertEqual(
                f.probe(FakeSession([answer]), "short_answer")["state"], "pass"
            )
        for answer in ("5", "The answer is four.", "arbitrary valid response"):
            value = f.probe(FakeSession([answer]), "short_answer")
            self.assertEqual(value["state"], "needs_review")
            self.assertEqual(value["replies"][0]["message"]["content"], answer)

    def test_dependent_sequence_and_negative_keeps_actual_reply(self):
        self.assertEqual(
            f.probe(
                FakeSession([" ".join(map(str, range(1, 33)))]), "dependent_decode"
            )["state"],
            "pass",
        )
        with self.assertRaises(f.ProbeFailure) as error:
            f.probe(FakeSession(["1 2 4"]), "dependent_decode")
        self.assertEqual(error.exception.replies[0]["message"]["content"], "1 2 4")

    def test_context_uses_far_apart_keys(self):
        session = FakeSession(["FIRST=cobalt LAST=amber"])
        self.assertEqual(f.probe(session, "long_context")["state"], "pass")
        text = session.calls[0][0]["content"]
        self.assertGreater(text.index("last key") - text.index("first key"), 800)
        self.assertTrue(352 <= session.count(session.calls[0]) <= 400)

    def test_conversation_passes_actual_history_and_fresh_replay(self):
        session = FakeSession(["cobalt", "OLD=cobalt NEW=amber", "cobalt"])
        self.assertEqual(f.probe(session, "conversation")["state"], "pass")
        self.assertEqual(session.calls[1][1], dict(role="assistant", content="cobalt"))
        self.assertEqual(session.calls[0], session.calls[2])
        self.assertEqual(len(session.calls[2]), 1)

    def test_workload_unavailable_when_no_length_fits(self):
        session = FakeSession([])
        session.count = lambda *_: 9999
        with self.assertRaises(f.WorkloadUnavailable):
            f.probe(session, "long_context")


if __name__ == "__main__":
    unittest.main()
