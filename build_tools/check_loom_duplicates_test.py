# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Check declaration context and clone diagnostics without changing sources."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from build_tools import check_loom_duplicates as duplicates


class DeclarationContextTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "source"
        self.root.mkdir()

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return Path(name)

    def report(self, findings):
        return json.dumps(
            dict(
                tool="loom-analyze",
                version="0.1.0",
                min_ops=40,
                summary=dict(modules=2),
                findings=findings,
            )
        ).encode()

    def test_context_preserves_clone_counts_locations_and_authored_sources(self):
        for symbol in (
            "model.hidden_size",
            "attention.cache_capacity",
            "serving.token_capacity",
        ):
            with self.subTest(symbol=symbol):
                self.check_declaration_context(symbol)

    def check_declaration_context(self, symbol):
        declarations = f"config.decl @loomify.{symbol} : index\n"
        owner = self.write("lib/serving/model_config.loom", declarations)
        source = f"%n = config.get @loomify.{symbol} : index\n"
        consumer = self.write("lib/consumer.loom", source)
        original = {path: (self.root / path).read_bytes() for path in (owner, consumer)}
        prepared = []

        def analyze(argv, cwd, **kwargs):
            prepared.append(cwd)
            self.assertEqual(argv[1:3], ["--min-ops=40", "--format=json"])
            self.assertEqual((cwd / owner).read_text(), declarations)
            text = (cwd / consumer).read_text()
            self.assertTrue(text.endswith(source))
            self.assertTrue(text.startswith(declarations))
            offset = text[: -len(source)].count("\n")
            findings = [
                dict(
                    applicable=True,
                    removable_ops=40,
                    op_count=40,
                    fingerprint="clone",
                    occurrences=[
                        dict(
                            file=str(consumer),
                            start_line=offset + line,
                            end_line=offset + line + 4,
                            callable=True,
                            motif_definition=False,
                        )
                        for line in (7, 20)
                    ],
                )
            ]
            return subprocess.CompletedProcess(argv, 1, self.report(findings))

        with mock.patch.object(duplicates.subprocess, "run", side_effect=analyze):
            result = duplicates.analyze(Path("/analyzer"), self.root, [owner, consumer])
        self.assertEqual([o["start_line"] for o in result[0]["occurrences"]], [7, 20])
        self.assertEqual([o["end_line"] for o in result[0]["occurrences"]], [11, 24])
        self.assertEqual(duplicates.count_copies(result[0]["occurrences"]), 2)
        self.assertEqual(len(duplicates.clone_groups(result)), 1)
        self.assertEqual(original, {p: (self.root / p).read_bytes() for p in original})
        self.assertFalse(prepared[0].exists())

    def test_source_owned_common_facts_keep_original_clone_lines(self):
        owner = self.write(
            "lib/serving/model_config.loom",
            "config.decl @loomify.model.hidden_size : index\n",
        )
        original = (
            "config.def @loomify.model.hidden_size = 128 : index\n"
            "%n = config.get @loomify.model.hidden_size : index\n"
        )
        consumer = self.write("fixture.loom", original)

        def analyze(argv, cwd, **kwargs):
            self.assertEqual((cwd / consumer).read_text(), original)
            return subprocess.CompletedProcess(argv, 0, self.report([]))

        with mock.patch.object(duplicates.subprocess, "run", side_effect=analyze):
            self.assertEqual(
                duplicates.analyze(Path("/analyzer"), self.root, [owner, consumer]), []
            )
        self.assertEqual((self.root / consumer).read_text(), original)

    def test_legacy_tree_and_native_failures_keep_their_existing_behavior(self):
        paths = [
            self.write("lib/a.loom", "legacy\n"),
            self.write("lib/b.loom", "legacy\n"),
        ]

        def analyze(argv, cwd, **kwargs):
            self.assertEqual(cwd, self.root)
            return subprocess.CompletedProcess(argv, 0, self.report([]))

        with mock.patch.object(duplicates.subprocess, "run", side_effect=analyze):
            self.assertEqual(
                duplicates.analyze(Path("/analyzer"), self.root, paths), []
            )
        with mock.patch.object(
            duplicates.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 2, b""),
        ):
            with self.assertRaisesRegex(ValueError, "exit 2"):
                duplicates.analyze(Path("/analyzer"), self.root, paths)


if __name__ == "__main__":
    unittest.main()
