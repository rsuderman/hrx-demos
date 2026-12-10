# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Tests for the tracked-source copyright header checker."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class CopyrightHeaderTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        source = Path(__file__).with_name("check_copyright_headers.py")
        tools = self.root / "build_tools"
        tools.mkdir()
        shutil.copyfile(source, tools / source.name)
        self.track("build_tools/check_copyright_headers.py", source.read_text())

    def track(self, name: str, content: str) -> Path:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        subprocess.run(["git", "add", "--", name], cwd=self.root, check=True)
        return path

    def run_checker(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-I",
                "build_tools/check_copyright_headers.py",
                *arguments,
            ],
            cwd=self.root,
            text=True,
            capture_output=True,
        )

    def test_check_accepts_canonical_headers_and_unicode_exception(self):
        self.track(
            "source.loom",
            "// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n",
        )
        self.track(
            "tool.py",
            "#!/usr/bin/env python3\n# Copyright 2026 AMD ROCm™ Software\n# SPDX-License-Identifier: MIT\n",
        )
        self.track(
            "MODULE.bazel",
            "# Copyright 2026 AMD ROCm™ Software\n# SPDX-License-Identifier: MIT\n",
        )
        self.track(
            "WORKSPACE",
            "# Copyright 2026 AMD ROCm™ Software\n# SPDX-License-Identifier: MIT\n",
        )
        self.track(
            "template.loom.in",
            "// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n",
        )
        self.track(
            ".githooks/pre-commit",
            "#!/bin/sh\n# Copyright 2026 AMD ROCm™ Software\n"
            "# SPDX-License-Identifier: MIT\n",
        )
        self.track(
            "lib/text/common/unicode_case_data.loom",
            "// Copyright 2026 AMD ROCm™ Software\n"
            "// SPDX-License-Identifier: MIT AND Unicode-3.0\n",
        )
        self.track("LICENSE", "MIT License\n\nCopyright (c) 2026 AMD ROCm™ Software\n")
        result = self.run_checker("--check")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_check_reports_missing_wrong_and_misplaced_headers(self):
        self.track("missing.cc", "int value;\n")
        self.track("missing.bazel", "exports_files([])\n")
        self.track(
            "wrong-exception.loom",
            "// Copyright 2026 AMD ROCm™ Software\n"
            "// SPDX-License-Identifier: MIT AND Unicode-3.0\n",
        )
        self.track(
            "wrong.py",
            "# Copyright 2026 The HRX Authors\n# SPDX-License-Identifier: MIT\n",
        )
        self.track(
            "late.sh",
            "#!/bin/sh\n\n# Copyright 2026 AMD ROCm™ Software\n# SPDX-License-Identifier: MIT\n",
        )
        result = self.run_checker("--check")
        self.assertEqual(result.returncode, 1)
        self.assertIn("missing.cc", result.stderr)
        self.assertIn("missing.bazel", result.stderr)
        self.assertIn("wrong-exception.loom", result.stderr)
        self.assertIn("wrong.py", result.stderr)
        self.assertIn("late.sh", result.stderr)

    def test_fix_preserves_shebang_and_replaces_legacy_headers(self):
        script = self.track(
            "script.sh",
            "#!/bin/bash\n# Copyright 2026 The IREE Authors\n"
            "# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\necho ok\n",
        )
        source = self.track("source.h", "// note\nint value;\n")
        license_file = self.track(
            "LICENSE",
            "MIT License\n\nCopyright (c) 2026 The HRX Authors\n",
        )
        result = self.run_checker("--fix")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(
            script.read_text().startswith(
                "#!/bin/bash\n# Copyright 2026 AMD ROCm™ Software\n"
                "# SPDX-License-Identifier: MIT\n"
            )
        )
        self.assertTrue(
            source.read_text().startswith("// Copyright 2026 AMD ROCm™ Software\n")
        )
        self.assertIn("Copyright (c) 2026 AMD ROCm™ Software", license_file.read_text())
        self.assertEqual(self.run_checker("--check").returncode, 0)

    def test_positional_paths_are_bounded_to_tracked_files(self):
        good = self.track(
            "good.bzl",
            "# Copyright 2026 AMD ROCm™ Software\n# SPDX-License-Identifier: MIT\n",
        )
        self.track("bad.cc", "int bad;\n")
        self.assertEqual(self.run_checker("--check", good.name).returncode, 0)
        result = self.run_checker("--check", "untracked.py")
        self.assertEqual(result.returncode, 2)
        self.assertIn("not a tracked file", result.stderr)


if __name__ == "__main__":
    unittest.main()
