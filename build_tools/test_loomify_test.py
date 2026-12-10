# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Exercise the maintained shell entrypoint with a configured resource wrapper."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import venv


class LoomifyLauncherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="loomify-launcher-")
        cls.root = Path(cls.temporary.name)
        cls.venv = cls.root / "task ' venv"
        venv.EnvBuilder(with_pip=False).create(cls.venv)
        cls.python = cls.venv / "bin/python"
        cls.wrapper = cls.root / "resource wrapper"
        cls.wrapper.write_text(
            f"#!{sys.executable}\n"
            "import json,os,sys\n"
            "from pathlib import Path\n"
            "Path(os.environ['CAPTURE']).write_text(json.dumps(dict("
            "args=sys.argv[1:],env=dict(os.environ),cwd=os.getcwd())))\n"
            "raise SystemExit(int(os.environ.get('LEAF_EXIT','0')))\n"
        )
        cls.wrapper.chmod(0o755)
        cls.launcher = Path(__file__).with_name("test-loomify.sh")

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def invoke(self, *args, **settings):
        capture = self.root / "capture.json"
        capture.unlink(missing_ok=True)
        environment = dict(os.environ)
        for name in (
            "LOOMIFY_TEST_PYTHON",
            "VIRTUAL_ENV",
            "LOOMIFY_VALIDATION_ENV_ACTIVE",
            "PYTHONPATH",
            "PYTHONHOME",
        ):
            environment.pop(name, None)
        environment.update(
            LOOMIFY_TEST_PYTHON=str(self.python),
            LOOM_SERVE_DIR=str(self.root / "private state"),
            LOOMIFY_BUILD_PATH=os.defpath,
            BAZEL=str(self.wrapper),
            CAPTURE=str(capture),
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        for name, value in settings.items():
            if value is None:
                environment.pop(name, None)
            else:
                environment[name] = value
        result = subprocess.run(
            ["/bin/bash", str(self.launcher), *args],
            cwd=self.root,
            env=environment,
            text=True,
            capture_output=True,
        )
        return result, json.loads(capture.read_text()) if capture.exists() else None

    def test_configured_wrapper_receives_policy_and_original_arguments(self):
        result, data = self.invoke("--jobs=3", "--", "a test argument")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(data["args"][:3], ["test", "--config=loomify", "--jobs=3"])
        self.assertEqual(data["args"][-2:], ["--", "a test argument"])
        self.assertEqual(data["cwd"], str(self.launcher.parent.parent))
        flags = data["args"]
        self.assertEqual(
            sum(x.startswith("--define=LOOMIFY_PYTHON=") for x in flags), 1
        )
        self.assertIn("--action_env=PATH=" + os.defpath, flags)
        self.assertIn("--action_env=LOOM_SERVE_DIR=", flags)
        self.assertIn("--host_action_env=LOOM_SERVE_DIR=", flags)
        self.assertIn(
            "--test_env=LOOM_SERVE_DIR=" + str(self.root / "private state"), flags
        )
        self.assertIn(
            "--test_env=PATH=" + str(self.python.parent) + ":" + os.defpath, flags
        )
        self.assertEqual(data["env"]["LOOMIFY_VALIDATION_ENV_ACTIVE"], "1")
        self.assertEqual(data["env"]["PATH"], os.defpath)

    def test_active_venv_default(self):
        result, data = self.invoke(LOOMIFY_TEST_PYTHON=None, VIRTUAL_ENV=str(self.venv))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNotNone(data)

    def test_explicit_selection_wins_and_leaf_failure_propagates(self):
        result, data = self.invoke(VIRTUAL_ENV="/missing/venv", LEAF_EXIT="7")
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertIsNotNone(data)

    def test_invalid_setup_fails_before_bazel(self):
        for settings, diagnostic in [
            ({"LOOMIFY_TEST_PYTHON": None}, "Select LOOMIFY_TEST_PYTHON"),
            ({"LOOMIFY_TEST_PYTHON": "/usr/bin/python3"}, "task venv"),
            ({"LOOM_SERVE_DIR": None}, "Supply --state"),
            ({"LOOM_SERVE_DIR": "relative"}, "must be absolute"),
            ({"LOOMIFY_VALIDATION_ENV_ACTIVE": "1"}, "Recursive"),
        ]:
            with self.subTest(settings=settings):
                result, data = self.invoke(**settings)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(diagnostic, result.stderr)
                self.assertIsNone(data)


if __name__ == "__main__":
    unittest.main()
