# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Behavioral checks for the opt-in isolated Bazel environment."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import venv

import validation_env as env


class ValidationEnvironmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="loomify-env-")
        cls.root = Path(cls.temporary.name)
        cls.venv = cls.root / "space ' quote"
        venv.EnvBuilder(with_pip=False).create(cls.venv)
        cls.python = cls.venv / "bin/python"
        cls.runtime = env.inspect_runtime(cls.python)
        cls.prepared = env.prepare_validation_environment(
            cls.python, cls.root / "state", os.defpath
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def fixture(self, script, *args):
        prepared = env.prepare_validation_environment(
            self.python, self.root / "state", os.defpath
        )
        command = next(
            flag.split("=", 2)[2]
            for flag in prepared.options
            if flag.startswith("--define=LOOMIFY_PYTHON=")
        )
        result = subprocess.run(
            ["/bin/bash", "-c", command + " " + shlex.join([str(script), *args])],
            env=prepared.environment,
            cwd=self.root,
            text=True,
            capture_output=True,
        )
        prepared.verify()
        return result

    def test_fixture_preserves_script_interface_and_venv_packages(self):
        package = Path(self.runtime["packages"][0]) / "fixture_package.py"
        package.write_text("VALUE = 73\n")
        sibling = self.root / "sibling.py"
        sibling.write_text("VALUE = 19\n")
        script = self.root / "script.py"
        script.write_text(
            "import json,sys,sibling,fixture_package\n"
            "print(json.dumps(dict(file=__file__,name=__name__,argv=sys.argv,"
            "prefix=sys.prefix,sibling=sibling.VALUE,package=fixture_package.VALUE)))\n"
        )
        try:
            baseline = subprocess.run(
                [str(self.python), "-E", "-s", "-B", "script.py", "an argument"],
                cwd=self.root,
                env=env._clean_environment(),
                text=True,
                capture_output=True,
                check=True,
            )
            actual = self.fixture("script.py", "an argument")
            self.assertEqual(actual.returncode, 0, actual.stderr)
            self.assertEqual(json.loads(actual.stdout), json.loads(baseline.stdout))
        finally:
            package.unlink()

    def test_fixture_skips_host_startup_and_cwd_imports(self):
        directory = self.root / "fixtures"
        directory.mkdir(exist_ok=True)
        (self.root / "cwd_only.py").write_text("VALUE = 1\n")
        script = directory / "probe.py"
        script.write_text(
            "import importlib.util,json,sys\n"
            "print(json.dumps(dict(no_site=sys.flags.no_site,"
            "no_user=sys.flags.no_user_site,bytecode=sys.dont_write_bytecode,"
            "hook='sitecustomize' in sys.modules,"
            "cwd_import=importlib.util.find_spec('cwd_only') is not None)))\n"
        )
        actual = self.fixture(script)
        self.assertEqual(actual.returncode, 0, actual.stderr)
        self.assertEqual(
            json.loads(actual.stdout),
            dict(no_site=1, no_user=1, bytecode=True, hook=False, cwd_import=False),
        )

    def test_fixture_preserves_exit_errors_and_source_encoding(self):
        script = self.root / "failure.py"
        for source, status in [
            (b"raise SystemExit(7)\n", 7),
            (b"raise RuntimeError('witness')\n", 1),
            (b"# coding: latin-1\nprint('caf\xe9')\n", 0),
        ]:
            with self.subTest(status=status):
                script.write_bytes(source)
                self.assertEqual(self.fixture(script).returncode, status)
        self.assertEqual(self.fixture(self.root / "missing.py").returncode, 2)

    def test_action_settings_stable_but_tests_keep_private_identity(self):
        with mock.patch.object(env, "inspect_runtime", return_value=self.runtime):
            other = env.prepare_validation_environment(
                self.python, self.root / "other state", os.defpath
            )
        build = lambda p: [
            x
            for x in p.options
            if x.startswith(("--action_env=", "--host_action_env="))
        ]
        self.assertEqual(build(self.prepared), build(other))
        self.assertIn("--action_env=LOOM_SERVE_DIR=", other.options)
        self.assertIn("--host_action_env=PATH=" + os.defpath, other.options)
        self.assertIn(
            "--test_env=LOOM_SERVE_DIR=" + str(self.root / "other state"), other.options
        )
        self.assertIn(
            "--test_env=LOOMIFY_PYTHON_RUNTIME=" + self.runtime["fingerprint"],
            other.options,
        )
        self.assertEqual(other.environment["HOME"], os.environ["HOME"])

    def test_runtime_changes_at_same_path_change_generator_and_test_keys(self):
        package = Path(self.runtime["packages"][0]) / "identity_witness.py"
        try:
            before = env.inspect_runtime(self.python)
            package.write_text("VALUE=1\n")
            after = env.prepare_validation_environment(
                self.python, self.root / "state", os.defpath
            )
            self.assertNotEqual(before["fingerprint"], after.runtime["fingerprint"])
            self.assertIn(
                "--test_env=LOOMIFY_PYTHON_RUNTIME=" + after.runtime["fingerprint"],
                after.options,
            )
            package.write_text("VALUE=2\n")
            with self.assertRaisesRegex(ValueError, "changed during validation"):
                after.verify()
        finally:
            package.unlink(missing_ok=True)

    def test_rejects_system_python_and_unsafe_paths(self):
        for python in (Path(sys._base_executable), self.root / "missing/bin/python"):
            with self.subTest(python=python):
                with self.assertRaises(ValueError):
                    env.inspect_runtime(python)
        for path in ("relative", "/tmp/dollar$path", "/tmp/line\nbreak"):
            with self.assertRaises(ValueError):
                env._path(path, "witness")

    def test_rejects_system_site_venv(self):
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            root = Path(directory)
            (root / "pyvenv.cfg").write_text("include-system-site-packages = true\n")
            with self.assertRaisesRegex(ValueError, "system site"):
                env.inspect_runtime(root / "bin/python")

    def test_rejects_executable_pth_and_custom_hooks(self):
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            root = Path(directory)
            for name, content in [
                ("hook.pth", "import os\n"),
                ("sitecustomize.py", "pass\n"),
                ("usercustomize.pyc", "compiled\n"),
            ]:
                with self.subTest(name=name):
                    hook = root / name
                    hook.write_text(content)
                    try:
                        with self.assertRaisesRegex(ValueError, "hook"):
                            env._package_roots([root], [root])
                    finally:
                        hook.unlink()

    def test_probe_does_not_execute_venv_hooks_before_rejecting_them(self):
        package_root = Path(self.runtime["packages"][0])
        marker = self.root / "hook-was-run"
        hook = package_root / "sitecustomize.py"
        hook.write_text(f"open({str(marker)!r}, 'w').write('ran')\n")
        try:
            with self.assertRaisesRegex(ValueError, "startup hook"):
                env.inspect_runtime(self.python)
            self.assertFalse(marker.exists())
        finally:
            hook.unlink()

    def test_fixture_imports_verified_path_only_pth_packages(self):
        extra = self.venv / "extra-packages"
        extra.mkdir()
        (extra / "pth_package.py").write_text("VALUE=83\n")
        pth = Path(self.runtime["packages"][0]) / "fixture-extra.pth"
        pth.write_text(str(extra) + "\n")
        script = self.root / "pth_fixture.py"
        script.write_text("import pth_package\nprint(pth_package.VALUE)\n")
        try:
            result = self.fixture(script)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, "83\n")
        finally:
            pth.unlink()
            (extra / "pth_package.py").unlink()
            extra.rmdir()

    def test_base_root_pth_keeps_host_hooks_inactive_without_duplicate_paths(self):
        pth = Path(self.runtime["packages"][0]) / "fixture-base.pth"
        # A base stdlib path is permitted even if it contains the host's
        # inactive sitecustomize, unlike a task package's custom hook.
        base = next(Path(p) for p in self.runtime["core_paths"] if Path(p).is_dir())
        pth.write_text(str(base) + "\n")
        script = self.root / "base_root_fixture.py"
        script.write_text(
            "import json,sys\n"
            "print(json.dumps(dict(unique=len(sys.path)==len(set(sys.path)),"
            "hook='sitecustomize' in sys.modules)))\n"
        )
        try:
            result = self.fixture(script)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), dict(unique=True, hook=False))
        finally:
            pth.unlink()

    def test_pth_paths_are_bounded_ordered_and_missing_paths_fingerprinted(self):
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            root = Path(directory)
            (root / "b.pth").write_text("inside\n")
            (root / "a.pth").write_text("future\ninside\n")
            (root / "sitecustomize_notes.txt").write_text("Not an importable hook\n")
            (root / "inside").mkdir()
            self.assertEqual(
                env._package_roots([root], [root]),
                [root, root / "future", root / "inside"],
            )
            roots = [("runtime", root, True)]
            before = env._fingerprint(roots, [root])
            (root / "future").mkdir()
            self.assertNotEqual(before, env._fingerprint(roots, [root]))
            (root / "a.pth").write_text("..\n")
            with self.assertRaisesRegex(ValueError, "escapes"):
                env._package_roots([root], [root])
            (root / "a.pth").write_text("dollar$path\n")
            with self.assertRaisesRegex(ValueError, "without controls"):
                env._package_roots([root], [root])

    def test_private_symlinks_and_cycles_cannot_hide_runtime_inputs(self):
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            root = Path(directory)
            outside = self.root / "outside.py"
            outside.write_text("VALUE=1\n")
            link = root / "escape.py"
            link.symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "escapes"):
                env._fingerprint([("runtime", root, True)], [root])
            link.unlink()
            (root / "cycle").symlink_to(root, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "Cyclic"):
                env._fingerprint([("runtime", root, True)], [root])

    def test_cli_preserves_wrapper_arguments_exit_and_startup_options(self):
        output = self.root / "wrapper.json"
        code = self.root / "wrapper.py"
        code.write_text(
            "import json,os,sys\n"
            f"open({str(output)!r},'w').write(json.dumps(dict(argv=sys.argv,"
            "state=os.environ['LOOM_SERVE_DIR'],path=os.environ['PATH'])))\n"
            "raise SystemExit(7)\n"
        )
        wrapper = self.root / "bazel wrapper"
        wrapper.write_text(
            "#!/bin/sh\nexec "
            + shlex.join([str(self.python), "-B", str(code)])
            + ' "$@"\n'
        )
        wrapper.chmod(0o755)
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(env.__file__)),
                "--python",
                str(self.python),
                "--state",
                str(self.root / "cli state"),
                "--build-path",
                os.defpath,
                "--",
                str(wrapper),
                "--output_base=/owned/output",
                "test",
                "//:witness",
                "--",
                "literal",
            ],
            env=env._clean_environment(),
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 7, result.stderr)
        actual = json.loads(output.read_text())
        self.assertEqual(
            actual["argv"][1:4], ["--output_base=/owned/output", "test", "//:witness"]
        )
        self.assertEqual(actual["argv"][-2:], ["--", "literal"])
        self.assertEqual(actual["state"], str(self.root / "cli state"))
        self.assertEqual(actual["path"], os.defpath)

    def test_cli_rejects_recursive_invocation(self):
        result = subprocess.run(
            [sys.executable, "-B", str(Path(env.__file__)), "--", "bazel", "test"],
            env=dict(env._clean_environment(), LOOMIFY_VALIDATION_ENV_ACTIVE="1"),
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Recursive", result.stderr)


if __name__ == "__main__":
    unittest.main()
