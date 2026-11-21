"""Generation recipes and runtime devices remain independent in local smoke."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location(
    "loomify_smoke", Path(__file__).with_name("loomify-smoke.py")
)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


class LocalRecipeInputsTest(unittest.TestCase):
    def test_existing_snapshot_and_missing_asset_never_download(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recipe = root / "recipe.json"
            files = {}
            for role, filename in (
                ("weights", "model.gguf"),
                ("tokenizer", "tokenizer.json"),
            ):
                source = {
                    "kind": "huggingface",
                    "repo_id": "author/model",
                    "revision": "a" * 40,
                    "filename": filename,
                }
                files[role] = {"source": source}
            recipe.write_text(json.dumps({"files": files}))
            args = smoke.argparse.Namespace(recipe=recipe, gguf=None, tokenizer=None)
            with mock.patch.dict(
                os.environ, {"HF_HUB_CACHE": str(root / "cache")}, clear=True
            ):
                expected = {}
                for name, role in (("gguf", "weights"), ("tokenizer", "tokenizer")):
                    path = smoke.cache_path(files[role]["source"])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
                    expected[name] = path
                with mock.patch.object(smoke.subprocess, "Popen") as launch:
                    self.assertEqual(smoke.inputs(args), expected)
                    expected["tokenizer"].unlink()
                    with self.assertRaisesRegex(ValueError, "no download attempted"):
                        smoke.inputs(args)
                    launch.assert_not_called()

    def test_cache_environment_precedence(self):
        source = {"repo_id": "a/b", "revision": "commit", "filename": "model.gguf"}
        environment = {
            "HF_HUB_CACHE": "/cache/hub",
            "HUGGINGFACE_HUB_CACHE": "/cache/legacy",
            "HF_HOME": "/cache/home",
            "XDG_CACHE_HOME": "/cache/xdg",
        }
        for key, prefix in (
            ("HF_HUB_CACHE", "/cache/hub"),
            ("HUGGINGFACE_HUB_CACHE", "/cache/legacy"),
            ("HF_HOME", "/cache/home/hub"),
            ("XDG_CACHE_HOME", "/cache/xdg/huggingface/hub"),
        ):
            with (
                self.subTest(key=key),
                mock.patch.dict(os.environ, environment, clear=True),
            ):
                self.assertEqual(
                    smoke.cache_path(source),
                    Path(prefix) / "models--a--b/snapshots/commit/model.gguf",
                )
            del environment[key]


class PlatformForwardingTest(unittest.TestCase):
    def run_smoke(self, arguments=(), export_status=0, completion_texts=None):
        completion_texts = iter(completion_texts or ["ok"] * 6)
        commands = []

        def launch(command, **_kwargs):
            commands.append(command)
            process = mock.Mock(returncode=None)
            if Path(command[0]).name == "fixture-converter":
                package = Path(
                    next(
                        a.split("=", 1)[1]
                        for a in command
                        if a.startswith("--output-dir=")
                    )
                )
                package.mkdir()
                (package / "model.json").write_text('{"name":"fixture"}')
                process.returncode = export_status
            process.wait.return_value = process.returncode
            process.poll.side_effect = lambda: process.returncode
            return process

        def stop(process):
            process.returncode = 0

        def response(request, **_kwargs):
            if request.full_url.endswith("/v1/status"):
                data = {"data": [{"id": "fixture", "loom": {"registration": "ready"}}]}
            elif request.full_url.endswith("/input_tokens"):
                data = {"input_tokens": 3}
            else:
                data = {
                    "choices": [
                        {
                            "message": {"content": next(completion_texts)},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 2,
                        "total_tokens": 5,
                    },
                }
            return io.StringIO(json.dumps(data))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gguf, tokenizer = root / "fixture.gguf", root / "tokenizer.json"
            gguf.touch()
            tokenizer.write_text("{}")
            argv = [
                "loomify-smoke.py",
                f"--gguf={gguf}",
                f"--tokenizer={tokenizer}",
                "--converter=fixture-converter",
                "--serve=fixture-serve",
                *arguments,
            ]
            output = io.StringIO()
            opener = mock.Mock()
            opener.open.side_effect = response
            with (
                mock.patch.object(smoke.sys, "argv", argv),
                mock.patch.object(
                    smoke.shutil, "which", side_effect=lambda value: value
                ),
                mock.patch.object(smoke.subprocess, "Popen", side_effect=launch),
                mock.patch.object(smoke, "stop", side_effect=stop),
                mock.patch.object(
                    smoke.urllib.request, "build_opener", return_value=opener
                ),
                mock.patch.object(smoke.socket, "socket") as socket,
                redirect_stdout(output),
            ):
                socket.return_value.__enter__.return_value.getsockname.return_value = (
                    "127.0.0.1",
                    12345,
                )
                socket.return_value.__enter__.return_value.connect_ex.return_value = 1
                status = smoke.main()
        return status, json.loads(output.getvalue()), commands

    def test_lifecycle_second_turn_and_fresh_replay(self):
        status, report, _ = self.run_smoke(
            ["--check-lifecycle"], completion_texts=["ok", "second", "ok"] * 2
        )
        self.assertEqual(status, 0)
        self.assertTrue(report["success"])
        for case in report["cases"]:
            self.assertEqual(
                case["lifecycle"]["second_turn"]["message"]["content"], "second"
            )
            self.assertEqual(
                case["lifecycle"]["fresh_replay"]["message"], case["message"]
            )

    def test_lifecycle_rejects_dirty_replay(self):
        status, report, _ = self.run_smoke(
            ["--check-lifecycle"], completion_texts=["ok", "second", "stale"]
        )
        self.assertEqual(status, 1)
        self.assertIn("replay differs", report["error"])

    def test_measured_prompt_boundary_is_required(self):
        status, report, _ = self.run_smoke(["--minimum-prompt-tokens=4097"])
        self.assertEqual(status, 1)
        self.assertIn("required token boundary", report["error"])

    def test_default_recipe_reaches_both_exports(self):
        status, result, commands = self.run_smoke()
        self.assertEqual(status, 0)
        self.assertTrue(result["success"])
        self.assertEqual(result["platform"], "amdgpu:gfx11-generic")
        self.assertEqual(result["device"], "amdgpu")
        self.assertEqual([case["format"] for case in result["cases"]], ["loom", "bc"])
        for command in commands[::2]:
            self.assertIn("--platform=amdgpu:gfx11-generic", command)
            self.assertFalse(any(a.startswith("--device=") for a in command))
        for command in commands[1::2]:
            self.assertIn("--device=amdgpu", command)
            self.assertFalse(any(a.startswith("--platform=") for a in command))

    def test_explicit_recipe_and_device_are_forwarded_independently(self):
        status, result, commands = self.run_smoke(
            ["--platform=fixture-recipe", "--device=fixture-device"]
        )
        self.assertEqual(status, 0)
        self.assertEqual(result["platform"], "fixture-recipe")
        self.assertEqual(result["device"], "fixture-device")
        for command in commands[::2]:
            self.assertIn("--platform=fixture-recipe", command)
        for command in commands[1::2]:
            self.assertIn("--device=fixture-device", command)

    def test_elastic_budget_reaches_serve_and_report(self):
        status, result, commands = self.run_smoke(
            [
                "--pool-backing=elastic",
                "--memory-bytes=805306368",
                "--weight-slab-bytes=2097152",
                "--state-slab-bytes=2097152",
            ]
        )
        self.assertEqual(status, 0)
        self.assertEqual(
            result["pool"],
            {
                "backing": "elastic",
                "memory_bytes": 805306368,
                "weight_slab_bytes": 2097152,
                "state_slab_bytes": 2097152,
            },
        )
        for command in commands[1::2]:
            self.assertIn("--pool_backing=elastic", command)
            self.assertIn("--memory_bytes=805306368", command)
            self.assertIn("--weight_slab_bytes=2097152", command)
            self.assertIn("--state_slab_bytes=2097152", command)
        for command in commands[::2]:
            self.assertFalse(any(a.startswith("--memory_bytes=") for a in command))

    def test_rejects_invalid_pool_configuration_before_launch(self):
        for arguments in (
            ["--memory-bytes=1"],
            ["--pool-backing=elastic", "--memory-bytes=0"],
            ["--pool-backing=elastic", "--state-slab-bytes=-1"],
        ):
            with (
                self.subTest(arguments=arguments),
                self.assertRaises(SystemExit) as raised,
            ):
                self.run_smoke(arguments)
            self.assertEqual(raised.exception.code, 2)

    def test_export_failure_retains_requested_recipe_and_device(self):
        status, result, commands = self.run_smoke(
            ["--platform=unsupported-fixture", "--device=fixture-device"],
            export_status=1,
        )
        self.assertEqual(status, 1)
        self.assertFalse(result["success"])
        self.assertEqual(result["platform"], "unsupported-fixture")
        self.assertEqual(result["device"], "fixture-device")
        self.assertEqual(result["error"], "loom export failed")
        self.assertEqual(len(commands), 1)
        self.assertIn("--platform=unsupported-fixture", commands[0])


if __name__ == "__main__":
    unittest.main()
