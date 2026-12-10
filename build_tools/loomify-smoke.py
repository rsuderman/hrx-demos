#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Local GGUF -> SOURCE/bytecode -> Serve smoke check. Never downloads models.

Supply --gguf/--tokenizer, or --recipe pointing to an existing recipe JSON.
The converter and server must already be built/installed. Temporary packages
and isolated server state are removed; the JSON result goes to stdout.
"""

import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def cache_path(source):
    """Locate an existing HF snapshot without importing the serving product."""
    configured = os.environ.get("HF_HUB_CACHE") or os.environ.get(
        "HUGGINGFACE_HUB_CACHE"
    )
    if configured:
        root = Path(configured).expanduser().absolute()
    elif os.environ.get("HF_HOME"):
        root = Path(os.environ["HF_HOME"]).expanduser().absolute() / "hub"
    else:
        root = (
            Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
            .expanduser()
            .absolute()
            / "huggingface"
            / "hub"
        )
    return (
        root
        / ("models--" + source["repo_id"].replace("/", "--"))
        / "snapshots"
        / source["revision"]
        / source["filename"]
    )


def inputs(args):
    recipe = json.loads(args.recipe.read_text()) if args.recipe else None
    paths = {}
    for name, role in (("gguf", "weights"), ("tokenizer", "tokenizer")):
        path = getattr(args, name)
        if path is None and recipe is not None:
            source = recipe["files"][role]["source"]
            if source["kind"] != "huggingface":
                raise ValueError(f"Supply --{name} for this recipe's {role} asset")
            path = cache_path(source)
        if path is None:
            raise ValueError(f"Supply --{name} or --recipe")
        # Preserve .gguf aliases and symlink/.. semantics; the exporter checks
        # the opened identity. Resolving here can lose the format extension.
        path = Path(path).expanduser().absolute()
        if not path.is_file():
            raise ValueError(f"Missing local {role}: {path} (no download attempted)")
        paths[name] = path
    return paths


def executable(value, name):
    found = shutil.which(value or name)
    if not found:
        option = "--serve" if name == "loom-serve" else "--converter"
        raise ValueError(f"Cannot find {name}; supply {option}")
    return str(Path(found).absolute())


_serve_spec = importlib.util.spec_from_file_location(
    "loomify_serve", Path(__file__).with_name("loomify_serve.py")
)
_serve_helpers = importlib.util.module_from_spec(_serve_spec)
_serve_spec.loader.exec_module(_serve_helpers)
stop = _serve_helpers.stop


def smoke(args, paths, converter, serve):
    root = Path(tempfile.mkdtemp(prefix="loomify-smoke-"))
    children = []
    lease = None
    result = {
        "success": False,
        "inputs": {k: str(v) for k, v in paths.items()},
        "converter": converter,
        "serve": serve,
        "platform": args.platform,
        "device": args.device,
        "pool": {
            "backing": args.pool_backing,
            "memory_bytes": args.memory_bytes,
            "weight_slab_bytes": args.weight_slab_bytes,
            "state_slab_bytes": args.state_slab_bytes,
        },
        "cases": [],
    }
    env = dict(os.environ, PYTHONNOUSERSITE="1")
    for name in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(port, path, body=None, timeout=None):
        return _serve_helpers.request(
            f"http://127.0.0.1:{port}", path, body, timeout or args.timeout
        )

    def launch(command, log, directory):
        child_env = dict(env, LOOM_SERVE_DIR=str(directory / "state"))
        process = subprocess.Popen(
            command,
            cwd=root,
            env=child_env,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        children.append(process)
        return process

    try:
        for fmt in ("loom", "bc"):
            case = {"format": fmt, "stage": "export"}
            result["cases"].append(case)
            directory = root / fmt
            directory.mkdir()
            package = directory / "package"
            with (directory / "export.log").open("w") as log:
                process = launch(
                    [
                        converter,
                        f"--gguf={paths['gguf']}",
                        f"--tokenizer={paths['tokenizer']}",
                        f"--output-dir={package}",
                        f"--format={fmt}",
                        f"--platform={args.platform}",
                        f"--prefill-capacity={args.prefill_capacity}",
                        f"--context-capacity={args.context_capacity}",
                    ],
                    log,
                    directory,
                )
                try:
                    if process.wait(timeout=args.timeout) != 0:
                        raise RuntimeError(f"{fmt} export failed")
                finally:
                    stop(process)
        # Native export/materialization is CPU preparation. Do not reserve the
        # shared device until both immutable packages are ready to register.
        if args.gpu_lock:
            lease = args.gpu_lock.open("a")
            fcntl.flock(lease, fcntl.LOCK_EX)
        for fmt, case in zip(("loom", "bc"), result["cases"]):
            directory = root / fmt
            package = directory / "package"
            model = json.loads((package / "model.json").read_text())
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            case["stage"] = "readiness"
            with (directory / "server.log").open("w") as log:
                server = launch(
                    [
                        serve,
                        f"--device={args.device}",
                        f"--pool_backing={args.pool_backing}",
                        *[
                            f"--{name}={getattr(args, name)}"
                            for name in (
                                "memory_bytes",
                                "weight_slab_bytes",
                                "state_slab_bytes",
                            )
                            if getattr(args, name) is not None
                        ],
                        f"--listen=127.0.0.1:{port}",
                        f"--model={package / 'model.json'}",
                    ],
                    log,
                    directory,
                )
                try:
                    deadline = time.monotonic() + args.timeout
                    while True:
                        if server.poll() is not None:
                            raise RuntimeError(
                                f"{fmt} server exited with {server.returncode}"
                            )
                        try:
                            status = request(port, "/v1/status", timeout=1)
                            entry = next(
                                (
                                    m
                                    for m in status.get("data", [])
                                    if m.get("id") == model["name"]
                                ),
                                {},
                            )
                            registration = entry.get("loom", {})
                            if registration.get("registration") == "failed":
                                raise RuntimeError(
                                    f"Registration failed: {registration.get('error')}"
                                )
                            if registration.get("registration") == "ready":
                                break
                        except (urllib.error.HTTPError, json.JSONDecodeError):
                            raise
                        except (OSError, urllib.error.URLError):
                            pass
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"{fmt} readiness timed out")
                        time.sleep(0.1)
                    case["devices"] = (
                        status.get("server", {}).get("resources", {}).get("devices", [])
                    )
                    case["stage"] = "request"

                    def complete(messages):
                        body = {
                            "model": model["name"],
                            "messages": messages,
                            "temperature": 0,
                            "max_tokens": args.max_tokens,
                        }
                        counted = request(
                            port, "/v1/chat/completions/input_tokens", body
                        )["input_tokens"]
                        if counted < args.minimum_prompt_tokens:
                            raise RuntimeError(
                                "Prompt did not reach the required token boundary"
                            )
                        response = request(port, "/v1/chat/completions", body)
                        choice = response["choices"][0]
                        usage = response["usage"]
                        if usage["prompt_tokens"] != counted:
                            raise RuntimeError(
                                "Input count and completion accounting disagree"
                            )
                        generated = usage["completion_tokens"]
                        if (
                            type(generated) is not int
                            or not 0 < generated <= args.max_tokens
                        ):
                            raise RuntimeError(
                                "No generation progress or invalid completion count"
                            )
                        if usage["total_tokens"] != counted + generated:
                            raise RuntimeError("Invalid total token accounting")
                        if not isinstance(choice["message"], dict) or not choice.get(
                            "finish_reason"
                        ):
                            raise RuntimeError("Incomplete completion response")
                        return dict(
                            message=choice["message"],
                            usage=usage,
                            finish_reason=choice["finish_reason"],
                            decode_exercised=generated > 1,
                        )

                    messages = [{"role": "user", "content": args.prompt}]
                    first = complete(messages)
                    case.update(first)
                    if args.check_lifecycle:
                        if not first["decode_exercised"]:
                            raise RuntimeError(
                                "Lifecycle check requires dependent decode"
                            )
                        second = complete(
                            [
                                *messages,
                                dict(first["message"], role="assistant"),
                                {
                                    "role": "user",
                                    "content": "Continue with one short sentence.",
                                },
                            ]
                        )
                        replay = complete(messages)
                        if replay != first:
                            raise RuntimeError(
                                "Fresh request replay differs after second turn"
                            )
                        case["lifecycle"] = dict(
                            second_turn=second, fresh_replay=replay
                        )
                finally:
                    stop(server)
            case["stage"] = "shutdown"
            if server.returncode != 0:
                raise RuntimeError(f"{fmt} server exited with {server.returncode}")
            with socket.socket() as sock:
                if sock.connect_ex(("127.0.0.1", port)) == 0:
                    raise RuntimeError(f"{fmt} server port remains open")
            case["stage"] = "passed"
        a, b = result["cases"]
        for field in ("message", "usage", "finish_reason"):
            if a[field] != b[field]:
                raise RuntimeError(
                    f"SOURCE/bytecode {field} differs under identical greedy settings"
                )
        if args.check_lifecycle and a["lifecycle"] != b["lifecycle"]:
            raise RuntimeError("SOURCE/bytecode lifecycle differs")
        result["success"] = True
    except (Exception, KeyboardInterrupt) as error:
        result["error"] = str(error) or "Interrupted"
        result["logs"] = {
            str(p.relative_to(root)): p.read_text(errors="replace")[-4000:]
            for p in root.rglob("*.log")
        }
    finally:
        previous = {
            sig: signal.signal(sig, signal.SIG_IGN)
            for sig in (signal.SIGINT, signal.SIGTERM)
        }
        try:
            for child in children:
                try:
                    stop(child)
                except RuntimeError as error:
                    result.update(success=False, cleanup_error=str(error))
                finally:
                    if child.poll() is None:
                        child.wait()
            # Keep failure/signal cleanup inside the same lease too. In
            # particular, stop() reports forced shutdown after waiting for exit.
            if lease is not None:
                lease.close()
            if all(child.poll() is not None for child in children):
                try:
                    shutil.rmtree(root)
                except OSError as error:
                    result.update(
                        success=False,
                        cleanup_error=str(error),
                        retained_work_dir=str(root),
                    )
            else:
                result.update(success=False, retained_work_dir=str(root))
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument(
        "--recipe",
        type=Path,
        help="existing recipe JSON; use pinned local HF cache only",
    )
    parser.add_argument(
        "--converter", help="existing loomify-gguf executable (otherwise PATH)"
    )
    parser.add_argument(
        "--serve", help="existing loom-serve executable (otherwise PATH)"
    )
    parser.add_argument(
        "--platform",
        default="amdgpu:gfx11-generic",
        help="maintained generation recipe, independent of the runtime device",
    )
    parser.add_argument("--device", default="amdgpu")
    parser.add_argument(
        "--gpu-lock",
        type=Path,
        help="existing shared lock: acquire after CPU exports, release after owned shutdown",
    )
    parser.add_argument("--pool-backing", choices=("fixed", "elastic"), default="fixed")
    for name in ("memory-bytes", "weight-slab-bytes", "state-slab-bytes"):
        parser.add_argument(
            f"--{name}", type=int, help="positive elastic pool byte count"
        )
    parser.add_argument("--prompt", default="Write a short greeting.")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument(
        "--check-lifecycle",
        action="store_true",
        help="check second turn and fresh request replay after dependent decode",
    )
    parser.add_argument(
        "--minimum-prompt-tokens",
        type=int,
        default=1,
        help="require measured input count to reach this boundary",
    )
    parser.add_argument("--prefill-capacity", type=int, default=8)
    parser.add_argument("--context-capacity", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--report", type=Path, help="also save the JSON result here")
    args = parser.parse_args()
    pool_sizes = (args.memory_bytes, args.weight_slab_bytes, args.state_slab_bytes)
    if any(value is not None and value <= 0 for value in pool_sizes):
        parser.error("elastic pool byte counts must be positive")
    if args.minimum_prompt_tokens < 1:
        parser.error("--minimum-prompt-tokens must be positive")
    if args.pool_backing == "fixed" and any(value is not None for value in pool_sizes):
        parser.error("pool byte counts require --pool-backing=elastic")
    if args.max_tokens < 1 or args.timeout <= 0:
        parser.error("--max-tokens and --timeout must be positive")
    try:
        paths = inputs(args)
        converter = executable(args.converter, "loomify-gguf")
        serve = executable(args.serve, "loom-serve")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt()

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        result = smoke(args, paths, converter, serve)
    finally:
        signal.signal(signal.SIGTERM, previous)
    text = json.dumps(result, indent=2) + "\n"
    if args.report:
        args.report.write_text(text)
    print(text, end="")
    return 0 if result["success"] else 1


if __name__ == "__main__":
    sys.exit(main())
