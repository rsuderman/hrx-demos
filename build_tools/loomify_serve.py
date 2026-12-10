# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Small shared package and owned Serve lifecycle helpers for local model checks."""

import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request


def request(base, path, body=None, timeout=300):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    query = urllib.request.Request(
        base + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with opener.open(query, timeout=timeout) as response:
            data = response.read(2 * 1024 * 1024 + 1)
            if len(data) > 2 * 1024 * 1024:
                raise RuntimeError("Serve response exceeds the local check limit")
            return json.loads(data)
    except urllib.error.HTTPError as error:
        raise RuntimeError(
            f"HTTP {error.code}: {error.read(4000).decode(errors='replace')}"
        ) from error


def stop(process, process_group=True):
    if process.poll() is not None:
        return
    for sig, timeout in ((signal.SIGINT, 15), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        try:
            if process_group:
                os.killpg(process.pid, sig)
            else:
                process.send_signal(sig)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=timeout)
            if sig != signal.SIGINT:
                raise RuntimeError(
                    f"Owned process {process.pid} required forced shutdown"
                )
            return
        except subprocess.TimeoutExpired:
            continue
    raise RuntimeError(f"Could not stop owned process {process.pid}")


def export_package(converter, selection, directory, options, timeout=300):
    # Cached content-addressed blobs have no extension. Native Serve's weight
    # loader dispatches by suffix, so retain a private alias through execution.
    weights = [dict(value) for value in selection["weights"]]
    aliases = directory.parent / "weight-inputs"
    for index, value in enumerate(weights):
        if not value["path"].endswith(".gguf"):
            aliases.mkdir(exist_ok=True)
            alias = aliases / f"weights-{index}.gguf"
            alias.symlink_to(Path(value["path"]).resolve(strict=True))
            value["path"] = str(alias)
    command = [
        str(converter),
        "--gguf=" + weights[0]["path"],
        "--tokenizer=" + selection["tokenizer"]["path"],
        "--output-dir=" + str(directory),
        "--format=" + options.get("form", "bc"),
        "--platform=" + options.get("platform", "amdgpu:gfx11-generic"),
        "--context-capacity=" + str(options.get("context_capacity", 512)),
        "--prefill-capacity=" + str(options.get("prefill_capacity", 8)),
    ]
    command += ["--gguf-part=" + w["path"] for w in weights[1:]]
    if selection.get("template"):
        command += ["--chat-template=" + selection["template"]]
    with (directory.parent / "export.log").open("w") as log:
        completed = subprocess.run(
            command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout
        )
    if completed.returncode:
        with (directory.parent / "export.log").open("rb") as log:
            log.seek(0, 2)
            log.seek(max(0, log.tell() - 8000))
            diagnostic = log.read().decode(errors="replace")
        raise RuntimeError(f"Export exited {completed.returncode}: {diagnostic}")
    model = directory / "model.json"
    declaration = json.loads(model.read_text())
    policy = {
        "session_cache_capacity": 0,
        "prefix_cache_capacity": 0,
        "max_sessions": 1,
    }
    if "definition" in declaration:
        declaration["definition"].update(policy)
    else:
        declaration = {
            "name": "validation",
            "model": {"path": "model.json"},
            "definition": {"kind": "text", **policy},
        }
    deployment = directory / "validation.json"
    deployment.write_text(json.dumps(declaration))
    return deployment


class WorkloadUnavailable(ValueError):
    """No inference was executed because the selected workload cannot fit."""


def package_identity(directory):
    records = {}
    for path in sorted(Path(directory).rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                records[str(path.relative_to(directory))] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    return records


class Session:
    """One loaded server; individual probes still use independent chat histories."""

    def __init__(self, serve, model, directory, timeout=300, options=None):
        self.serve, self.model = str(serve), Path(model)
        self.directory, self.timeout = Path(directory), timeout
        self.options = options or {}
        self.process = None
        self.log = None
        self.base = None
        self.models = None

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.base = f"http://127.0.0.1:{self.port}"
        env = dict(
            os.environ,
            LOOM_SERVE_DIR=str((self.directory / "state").absolute()),
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        for key in ("PYTHONPATH", "PYTHONHOME"):
            env.pop(key, None)
        self.log = (self.directory / "serve.log").open("w")
        self.command = [
            self.serve,
            "--pool_backing=" + self.options.get("pool_backing", "fixed"),
            "--device=" + self.options.get("device", "amdgpu://0"),
            "--listen=127.0.0.1:" + str(self.port),
            "--model=" + str(self.model),
        ]
        for key in ("memory_bytes", "weight_slab_bytes", "state_slab_bytes"):
            if self.options.get(key) is not None:
                self.command.append("--" + key + "=" + str(self.options[key]))
        # Stay in the caller's process group: cancellation of the outer check
        # also reaps the server, even if the Python caller is killed abruptly.
        self.process = subprocess.Popen(
            self.command,
            cwd=self.directory,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + self.timeout
        try:
            while True:
                if self.process.poll() is not None:
                    raise RuntimeError(
                        "Serve exited during preparation: " + self.log_tail()
                    )
                try:
                    status = request(self.base, "/v1/status", timeout=2)
                    for row in status.get("data", []):
                        if row.get("loom", {}).get("registration") == "failed":
                            raise RuntimeError(
                                str(
                                    row["loom"].get(
                                        "error", "Model registration failed"
                                    )
                                )
                            )
                    if any(
                        row.get("loom", {}).get("registration") == "ready"
                        for row in status.get("data", [])
                    ):
                        self.models = request(self.base, "/v1/models", timeout=2)
                        self.model_id = self.models["data"][0]["id"]
                        self.status = status
                        return self
                except (OSError, ValueError):
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError("Serve readiness timed out")
                time.sleep(0.1)
        except BaseException as error:
            try:
                self.__exit__(None, None, None)
            except Exception as cleanup:
                error.add_note(f"Cleanup: {cleanup}")
            raise

    def log_tail(self):
        if self.log:
            self.log.flush()
        with (self.directory / "serve.log").open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 4000))
            return stream.read().decode(errors="replace")

    def __exit__(self, *_):
        try:
            if self.process is not None:
                stop(self.process, process_group=False)
                if self.process.returncode != 0:
                    raise RuntimeError(f"Serve shutdown exit {self.process.returncode}")
        finally:
            if self.log is not None:
                self.log.close()

    def body(self, messages, max_tokens):
        body = dict(
            model=self.model_id, messages=messages, temperature=0, max_tokens=max_tokens
        )
        extra = self.options.get("request_options", {})
        if set(extra) & {"model", "messages", "temperature", "max_tokens", "stream"}:
            raise ValueError("Request options cannot override the validation contract")
        body.update(extra)
        return body

    def count(self, messages, max_tokens=64):
        count = request(
            self.base,
            "/v1/chat/completions/input_tokens",
            self.body(messages, max_tokens),
            self.timeout,
        )["input_tokens"]
        if type(count) is not int or count < 1:
            raise RuntimeError("Invalid rendered input token count")
        return count

    def complete(self, messages, max_tokens=64):
        count = self.count(messages, max_tokens)
        if count + max_tokens > self.options.get("context_capacity", 512):
            raise WorkloadUnavailable(
                "workload_unavailable: prompt and output exceed configured context"
            )
        started = time.monotonic()
        response = request(
            self.base,
            "/v1/chat/completions",
            self.body(messages, max_tokens),
            self.timeout,
        )
        choice = response["choices"][0]
        usage, message = response["usage"], choice["message"]
        if (
            type(usage.get("prompt_tokens")) is not int
            or usage["prompt_tokens"] != count
            or type(usage.get("completion_tokens")) is not int
            or not 0 < usage["completion_tokens"] <= max_tokens
            or usage.get("total_tokens") != count + usage["completion_tokens"]
            or usage.get("prompt_tokens_details", {}).get("cached_tokens", 0) != 0
            or message.get("role") != "assistant"
            or not isinstance(message.get("content"), str)
            or not message["content"].strip()
            or not choice.get("finish_reason")
        ):
            raise RuntimeError(
                "Invalid completion content, token accounting or termination"
            )
        return dict(
            messages=messages,
            message=message,
            usage=usage,
            finish_reason=choice["finish_reason"],
            request_ms=(time.monotonic() - started) * 1000,
        )
