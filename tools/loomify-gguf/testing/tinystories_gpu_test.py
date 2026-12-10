#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Compare packaged gfx1151 execution with llama.cpp's CPU greedy token IDs."""

import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error

sys.path.insert(0, str(Path(os.environ["TEST_SRCDIR"]) / "_main" / "build_tools"))
from loomify_serve import request, stop

PROMPT = "Once upon a time"
TOKEN_COUNT = 32
CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ message['role'] + ': ' + message['content'] + '</s>' }}"
    "{% endfor %}{% if add_generation_prompt %}{{ 'assistant: ' }}{% endif %}"
)


def reference(gguf, server, directory):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    log = directory / "llama-server.log"
    with log.open("w") as stream:
        process = subprocess.Popen(
            [
                server,
                "--model",
                gguf,
                "--device",
                "none",
                "--n-gpu-layers",
                "0",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--ctx-size",
                "128",
                "--threads",
                "4",
                "--parallel",
                "1",
            ],
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 20
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"llama-server exited with {process.returncode}")
                try:
                    request(base, "/health", timeout=1)
                    break
                except (urllib.error.URLError, RuntimeError):
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.05)
            ids = request(
                base, "/tokenize", {"content": PROMPT, "add_special": True}, timeout=10
            )["tokens"]
            response = request(
                base,
                "/completion",
                {
                    "prompt": ids,
                    "n_predict": TOKEN_COUNT,
                    "temperature": 0,
                    "cache_prompt": False,
                    "return_tokens": True,
                    "stream": False,
                },
                timeout=15,
            )
            tokens = response["tokens"]
            text = response["content"]
            if len(tokens) != TOKEN_COUNT or len(text.split()) < 10:
                raise RuntimeError(
                    f"llama.cpp did not produce a full story fragment: {response}"
                )
            return ids, tokens, text
        except Exception:
            print(log.read_text(), file=sys.stderr)
            raise
        finally:
            stop(process)


def package(converter, gguf, tokenizer, directory):
    template = directory / "story.jinja"
    template.write_text(CHAT_TEMPLATE, encoding="utf-8")
    result = directory / "package"
    subprocess.run(
        [
            converter,
            f"--gguf={gguf}",
            f"--tokenizer={tokenizer}",
            f"--chat-template-file={template}",
            "--platform=amdgpu:gfx1151",
            "--context-capacity=128",
            "--prefill-capacity=8",
            "--format=bc",
            f"--output-dir={result}",
        ],
        check=True,
        timeout=30,
    )
    manifest = result / "model.json"
    definition = json.loads(manifest.read_text())["definition"]
    if definition["sources"] != ["model.loombc"]:
        raise RuntimeError(
            f"Expected a bytecode package, found {definition['sources']}"
        )
    for name in ("model.loombc", "prepare.loom", "control.loom", "weights.loom"):
        if not (result / name).stat().st_size:
            raise RuntimeError(f"Empty package product: {name}")
    return manifest


def main():
    converter, runner = (Path(name).absolute() for name in sys.argv[1:])
    gguf = Path(os.environ["TINYSTORIES_GGUF"])
    tokenizer = Path(os.environ["TINYSTORIES_TOKENIZER"])
    server = Path(os.environ["TINYSTORIES_LLAMA_SERVER"])
    cgroup = next(
        line.removeprefix("0::").lstrip("/")
        for line in Path("/proc/self/cgroup").read_text().splitlines()
        if line.startswith("0::")
    )
    memory = Path("/sys/fs/cgroup") / cgroup
    limits = tuple(
        (memory / name).read_text().strip()
        for name in ("memory.max", "memory.swap.max")
    )
    if limits != (str(92 << 30), "0"):
        raise RuntimeError(
            f"Expected the GPU lease memory scope (92 GiB, zero swap), found {limits}"
        )
    print(f"MemoryMax={limits[0]}, MemorySwapMax={limits[1]}", flush=True)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as scratch:
        directory = Path(scratch)
        manifest = package(converter, gguf, tokenizer, directory)
        ids, tokens, story = reference(gguf, server, directory)
        with gguf.open("rb") as model:
            digest = hashlib.file_digest(model, "sha256").hexdigest()
        print(f"GGUF SHA-256: {digest}", flush=True)
        print(
            f"llama.cpp prompt IDs: {ids}\nllama.cpp greedy IDs: {tokens}", flush=True
        )
        print(f"{PROMPT}{story}", flush=True)
        oracle = directory / "tokens.txt"
        completion_path = directory / "completion.txt"
        oracle.write_text(
            " ".join(map(str, [len(ids), len(tokens), *ids, *tokens])) + "\n"
        )
        native_started = time.monotonic()
        result = subprocess.run(
            [runner],
            env=dict(
                os.environ,
                TINYSTORIES_PACKAGE=str(manifest),
                TINYSTORIES_TOKEN_ORACLE=str(oracle),
                TINYSTORIES_COMPLETION=str(completion_path),
                LOOM_SERVE_DIR=str(directory / "serve-state"),
            ),
            check=True,
            timeout=40,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        print(result.stdout, end="")
        completion = completion_path.read_bytes().decode("utf-8")
        if completion != story:
            raise RuntimeError(
                f"Decoded completion differs: {completion!r} vs {story!r}"
            )
        print(f"Loom completion: {completion}")
        print(
            f"Native load, generation and reset replay: {time.monotonic() - native_started:.2f}s"
        )
    print(f"TinyStories smoke: {time.monotonic() - started:.2f}s")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        if error.stdout:
            print(error.stdout, end="", file=sys.stderr)
        raise
