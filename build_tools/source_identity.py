# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
# Licensed under the MIT License.
"""Capture current source bytes with independent, container-visible Git metadata."""

import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess


def git(root, *args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(root), *args]
    )


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def inputs(root):
    tracked = (
        set(git(root, "ls-files", "-z", "--cached").decode().split("\0"))
        | set(git(root, "ls-tree", "-rz", "--name-only", "HEAD").decode().split("\0"))
    ) - {""}
    untracked = set(
        git(root, "ls-files", "-z", "--others", "--exclude-standard")
        .decode()
        .split("\0")
    ) - {""}
    answer = {}
    for name in sorted(tracked | untracked):
        parts = Path(name).parts
        if parts[0] == ".git" or name in (".bazelrc.local", ".bazelrc.configured"):
            continue
        if name not in tracked and (
            parts[0]
            in (
                ".deps",
                "build",
                "dist",
                ".beads",
                ".agents",
                ".codex",
                ".loom-serve",
                ".loom",
                "loom-state",
            )
            or parts[0].startswith("bazel-")
            or Path(name).suffix.lower()
            in (".gguf", ".safetensors", ".pt", ".pth", ".ckpt", ".whl")
        ):
            continue
        path = root / name
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue  # Tracked deletion is part of the captured identity.
        if stat.S_ISLNK(info.st_mode):
            target = os.readlink(path)
            resolved = path.resolve(strict=True)
            if os.path.isabs(target) or not resolved.is_relative_to(root):
                raise ValueError(f"Escaping source symlink: {name}")
            answer[name] = {"kind": "symlink", "target": target}
        elif stat.S_ISREG(info.st_mode):
            answer[name] = {
                "kind": "file",
                "mode": stat.S_IMODE(info.st_mode),
                "executable": bool(info.st_mode & 0o111),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        else:
            raise ValueError(f"Unsupported source input: {name}")
    return answer
