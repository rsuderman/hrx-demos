#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Separate stable Bazel build settings from private validation settings."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass

# Neither discovery nor fixture startup may execute site/.pth customizations.
_FLAGS = ["-E", "-s", "-S", "-B"]
_PROBE = """import sys
sys.path[:] = [p for p in sys.path if p]
import json, os, sysconfig
root = sys.argv[1]
packages = sysconfig.get_paths(scheme='posix_prefix', vars={'base':root,'platbase':root})
lib = os.path.join(sysconfig.get_config_var('LIBDIR') or '', sysconfig.get_config_var('LDLIBRARY') or '')
print(json.dumps(dict(executable=sys.executable, prefix=sys.prefix, base_prefix=sys.base_prefix,
    paths=sys.path, packages=[packages['purelib'],packages['platlib']],
    libpython=lib, version=sys.version, no_user_site=bool(sys.flags.no_user_site),
    no_site=bool(sys.flags.no_site), dont_write_bytecode=sys.dont_write_bytecode)))
"""

# Ordinary source-file execution, including relative argv[0] and absolute
# __file__, without importing site or leaving the -c working directory on path.
_FIXTURE = """import sys
sys.path[:] = [p for p in sys.path if p]
import importlib.machinery, json, os, types
root, packages = json.loads(sys.argv[1])
sys.argv[:] = sys.argv[2:]
path = os.path.abspath(sys.argv[0])
sys.prefix = sys.exec_prefix = root
sys.path[:] = list(dict.fromkeys([os.path.dirname(path)] + sys.path + packages))
module = types.ModuleType('__main__')
module.__file__ = path
module.__package__ = module.__spec__ = module.__cached__ = None
module.__loader__ = importlib.machinery.SourceFileLoader('__main__', path)
sys.modules['__main__'] = module
try:
    with open(path, 'rb') as source:
        code = compile(source.read(), path, 'exec')
except OSError as error:
    print(str(error), file=sys.stderr)
    raise SystemExit(2)
exec(code, module.__dict__)
"""


def _path(value: str | Path, name: str) -> Path:
    value = os.fspath(value)
    if not os.path.isabs(value) or any(
        ord(c) < 32 or ord(c) == 127 or c == "$" for c in value
    ):
        raise ValueError(f"{name} must be absolute without controls or '$': {value!r}")
    return Path(os.path.abspath(value))


def _within(path: Path, roots: list[Path]) -> bool:
    return any(path == root or root in path.parents for root in roots)


def _clean_environment() -> dict[str, str]:
    result = dict(os.environ)
    result.update(
        PYTHONPATH="", PYTHONHOME="", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1"
    )
    return result


def _package_roots(
    bases: list[Path], allowed: list[Path], private_root: Path | None = None
) -> list[Path]:
    def hook_name(name: str, hook: str) -> bool:
        return name in (hook, hook + ".py", hook + ".pyc") or (
            name.startswith(hook + ".") and name.endswith((".so", ".pyd"))
        )

    result = []
    for base in dict.fromkeys(bases):
        if not _within(base.resolve(), allowed):
            raise ValueError(
                f"Python package root escapes the selected runtime: {base}"
            )
        additions = [base]
        if base.is_dir():
            for pth in sorted(base.glob("*.pth")):
                if not _within(pth.resolve(), allowed):
                    raise ValueError(f"Python path file escapes the runtime: {pth}")
                for line in pth.read_text(encoding="utf-8").splitlines():
                    if not line or line.startswith("#"):
                        continue
                    if line.startswith(("import ", "import\t")):
                        raise ValueError(
                            f"Executable .pth hook; use a clean task venv: {pth}"
                        )
                    entry = _path((base / line.rstrip()).resolve(), "Python .pth entry")
                    if not _within(entry, allowed):
                        raise ValueError(f"Python .pth path escapes the runtime: {pth}")
                    # Missing entries are fingerprinted too: creating one changes
                    # the identity and the import path on the next invocation.
                    additions.append(entry)
        for entry in additions:
            if entry not in result:
                result.append(entry)
    for root in result:
        if private_root is not None and not _within(root.resolve(), [private_root]):
            # Base-runtime hooks are inactive under -S. The rejection policy
            # applies to customizations of the task's selected packages.
            continue
        if root.is_dir():
            for hook in ("sitecustomize", "usercustomize"):
                if any(hook_name(p.name, hook) for p in root.iterdir()) or list(
                    (root / "__pycache__").glob(hook + ".*")
                ):
                    raise ValueError(
                        f"Custom startup hook; use a clean task venv: {root}"
                    )
        elif root.is_file() and zipfile.is_zipfile(root):
            with zipfile.ZipFile(root) as archive:
                if any(
                    hook_name(n.split("/", 1)[0], hook)
                    for n in archive.namelist()
                    for hook in ("sitecustomize", "usercustomize")
                ):
                    raise ValueError(
                        f"Custom startup hook; use a clean task venv: {root}"
                    )
    return result


def _fingerprint(roots: list[tuple[str, Path, bool]], allowed: list[Path]) -> str:
    digest = hashlib.sha256()

    def visit(path: Path, logical: str, private: bool, active: set[Path]) -> None:
        digest.update(json.dumps(logical).encode() + b"\0")
        if not path.exists() and not path.is_symlink():
            digest.update(b"absent\0")
            return
        info = path.lstat()
        digest.update(str(stat.S_IMODE(info.st_mode)).encode() + b"\0")
        if path.is_symlink():
            try:
                target = path.resolve(strict=True)
            except RuntimeError as error:
                raise ValueError(f"Cyclic Python runtime symlink: {path}") from error
            if private and not _within(target, allowed):
                raise ValueError(
                    f"Package symlink escapes the selected runtime: {path}"
                )
            digest.update(b"link\0" + os.fsencode(os.readlink(path)) + b"\0")
            visit(target, logical + "->", private, active)
        elif path.is_dir():
            resolved = path.resolve()
            if resolved in active:
                raise ValueError(f"Cyclic Python runtime directory: {path}")
            digest.update(b"directory\0")
            for child in sorted(path.iterdir()):
                visit(child, logical + "/" + child.name, private, active | {resolved})
        elif path.is_file():
            digest.update(b"file\0")
            content = hashlib.sha256()
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    content.update(chunk)
            digest.update(content.digest())
        else:
            raise ValueError(f"Unsupported Python runtime input: {path}")

    for name, root, private in roots:
        digest.update(json.dumps(str(root)).encode() + b"\0")
        visit(root, name, private, set())
    digest.update(_FIXTURE.encode())
    return digest.hexdigest()


def inspect_runtime(python_executable: str | Path) -> dict:
    """Inspect a task venv without running any automatic startup hooks."""
    start = time.monotonic()
    python = _path(python_executable, "Python executable")
    root = python.parent.parent
    config = root / "pyvenv.cfg"
    if not config.is_file():
        raise ValueError(f"Select a task venv Python (missing {config})")
    values = dict(
        line.split("=", 1) for line in config.read_text().splitlines() if "=" in line
    )
    values = {k.strip().lower(): v.strip().lower() for k, v in values.items()}
    if values.get("include-system-site-packages") != "false":
        raise ValueError("Task venv must disable system site packages")
    probe = subprocess.run(
        [str(python), *_FLAGS, "-c", _PROBE, str(root)],
        env=_clean_environment(),
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(probe.stdout)
    if Path(data["executable"]).absolute() != python:
        raise ValueError("Selected Python executable does not match its probe")
    if not all(data[key] for key in ("no_user_site", "no_site", "dont_write_bytecode")):
        raise ValueError("Selected Python did not apply startup isolation flags")
    core = list(
        dict.fromkeys(_path(p, "Python runtime path") for p in data["paths"] if p)
    )
    allowed = [root.resolve(), *[p.resolve() for p in core if p.is_dir()]]
    packages = _package_roots(
        [_path(p, "Python package path") for p in data["packages"]],
        allowed,
        private_root=root.resolve(),
    )
    roots = [("venv-config", config, True), ("python", python.resolve(), False)]
    # Nested native-extension roots are already covered by the stdlib tree.
    for i, path in enumerate(core):
        if not any(parent != path and parent in path.parents for parent in core):
            roots.append((f"core-{i}", path, False))
    library = Path(data["libpython"])
    if library.is_absolute() and library.is_file():
        roots.append(("libpython", library, False))
    for i, path in enumerate(packages):
        roots.append((f"packages-{i}", path, _within(path.resolve(), [root.resolve()])))
    identity = _fingerprint(roots, allowed)
    return dict(
        python=str(python),
        prefix=str(root),
        probe_prefix=data["prefix"],
        packages=[str(p) for p in packages if p.exists()],
        core_paths=[str(p) for p in core],
        version=data["version"],
        no_user_site=data["no_user_site"],
        no_site=data["no_site"],
        dont_write_bytecode=data["dont_write_bytecode"],
        fingerprint=identity,
        seconds=time.monotonic() - start,
        policy="startup-free fixture; selected venv packages; fixed same-host native loader",
    )


@dataclass
class ValidationEnvironment:
    environment: dict[str, str]
    options: list[str]
    runtime: dict

    def verify(self) -> None:
        if (
            inspect_runtime(self.runtime["python"])["fingerprint"]
            != self.runtime["fingerprint"]
        ):
            raise ValueError(
                "Python runtime changed during validation; rerun with its new identity"
            )


def prepare_validation_environment(
    python_executable: str | Path,
    state_directory: str | Path,
    stable_build_path: str,
) -> ValidationEnvironment:
    state = _path(state_directory, "Serve state directory")
    directories = stable_build_path.split(os.pathsep)
    for item in directories:
        _path(item, "Build PATH entry")
    runtime = inspect_runtime(python_executable)
    package_data = json.dumps([runtime["prefix"], runtime["packages"]])
    command = shlex.join(
        [
            "/usr/bin/env",
            "LOOMIFY_PYTHON_RUNTIME=" + runtime["fingerprint"],
            runtime["python"],
            *_FLAGS,
            "-c",
            _FIXTURE,
            package_data,
        ]
    )
    environment = _clean_environment()
    environment.update(PATH=stable_build_path, LOOM_SERVE_DIR=str(state))
    test_path = str(Path(runtime["python"]).parent) + os.pathsep + stable_build_path
    stable = dict(
        PATH=stable_build_path,
        PYTHONPATH="",
        PYTHONHOME="",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        LOOM_SERVE_DIR="",
        LOOMIFY_PYTHON_RUNTIME="",
    )
    options = [
        "--define=LOOMIFY_PYTHON=" + command,
        "--repo_env=PATH=" + stable_build_path,
    ]
    for name, value in stable.items():
        options.extend(
            [f"--action_env={name}={value}", f"--host_action_env={name}={value}"]
        )
    test = dict(stable, PATH=test_path, LOOM_SERVE_DIR=str(state))
    test["LOOMIFY_PYTHON_RUNTIME"] = runtime["fingerprint"]
    options.extend(f"--test_env={name}={value}" for name, value in test.items())
    return ValidationEnvironment(environment, options, runtime)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--python", default=os.environ.get("LOOMIFY_TEST_PYTHON", sys.executable)
    )
    parser.add_argument("--state", default=os.environ.get("LOOM_SERVE_DIR"))
    compiler = os.environ.get("CC", "")
    default_path = os.defpath
    if os.path.isabs(compiler):
        default_path = str(Path(compiler).parent) + os.pathsep + default_path
    parser.add_argument(
        "--build-path", default=os.environ.get("LOOMIFY_BUILD_PATH", default_path)
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    try:
        if os.environ.get("LOOMIFY_VALIDATION_ENV_ACTIVE"):
            raise ValueError("Recursive validation environment wrapper")
        if not args.state or not command:
            raise ValueError(
                "Supply --state and -- <Bazel executable/wrapper> <command>"
            )
        supported = {"build", "test", "aquery", "cquery", "info"}
        index = next(
            (i for i, token in enumerate(command[1:], 1) if token in supported), None
        )
        if index is None:
            raise ValueError("Expected a Bazel build/test/aquery/cquery/info command")
        prepared = prepare_validation_environment(
            args.python, args.state, args.build_path
        )
        if args.manifest:
            args.manifest.write_text(json.dumps(prepared.runtime, indent=2) + "\n")
        stop = (
            command.index("--", index + 1)
            if "--" in command[index + 1 :]
            else len(command)
        )
        command[stop:stop] = prepared.options
        prepared.environment["LOOMIFY_VALIDATION_ENV_ACTIVE"] = "1"
        result = subprocess.run(command, env=prepared.environment)
        prepared.verify()
        return result.returncode
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f"validation environment: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
