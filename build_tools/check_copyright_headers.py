# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Check or repair canonical copyright headers on tracked first-party sources."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

CPP_HEADER = (
    "// Copyright 2026 AMD ROCm™ Software",
    "// SPDX-License-Identifier: MIT",
)
HASH_HEADER = (
    "# Copyright 2026 AMD ROCm™ Software",
    "# SPDX-License-Identifier: MIT",
)
LICENSE_COPYRIGHT = "Copyright (c) 2026 AMD ROCm™ Software"
CPP_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp"}
HASH_SUFFIXES = {".py", ".sh", ".bzl", ".bazel"}
SPECIAL_HEADERS = {
    "lib/text/common/unicode_case_data.loom": (
        "// Copyright 2026 AMD ROCm™ Software",
        "// SPDX-License-Identifier: MIT AND Unicode-3.0",
    ),
}


def tracked_files(root: Path) -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    return [name.decode() for name in result.stdout.split(b"\0") if name]


def header_for(name: str) -> tuple[str, str] | None:
    if name in SPECIAL_HEADERS:
        return SPECIAL_HEADERS[name]
    path = Path(name)
    if (
        path.suffix in CPP_SUFFIXES
        or name.endswith(".loom")
        or name.endswith(".loom.in")
    ):
        return CPP_HEADER
    if (
        path.suffix in HASH_SUFFIXES
        or path.name in {"BUILD", "WORKSPACE"}
        or name.endswith("BUILD.bazel")
    ):
        return HASH_HEADER
    if path.parts and path.parts[0] == ".githooks":
        return HASH_HEADER
    return None


def insertion_index(lines: list[str], header: tuple[str, str]) -> int:
    return 1 if header == HASH_HEADER and lines and lines[0].startswith("#!") else 0


def has_header(lines: list[str], header: tuple[str, str]) -> bool:
    start = insertion_index(lines, header)
    return lines[start : start + 2] == list(header)


def is_header_line(line: str) -> bool:
    stripped = line.lstrip("/# ")
    return stripped.startswith("Copyright ") or stripped.startswith(
        "SPDX-License-Identifier:"
    )


def fixed_source(text: str, header: tuple[str, str]) -> str:
    lines = text.splitlines()
    shebang = []
    if header == HASH_HEADER and lines and lines[0].startswith("#!"):
        shebang = [lines.pop(0)]
    scan = min(len(lines), 12)
    lines = [
        line
        for index, line in enumerate(lines)
        if index >= scan or not is_header_line(line)
    ]
    while lines and not lines[0]:
        lines.pop(0)
    result = [*shebang, *header, *lines]
    return "\n".join(result) + "\n"


def fixed_license(text: str) -> str:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("Copyright "):
            lines[index] = LICENSE_COPYRIGHT
            break
    else:
        raise ValueError("LICENSE has no copyright line")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--fix", action="store_true")
    parser.add_argument("paths", nargs="*", help="tracked paths to inspect")
    args = parser.parse_args(argv)

    root = Path(
        subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"], text=True
        ).strip()
    )
    tracked = set(tracked_files(root))
    names = args.paths or sorted(tracked)
    unknown = [name for name in names if name not in tracked]
    if unknown:
        for name in unknown:
            print(f"not a tracked file: {name}", file=sys.stderr)
        return 2

    violations: list[str] = []
    changed: list[str] = []
    for name in names:
        path = root / name
        if path.is_symlink() or not path.is_file():
            continue
        if name == "LICENSE":
            text = path.read_text()
            valid = LICENSE_COPYRIGHT in text.splitlines()
            replacement = fixed_license(text) if not valid else text
        else:
            header = header_for(name)
            if header is None:
                continue
            text = path.read_text()
            valid = has_header(text.splitlines(), header)
            replacement = fixed_source(text, header) if not valid else text
        if valid:
            continue
        violations.append(name)
        if args.fix:
            path.write_text(replacement)
            changed.append(name)

    if args.fix:
        if changed:
            print(f"fixed copyright headers in {len(changed)} files")
        return 0
    for name in violations:
        print(f"invalid copyright header: {name}", file=sys.stderr)
    if violations:
        print(f"{len(violations)} copyright header violation(s)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
