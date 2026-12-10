# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Reject growth in large Loom clone groups between HEAD and the staged tree."""

from collections import defaultdict
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

MIN_OPS = 40
GIT_FILE_FORMAT = "--format=%(objectmode) %(objectname)%x09%(path)"


def git(root, *args, **kwargs):
    return subprocess.check_output(["git", "-C", root, *args], **kwargs)


def sources(entries):
    """Yield paths and object IDs for regular, maintained library sources."""
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        metadata, name = entry.split(b"\t", 1)
        mode, oid = metadata.split()
        path = Path(os.fsdecode(name))
        if (
            mode in (b"100644", b"100755")
            and path.suffix == ".loom"
            and "testing" not in path.parts
        ):
            yield path, oid


def materialize_head(root, files, destination):
    if not files:
        return
    blobs = io.BytesIO(
        git(
            root,
            "cat-file",
            "--batch",
            input=b"\n".join(oid for oid in files.values()) + b"\n",
        )
    )
    for path, oid in files.items():
        object_id, kind, size = blobs.readline().split()
        if object_id != oid or kind != b"blob":
            raise ValueError(f"Unexpected HEAD object for {path}")
        content = blobs.read(int(size))
        if blobs.read(1) != b"\n":
            raise ValueError(f"Incomplete HEAD blob for {path}")
        output = destination / path
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(content)


def analyze(analyzer, root, paths):
    if not paths:
        return []
    offsets = {}
    declaration_file = root / "lib/serving/model_config.loom"
    with tempfile.TemporaryDirectory(
        dir=root.parent, prefix="loom-duplicate-context-"
    ) as tmp:
        analysis_root = root
        if declaration_file.is_file():
            # The native parser resolves each file before clone analysis. Keep
            # the authored declarations shared while supplying that context.
            analysis_root = Path(tmp)
            declarations = declaration_file.read_text() + "\n"
            for path in paths:
                text = (root / path).read_text()
                prefix = ""
                if re.search(
                    r"config.get @loomify\.(?:model|attention|serving)\.", text
                ) and not re.search(
                    r"config\.(?:decl|def) @loomify\.(?:model|attention|serving)\.",
                    text,
                ):
                    prefix = declarations
                    offsets[path] = prefix.count("\n")
                output = analysis_root / path
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(prefix + text)
        run = subprocess.run(
            [analyzer, f"--min-ops={MIN_OPS}", "--format=json", *paths],
            cwd=analysis_root,
            stdout=subprocess.PIPE,
        )
    if run.returncode not in (0, 1):
        raise ValueError(f"loom-analyze failed with exit {run.returncode}")
    report = json.loads(run.stdout)
    findings = report["findings"]
    if (
        report["tool"] != "loom-analyze"
        or report["version"] != "0.1.0"
        or report["min_ops"] != MIN_OPS
        or report["summary"]["modules"] != len(paths)
        or not isinstance(findings, list)
        or run.returncode != bool(findings)
    ):
        raise ValueError("Unexpected loom-analyze report")
    for finding in findings:
        for occurrence in finding["occurrences"]:
            path = Path(occurrence["file"])
            if path.is_absolute():
                path = path.relative_to(analysis_root)
            offset = offsets.get(path, 0)
            occurrence["file"] = os.fspath(path)
            if offset and occurrence["end_line"] <= offset:
                occurrence["file"] = "lib/serving/model_config.loom"
            else:
                if occurrence["start_line"] <= offset:
                    raise ValueError("Clone spans the declaration context boundary")
                occurrence["start_line"] -= offset
                occurrence["end_line"] -= offset
    return findings


def clone_groups(findings):
    copies = defaultdict(list)
    for finding in findings:
        occurrences = finding["occurrences"]
        if (
            type(finding["applicable"]) is not bool
            or type(finding["removable_ops"]) is not int
            or type(finding["op_count"]) is not int
            or not isinstance(finding["fingerprint"], str)
            or not isinstance(occurrences, list)
            or any(
                type(entry["callable"]) is not bool
                or type(entry["motif_definition"]) is not bool
                for entry in occurrences
            )
        ):
            raise ValueError("Unexpected loom-analyze finding")
        if finding["applicable"] and finding["removable_ops"] > 0:
            key = finding["fingerprint"], finding["op_count"]
            copies[key].extend(occurrences)
    return copies


def count_copies(occurrences):
    return sum(
        occurrence["callable"] is True and occurrence["motif_definition"] is False
        for occurrence in occurrences
    )


def check(root, staged, revision, analyzer):
    staged_files = dict(
        sources(git(staged, "ls-files", "-z", GIT_FILE_FORMAT, "--", "lib"))
    )
    head_files = (
        dict(
            sources(git(root, "ls-tree", "-rz", GIT_FILE_FORMAT, revision, "--", "lib"))
        )
        if revision
        else {}
    )
    if not staged_files or staged_files == head_files:
        return 0
    if not analyzer.is_absolute() or not os.access(analyzer, os.X_OK):
        raise ValueError(f"Missing executable {analyzer}. See build_tools/README.md.")

    with tempfile.TemporaryDirectory(
        dir=staged.parent, prefix="loom-duplicate-head-"
    ) as tmp:
        baseline = Path(tmp)
        materialize_head(root, head_files, baseline)
        before = clone_groups(analyze(analyzer, baseline, head_files))
        after = clone_groups(analyze(analyzer, staged, staged_files))

    growth = False
    for key, occurrences in after.items():
        increase = count_copies(occurrences) - count_copies(before.get(key, ()))
        if increase <= 0:
            continue
        growth = True
        print(
            f"Loom duplication grew by {increase} ({key[1]} operations per copy).",
            file=sys.stderr,
        )
        for occurrence in occurrences:
            motif = " (motif definition)" if occurrence["motif_definition"] else ""
            symbol = occurrence.get("symbol")
            owner = f" @{symbol}" if symbol else ""
            print(
                f"  {occurrence['file']}:{occurrence['start_line']}"
                f"-{occurrence['end_line']}{owner}{motif}",
                file=sys.stderr,
            )
    return int(growth)


if __name__ == "__main__":
    try:
        checkout, snapshot, head, executable = sys.argv[1:]
        sys.exit(check(Path(checkout), Path(snapshot), head, Path(executable)))
    except (
        OSError,
        subprocess.CalledProcessError,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        print(f"Cannot check Loom duplication: {error}", file=sys.stderr)
        sys.exit(2)
