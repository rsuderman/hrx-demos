#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent compilation checks with bounded, versioned JSONL results."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import tempfile
import threading
import time

VERSION = 1
RESULT_LIMIT = 64 * 1024
EVENT_LIMIT = 256 * 1024


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(path):
    p = Path(path).resolve(strict=True)
    s = p.stat()
    return [str(p), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def execute(command, env, stop, timeout, limit=16384, cwd=None):
    """Drain output continuously, retain only a bounded excerpt, reap descendants."""
    proc = subprocess.Popen(
        command,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        cwd=cwd,
    )
    start, output, truncated = time.monotonic(), bytearray(), False
    reason = None
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ)
            while selector.get_map() or proc.poll() is None:
                if stop.is_set() or time.monotonic() - start > timeout:
                    reason = "interrupted" if stop.is_set() else "timeout"
                    break
                for key, _ in selector.select(0.05):
                    block = os.read(key.fd, 65536)
                    if not block:
                        selector.unregister(key.fileobj)
                        continue
                    room = max(0, limit - len(output))
                    output.extend(block[:room])
                    truncated |= len(block) > room
        if reason is None:
            proc.wait()
        return proc.poll(), output.decode("utf-8", errors="replace"), truncated, reason
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        proc.stdout.close()


def result(state, reason, diagnostic="", **extra):
    value = dict(
        state=state,
        reason_code=reason,
        diagnostic=diagnostic,
        diagnostic_truncated=False,
        started_at=None,
        finished_at=utc(),
        duration_seconds=0,
        exit_code=None,
        input_key=None,
        reused=False,
        **extra,
    )
    # Bound serialized records, including escaping, without damaging provenance.
    while len(json.dumps(value, ensure_ascii=True).encode()) > RESULT_LIMIT:
        if not value["diagnostic"]:
            raise ValueError("Stage identity exceeds result budget")
        value["diagnostic"] = value["diagnostic"][: len(value["diagnostic"]) // 2]
        value["diagnostic_truncated"] = True
    return value


def validate_options(options):
    if (
        not isinstance(options, dict)
        or type(options.get("strict_prefill_audit", False)) is not bool
    ):
        raise ValueError("strict_prefill_audit must be a boolean option")
    return options


def validate_audit(audit):
    if (
        not isinstance(audit, dict)
        or audit.get("version") != 1
        or audit.get("policy") != "classified_fallback_v1"
        or audit.get("evidence") != "static_potential_routes"
        or audit.get("coverage") != "classified_classes_only"
        or audit.get("threshold") != 17
        or type(audit.get("records_truncated")) is not bool
    ):
        raise RuntimeError("Invalid native prefill audit report")
    for key in (
        "finding_count",
        "exemption_count",
        "unresolved_count",
        "root_count",
        "visits",
        "unclassified_launches",
    ):
        if type(audit.get(key)) is not int or audit[key] < 0:
            raise RuntimeError("Invalid native prefill audit counts")
    for key, count in (
        ("findings", "finding_count"),
        ("exemptions", "exemption_count"),
        ("unresolved", "unresolved_count"),
        ("roots", "root_count"),
    ):
        if (
            not isinstance(audit.get(key), list)
            or len(audit[key]) > audit[count]
            or (len(audit[key]) != audit[count] and not audit["records_truncated"])
        ):
            raise RuntimeError("Invalid native prefill audit coverage")
        for row in audit[key]:
            if not isinstance(row, dict):
                raise RuntimeError("Invalid native prefill audit row")
            for dimension in (
                ("root_capacity",)
                if key == "roots"
                else ("root_capacity", "launch_rows", "runtime_active_rows", "K", "N")
            ):
                if dimension not in row or (
                    row[dimension] is not None and type(row[dimension]) is not int
                ):
                    raise RuntimeError("Invalid native prefill audit dimension")
    verdict = (
        "fallback_detected"
        if audit["finding_count"]
        else "incomplete" if audit["unresolved_count"] else "pass"
    )
    if audit.get("verdict") != verdict:
        raise RuntimeError("Invalid native prefill audit verdict")
    if len(json.dumps(audit, ensure_ascii=True).encode()) > 24576:
        raise RuntimeError("Native prefill audit report exceeds budget")
    return audit


def check_stage(
    selection, stage, converter, options, stop, scratch_parent, environment=None
):
    validate_options(options)
    if stage not in ("architecture", "control"):
        raise ValueError("Unsupported check stage")
    weights = selection.get("weights", [])
    tokenizer = selection.get("tokenizer")
    if not weights or selection.get("input_error"):
        return result(
            "untested",
            selection.get("input_reason", "missing_input"),
            selection.get("input_error", "No exact GGUF input"),
        )
    if stage == "control" and not tokenizer:
        return result(
            "untested",
            "missing_input",
            selection.get("tokenizer_error", "No matching tokenizer recorded"),
        )
    paths = [w["path"] for w in weights]
    if stage == "control":
        paths.append(tokenizer["path"])
    try:
        before = [fingerprint(p) for p in paths]
    except OSError as exc:
        return result("untested", "missing_input", str(exc))
    expected = [w.get("fingerprint") for w in weights]
    if stage == "control":
        expected.append(tokenizer.get("fingerprint"))
    if any(
        wanted is not None and wanted != actual
        for wanted, actual in zip(expected, before)
    ):
        return result(
            "untested", "input_changed", "Input changed after content verification"
        )
    if not os.access(converter, os.X_OK):
        return result("untested", "tooling_unavailable", "Converter is unavailable")
    started, start = utc(), time.monotonic()
    with tempfile.TemporaryDirectory(prefix="check-", dir=scratch_parent) as scratch:
        report = Path(scratch) / "result.json"
        member_paths = [w["path"] for w in weights]
        if len(member_paths) > 1:
            # Native split inputs retain format-bearing aliases even when their
            # verified storage objects are named only by content hash.
            try:
                inputs = Path(scratch) / "inputs"
                inputs.mkdir()
                aliases = []
                for i, path in enumerate(member_paths):
                    alias = inputs / f"member-{i:05d}.gguf"
                    alias.symlink_to(Path(path).absolute())
                    aliases.append(str(alias))
                member_paths = aliases
            except OSError as exc:
                return result("untested", "tooling_unavailable", str(exc))
        command = [
            str(converter),
            "--gguf=" + member_paths[0],
            "--check-result=" + str(report),
        ]
        command += ["--gguf-part=" + path for path in member_paths[1:]]
        if stage == "architecture":
            command += [
                "--output=" + scratch + "/model.loombc",
                "--format=bc",
                "--platform=" + options["platform"],
                "--context-capacity=" + str(options["context_capacity"]),
                "--prefill-capacity=" + str(options["prefill_capacity"]),
            ]
            if options.get("strict_prefill_audit", False):
                command += ["--strict-prefill-audit"]
        else:
            command += ["--check-control", "--tokenizer=" + tokenizer["path"]]
            if selection.get("template"):
                command += ["--chat-template=" + selection["template"]]
        env = dict(
            os.environ if environment is None else environment,
            TMPDIR=scratch,
            LOOM_SERVE_DIR=scratch + "/state",
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        for key in (
            "PYTHONPATH",
            "PYTHONHOME",
            "RUNFILES_DIR",
            "RUNFILES_MANIFEST_FILE",
        ):
            env.pop(key, None)
        try:
            code, log, truncated, reason = execute(
                command, env, stop, options["timeout"]
            )
        except OSError as exc:
            return result("untested", "tooling_unavailable", str(exc))
        extras = dict(
            argv=command,
            options=dict(options),
            options_sha256=hashlib.sha256(
                json.dumps(options, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            started_at=started,
            duration_seconds=time.monotonic() - start,
            exit_code=code,
        )
        # result() owns the defaults; apply measured fields after construction.
        if reason:
            value = result("untested", reason, log)
        else:
            if not report.is_file() or report.stat().st_size > 1024 * 1024:
                raise RuntimeError(
                    "Native checker did not produce a bounded typed report: "
                    + log[:400]
                )
            native = json.loads(report.read_text())
            outcome = native.get("outcome")
            if native.get("version") != VERSION or not isinstance(
                native.get("diagnostic"), str
            ):
                raise RuntimeError("Invalid native check report")
            mapping = {
                "compiled": ("pass", "compiled"),
                "prefill_fallback_detected": ("fail", "prefill_fallback_detected"),
                "prefill_audit_incomplete": ("untested", "prefill_audit_incomplete"),
                "compilation_failed": ("fail", "compilation_failed"),
                "input_unavailable": ("untested", "missing_input"),
                "tooling_unavailable": ("untested", "tooling_unavailable"),
            }
            if outcome not in mapping or (code == 0) != (outcome == "compiled"):
                raise RuntimeError(
                    "Native checker internal/protocol failure: "
                    + native["diagnostic"][:400]
                )
            audit = native.get("prefill_audit")
            if audit is not None:
                validate_audit(audit)
            if outcome.startswith("prefill_") or (
                stage == "architecture"
                and options.get("strict_prefill_audit", False)
                and outcome == "compiled"
            ):
                if (
                    audit is None
                    or stage != "architecture"
                    or not options.get("strict_prefill_audit", False)
                ):
                    raise RuntimeError(
                        "Missing or unexpected native strict prefill audit"
                    )
                expected = {
                    "compiled": "pass",
                    "prefill_fallback_detected": "fallback_detected",
                    "prefill_audit_incomplete": "incomplete",
                }
                if audit["verdict"] != expected[outcome]:
                    raise RuntimeError("Native prefill audit outcome mismatch")
            value = result(*mapping[outcome], native["diagnostic"] or log)
            if audit is not None:
                value["prefill_audit"] = audit
            value["effective_template"] = native.get("effective_template")
            value["diagnostic_truncated"] |= bool(native.get("diagnostic_truncated"))
        try:
            unchanged = before == [fingerprint(p) for p in paths]
        except OSError:
            unchanged = False
        if not unchanged:
            value = result("untested", "input_changed", "Input changed during check")
        value.update(extras)
        value["diagnostic_truncated"] |= truncated
        # Reapply serialized bound after all measured identity fields are attached.
        while len(json.dumps(value, ensure_ascii=True).encode()) > RESULT_LIMIT:
            if not value["diagnostic"]:
                raise ValueError("Stage identity exceeds result budget")
            value["diagnostic"] = value["diagnostic"][: len(value["diagnostic"]) // 2]
            value["diagnostic_truncated"] = True
        return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selections", type=Path, required=True)
    parser.add_argument("--converter", type=Path, required=True)
    parser.add_argument("--jsonl", action="store_true", required=True)
    parser.add_argument("--strict-prefill-audit", action="store_true")
    args = parser.parse_args()
    if args.selections.stat().st_size > 16 * 1024 * 1024:
        parser.error("Selections too large")
    data = json.loads(args.selections.read_text())
    if data.get("version") != 1 or len(data["selections"]) > 10000:
        parser.error("Invalid selections")
    validate_options(data["options"])
    if args.strict_prefill_audit:
        data["options"]["strict_prefill_audit"] = True
    seq, failed = 0, False

    def emit(kind, **fields):
        nonlocal seq
        seq += 1
        event = dict(
            version=1, run_id=data["run_id"], sequence=seq, type=kind, **fields
        )
        encoded = json.dumps(event, ensure_ascii=True)
        if len(encoded.encode()) > EVENT_LIMIT:
            raise ValueError("Event too large")
        print(encoded, flush=True)

    stop = threading.Event()

    def cancel(*_):
        stop.set()

    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    with tempfile.TemporaryDirectory(prefix="model-check-") as scratch:
        for i, selection in enumerate(data["selections"]):
            if stop.is_set():
                break
            key = selection["selection_key"]
            emit(
                "model_started",
                selection_key=key,
                model_id=selection["model_id"],
                display_name=selection["display_name"],
            )
            row = {}
            for stage in ("architecture", "control"):
                emit("stage_started", selection_key=key, stage=stage)
                # Direct CLI verifies declared content; app may reuse a fingerprint receipt.
                inputs = selection.get("weights", []) + (
                    [selection["tokenizer"]]
                    if stage == "control" and selection.get("tokenizer")
                    else []
                )
                checked = dict(selection)
                try:
                    for item in inputs:
                        observed = fingerprint(item["path"])
                        if digest(item["path"]) != item[
                            "sha256"
                        ] or observed != fingerprint(item["path"]):
                            checked["input_error"] = (
                                "Input changed or content hash mismatched"
                            )
                            checked["input_reason"] = "input_changed"
                        item["fingerprint"] = observed
                except OSError as exc:
                    # Never permit a file that reappears after failed hashing to pass.
                    checked["input_error"] = str(exc)
                    checked["input_reason"] = "missing_input"
                value = check_stage(
                    checked, stage, args.converter, data["options"], stop, scratch
                )
                row[stage] = value
                failed |= value["state"] != "pass"
                emit("stage_finished", selection_key=key, stage=stage, result=value)
            emit(
                "model_finished",
                selection_key=key,
                completed=i + 1,
                total=len(data["selections"]),
                row=row,
            )
    return int(failed or stop.is_set())


if __name__ == "__main__":
    raise SystemExit(main())
