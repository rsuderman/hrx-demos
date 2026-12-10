#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Run independently selected end-to-end model probes; never download assets."""

import argparse
from contextlib import contextmanager
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import tempfile
import time

_spec = importlib.util.spec_from_file_location(
    "loomify_serve", Path(__file__).with_name("loomify_serve.py")
)
_serve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_serve)
Session, export_package = _serve.Session, _serve.export_package

STAGES = ("short_answer", "dependent_decode", "long_context", "conversation")
VERSION = 1


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(value, ensure_ascii=True) + "\n")
    os.replace(temporary, path)


def message(text):
    return {"role": "user", "content": text}


def short_answer(reply, expected=4):
    text = reply["message"]["content"].strip()
    match = re.fullmatch(r"([0-9]+)[.!]?", text)
    return (
        "pass"
        if expected is not None and match and int(match[1]) == expected
        else "needs_review"
    )


WorkloadUnavailable = _serve.WorkloadUnavailable


class ProbeFailure(AssertionError):
    def __init__(self, reason, replies):
        super().__init__(reason)
        self.replies = replies


def probe(session, stage, profile="default", expected=4):
    replies = []
    if stage == "short_answer":
        prompt = [message("What is two plus two? Reply with only the number.")]
        replies.append(session.complete(prompt, 64))
        state = short_answer(replies[-1], expected)
        return dict(
            state=state,
            reason_code="known_match" if state == "pass" else "review_required",
            expected=expected,
            replies=replies,
        )
    if stage == "dependent_decode":
        items, limit = (48, 256) if profile == "extended" else (32, 192)
        replies.append(
            session.complete(
                [
                    message(
                        f"Write the integers from 1 through {items} in order, separated by spaces. "
                        "Write every integer. Do not add any other words."
                    )
                ],
                limit,
            )
        )
        text = replies[-1]["message"]["content"].strip()
        valid = bool(re.fullmatch(r"[0-9,;\s]+[.!]?", text))
        values = [int(x) for x in re.findall(r"\d+", text)]
        if not valid or values != list(range(1, items + 1)):
            raise ProbeFailure(
                "Expected the complete ordered integer sequence", replies
            )
        if replies[-1]["usage"]["completion_tokens"] < 64:
            raise ProbeFailure(
                "Completed output did not exercise 64 dependent completion tokens; select extended",
                replies,
            )
    elif stage == "long_context":
        low, high = (112, 144) if profile == "compact" else (352, 400)
        left, right = 0, 200
        chosen = None
        for _ in range(16):
            records = (left + right) // 2
            filler = "\n".join(
                f"record {i}: neutral stone field." for i in range(records)
            )
            prompt = [
                message(
                    "The first key is cobalt.\n"
                    + filler
                    + "\nThe last key is amber. What are the first and last keys? Reply FIRST=<first key> LAST=<last key>."
                )
            ]
            count = session.count(prompt)
            if low <= count <= high:
                chosen = prompt
                break
            if count < low:
                left = records + 1
            else:
                right = records - 1
            if left > right:
                break
        if chosen is None:
            raise WorkloadUnavailable(
                "workload_unavailable: cannot fit rendered prompt token band"
            )
        replies.append(session.complete(chosen, 64))
        if not re.fullmatch(
            r"FIRST\s*=\s*cobalt\s+LAST\s*=\s*amber[.!]?",
            replies[-1]["message"]["content"].strip(),
            re.I,
        ):
            raise ProbeFailure("Expected both first and last context keys", replies)
    elif stage == "conversation":
        prompt = [
            message("Remember the codeword cobalt. Reply with only the codeword.")
        ]
        first = session.complete(prompt, 64)
        replies.append(first)
        if first["message"]["content"].strip().lower().rstrip(".!") != "cobalt":
            raise ProbeFailure("Expected initial codeword cobalt", replies)
        follow = [
            *prompt,
            first["message"],
            message(
                "Replace the codeword with amber. What was the previous codeword, and what is it now? "
                "Reply OLD=<previous> NEW=<current>."
            ),
        ]
        replies.append(session.complete(follow, 64))
        if not re.fullmatch(
            r"OLD\s*=\s*cobalt\s+NEW\s*=\s*amber[.!]?",
            replies[-1]["message"]["content"].strip(),
            re.I,
        ):
            raise ProbeFailure("Expected previous cobalt and current amber", replies)
        replies.append(session.complete(prompt, 64))
        if replies[-1]["message"]["content"].strip().lower().rstrip(".!") != "cobalt":
            raise ProbeFailure("Fresh replay retained the changed codeword", replies)
    else:
        raise ValueError("Unknown functional stage")
    return dict(state="pass", reason_code="validated", replies=replies)


@contextmanager
def gpu_lease(path, progress=None):
    if not Path(path).is_absolute() or not Path(path).is_file():
        raise ValueError("An existing absolute project GPU lock is required")
    with Path(path).open("a") as lock:
        if progress:
            progress()
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def run(config, report_path, session_type=Session):
    stages = config.get("stages", list(STAGES))
    if (
        not isinstance(stages, list)
        or not stages
        or len(set(stages)) != len(stages)
        or any(s not in STAGES for s in stages)
    ):
        raise ValueError("Invalid selected stages")
    profile = config.get("profile", "default")
    if profile not in ("default", "compact", "extended"):
        raise ValueError("Invalid workload profile")
    result = dict(
        version=VERSION,
        phase="preparing",
        results={},
        stages=stages,
        profile=profile,
        cleanup=None,
    )

    def save():
        atomic_json(report_path, result)

    save()
    options = config.get("options", {})
    timeout = options.get("timeout", 300)
    try:
        with tempfile.TemporaryDirectory(
            prefix="functional-", dir=config["scratch"]
        ) as name:
            root = Path(name)
            package = export_package(
                config["converter"],
                config["selection"],
                root / "package",
                options,
                timeout,
            )
            result["package"] = _serve.package_identity(package.parent)
            result["cache_policy"] = dict(
                session_cache_capacity=0,
                prefix_cache_capacity=0,
                max_sessions=1,
                fresh_history_per_stage=True,
            )

            def waiting():
                result.update(phase="waiting_for_gpu")
                save()

            with gpu_lease(config["gpu_lock"], waiting):
                result.update(phase="starting")
                save()
                with session_type(
                    config["serve"], package, root / "runtime", timeout, options
                ) as session:
                    result.update(
                        models=session.models,
                        device_status=session.status,
                        server_command=session.command,
                    )
                    for stage in stages:
                        result.update(phase="checking", current_stage=stage)
                        save()
                        start = time.monotonic()
                        try:
                            value = probe(
                                session, stage, profile, config.get("short_expected", 4)
                            )
                            value["diagnostic"] = ""
                        except WorkloadUnavailable as error:
                            value = dict(
                                state="untested",
                                reason_code="workload_unavailable",
                                diagnostic=str(error),
                            )
                        except (
                            AssertionError,
                            RuntimeError,
                            ValueError,
                            OSError,
                            KeyError,
                            IndexError,
                            TypeError,
                        ) as error:
                            value = dict(
                                state="fail",
                                reason_code="validation_failed",
                                diagnostic=str(error)[:4000],
                                replies=getattr(error, "replies", []),
                            )
                        value.update(duration_seconds=time.monotonic() - start)
                        result["results"][stage] = value
                        save()
                        process = getattr(session, "process", None)
                        if process is not None and process.poll() is not None:
                            raise RuntimeError(
                                "Shared model server exited; remaining stages untested"
                            )
                result["cleanup"] = "passed"
                result["server_exit"] = (
                    session.process.returncode
                    if getattr(session, "process", None)
                    else 0
                )
        result.update(phase="complete", current_stage=None)
    except BaseException as error:
        result.update(
            phase="interrupted" if isinstance(error, KeyboardInterrupt) else "error",
            error=str(error)[:4000],
        )
        for stage in stages:
            result["results"].setdefault(
                stage,
                dict(
                    state="untested",
                    reason_code="preparation_failed",
                    diagnostic=str(error)[:4000],
                ),
            )
    save()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    result = run(json.loads(args.request.read_text()), args.report)
    return 0 if result["phase"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
