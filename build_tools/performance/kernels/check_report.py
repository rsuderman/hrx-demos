#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Reject empty, skipped or failed pinned loom-test scenario reports."""

import json
from pathlib import Path
import sys


def validate(report, scenario):
    if report.get("format") != "loom.test.v0":
        raise ValueError("Expected pinned loom.test.v0 report")
    for key, expected in {
        "case_count": 0,
        "scenario_count": 1,
        "sample_count": 0,
        "failed_sample_count": 0,
        "failed_trial_count": 0,
        "skipped_case_count": 0,
        "skipped_scenario_count": 0,
        "planning_issue_count": 0,
        "xfail_count": 0,
        "xpass_count": 0,
        "xfail_mismatch_count": 0,
    }.items():
        if type(report.get(key)) is not int or report[key] != expected:
            raise ValueError(f"Unexpected {key}: {report.get(key)!r}")
    count = report.get("trial_count")
    trials = report.get("trials")
    if (
        type(count) is not int
        or count < 1
        or not isinstance(trials, list)
        or len(trials) != count
    ):
        raise ValueError("Expected executed trials matching trial_count")
    for trial in trials:
        if trial.get("scenario") != scenario or trial.get("passed") is not True:
            raise ValueError("Requested scenario did not execute and pass")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: check_report.py REPORT.json SCENARIO_NAME")
    validate(json.loads(Path(sys.argv[1]).read_text()), sys.argv[2])
