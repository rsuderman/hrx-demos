#!/usr/bin/env bash
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
# Licensed under the MIT License.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$root"
python=${LOOMIFY_TEST_PYTHON:-${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}}
if [[ -z "$python" ]]; then
  echo "Select LOOMIFY_TEST_PYTHON or activate a task venv before running Loomify tests." >&2
  exit 2
fi
exec "$python" -E -s -S -B "$root/build_tools/validation_env.py" \
  --python "$python" --state "${LOOM_SERVE_DIR:-}" \
  -- "${BAZEL:-bazel}" test --config=loomify "$@"
