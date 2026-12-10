#!/usr/bin/env bash
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
# Execute only through the existing sole SDK/GPU owner and shared resource lease.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 OUTPUT_DIR [smoke|benchmark]" >&2
  exit 2
fi
mode=${2:-smoke}
[[ $mode == smoke || $mode == benchmark ]] || { echo 'mode must be smoke or benchmark' >&2; exit 2; }
: "${BAZEL:?Set the existing sole SDK Bazel wrapper; do not create a namespace}"
: "${LOOM_TEST:?Set matching pinned loom-test executable}"
: "${LOOM_BENCHMARK:?Set matching pinned loom-benchmark executable}"
format=${KERNEL_FORMAT:-text}
[[ $format == text || $format == bc ]] || { echo 'KERNEL_FORMAT must be text or bc' >&2; exit 2; }
timeout_s=${KERNEL_TIMEOUT_SECONDS:-120}
[[ $timeout_s =~ ^[0-9]+$ ]] && ((timeout_s > 0)) || { echo 'invalid timeout' >&2; exit 2; }
if [[ -n ${QWEN3_RING_MIN_BYTES:-} ]]; then
  [[ $mode == benchmark && -n ${QWEN3_DATA_DIR:-} ]] || { echo 'streaming requires external data and benchmark mode' >&2; exit 2; }
  [[ $QWEN3_RING_MIN_BYTES =~ ^[0-9]+$ ]] && ((QWEN3_RING_MIN_BYTES >= 67108864)) || { echo 'requested ring must be >=64MiB' >&2; exit 2; }
fi
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../../../.." && pwd)
output=$(realpath -m -- "$1")
case "$output/" in "$repo_root/"*) echo 'OUTPUT_DIR must be outside checkout' >&2; exit 2 ;; esac
[[ ! -e $output ]] || { echo 'OUTPUT_DIR must be new' >&2; exit 2; }
mkdir -p -- "$output"
exec > >(tee "$output/commands.log") 2>&1
set -x
cd "$repo_root"
label=//build_tools/performance/kernels/qwen3
"$LOOM_TEST" --help > "$output/loom-test-help.txt"
"$LOOM_BENCHMARK" --help > "$output/loom-benchmark-help.txt"
"$BAZEL" build --config=opt "$label:module_$format"
bazel_bin=$("$BAZEL" info --config=opt bazel-bin)
suffix=loom
[[ $format != bc ]] || suffix=loombc
module="$bazel_bin/build_tools/performance/kernels/qwen3/module_$format.$suffix"
if [[ -n ${QWEN3_DATA_DIR:-} ]]; then
  : "${LOOM_LINK:?External data needs matching public loom-link executable}"
  python3 "$script_dir/realistic.py" "$QWEN3_DATA_DIR" "$output/external_checks.loom"
  "$LOOM_LINK" "$module" "$output/external_checks.loom" --mode=merge --to="$format" --output="$output/workload.$suffix"
  python3 - "$QWEN3_DATA_DIR" "$output/input-provenance.json" <<'COPY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
Path(sys.argv[2]).write_text(json.dumps({str(p.relative_to(root)):json.loads(p.read_text()) for p in sorted(root.glob('*/provenance.json'))},indent=2)+'\n')
COPY
  echo 'external-data replay against independently supplied goldens; provenance/distribution/reuse still need qualification' > "$output/data-policy.txt"
else
  cp -- "$module" "$output/workload.$suffix"
  echo 'synthetic correctness witness; cache-hot diagnostic only; constants/MALL can inflate performance; no model speedup claim' > "$output/data-policy.txt"
fi
sha256sum "$script_dir/../check_report.py" MODULE.bazel "$script_dir/BUILD.bazel" "$script_dir/programs.loom" "$script_dir/fixtures.py" "$script_dir/realistic.py" "$script_dir/run.sh" "$script_dir/../npy_inputs.py" "$output/workload.$suffix" > "$output/source-sha256.txt"
sha256sum "$(command -v -- "$LOOM_TEST")" "$(command -v -- "$LOOM_BENCHMARK")" > "$output/tool-sha256.txt"
if [[ -n ${LOOM_LINK:-} && -n ${QWEN3_DATA_DIR:-} ]]; then
  sha256sum "$(command -v -- "$LOOM_LINK")" >> "$output/tool-sha256.txt"
fi
git rev-parse HEAD > "$output/source-commit.txt"
git diff --binary HEAD > "$output/source-diff.patch"
cases=(decoder.padding.ctx128.baseline decoder.padding.ctx191.baseline decoder.padding.ctx254.baseline)
benchmarks=(bench_ctx128_baseline bench_ctx191_baseline bench_ctx254_baseline)
if [[ -n ${QWEN3_DATA_DIR:-} ]]; then
  cases=(qwen3.realistic.ctx128.baseline qwen3.realistic.ctx191.baseline qwen3.realistic.ctx254.baseline)
  benchmarks=(qwen3.realistic.ctx128.baseline.benchmark qwen3.realistic.ctx191.baseline.benchmark qwen3.realistic.ctx254.baseline.benchmark)
fi
for i in "${!cases[@]}"; do
  "$LOOM_BENCHMARK" "$output/workload.$suffix" --benchmark="@${benchmarks[$i]}" --dry-run --output="$output/plan-$i.json"
  timeout --signal=TERM --kill-after=5s "$timeout_s" "$LOOM_TEST" "$output/workload.$suffix" --case="@${cases[$i]}" --device=amdgpu --target=amdgpu:gfx11-generic --sanitizer=access > "$output/correctness-$i.json"
  python3 "$script_dir/../check_report.py" "$output/correctness-$i.json" "${cases[$i]}"
done
if [[ $mode == benchmark ]]; then
  ring=(--input-ring-count=1)
  echo 'input-ring-count=1; cache-hot component replay, not model throughput' > "$output/reuse-policy.txt"
  if [[ -n ${QWEN3_RING_MIN_BYTES:-} ]]; then
    ring=(--input-ring-min-bytes="$QWEN3_RING_MIN_BYTES")
    echo "external-data replay; requested input-ring-min-bytes=$QWEN3_RING_MIN_BYTES; inspect effective ring/bytes; not model throughput" > "$output/reuse-policy.txt"
  fi
  for i in "${!cases[@]}"; do
    timeout --signal=TERM --kill-after=5s "$timeout_s" "$LOOM_BENCHMARK" "$output/workload.$suffix" --benchmark="@${benchmarks[$i]}" --sample=0 --device=amdgpu --target=amdgpu:gfx11-generic --scenario-correctness=true --measure=dispatch_complete --batch-size=1 "${ring[@]}" --repetitions=5 --output-format=jsonl --output="$output/benchmark-$i.jsonl"
  done
fi
