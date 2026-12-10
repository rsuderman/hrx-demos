#!/usr/bin/env bash
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
# Run only through the existing sole SDK/GPU owner and resource policy.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 OUTPUT_DIR [smoke|benchmark]" >&2
  exit 2
fi
mode=${2:-smoke}
[[ $mode == smoke || $mode == benchmark ]] || { echo 'mode must be smoke or benchmark' >&2; exit 2; }
: "${BAZEL:?Set the existing sole SDK Bazel wrapper; do not create a namespace}"
: "${LOOM_TEST:?Set the matching c1ff loom-test executable}"
: "${LOOM_BENCHMARK:?Set the matching c1ff loom-benchmark executable}"
if [[ -n ${QWEN35_RING_MIN_BYTES:-} ]]; then
  [[ $mode == benchmark && -n ${QWEN35_DATA_DIR:-} ]] || { echo 'streaming mode requires benchmark and realistic data+oracle' >&2; exit 2; }
  [[ $QWEN35_RING_MIN_BYTES =~ ^[0-9]+$ ]] && ((QWEN35_RING_MIN_BYTES >= 67108864)) || { echo 'ring minimum must be >=64MiB' >&2; exit 2; }
fi
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../../../.." && pwd)
output=$(realpath -m -- "$1")
case "$output/" in "$repo_root/"*) echo 'OUTPUT_DIR must be outside the checkout' >&2; exit 2 ;; esac
[[ ! -e $output ]] || { echo 'OUTPUT_DIR must be new; preserve prior evidence' >&2; exit 2; }
mkdir -p -- "$output"
exec > >(tee "$output/commands.log") 2>&1
set -x
cd "$repo_root"
label=//build_tools/performance/kernels/qwen35
subject=qwen35_prefill_r128_c512_k1024_n3584
"$LOOM_TEST" --help > "$output/loom-test-help.txt"
"$LOOM_BENCHMARK" --help > "$output/loom-benchmark-help.txt"
# Existing output root/configuration is selected by BAZEL. No --output_base.
if [[ -n ${QWEN35_DATA_DIR:-} ]]; then
  : "${LOOM_LINK:?External mode needs the matching public loom-link executable}"
  "$BAZEL" build --config=opt "$label:provider_text"
  bazel_bin=$("$BAZEL" info --config=opt bazel-bin)
  python3 "$script_dir/fixture.py" "$output/external_checks.loom" --data-dir "$QWEN35_DATA_DIR"
  "$LOOM_LINK" "$bazel_bin/build_tools/performance/kernels/qwen35/provider_text.loom" "$output/external_checks.loom" --mode=merge --to=text --output="$output/workload.loom"
  cp -- "$QWEN35_DATA_DIR/provenance.json" "$output/input-provenance.json"
  echo 'real-input replay; correctness against independently supplied canonical goldens' > "$output/data-policy.txt"
else
  "$BAZEL" build --config=opt "$label:prefill_text"
  bazel_bin=$("$BAZEL" info --config=opt bazel-bin)
  cp -- "$bazel_bin/build_tools/performance/kernels/qwen35/prefill_text.loom" "$output/workload.loom"
  echo 'synthetic nonuniform correctness witness; cache-hot component timing only, no model performance claim' > "$output/data-policy.txt"
fi
sha256sum "$script_dir/../check_report.py" MODULE.bazel "$script_dir/fixture.py" "$script_dir/BUILD.bazel" "$script_dir/run.sh" "$output/workload.loom" > "$output/source-sha256.txt"
sha256sum "$(command -v -- "$LOOM_TEST")" "$(command -v -- "$LOOM_BENCHMARK")" > "$output/tool-sha256.txt"
if [[ -n ${QWEN35_DATA_DIR:-} ]]; then
  sha256sum "$(command -v -- "$LOOM_LINK")" >> "$output/tool-sha256.txt"
fi
git rev-parse HEAD > "$output/source-commit.txt"
git diff --binary HEAD > "$output/source-diff.patch"
"$LOOM_BENCHMARK" "$output/workload.loom" --benchmark="@bench_$subject" --dry-run --output="$output/plan.json"
"$LOOM_TEST" "$output/workload.loom" --case="@$subject" --device=amdgpu --target=amdgpu:gfx11-generic --sanitizer=access > "$output/correctness.json"
python3 "$script_dir/../check_report.py" "$output/correctness.json" "$subject"
if [[ $mode == benchmark ]]; then
  ring=(--input-ring-count=1)
  echo 'input-ring-count=1; cache-hot component replay, not model throughput' > "$output/reuse-policy.txt"
  if [[ -n ${QWEN35_RING_MIN_BYTES:-} ]]; then
    ring=(--input-ring-min-bytes="$QWEN35_RING_MIN_BYTES")
    echo "real-input replay; requested input-ring-min-bytes=$QWEN35_RING_MIN_BYTES; inspect effective ring/bytes, not model throughput" > "$output/reuse-policy.txt"
  fi
  "$LOOM_BENCHMARK" "$output/workload.loom" --benchmark="@bench_$subject" --sample=0 --device=amdgpu --target=amdgpu:gfx11-generic --scenario-correctness=true --measure=dispatch_complete --batch-size=1 "${ring[@]}" --repetitions=5 --output-format=jsonl --output="$output/benchmark.jsonl"
fi
