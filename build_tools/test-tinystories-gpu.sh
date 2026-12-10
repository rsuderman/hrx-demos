#!/usr/bin/env bash
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
set -euo pipefail

usage() {
  echo "Usage: $0 [--gguf PATH] [--tokenizer PATH] [--llama-server PATH]"
  echo "Uses TINYSTORIES_GGUF, TINYSTORIES_TOKENIZER and TINYSTORIES_LLAMA_SERVER as defaults."
}

gguf=${TINYSTORIES_GGUF:-}
tokenizer=${TINYSTORIES_TOKENIZER:-}
llama_server=${TINYSTORIES_LLAMA_SERVER:-}
while (($#)); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --gguf|--tokenizer|--llama-server)
      if (($# < 2)) || [[ $2 == --* ]]; then
        usage >&2
        exit 2
      fi
      case "$1" in
        --gguf) gguf=$2 ;;
        --tokenizer) tokenizer=$2 ;;
        --llama-server) llama_server=$2 ;;
      esac
      shift 2 ;;
    *) usage >&2; exit 2 ;;
  esac
done

workspace=${CODEX_PROJECT_WORKSPACES:-$HOME/codex/project-workspaces}/hrx-solutions
lease=$workspace/tools/gpu-lease-run-under.sh
llama_server=${llama_server:-$workspace/tools/llama-vulkan/current/bin/llama-server}
if [[ -z $gguf || ! -f $gguf ]]; then
  echo "Supply a local Stories15M GGUF with --gguf or TINYSTORIES_GGUF." >&2
  exit 2
fi
if [[ -z $tokenizer ]]; then
  tokenizer=$(dirname -- "$gguf")/tokenizer.json
fi
if [[ ! -f $tokenizer || ! -x $llama_server || ! -x $lease ]]; then
  echo "The local Stories15M tokenizer, llama.cpp server and GPU lease wrapper are required." >&2
  exit 2
fi

# Preserve the GGUF suffix when the input is a cache alias to a blob.
gguf=$(cd -- "$(dirname -- "$gguf")" && pwd -P)/$(basename -- "$gguf")
export TINYSTORIES_GGUF=$gguf
export TINYSTORIES_TOKENIZER=$(realpath -- "$tokenizer")
export TINYSTORIES_LLAMA_SERVER=$(realpath -- "$llama_server")
export LOOMIFY_GPU_LEASE_LOCK=$workspace/gates/qwen08-gpu.lock
export LOOMIFY_GPU_LEASE_EXCLUSIVE=1
export LOOMIFY_GPU_MEMORY_MAX=92G

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec "${BAZEL:-bazel}" test //tools/loomify-gguf/testing:tinystories_amd_gpu_hardware_test \
  --compilation_mode=opt --check_visibility=false --test_strategy=standalone \
  --run_under="$lease" --test_timeout=1860,2100,2700,5400 \
  --nocache_test_results --test_output=all \
  --test_env=TINYSTORIES_GGUF --test_env=TINYSTORIES_TOKENIZER \
  --test_env=TINYSTORIES_LLAMA_SERVER --test_env=XDG_RUNTIME_DIR \
  --test_env=DBUS_SESSION_BUS_ADDRESS --test_env=LOOMIFY_GPU_LEASE_LOCK \
  --test_env=LOOMIFY_GPU_LEASE_EXCLUSIVE --test_env=LOOMIFY_GPU_MEMORY_MAX \
  --test_env=LOOMIFY_GPU_LEASE_TRACE
