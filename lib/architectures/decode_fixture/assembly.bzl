# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Test-only ordinary declarations; neither is in production ASSEMBLIES."""

load("//build_tools:model_assembly.bzl", "ordinary_assembly")

DECODE_ENTRY = ordinary_assembly(
    runtime_pool_keys = [],  # Test-only count kernel has no attention.
    family = "decode_fixture",
    resource_stem = "Qwen3",
    architecture_srcs = ["//lib/architectures/decode_fixture:model.loom"],
    implementation_srcs = [],
    publication = "eos",
    context_limit = 4096,
    unsupported = "test only",
    specialized_decode = True,
)
DEFAULT_ENTRY = ordinary_assembly(
    runtime_pool_keys = [],  # Test-only count kernel has no attention.
    family = "decode_fixture_default",
    resource_stem = "Llama",
    architecture_srcs = [],
    implementation_srcs = [],
    publication = "eos",
    context_limit = 4096,
    unsupported = "test only",
    specialized_decode = False,
)
