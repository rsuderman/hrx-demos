# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Paired representations of the same explicit provider/check boundary."""

load("@hrx_system//loom/build_tools/bazel:defs.bzl", "loom_execution_profile", "loom_test")
load("@hrx_system//loom/target/amdgpu:execution_profiles.bzl", _AMD_GPU_HARDWARE_PROFILE = "AMD_GPU_HARDWARE_PROFILE")
load("//build_tools:loom_merge.bzl", "loom_merge")

# Hardware correctness tests share the GPU capacity declared in .bazelrc.
AMD_GPU_HARDWARE_PROFILE = loom_execution_profile(
    name = _AMD_GPU_HARDWARE_PROFILE.name,
    target_family = _AMD_GPU_HARDWARE_PROFILE.target_family,
    target_class = _AMD_GPU_HARDWARE_PROFILE.target_class,
    executor = _AMD_GPU_HARDWARE_PROFILE.executor,
    runner_args = _AMD_GPU_HARDWARE_PROFILE.runner_args,
    runner = _AMD_GPU_HARDWARE_PROFILE.runner,
    build_requirements = _AMD_GPU_HARDWARE_PROFILE.build_requirements,
    run_requirements = _AMD_GPU_HARDWARE_PROFILE.run_requirements,
    resource_group = None,
    tags = _AMD_GPU_HARDWARE_PROFILE.tags + ["gpu", "amdgpu", "resources:gpu:1"],
)

def loom_checks(name, provider_name, checks, execution_profiles, parity = False, **kwargs):
    """Add checks sharing an existing text/BC provider pair."""
    tags = list(kwargs.pop("tags", []))
    for output_format in ["text", "bc"]:
        loom_test(
            name = name + "_" + output_format + "_test",
            srcs = checks + [":" + provider_name + "_" + output_format],
            benchmark_smoke = False,
            execution_profiles = execution_profiles,
            tags = tags + (["manual"] if output_format == "text" and not parity else []),
            **kwargs
        )

def loom_provider_checks(name, provider_name, provider_srcs, checks, execution_profiles, declarations = None, parity = False, **kwargs):
    """Merge providers separately from checks in both maintained representations."""
    for output_format in ["text", "bc"]:
        loom_merge(
            name = provider_name + "_" + output_format,
            testonly = True,
            srcs = provider_srcs,
            output_format = output_format,
            declarations = declarations,
        )
    loom_checks(name, provider_name, checks, execution_profiles, parity = parity, **kwargs)
