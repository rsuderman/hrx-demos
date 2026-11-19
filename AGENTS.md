# Loomify agent guide

This project converts supported GGUF checkpoints into inspectable Loom modules,
bytecode, and packages. Keep GGUF admission/assembly, numerical kernels, generated
text controls, native APIs/CLIs, and their validation here. HRX supplies the pinned
compiler/runtime and Loom Serve. Keep model weights and generated outputs external.

Before changing a model or numerical program, read
[component coverage](lib/docs/coverage.md) and the implementation-adjacent tests.
Before benchmark or performance work, read
[the benchmarking workflow](lib/docs/benchmarking.md). For build/tool setup and
validation entrypoints, read [build_tools/README.md](build_tools/README.md).

Preserve the HRX pin in `MODULE.bazel` unless a pin update is explicitly in scope;
a development override needs separately identified evidence. Keep concurrent tasks
in separate worktrees and mutable Bazel output bases, reusing configured shared
repository/action caches. Hold the established GPU lock for hardware checks.

Before handoff or commit, run `bash build_tools/format.sh --fix`, then require
`bash build_tools/format.sh --check` and affected tests to pass. Record exact source,
commands, results, and remaining qualification limits outside the checkout.
Native/compiler checks and actual generated SOURCE/BC-to-Serve checks serve
different acceptance purposes; retain both when affected. The historical
`hrx_solutions` Bazel module name does not imply a Python distribution.

The designated integrator owns changes to `loomify-main`. A source cleanup does
not authorize pin changes, publishing, pushing, or integration of unrelated work.
