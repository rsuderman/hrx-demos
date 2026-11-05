# Retained Loom pipeline inputs

These authored sources are the explicit dependency closure for native generation,
projection-topology, and LoomCXX consumer contract tests. `BUILD.bazel` records the
retained cohorts and exports. The shared fixed-epoch ABI is also used by maintained
model assemblies in `lib/architectures`.

Loomify's public model converter assembles generated packages through `lib/loomify`;
these inputs are not a packaged model catalog. See the
[export guide](../lib/docs/gguf-export.md) for generation and runtime validation.
