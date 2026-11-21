# Loomify build tools

Shared native build rules and validation helpers live here. Build the converter
with `bazel build //:loomify-gguf` using the HRX revision in `MODULE.bazel`.
Keep concurrent output bases separate and reuse configured shared caches.
