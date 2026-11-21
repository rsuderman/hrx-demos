# loomify-gguf

The thin CLI for the reusable [native converter library](../../lib/docs/gguf-export.md).
That guide covers configuration inspection, numerical module export, Serve packages,
C++ API, supported capabilities and validation.

```sh
bazel build //tools/loomify-gguf:loomify-gguf
bazel-bin/tools/loomify-gguf/loomify-gguf \
  --gguf=/path/to/model.gguf --configuration-output=/path/to/new-inspection
```

Generated output and model assets remain external. The converter is built as a native developer tool. Architecture/tensor reporting remains a separate
[model inspector](../loom-model-inspect/README.md).

## Independent compilation checks

`--gguf=MODEL --tokenizer=JSON --check-control` prepares and strictly compiles the
selected original text/control independently of architecture support, without
publishing a package. Numerical compilation remains the existing `--output` path.
Both accept `--check-result=NEW_JSON_FILE` for a version1 typed result: `compiled`,
`compilation_failed`, `input_unavailable`, `tooling_unavailable`, or `internal_error`.
The report includes a bounded diagnostic/truncation flag and selected template
name/hash where available. Exit0 plus `compiled` is required for a pass; missing
or contradictory reports are infrastructure errors, never inferred model failures.
Report and numerical output destinations must be new, task-owned paths.

`build_tools/model-check.py --selections=FILE --converter=ABSOLUTE_EXECUTABLE
--jsonl` consumes version1 exact selections and produces flushed stage/model
JSONL events. Model selections include explicit ordered shards, content SHA256s,
optional exact tokenizer and template selector. Missing inputs/timeouts are
Untested; the two compilation stages remain independent. Compilation passes do
not establish output equivalence, numerical accuracy, or full Serve support.
