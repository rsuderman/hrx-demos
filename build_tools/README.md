# Loomify build and validation tools

Build the native converter and model inspector with the isolated Bazel invocation
documented below and target `//:native`.
`MODULE.bazel` selects the HRX compiler/runtime revision; an explicit absolute
`--override_module=hrx=/path/to/hrx-system` is a development override, not a new
published-pin qualification. Keep model inputs, mutable build state, generated
packages, and validation evidence outside the checkout.

## Formatting

Before handoff or commit, install the pinned developer tools in a new external
directory, add their executables to `PATH`, then run:

```bash
bash build_tools/format.sh --fix
bash build_tools/format.sh --check
```

With no option the command checks only. Both modes require the versions in
`build_tools/format-tools.env` for Black, clang-format, and Buildifier; these
three tools must already be installed. Formatting is also
checked by the lightweight GitHub workflow and the staged commit hook.
Loom formatting uses `loom-format` from the HRX revision pinned in
`MODULE.bazel`. A verified standalone copy can be reused across checkouts and
raw staged snapshots. Every selected file is still checked; the cache stores a
formatter executable, not formatting results. A C/C++ toolchain is required for
population, but no GPU or model assets are needed.

The ordinary uncached path retains `BAZEL` (including operational wrappers) and
`HRX_FORMAT_BAZEL_ROOT` (absolute external Bazel state). Set
`HRX_FORMATTER_CACHE=off` to explicitly retain custom wrapper build semantics.
Default canonical cache hits bypass the wrapper. Cache entries live under
`HRX_FORMATTER_CACHE_ROOT`, an absolute external directory defaulting to the
project workspace's `tools/loom-format`.

To populate canonical entries, provision the published Linux x86-64 Bazel 9.3.2
binary separately and set `HRX_FORMATTER_BAZEL` to its absolute path. Its SHA256
must be `2e14c55c298752d71e8a0bbd762665ffce5966c9ad00ec5d1a8b82a58e7bfa06`;
Bazelisk and arbitrary wrappers are not population launchers. Acquire it from
`https://releases.bazel.build/9.3.2/release/bazel-9.3.2-linux-x86_64`, verify the
published checksum, and make it executable. Format calls never download it.
Population uses `/usr/bin/clang` and `/usr/bin/clang++`, ignores all Bazel rc files,
sets explicit strict/pinned dependency and task/VM/static-tool options, and uses
a temporary owned Bazel output. It shuts down that output and removes it after
copying and checking the standalone executable. A configured invalid launcher
or failed canonical build is an error. Without canonical setup, unsupported
hosts/pins or local module overrides use the existing uncached path, with no
cache publication.

Entries identify the snapshot's MODULE/lock/version bytes, published HRX pin,
host ABI, compiler/Bazel bytes and maintained recipe. The executable hash is
checked on every use. Partial, corrupt or symlinked entries never execute;
concurrent writers publish atomically. The resolver is the cache owner and
keeps the current entry plus the newest entry for another pin, skipping entries
held by active format calls. Deleting the cache when no formatter is running is
safe. Task cleanup removes population scratch, not these documented reusable
tool entries. No private SDK, shared compiler library or runfiles are retained.
The pre-commit hook selects the staged pin even when the working tree has a
different unstaged pin. Install Bazelisk as `bazel` for the uncached fallback.
Setup on Linux x86-64:

```bash
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
source build_tools/format-tools.env
format_tools="${CODEX_PROJECT_WORKSPACES:-$HOME/codex/project-workspaces}/hrx-solutions/tools/formatting"
python3 -m venv "$format_tools"
"$format_tools/bin/python" -m pip install "black==$BLACK_VERSION" "clang-format==$CLANG_FORMAT_VERSION"
curl --fail --location --silent --show-error \
  "https://github.com/bazel-contrib/buildtools/releases/download/v$BUILDIFIER_VERSION/buildifier-linux-amd64" \
  --output "$format_tools/bin/buildifier"
echo "$BUILDIFIER_LINUX_AMD64_SHA256  $format_tools/bin/buildifier" | sha256sum --check --status
chmod +x "$format_tools/bin/buildifier"
curl --fail --location --silent --show-error \
  "https://github.com/bazelbuild/bazelisk/releases/download/v1.29.0/bazelisk-linux-amd64" \
  --output "$format_tools/bin/bazel"
chmod +x "$format_tools/bin/bazel"
export PATH="$format_tools/bin:$PATH"
```

Python 3.10 or newer runs the tools; Black preserves the project's Python 3.9
target. Clang-format uses the LLVM-based root configuration with include sorting
disabled. Buildifier formatting does not enable lint fixes. Its `listsort` and
`label` rewrites are disabled with separate repeated flags so custom Loom merge
rules retain source order and literal label spellings. The command formats
tracked Bazel/Starlark, C/C++ (including `.cxx`), Python, `.loom`, and
`.loom-test` files. Loom uses `--in-place` for fixes and `--check` for
verification. It skips symlinks, deleted/untracked files, build/vendor trees,
and unsupported types such as Jinja, JSON, and TypeScript. Tracked candidates
resolving outside the checkout are rejected before modification.

Install the tracked commit hook once per clone (shared by its worktrees):

```bash
git config --local core.hooksPath .githooks
```

The hook requires Bash, Git, `flock`, and `sha256sum` on Linux.
It checks a disposable snapshot of the **staged contents**, including
partially staged files, through the same `format.sh --check` command. It never
rewrites files or stages fixes. On failure, run `format.sh --fix`, review the
changes, and stage the fixes you intend to commit. The runner automatically
uses the documented external `tools/formatting/bin` installation, including from editor Git hooks.
`HRX_FORMAT_TOOLS` can select another installation directory; otherwise the
pinned tools must be on `PATH`. Hook snapshots are serialized per checkout and removed on exit. Their locks live under the external project
workspace's `tools/formatting-hooks`; `HRX_FORMAT_HOOK_ROOT` can select another
external directory. Git does not enable tracked hooks automatically on clones;
CI remains the shared enforcement point. If you already use a custom hooks
path, arrange for its pre-commit hook to call `bash build_tools/pre-commit.sh`
instead of replacing it.

Staged changes to `lib/**/*.loom` also run the Loom duplicate check. The
check compares exact IR clone groups of at least 40 operations in HEAD and the
staged snapshot, across regular files outside `testing` directories. It rejects
growth in callable copies when the analyzer reports an applicable extraction
with operation savings. Existing clone counts and moves with identical clone
groups pass. Findings show all source ranges in the growing group. The analyzer
reports maximal matches, so edits can expose a previously hidden subgroup.

The hook uses the standalone `loom-analyze` from
[HRX PR #3566](https://github.com/ROCm/hrx-system/pull/3566), revision
`00870174c2ac4ac3badc9b5b5963cc9e4f407edd`. Install it at
`${CODEX_PROJECT_WORKSPACES:-$HOME/codex/project-workspaces}/hrx-solutions/tools/loom-analysis/bin/loom-analyze`,
or set `HRX_LOOM_ANALYZE` to its absolute path. To build it in a separate HRX
checkout at that revision, run Bazel 9.3.2 with
`bazel build --nocheck_visibility //loom/src/loom/tools/loom-analyze` and copy
the resulting `loom-analyze` from `bazel-bin/loom/src/loom/tools/loom-analyze/`.
The visibility flag is needed for a private dependency in the PR. Analyzer
errors stop affected commits with a separate diagnostic. Commits without staged
production Loom changes skip this check.

Keep the initial bulk formatting separate from functional or tooling commits.
After that formatting commit exists, record its final full hash in
`.git-blame-ignore-revs` in a following bookkeeping commit. To use the tracked
list locally, run `git config blame.ignoreRevsFile .git-blame-ignore-revs`, or use
`git blame --ignore-revs-file .git-blame-ignore-revs PATH`. Clones do not inherit
the local Git setting. Preserve the formatting commit at integration, or update
the tracked hash if history changes.


## Validation

### Isolated validation environment

The maintained suite command is `bash build_tools/test-loomify.sh`. Select a
clean task-owned venv and absolute Serve state directory before running it:

```sh
python3 -m venv /absolute/task/venv
export LOOMIFY_TEST_PYTHON=/absolute/task/venv/bin/python
export LOOM_SERVE_DIR=/absolute/task/state
export LOOMIFY_BUILD_PATH=/absolute/toolchain/bin:/usr/bin:/bin
export BAZEL=/absolute/task/bazel-wrapper
bash build_tools/test-loomify.sh
```

An activated `VIRTUAL_ENV` supplies the Python default when
`LOOMIFY_TEST_PYTHON` is unset. Missing selection, a system interpreter, or missing
absolute state fails before Bazel. Install any required packages into that venv
before starting validation; do not mutate it during a command. The stable build
PATH defaults to the absolute `CC` directory, when set, plus standard system
locations. Normal HOME, credentials, asset inputs and caller options are retained.

`validation_env.py` keeps native compiler actions independent of task venv/state
paths and selects the private Python explicitly for every Python fixture genrule.
Direct builds, queries and focused tests with fixture dependencies need the same
binding; use the helper rather than raw Bazel:

```sh
"$LOOMIFY_TEST_PYTHON" -E -s -S -B build_tools/validation_env.py \
  -- "$BAZEL" build //:native
```

The configured `BAZEL` wrapper owns output/cache/startup options and must preserve
the helper's environment and arguments. It must not overwrite prepared PATH or
Serve/test settings or wrap the helper recursively. An operational wrapper that
also prepares direct invocations must use its resource-only path when
`LOOMIFY_VALIDATION_ENV_ACTIVE=1`; the normal suite always prepares exactly once.
Use private mutable outputs and the documented supported shared caches.

The helper accepts ordinary `build`, `test`, `aquery`, `cquery`, and `info`
commands, including caller-owned startup options. It preserves the command's
exit status unless the selected Python runtime changes during execution. An
optional `--manifest` writes runtime identity and fingerprint timing to an
explicit external path. The Python API is `prepare_validation_environment()`;
call `verify()` after the associated command when using that API directly.

Fixture startup is explicit: `-E -s -S -B`, standard-library paths plus verified
task-venv package paths, and no automatic startup hooks. System startup hooks
may exist but do not execute in fixture mode. Task custom startup hooks,
executable `.pth` files and escaping package paths are rejected; path-only `.pth`
entries inside the selected runtime are supported. Ordinary source-file
arguments, sibling imports, encoding and exit status are retained. This is a
local same-host tool policy, not a general replacement for Python's CLI.

The runtime fingerprint enters the fixture command and test environment; private
Serve paths and venv `PATH` do not enter C/C++ action environments. This keeps
real Python changes sensitive to caching while avoiding unrelated compiler
invalidation. Output bases, caches, services and GPU locks remain caller-owned.
Run the new helper checks with the existing tooling discovery command below.

Run Python harness and tooling tests without installing a project package:

```sh
python3 -m venv /absolute/external/loomify-test-venv
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
/absolute/external/loomify-test-venv/bin/python -m unittest discover -s build_tools -p '*_test.py'
/absolute/external/loomify-test-venv/bin/python -m unittest discover -s build_tools/performance -p '*_test.py'
```

`test-loomify.sh` selects the native/compiler/GPU test targets in
`loomify-tests.txt`.

Bazel schedules at most four Loomify AMD GPU hardware tests at once by default.
Use `--local_resources=gpu=N` to override the capacity for the current host.
The suite uses half the logical CPUs for local test jobs, which matches the
physical core count on a two-thread-per-core host. Hardware correctness gates
still share the host GPU lock across separate Bazel invocations.

The separate `loomcxx-pipeline` suite and its importer flag are
documented in [its guide](../loomcxx-pipeline/README.md). CPU tests do not replace
actual runtime or hardware acceptance.

`loomify-validation.py native` runs a bounded set of CPU admission/materialization
tests. Its `hardware` subcommand accepts an explicit target file and acquires the
supplied GPU lock. Both require an isolated task venv, an absolute task-owned
`LOOM_SERVE_DIR`, and a caller-owned Bazel wrapper; `--help` lists fixture and result
arguments. Keep repository/action caches shared through supported Bazel flags,
while assigning each concurrent task a private output base.

`loomify-smoke.py` accepts a built converter, an upstream `loom-serve`, and existing
GGUF/tokenizer files. It exports SOURCE and bytecode packages, checks generation
and usage accounting, and retires its owned processes. `--recipe` can select files
already present in a Hugging Face snapshot cache. Resolution honors `HF_HUB_CACHE`,
`HUGGINGFACE_HUB_CACHE`, `HF_HOME`, then `XDG_CACHE_HOME`/the user cache default;
no asset download or model management is performed.

Use `--check-lifecycle` to require dependent decode, a second conversation turn,
and identical fresh-request replay after that turn. `--minimum-prompt-tokens=N`
requires the measured input count to reach N; use it for an actual context-boundary
crossing rather than estimating tokens from prompt length. The report compares
HTTP message/accounting results between SOURCE and bytecode. Raw generated IDs
need a separate native check because the pinned HTTP response does not expose them.

The actual-model epoch runner `lib/loomify/testing/run_epoch_validation.py` accepts
`--phi-late-history` for bounded full-model Phi cache-history sensitivity,
greedy-dependent append/chunk equality, reset and invalid-packet ownership checks.
`--phi-preflight` restricts that mode to the first late query in each form;
`--execution-timeout` bounds each device invocation. Large Phi states use mapped
files and bounded host copies. These are synthetic K/V histories, independent of
real-text prefill and the separate first-layer arithmetic oracle. Run its host
storage tests with `python3 -m unittest discover -s lib/loomify/testing -p
'run_epoch_validation_test.py'`, then use emitted actual-model roots for hardware
qualification under the shared GPU lock.

Smoke defaults to fixed backing. Select `--pool-backing=elastic` and explicit
`--memory-bytes`, `--weight-slab-bytes`, and `--state-slab-bytes` to validate an
elastic deployment; the report records that policy. The pinned server derives
cache addressability from the shared memory budget, so match the generated
package profile and account for weights, workspace and active state before
running hardware checks.

The manual `//lib/architectures/lfm2:retained_state_test` consumes an existing
LFM2-1.2B T128/C512 generated package through `LFM2_RETAINED_MODEL`. Build this
target alone with `--check_visibility=false`: it inspects pinned private native
model/test APIs to compare actual history across fixed/elastic backing, append,
trim and reset. Run the executable under the established external GPU lock and
repeat for SOURCE and bytecode packages. It requires its package input and does
not download weights. Ordinary product builds and the maintained test gate use
normal visibility checking; this manual target is excluded from wildcard runs.

For numerical/performance work, read the
[benchmarking workflow](../lib/docs/benchmarking.md) and use the
[kernel benchmark packs](performance/kernels/README.md). Preserve independent
oracles, fixture identities, and actual tool/runtime evidence.

## Explicit local model evaluation

`loomify-functional.py --request REQUEST.json --report RESULT.json` exports one
cached checkpoint, starts its matching native Serve, and runs selected probes.
It never downloads assets. Use a private external scratch directory and the
established project GPU lock. The request contains trusted local tool paths:

```json
{
  "converter": "/absolute/loomify-gguf",
  "serve": "/absolute/matching/loom-serve",
  "scratch": "/absolute/private/scratch",
  "gpu_lock": "/absolute/project/gates/qwen08-gpu.lock",
  "selection": {
    "weights": [{"path": "/absolute/model.gguf"}],
    "tokenizer": {"path": "/absolute/tokenizer.json"}
  },
  "options": {"form": "bc", "context_capacity": 512, "prefill_capacity": 8},
  "stages": ["short_answer", "dependent_decode", "long_context", "conversation"],
  "profile": "default"
}
```

Any stage can run alone. The compact profile reduces the long-context workload;
extended increases the decode workload. Reports retain actual replies, usage,
diagnostics, package hashes and lifecycle facts, and distinguish failure from an
unavailable workload. Short-answer unknown/different text is `needs_review`, not
an automatic semantic failure; the dashboard records an attempt-specific user
decision after releasing all hardware resources. A passing compilation check
does not imply passing functional checks.

`loomify-benchmark.py` accepts the same request shape, with `llama_server` pointing
to a verified Vulkan-enabled llama.cpp server. Omit `stages`; set context1024 and
prefill256. The first spike runs one stream, greedy sampling, independent
short-answer preflight, one excluded warmup and three measured requests per
engine. Engines run serially under the same GPU lock, with caches disabled.
Per-engine phase rates have explicitly different timing boundaries; end-to-end
request latency and observed token counts are recorded too. Missing/mixed/dropped
phase telemetry is unavailable, never zero or an estimated split. No speedup
ratio is claimed without matching token identities and timing boundaries.
