# Checked stateful compute subjects

These authored subjects call the maintained GDN conv4/recurrent bodies and
persistent seven-tap or complete three-tap convolution. They add no recurrence,
scan, tap-count API, production route or provider arithmetic. The Python fixture
generator uses only the standard library.

| Product family | Checked computation and fixed recipe |
| --- | --- |
| `gdn16` | State128/key-head16/value-head16; recurrent counts1/3/5, source-to-writer then writer-to-writer continuation, publication suppressed, clean-state reset and two invocations with seed restoration; conv4 including all Q/K inverse norms/history; complete conv/clear/recurrent/norm-gate cuts |
| `gdn48`, `gdn64` | Separate existing48/64-value-head profiles; modulo16 key mapping, full state and history, three-token continuation and conv4; no new span admission |
| `shortconv` | Seven taps at width256/2048, three taps at width2048; physical capacity8, counts0/1/3/8, fresh dirty-history reset, append history and repeat2; three taps always include compute **and commit** |

Each family has `module_<family>_text` and `module_<family>_bc` Bazel targets in
this package. Providers are merged separately into SOURCE and true bytecode
products before joining the same authored checks. The corresponding
`<family>_{text,bc}_test` targets use the existing AMD hardware profile and are
included in the normal `//build_tools/...` test selection. Host anchor checks run
with the task venv's Python:

```sh
"$LOOMIFY_TEST_PYTHON" build_tools/performance/kernels/stateful/fixtures_test.py
```

Use the pinned HRX tools and isolated build/venv/state setup from
[the build guide](../../../README.md). Build before acquiring the established
shared GPU lock. For example, using a task-owned Bazel wrapper:

```sh
"$BAZEL" build --config=opt \
  //build_tools/performance/kernels/stateful:module_gdn16_text \
  //build_tools/performance/kernels/stateful:module_gdn16_bc
```

Resolve `MODULE` to the resulting external `module_gdn16_text.loom` or
`module_gdn16_bc.loombc`. Run the existing public tools while holding the GPU
lease, saving their reports outside the checkout:

```sh
"$LOOM_TEST" "$MODULE" --device=amdgpu --target=amdgpu:gfx11-generic \
  --sanitizer=access
"$LOOM_BENCHMARK" "$MODULE" \
  --benchmark=@bench_gdn16_complete_r1 --scenario-correctness=true \
  --device=amdgpu --target=amdgpu:gfx11-generic \
  --measure=dispatch_complete --batch-size=1 --input-ring-count=1 \
  --warmup-iterations=1 --iterations=5 --min-time-ms=0 --max-batches=5 \
  --stable-p90-to-p50-ppm=0 --output="$RESULT"
```

Inspect executed passing trials, zero failures/skips/planning issues, and checked
benchmark samples. Process success, a dry run or product generation alone does
not establish numerical execution. The same invocation works for separately
named prepared-recurrent, conv-only and shortconv benchmark records; list the
authored `check.benchmark` records in the module to choose one. No new runner is
required.

Every measured invocation restores immutable seed images with the checked copy
kernel before advancing state. The measured cut includes those copies; complete
GDN additionally includes convolution, Q/K inverse norms, physical raw clear,
recurrent state stores, full-capacity norm/gate and output stores. Projections,
FFN, allocation, fixture/oracle initialization and readback are outside that cut.
Convolution-only includes history restoration and publication. Prepared recurrence
assumes prepared Q/K/V and inverse norms; it includes state restoration and final
state publication. It is not a complete layer score.

All GDN controls use byte origin16 and token begin1, with first-state/history byte
origin256 and a disjoint guarded writer. Continuation uses another descriptor at
byte origin32 and then the existing writer as both source and destination.
State and histories are restored even at logical position zero: GDN does not
implicitly discard old state. Seven-/three-tap fresh descriptors do ignore old
history by their own existing contracts. Nonzero controls/history origins and
whole-owner guards remain observable.

The independent recurrence anchor uses head-dependent one-hot Q/K, nonzero
head/column/key-varying state and time-varying V. With decay=beta=1/2, the selected
key has a finite geometric-sum solution and other keys decay by `2**-n`.
Readout retains `1/sqrt(128)`. Every state cell, fork source, guard and inactive
output is checked, rather than inferring state from the readout. Conv4 expectations
use immutable chronological causal indexing, ordered pair sums and independent
SiLU/norm values. The complete witness uses last-tap convolution to retain the
closed-form recurrence and independently checks the norm/gate output. Shortconv
uses asymmetric signed dyadics whose sums are exact, preserving F32 FMA and all
history samples. Existing numerical budgets remain unchanged; immutable inputs,
source slots, history and guards have bitwise expectations where appropriate.

The checked copy kernel copies the entire explicitly sized state image, including
internal guard gaps, and is part of the subject source closure. Seed setup is
outside timing; each replay produces the same defined mutation from that seed.
The repeat2 scenarios verify restoration between transitions. No advancing-stream
throughput is reported as identical-start replay.

These are finite component correctness witnesses and cache-hot synthetic replay
subjects. They do not establish full checkpoint admission, numerical fidelity for
every input, an optimization gain or whole-model throughput. Production changes
would additionally require selected-model correctness/state and performance gates.
