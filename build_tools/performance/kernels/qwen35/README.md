# Qwen3.5-0.8B multirow prefill gate/up

This pack isolates the **post-normalized F32 input → canonical Q8 activation
packing → two Q4_K projections → F32 SwiGLU** boundary. It invokes the production
`@llm.ffn.gate_up_prefill` template rather than a newly optimized implementation.
K=1024, N=3584, active/launch rows=128, capacity/scratch rows=512, canonical
projection policy=1, Q4 tag=12, M4 disabled. Input is already post-normalized;
residual/RMS, down projection and full-model control are outside this boundary.

The serving source is `lib/programs/qwen35/ffn.loom`'s
`@qwen38_ffn_gate_up_prefill`, implemented by
`lib/kernels/qwen/ffn/children.loom`. On this multirow path,
`lib/programs/ffn/gate_up.loom` retains separate projections and SwiGLU. The shared
packed bank is589824bytes; gate and up scratch are7340032bytes each. They remain
inside the subject. No donor row-scaled F16 policy is substituted for canonical
Q8. This is a component cut; it does not include parameter lookup or claim a
full model replay.

Provenance for selecting the cut: external project evidence
`agents/model-performance-comparison/deep-gap-costs.md` and
`deep-kernel-mechanisms.md`, fresh corrected Qwen35 paired profiles. Those report
prefill14.261→108.041ms with FFN residual/RMS/prep/gateup adding35.209ms; the
present narrower cut excludes residual/RMS and is **not that entire measured
cut**. Event sums are not HTTP decomposition. No new measurement is claimed here.
Source base47a43be, HRX pin c1ffae0699506191a3a997d3f1ffe965c03dfdf7;
`loom-skills` guidance9df25ce. Integration may update the source base only while
retaining exact fixture/provider identities in execution evidence.

The synthetic witness has128 distinct rows, signed nonuniform32-element input
groups and nonuniform gate/up channel scales. Independent logical anchors
compute the mathematical dot and SwiGLU; they do not run the candidate or read
candidate packed data. The selected canonical Q8 scales/codes are exactly
representable. The oracle checks every active output at atol/rtol1e-4, bitwise
redzones/inactive output rows, immutable inputs/weights/count. CPU checks also
independently reconstruct the logical Q8 dot. Structured repeating weights are
still synthetic and may exploit data-dependent hardware behavior. They are a
correctness witness, not realistic model data or a performance qualification.

Build targets (same source's existing sole SDK wrapper, no new output base):

```sh
"$BAZEL" build --config=opt //build_tools/performance/kernels/qwen35:prefill_text
"$BAZEL" build --config=opt //build_tools/performance/kernels/qwen35:provider_text
```

The checked case is `@qwen35_prefill_r128_c512_k1024_n3584`; its benchmark is
`@bench_qwen35_prefill_r128_c512_k1024_n3584`. The default entry point is:

```sh
bash build_tools/performance/kernels/qwen35/run.sh "$RUN_DIR" smoke
```

Set `BAZEL`, `LOOM_TEST`, `LOOM_BENCHMARK` to the already authorized matching
executor tools. `RUN_DIR` must be new and outside the checkout. The script records
source/diff/merged workload/tool hashes and exact shell commands, performs dry-run
selection, then runs access-sanitized correctness. Inspect the tool report:
every selected trial must actually pass, without skips or planning issues.
The script itself does not acquire GPU exclusion; the existing sole executor
must hold its established resource lease across the invocation. Do not run it
alongside serving or timed work. No SDK or GPU execution was performed while
authoring this pack.

`benchmark` additionally performs five ordinary dispatch-complete samples with
scenario correctness enabled, batch-size1 and input-ring-count1 by default.
Scenario setup/oracle/comparison/readback are outside timing; subject packing,
projections, activation and accesses to required scratch belong inside it;
one-time device/scratch allocation and materialization are outside replay timing. There is no mutable
input state or reset kernel. Each call rewrites active outputs; canaries and
inactive rows remain defined. These defaults are explicitly **cache-hot component
replay**. The pair of Q4 weights is about4.13MB, below Strix Halo's32MB MALL;
repeated synthetic/cache-hot timing must never become a model-throughput claim.

For independently captured realistic inputs, set `QWEN35_DATA_DIR`. It must
contain contiguous NPYv1/2 files with these flattened shapes/dtypes:

| File | Shape | Dtype | Meaning |
|---|---|---|---|
|input.npy|524288|little-endian F32|512-row post-normalized bank; first128 active|
|gate.npy|2064384|I8|physical Q4_K gate weights|
|up.npy|2064384|I8|physical Q4_K up weights|
|expected.npy|458752|little-endian F32|independent canonical-policy golden for128x3584|

Also supply `provenance.json` with nonempty `source`, `oracle`,
`numeric_policy: "canonical-q8_1_x4-q4k-f32-swiglu"`, and `files` mapping each of
the four filenames to its SHA256. Record checkpoint/layer/capture and oracle
implementation revisions in those descriptions. The generator rejects wrong
shape/dtype, object/pickled arrays, nonfinite floats, constant activation data,
truncation/trailing payload, policy mismatch and hash mismatch. It verifies the
contract and hashes, not the truth of the supplied oracle's provenance. No
weights, captures, golden arrays or absolute machine paths belong in Git.
External mode also requires `LOOM_LINK`; it merges the same production providers
with the file-backed checked scenario. The independent VM golden-copy oracle
checks active results and preserves/bitwise-checks inactive output and input state.

To request streaming-style replay, set `QWEN35_RING_MIN_BYTES` to at least67108864
with realistic data and `benchmark`. Inspect effective input-ring byte/count
fields in the actual result; a requested minimum is not evidence of cache misses
or full-model residency. Keep reuse and prepare/reset boundaries identical for
any later candidate comparison. No speedup, physical correctness pass or model
performance claim follows from unexecuted workloads or CPU checks.

CPU-only author checks:

```sh
python3 build_tools/performance/kernels/qwen35/fixture_test.py
bash -n build_tools/performance/kernels/qwen35/run.sh
```

Exact-source native checked smoke and full repository formatter fix/check remain
with the existing sole SDK executor (resource blocker proj-0w5 if still held).
No new SDK/build namespace, optimization source changes or main landing.
