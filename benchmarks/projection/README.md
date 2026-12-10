<!-- Copyright 2026 AMD ROCm™ Software
     SPDX-License-Identifier: MIT -->

# Complete projection

[`cases.json`](../../lib/programs/projection/testing/regions/cases.json) holds workload and checkpoint provenance. The initial case is a Q6_K
FFN down projection with 128 rows, input width 8192 and output width 3072. Both
subjects start with the same post-SwiGLU F32 values and end with F32 projection
results; SwiGLU and the subsequent residual add are outside both cuts.

The current subject invokes live `llm.ffn.down_rows(profile0, phase0)`, the same
shared down-projection dispatch used by the owning FFN caller. For this measured
prefill tuple it selects existing scaled-F16 preparation and the existing shared
m128 matrix provider. Explicit Q8 projection APIs retain their original policy. The reference invokes the
original live-row F16 preparation plus the extracted m128 GEMM. `reference.json`
records the one frozen source-call/schedule identity, original source/license and
unchanged bodies. The donor's existing live-info is immutable cut input; producing
it is outside timing, just as producing the current operation's count packet is.
All activation-dependent packing, scaling, conversion and projection remain timed.

Inputs are synthetic, deterministic and nonuniform; no checkpoint weights are
included. Logical signed Q6 codes/scales independently define packed bytes and
F64 mathematical expectations. Every output uses the existing `1e-5` absolute and
relative bounds; inputs, packed weights, count/info and allocation guards retain
bitwise checks. There are 32 distinct channel patterns repeated across the full
output extent. Exact-grid activations and weights are representable in both
preparation policies. This checks traversal and agreement on those inputs, not
arbitrary-input equivalence of Q8 and scaled F16 or model fidelity.

Use a private Bazel output base, standalone venv and the project validation helper
as described in [build tools](../../build_tools/README.md). Build the runnable
merged modules and both authored hardware checks:

```sh
bazel build //benchmarks/projection:complete_text //benchmarks/projection:complete_bc
bazel test //benchmarks/projection:complete_text_test //benchmarks/projection:complete_bc_test
```

Run hardware commands under the project's canonical GPU lease. With the selected
Bazel output path in `fixture`, invoke the pinned native executable, for example:

```sh
loom-benchmark "$fixture" \
  --benchmark=@bench_q6_down_r128_k8192_n3072_current \
  --device='amdgpu://0?completion_spin_ns=1000000' --target=amdgpu:gfx1151 \
  --scenario-correctness=true --batch-size=16 --input-ring-count=1 \
  --warmup-iterations=1 --iterations=2 --min-time-ms=100 \
  --warmup-time-ms=0 --max-batches=1024 --stable-p90-to-p50-ppm=0 \
  --output="$result"
```

Use the `_reference` benchmark for the other arm. The existing native adapter
owns interleaved independent-process AA and AB campaigns and their complete GPU
lease; do not wrap it in another lease. Freeze source/module/tool identities and
settings before scoring. Ring 1 measures cache-hot operation reuse, not full-model
weight traffic. Native dispatch-complete timing includes host submission through
completion, normalized per operation; fixture setup, oracle and readback are
outside timing. Collect resource/launch profiles separately and preserve noisy or
negative results without retrying for a favorable classification.

The same case data drives correctness-only composed FFN witnesses through
`//lib/programs/ffn/testing:independent_projection_pilot_{text,bc}_test`.
Their independent oracle models the intended existing F16 matrix down arithmetic
(row scaling, half activations and half-FMA weight dequantization) after the
unchanged compatible gate/up computation, using the existing `1e-4` residual
tolerance and exact inactive/input/guard checks. Existing smaller classic FFN
and explicit Q8 operation oracles remain unchanged. F16 input preparation is an
explicit prefill precision choice, not a claim of equivalence to Q8 rounding.

`//benchmarks/projection:regression` groups the bytecode case, the composed FFN
witnesses, the classic FFN checks and the scaled-Q6 matrix controls. The SOURCE
checks remain available by explicit label.
Use this affected hot-region suite for shared changes; full-model throughput is
not part of this routine isolated gate.

## Local multi-tile comparisons

`local_tiles_<llama_q6_down|qwen3_gate_up>_r<128|256>` retains complete
preparation plus projection or gate/up+SwiGLU. The Llama region uses the retained
Llama-3.2-3B-Instruct Q6_K down shape K8192/N3072 and the original independent
32-pattern signed wire/input recipe. Qwen3-0.6B supplies K1024/N3072 gate/up
geometry with authored independent Q4_K/Q4_K weights, distinct rotated up rows
and ordinary staged-F16 SwiGLU (public arithmetic1; internal MMA accumulation0). This is component/configuration evidence, not
checkpoint-weight or full-model throughput.

The public operation is `baseline` (also exposed through an identical
`baseline_control` benchmark alias). Llama R128 calls the retained architecture
`down_rows` route; R256 calls the public `matrix` provider, since architecture
`down_rows` retains its legacy policy at that capacity. Platform tile evidence
does not adopt that architecture caller. The explicit `m128` alternative uses the
existing regular128x128/depth1/factor4 or paired128x64/depth1/factor4 tile;
`m256`, present only at P256, uses regular256x128/depth2/factor1 or
paired256x64/depth1/factor4. These are local schedules, not donor next-K64 global
prefetch ports. The R128 Q6 baseline already retains its adopted128x128 schedule;
its purpose is preservation/control. All alternatives include their required
preparation, input/weight/guard checks and independent logical products.

Use the maintained native interleaved comparison and A/A controls. Stream with
at least64MiB of actually touched inputs: four Llama weight sets contain
82,575,360bytes, and24Qwen paired weight sets contain84,934,656bytes. Inspect
effective binding/command rings, rather than inferring cache state from requested
flags. Compare ring1 diagnostics at the same per-profile batch size. Only measured
useful tiles may enter production selection; no count129-to192 padding change,
residual/gathered expansion, nonordinary arithmetic or universal gain is implied.

The qualified local selection is deliberately bounded to ordinary paired
Q4_K/Q4_K C=P128/K1024/N3072, which selects128x64. Its full-active and A65
bucket-edge streaming/hot controls qualify this rule. Regular C256 retains64x64:
its full-active M128 gain did not qualify static adoption after the A129
bucket-edge control showed a hot loss and inconclusive streaming result.
Other geometries retain their existing routes, including paired C256 and every
M256 candidate. Selection belongs to the
platform provider; the architecture `down_rows` rule is unchanged. Static C=P
does not mean the device count is full: selected public routes include zero,
partial, negative and oversized-count correctness checks, while partial-active
performance beyond the two checked active counts remains unqualified. Inactive inputs are poisoned and inactive
outputs and allocation guards are checked exactly.

`baseline` always follows the current public operation, so it selects these
qualified tiles after adoption. Historical comparisons against64x64 belong to
their frozen pre-adoption source and modules; do not relabel them as measurements
of a later baseline. The maintained complete FFN witnesses cover the selected
Qwen3 Q4_K region and the distinct Qwen3.5 Q5_K fallback in SOURCE and true BC.

The two `local_edges_<profile>_r<C>_a<A>` fixtures cover exactly regular
C256/A129 and paired C128/A65. `old64` uses the unchanged public fallback's
preparation, typed weight extents and launch ABI; `selected` calls the current
public operation. They retain independent oracles and exact inactive zeros and
guards. As with `baseline`, `selected` follows later production dispositions, so
historical candidate observations must remain bound to their frozen modules.

## Llama prefill policy promotion

`prefill_cases.json` records the actual Llama-3.2-3B layer-zero geometry and
independent Q/K/V and gate/up/down formats at C128 and C512. The fixtures use
independently encoded synthetic weights and fixed dense inputs; they do not copy
checkpoint payloads. `prefill_<case>_<norm_qkv|full_ffn>_<baseline|candidate>`
provides SOURCE/BC products and corresponding `_text_test`/`_bc_test` targets.
Both policies have separate independent arithmetic references and exact input,
count and allocation-guard checks.

`norm_qkv` includes the unchanged Llama F32 RMS normalization, complete shared
activation preparation and all three projections. `full_ffn` includes the same
input-to-residual reset copy in both arms, normalization, gate/up preparation and
products, SiLU, down preparation/product and residual addition. `baseline` calls
Llama profile0; `candidate` calls the public `matrix_qkv` or `matrix_swiglu`
operation. Common canonical `matrix_fallback` is a different numerical policy
and must not replace this baseline. The expected FFN anchors use compact rodata
and a row loop so the host oracle does not require a large VM invocation frame.

Use native `loom-benchmark` with matched complete-operation A/A and A/B runs.
Ring1 is the hot-reuse diagnostic. For a streaming comparison, seven QKV weight
sets touch67,608,576bytes; two complete FFN weight sets touch97,910,784bytes.
Inspect the effective native binding ring and keep identical work/batch settings
in both arms. Fixture setup and independent oracle evaluation remain outside the
score; required activation preparation and the FFN reset stay inside it.

This is an explicit Q8-to-scaled-F16 precision-policy comparison. An isolated
component speedup does not establish whole-model throughput or token fidelity.
Actual Llama SOURCE/BC prefill, dependent decode, reset and same-prompt legacy
policy token checks are separate adoption requirements. Existing Qwen3 QKV and
complete FFN subjects provide compatible shared-operation controls without
changing their callers or claiming another Llama model is qualified.
