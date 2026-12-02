# Complete routed experts

These operation subjects compare the original raw MXFP4 expert sequence with
selected grouped WMMA, and Gemma4's retained64 cutoff with proposed17/32 cutoffs.
The production selected body owns every kernel and allocation; fixture adapters
bind only its static cutoff. The live public cutoff is an independent adoption
decision. Model provenance is GPT-OSS (32experts, top4, width/hidden2880) and
Gemma4 (128experts, top8, width2816/hidden704, Q4_K gate/up and Q5_0/Q8_0 down).
Inputs are synthetic deterministic nonuniform values and logical encoded weights;
no checkpoint weights or whole-model throughput claims are included.

Each capacity17/32/64 declares `bench_experts_<family>_c<rows>_<policy>` where
family is `mxfp4`, `gemma4` (Q8_0 down), or `gemma4_q5`; policy is `raw`,
`selected17`, `selected32`, `selected64` or the identical-code A/A alias `same64`.
Assignments cycle across all experts, rather than concentrating every token into
four experts. Additional `<family>_concentrated_c32` fixtures retain four
selected experts to expose cache-sensitive behavior. Independent original-slot oracles retain OAI biases/clipping and
GeGLU, physical strides, explicit F16 rounding at grouped boundaries, weighted
combination, immutable operands, inactive zeros and allocation guards.

Build `//benchmarks/experts:<family>_c<rows>_<text|bc>_test_module` and execute
with pinned native `loom-test --device=amdgpu --target=amdgpu:gfx1151
--sanitizer=access` under the shared GPU lease. Both forms are owned SOURCE/true
bytecode checks. Use the corresponding native `loom-benchmark --compare` names
with checked scenarios, representative warmup, batched ABABA repetitions and
matched cache settings as documented in [benchmarking](../../lib/docs/benchmarking.md).

The measured region starts with F32 tokens, count packet, selected IDs and packed
weights. It includes grouping, input conversion, gate/up activation, down input
preparation, down projection, restoration/scatter and common weighted combine.
The selected path includes the complementary small-grid launch costs. Routing,
normalization and residual addition are outside both arms. Setup, weight/input
initialization, independent expectations and readback are outside timing. No
activation-dependent preparation or timed dispatch is subtracted.

Use `--input-ring-min-bytes=67108864 --input-ring-count=0` for streaming and
`--input-ring-count=1` for the cache-hot diagnostic. Concentrated C32 subjects
require explicit `--input-ring-count=8 --batch-size=8` for streaming, because
the touched subset is only14–53MiB despite the full binding size. Eight sets
exceed64MiB of touched weights in every family; compare ring1 at the same batch
size. Inspect actual reachable
bytes/ring counts: one full expert bank already exceeds64MiB, so both policies
may legitimately select one set. That does not imply a cache-resident bank or
whole-model reuse. Keep A/A sensitivity, native uncertainty/warnings, selected
route evidence and separate per-consumer dispositions with the saved results.

`<gptoss|gemma4_q8|gemma4_q5>_model_<text|bc>_test_module` supplements those
region subjects with actual production FFN command execution. The maintained
configuration producer derives facts from the existing model fixture catalogs,
placing only the exercised layer's synthetic FFN parameters in a compact prefix.
The command executes64 active rows, resets to16, then0, then replays64 after a
fresh residual reset. Nonzero varied residuals, an independent final-output
oracle, exact inactive bytes, full parameter-bank preservation and bitwise replay
checks cover the generated wiring. GPT uses nonuniform down biases; Gemma uses
independently encoded constant positive expert matrices and both actual FFN0/Q8
and FFN3/Q5 branches. Its oracle includes GeGLU, explicit half rounding and both
post-combination RMS denominators at the actual configured epsilon. These are
bounded functional checks; they contain no benchmark declarations and do not
measure full-model throughput or checkpoint fidelity.
