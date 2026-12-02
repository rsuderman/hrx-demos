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

`indexed_<qwen3moe|mellum|lfm2moe>` retains the indexed split-Q8 region
using each supported catalog's dimensions and codecs. Subjects
`bench_indexed_<profile>_c17_n<1|17>` cover singleton and full live counts at
capacity17; `indexed_qwen3moe_c1` supplies a singleton capacity control. The
Qwen3MoE and Mellum regions include softmax/top8, both split-Q8 packs,
indexed gate/up plus SwiGLU, indexed down and ordered weighted combination.
The LFM2MoE region starts with selected top4 IDs and signed weights, so its
unchanged sigmoid-bias router is outside timing. Family normalization,
residual/shared branches, initialization, independent scalar goldens and
readback are outside these regions. The `rms_routed` correctness fixtures
separately exercise Qwen3MoE's production residual composition.

The generated `.loom.bounds.json` records the exact dimensions, codec tags,
selected expert-ID union and touched weight bytes. Streaming must use its
explicit ring count with a batch at least that large: a full bank is larger
than the touched expert subset, so automatic reachable-binding sizing does
not establish streaming over that subset. Use ring1 for a labeled hot-reuse
control. Weights and activations are deterministic synthetic inputs, not
checkpoint-accuracy evidence. Existing native tools own all initialization,
correctness preflight and timing; compare frozen provider versions through
separate native subjects with identical input recipes and cache settings.

Indexed `_small` pack/pair/single entries accept a minimum count. Minimum0
retains unconditional dispatch; positive minima run only the complementary
small route, including invalid signed counts so scratch is fully zeroed.
The public FFN selector retains this path for unqualified workloads and uses
the complete-region cases below to qualify grouped selection. Indexed bodies keep
literal codec binding and fixed32/64/96-thread schedule adapters; split-Q8
metadata and ordered wave reductions are shared across those adapters.

## General grouped SwiGLU regions

`<qwen3moe|lfm2moe>_generic_c<C>_<spread|concentrated>` compares the existing
complete selected split-Q8 sequence with the general grouped scaled-F16 program,
followed by the same production weighted combine. The maintained catalog
geometries are Qwen3-MoE D=2048/F=768/X=128/topK=8 and LFM2-MoE
D=2048/F=1536/X=64/topK=4, using separate Q4_K gate/up and Q6_K down banks.
The component selection in these operation subjects does not adopt a caller or
change a model's selection policy. The general API binds codecs 12/13/14/8/6/39
(Q4_K/Q5_K/Q6_K/Q8_0/Q5_0/MXFP4); NVFP4 tag 40 remains unsupported.
Routing, normalization and residual addition
remain outside both arms.

Capacities 17/32/64/256 use spread assignments. Concentrated C=32 uses exactly four
experts. Each subject has `raw`, identical `same_raw`, and `grouped` scenarios,
with benchmark names `bench_experts_generic_<family>_c<C>_<distribution>_<arm>`.
The independent scalar references preserve each numerical path: original
coefficients and split-Q8 quantization for the baseline; explicit decoded-weight
and activation F16 rounding, row-factor restoration, ordinary SwiGLU and second
preparation for grouped. Both use ordered F32 weighted combination. Whole-owner
checks retain immutable operands and guards. Tolerance is fixed at absolute 0.002
and relative 0.005; inactive output requires numeric exact zero.

Both arms retain their production scratch allocation schedule. The authored
region includes every required preparation, grouping/map, projection, activation,
scatter and combine dispatch. Setup and
independent expected values remain outside timing. Use the native tool's A/A
comparison (`raw,same_raw`) before matched interleaved A/B (`raw,grouped`), and
retain variance, mixed results and regressions without retry-to-win. Build each
`_text_test_module` or `_bc_test_module` for SOURCE and true-bytecode validation.

Request at least 67,108,864 input-ring bytes for streaming and inspect the actual
ring. Concentrated subjects require eight physical binding sets and batch 8:
four touched experts occupy 12,238,848 bytes for Qwen3-MoE or 24,477,696 bytes for
LFM2-MoE per set, so eight sets exceed 64 MiB. Compare the ring 1 diagnostic at the
same batch size. Spread may select ring 1 for both requested policies because
its touched experts already exceed 64 MiB. Record active-expert counts and touched
weight estimates; a large mostly unused weight binding alone is insufficient
cache-residency evidence. These are operation results, not whole-model rates.


## Common selected-expert policy regions

`selected_<profile>_c256_n<129|256>` compares explicit minimum0/raw with
minimum256 selection through the same common producer and one weighted combine.
Supplied IDs and signed weights are identical; routers, RMS, shared experts and
residuals are outside both arms. Full input preparation, grouping/maps, both
projections, hidden preparation, scatter and combine remain inside timing.
The profile labels identify existing consumers of this hot region:

| Profile | D / F / experts / topK | gate / up / down tags |
| --- | --- | --- |
| qwen3moe | 2048 / 768 / 128 / 8 | 12 / 12 / 14 |
| lfm2moe | 2048 / 1536 / 64 / 4 | 12 / 12 / 14 |
| mellum | 2304 / 896 / 64 / 8 | 12 / 13 / 6 |
| qwen35moe (also Laguna) | 2048 / 512 / 256 / 8 | 12 / 12 / 12 |
| qwen35moe_large | 3072 / 1024 / 256 / 8 | 12 / 12 / 12 |
| flint | 2048 / 512 / 256 / 6 | 12 / 12 / 12 |
| flint_bf16 | 2048 / 512 / 256 / 6 | 8 / 8 / 8 |

The Flint BF16 variant names its router format; its expert weights are Q8_0.
Laguna shares one identical common-region case instead of duplicating timing.
`selected_qwen3moe_c512_n257` isolates the lower edge of the ordinary 512-row
bucket; ordinary 256-token work fits the smaller 256-row root.

Each module contains `raw` and `selected` scenarios and corresponding
`bench_experts_selected_<profile>_c<C>_n<N>_m256_spread_<arm>` subjects.
Use raw/raw for matched A/A and raw/selected for A/B with the existing native
benchmark tooling. At N129 the selected arm must execute its indexed fallback;
at N256/257 it must execute the grouped producer. This makes fallback overhead
visible without changing IDs, reset boundaries or independent expectations.
Both numerical paths retain their own split-Q8 or scaled-F16 oracle; the Q8
fixture explicitly models production half-rounded scales, including zero from
finite positive scale underflow. Existing strict fixture defaults remain.

These cases opt into 64-row periodic host initialization copies. Logical bank
bytes and actual timed commands are unchanged; full-byte owner witnesses cover
strides, sparse experts, tails and guards. Setup constants become larger while
VM copy counts fall; account for both constants and banks in the physical-memory
budget. Initialization and golden generation remain outside timing.
All spread cases touch more than 64 MiB of weights at ring1, so ring1 is not
also evidence of a distinct cache-hot workload. Retain every A/A and fallback
inconclusive result alongside gains; these isolated results do not establish
whole-model throughput.
