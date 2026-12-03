# Attention hot regions

`h128_gqa2_complete_text` and `_bc` expose the maintained decoder attention
fixture without copying its provider or independent F64 oracle. `regression`
runs the bytecode checks for causal/paged access, inactive rows, guards and reset.
The SOURCE checks remain available by explicit label.

The `op_t17_c512`, `op_t1_c512_short` and `op_t1_c512_long` cases record Qwen3-VL
text-path provenance: H128, QH16/KH8, pool/context512, T17 initial prefill and
singleton visible32/257. `baseline` directly calls the generic production H128
operation; `selected` calls the production priority selector, including its
scratch allocation and split/combine when eligible. These isolate attention,
not the whole model or query/cache preparation. The other existing cases retain
their original provenance and assertions.

Build with the pinned toolchain, then pass the module and
`--benchmark=@bench_op_t17_c512_selected` (or `_baseline`) to `loom-benchmark`.
Follow [the shared benchmark contract](../../lib/docs/benchmarking.md), match
warmup/batching/repeats and input reset, and record both cache-hot diagnostics
and `--input-ring-min-bytes=67108864` streaming results. No full-model speedup
follows from these isolated operation results.

A physical input ring can include cache slots that a short history never reads.
For these fixed fixtures, each visible key touches 4096 unique K/V bytes
(8 KV heads, width128, K+V in F16) in the selected layer. Use these exact ring
counts and at least that batch size to exceed64MiB of touched K/V data:

| Case | Visible keys | Ring count / batch size | Touched K/V per ring |
| --- | ---: | ---: | ---: |
| `op_t17_c512` | 17 | 1024 | 68MiB |
| `op_t1_c512_short` | 32 | 1024 | 128MiB |
| `op_t1_c512_long` | 257 | 64 | 64.25MiB |

Set `--input-ring-count` explicitly alongside the minimum-byte flag, and confirm
the effective count in the native report. The largest ring needs about4GiB of
physical cache plus query/output storage per arm; check available memory before
running matched comparisons. Use count1 for cache-hot diagnostics. Short-history
results remain dispatch/control evidence; this table alone establishes no memory
bandwidth or model throughput claim.


## Grouped H64/H128 decode

`decode_grouped_complete_text` and `_bc` reuse the maintained split-context
fixture and independent F64 oracle. `decode_grouped_regression` runs the
bytecode fixture with access checking. These are isolated prepared-attention regions,
with deterministic synthetic inputs and geometry verified against cached model
headers; they do not demonstrate generated-model selection or model throughput.

| Subject prefix | Geometry provenance | H | QH / KH | Count / base | Context / pool |
| --- | --- | ---: | ---: | ---: | ---: |
| `bench_region_qwen2` | Qwen2.5 0.5B | 64 | 14 / 2 | 1 / 2047 | 4096 / 4096 |
| `bench_region_llama` | Llama 3.2 3B | 128 | 24 / 8 | 1 / 2047 | 4096 / 4096 |

Append `_baseline`, `_baseline_control` or `_grouped` to either prefix.
The control aliases the exact baseline case for A/A. Qwen2's baseline calls the
existing shared H64 decoder attention operation; Llama's calls the current
phase0 attention adapter, including count preparation, its skipped native branch
and fixed-eight split/combine. Grouped calls the isolated grouped decoder with
private64-slot partial state, count preparation, producer and combine. Neither
point has a window, sink or gate. Both retain output/input guards and immutable
inputs. Both arms use zero-origin Q/output payloads with outer allocation guards;
cache rows keep their native tightly packed layout.

Build an alias, then pass its module and, for example,
`--benchmark=@bench_region_qwen2_grouped` to `loom-benchmark`. Match A/A and A/B
warmup, batching, minimum duration and input reset under the shared benchmark
contract. Use hot ring1, then these exact streaming counts with
`--input-ring-min-bytes=67108864` and batch64:

| Point | Touched K/V per binding set | Ring count | Total touched K/V |
| --- | ---: | ---: | ---: |
| H64 / KV2 | 1 MiB | 64 | 64 MiB |
| H128 / KV8 | 8 MiB | 8 | 64 MiB |

The page permutation covers2048 unique logical keys per set. The physical
two-layer fixture cache is4 MiB or32 MiB per set, respectively, so each arm uses
about256 MiB plus other bindings and private storage. Confirm effective native
ring counts and memory totals. The source includes actual scratch requirements
and every attention command; native binding/private-storage materialization,
oracle and readback remain outside repeated dispatch-complete timing. Q/K
preparation, KV publication, projection and whole-model work are outside this cut.
The ordinary five-word fixture packet is not a compatibility claim for another
model packet. The earlier zero-grid combine submission remains unresolved;
these long-history points do not establish short-history nonregression or
production adoption.

## Scaled H256 prefill

`scaled_h256_<profile>_c<rows>_b<base>_{text,bc}_test_module` exposes a complete
prepared evaluator comparison. Profiles carry workload provenance, not a
production dispatch key:

| Profile | Concrete geometry provenance | QH / KH | Window | Gate |
| --- | --- | ---: | ---: | --- |
| `gemma3_1b` | Gemma 3 1B IT | 4 / 1 | 512 | none |
| `gemma3_12b` | Gemma 3 12B IT | 16 / 8 | 1024 | none |
| `spark2_5` | Spark X2.6 4B, admitted `spark2_5` family | 16 / 4 | 512 | head sigmoid |
| `gemma3_1b_global` | Gemma 3 1B global layers | 4 / 1 | 0 | none |
| `spark2_5_global` | Spark X2.6 4B global layers | 16 / 4 | 0 | head sigmoid |

All use H256, F32 prepared queries/output and F16 KV. `scaled_raw` is the shared
scalar F32 row traversal and original head-gate epilogue; `scaled_selected` uses
the production selector, including its scalar-tail/bulk dispatches and sigmoid.
Q/K preparation, KV publication, output projection and whole-model work are
outside this cut. Cached-model headers establish geometry provenance; the input
recipe is deterministic synthetic nonuniform data, not checkpoint activations.

Cases cover C17/32/64/256 at base63 and1088. The short cases use the supported
context `max(128,ceil((base+C)/64)*64)`; long cases retain context2112. Physical
pool capacity is context+128 with a nonidentity page map. The generated
`.bounds.json` records exact dimensions, numerical budgets, visible KV union,
benchmark names and the explicit ring count needed to touch at least64MiB.
Use that count and a batch at least as large; allocation size alone is not the
KV reuse policy. Use ring1 separately for the cache-hot diagnostic.

For example, build
`//benchmarks/attention:scaled_h256_spark2_5_c64_b1088_text_test_module`, then run
native `loom-benchmark` with
`--compare=@bench_h256_spark2_5_c64_b1088_scaled_raw,@bench_h256_spark2_5_c64_b1088_scaled_selected`.
Add matched warmup/batching/interleaving under the shared benchmark contract;
use the `_control` alias of the raw benchmark for A/A. No native timing loop or
runner is implemented by this folder.

`scaled_shapes_{text,bc}_test` aggregates the representative local/global shape
cuts into two correctness invocations. `gemma3_model_{text,bc}_test` and
`spark2_5_model_{text,bc}_test` additionally execute the actual attention commands
at their real hidden/head geometries and a bounded layer subset, including
projection, Q/K preparation, paged KV publication and final output. Independent
sparse BF16/Q8 coefficients make expected uniform attention, canonical Q8
packing, sigmoid and RMS/residual results tractable. Local/global, nonzero
layer/control/map/cache origins, counts17/1/0 and dirty storage are covered.
Parameters and inputs remain immutable; V/cache/guards are exact. Only signs of
newly published expected-zero K are ignored because the unchanged RoPE producer
explicitly uses `nsz`; all15 magnitude bits are still checked. These are bounded
composition checks, not checkpoint accuracy or whole-model throughput claims.


## Nongated singleton caller adapters

`decode_nongated_adapters_text` and `_bc` retain the unadopted Qwen2 H64
candidate alongside the Llama phase0 singleton adapter. This grouped Qwen2
prototype remains unadopted; the distinct native H64/H128 path is described below. `decode_nongated_adapter_regression`
runs the bytecode checks with access guards, minimal two-word packet suffixes,
255/256 and2047/2048 boundaries and dirty native/grouped/reset transitions.
Short Llama anchors explicitly narrow normalized probabilities and products to
F16, then fold F32 pairs; the original independent F64 anchors remain unchanged
for ordinary F32 evaluation. The pre-adapter Llama baseline orchestration is
frozen in the test-only `llama_baseline.loom`, sharing the maintained kernels.

The bounded comparison names are
`bench_adapter_{qwen2,llama}_{short32,long2048}_{baseline,baseline_control,grouped}`.
Use short32 with ring1 as a dispatch control, not a bandwidth result. Long2048
uses the same touched-KV estimates as the table above: Qwen2 ring64 or Llama
ring8 touches64MiB, with batch64; ring1 is the separate hot diagnostic.
The grouped caller includes count preparation, private partial storage and
producer/combine; Llama also includes its complementary native fallback command.
These caller boundaries must not inherit a three-command component score without
exact lowered-boundary evidence. This pack reports no universal crossover,
submission elimination, bandwidth or whole-model throughput guarantee.


## Native H64/H128 partition callers

`decode_native_h64_text` and `_bc` retain the original Q14/K2/H64 prepared
comparison. The shared producer now uses fixed64/128-workitem wrappers around
one native scan body and the common state/combiner contract. A shared structural
singleton provider replaces Qwen-only shape/capacity bindings; raw and multirow
consumers retain scalar defaults, while qualified GQA2 and Llama precision/policy
paths remain separate. The original grouped and static-single-part negative
studies remain distinct.

Use `bench_adapter_qwen2_{short32,long4096}_{baseline,baseline_control,grouped}`
with the H64 pack. The complete candidate includes count preparation, private64-slot
state, native head/part producer and the existing combiner, including zero-grid
command overhead. The accepted finite tradeoff is short13.896→16.122us (+16.02%),
long4096hot1182.864→77.996us and longstream1805.488→103.635us. Short ring1 touches16KiB;
long ring1 touches2MiB and ring32 touches64MiB with batch64. The named H64 waiver
does not qualify other regressions.

`decode_native_h128_text` and `_bc` expose the actual Qwen2.5-1.5B Q12/K2/H128
complete evaluator boundary. The test-only `qwen2_split_baseline.loom` preserves
the original priority30 count/scalar-fallback/eight-part split/combine caller;
the candidate calls the real public structural provider with private64-slot
state. Use `bench_model_qwen15_{short32,long4096}_{baseline,baseline_control,grouped}`.
The finite native medians are18.353→16.023us at short32,186.673→132.912us at long4096
hot and336.403→183.354us streaming. Short ring1 touches32KiB; long ring1 touches4MiB
and ring16 touches64MiB. Both long regimes and the meaningful short control are
required; reported whole-binding ring bytes do not replace touched-KV estimates.

All numbers are host queue-completion normalized prepared-operation scores,
not GPU-only latency, bandwidth or full-model throughput. Preserve raw windows,
A/A variation and actual ring counts; there is no universal crossover or noise
retry policy. Model state/Serve evidence is separate from these operation scores.
The native projection/partition/adapter SOURCE/BC access fixtures own numerical,
origin, invalid/empty, padding and output-ownership checks. One-part local
normalization still retains the zero-grid combine submission boundary.

## Bounded H128/GQA3 continuation

`h128_gqa3_continuation_c128_{text,bc}` aliases the maintained independent
oracle and actual Llama production-adapter fixtures. Both arms evaluate complete
attention from prepared F32 Q and mapped F16 KV to F32 output. The candidate
includes count preparation, complementary native/bulk submissions and required
inactive output zeros. Q/K/V preparation/publication and output projection are
outside this unchanged evaluator boundary. No timing runner is implemented here.

The first route admits only phase0 C128/count128/base256 with H128/Q24/K8,
logical/physical capacity512. Other counts/bases retain native full-C evaluation;
static C1/C32 and legacy phase1 retain their original path. This bounds a first
Llama milestone; it does not qualify H64/general GQA WMMA or other families and
feature policies. Geometry and control facts select the route, never a model name.

Use native `loom-benchmark` with the following benchmark suffixes. Prefix each
with `@bench_baseline_` and `@bench_candidate_` for matched A/B; use the baseline
`_control` suffix for identical-implementation A/A.

| Point | Suffix | Streaming rings | Actually touched working set |
| --- | --- | ---: | ---: |
| Selected full continuation | `c128_a128_n128_b256` | 16 | 72 MiB |
| Native fresh control | `c128_a128_n128_b0` | 20 | 70 MiB |
| Native routed lower edge | `c128_a65_n65_b256` | 20 | 70.3125 MiB |

Set both `--input-ring-count` and `--input-ring-min-bytes=67108864`, and verify
the effective ring status in the native report. Use ring1 separately for hot
diagnostics. These lower bounds count the visible KV union, active Q reads and
full-C output writes; physical bindings also contain untouched cache/Q space.
Inputs are deterministic synthetic fixtures at the actual geometry, not captured
checkpoint activations. The native tool owns matched warmup, batching, interleave
and statistics under the shared benchmark contract and canonical GPU lease.

Ordinary T128/B0 routing maps N17 to C32 and N65..128 to C128. The retained
callable direct C128/N17 case is a different domain: its historical hot regression
remains a negative result, not an ordinary N17 measurement. Preserve full/fresh/
lower-edge uncertainty and every historical loss; this inventory implies neither
a universally optimal crossover nor an every-count timing gate. Actual generated
model route/state/reset/trueBC checks and source-bound performance qualification
remain separate requirements before production adoption.

## Ordinary H128/GQA6 prefill

`h128_gqa6_ordinary_c128_{text,bc}` exposes the maintained ordinary-decoder
complete evaluator. Its baseline uses native attention; `selected` includes
count preparation, complementary native/WMMA commands and required inactive
output zeros. Q/K preparation, KV publication and projections stay outside both
prepared-evaluator arms. This is an isolated region, not model throughput.

The fixed geometry is C128, Q12/K2/H128 and logical/physical cache512, with real
page mapping and nonzero descriptor/cache/map origins. Full valid chunks use the
ordinary F32 policy at both fresh and continuation positions. Partial, invalid
and clipped descriptors retain native evaluation. Other geometries and singleton
selection keep their existing owners; backend availability does not qualify them.

Build `//benchmarks/attention:h128_gqa6_ordinary_c128_text` and use the resulting
`lib/kernels/decoder/testing/h128_gqa6_region_module_text.loom` with the native
benchmark tool. The three benchmark stems are `op_t128_g6_long`,
`op_t128_g6_fresh` and `op_t128_g6_n65`. Each provides
`bench_<stem>_{baseline,baseline_control,selected}`: compare baseline/control for
A/A and baseline/selected for A/B. Hold the established GPU lease through the
complete comparison and shutdown, and enable scenario correctness.

Hot diagnostics use one binding set. A 64-set streaming policy has these
conservative actually touched footprints; allocated bindings additionally include
untouched cache planes, guards and padding.

| Point | Active rows/base | Touched bytes/set | Touched MiB across 64 sets |
| --- | --- | --- | --- |
| Long | 128/256 | 1,966,080 | 120 |
| Fresh | 128/0 | 1,703,936 | 104 |
| Native fallback | 65/256 | 1,514,496 | 92.4375 |

Use native dispatch-complete timing, matched warmup/batching and interleaved
windows. Retain A/A variation and every point's verdict separately. The existing
Llama-specific cost waiver does not apply to these ordinary-decoder measurements.


## Ordinary two-head-group H128 prefill

`h128_gqa2_ordinary_c128_text` and `_bc` reuse the maintained independent
prepared-attention fixtures for C128/Q16/K8/H128/cache512/pool512, matching actual
Qwen3-0.6B geometry. `bench_op_t128_g2_long`, `_fresh` and `_n65` use bases256/0/256
and counts128/128/65. Append `_paired`, `_paired_control` or `_selected`.
The paired baseline is the existing production register evaluator, including its
two-row grouping; selected includes device count preparation, complementary
paired fallback and common precise WMMA. Query/cache preparation, publication,
projection and whole-model work remain outside this prepared-attention cut.

These entrypoints do not assert a measured gain. Current functional delivery
accepts performance regressions and runs no new score matrix. For future matched
measurements under the shared benchmark contract, ring64 and batch64 touch at
least224MiB (long),160MiB (fresh) or176.75MiB (N65) of active Q/visible KV/complete
output. Physical cache allocation includes untouched planes/prefixes and is a
separate quantity. Use ring1 for explicitly labeled hot diagnostics; keep fixed
A/A and interleaved A/B settings, native timers and the canonical lease.


## Ordinary seven-head-group H64 prefill

`h64_gqa7_ordinary_c128_text` and `_bc` expose the complete prepared-attention
region for C128/Q14/K2/H64/cache512, matching Qwen2.5-0.5B. The
`bench_op_t128_g7_{long,fresh,n65}_{baseline,baseline_control,selected}` entrypoints
retain native evaluation for partial/invalid chunks and include count preparation,
native exclusion/fallback and shared precise WMMA. Query/cache publication,
projection and whole-model work remain outside this operation boundary.

Functional delivery adds no new score matrix or gain claim. Future matched
native measurements may use ring128/batch128: active Q, visible KV and complete
output touch at least136MiB (long),120MiB (fresh) or104.5MiB (N65). Allocated
bindings additionally include untouched cache planes and padding. Keep hot
ring1 diagnostics separate, and freeze A/A, interleaved A/B and the canonical
lease policy before any timing campaign.

The ordinary H128 G4 evaluator is available through
`h128_gqa4_ordinary_{text,bc}`. Its maintained stems are
`bench_op_t128_g4_{long,fresh,n65}_{baseline,baseline_control,selected}`.
The boundary includes the existing active-row count preparation, complementary
native fallback, zero grids, WMMA and inactive output zeros; query preparation,
cache publication and projection remain outside this prepared-attention region.
Correctness additionally covers structural row/head/page/stride limits and
unchanged paired/scalar fallback. No performance result is implied by these aliases.

A future streaming run must verify independent rotated bindings and actually
accessed data, including output zero writes, rather than counting unused KV
planes. For these three stems each invocation writes 1 MiB of output and reads
at least 65 rows of 2,048 F32 query values; 128 independently bound query/output
sets alone exceed 192 MiB touched, before KV and control/map accesses. Retain
hot diagnostics separately and freeze native timing/cache policy before scoring.
No G4 timing campaign is part of this delivery.


## H128 seven-head prefill

`h128_gqa7_ordinary_c32_{text,bc}` exposes the maintained G7 region and its
independent F64 checks. Use `bench_g7_dense_baseline`,
`bench_g7_dense_baseline_control` and `bench_g7_dense_selected` for the exact
Qwen2.5-VL text-head geometry: H128, QH28/KH4, rows32, count32/base256,
context512/pool576, nonidentity64-token pages and nonzero cache/control/map origins.
The selected boundary includes count preparation, complementary native exclusion
or fallback, shared precise WMMA and inactive zeros. Q/K preparation, KV
publication, projection, oracle and readback are outside repeated attention timing.
Correctness is `//lib/kernels/decoder/testing:h128_gqa7_region_bc_test`; SOURCE is
available explicitly. These definitions add no timing campaign or speed claim.

For future matched A/A and interleaved A/B only, retain hot ring1 separately.
The visible KV union is288 keys, each touching2048 K+V bytes, so an independent
ring128/batch128 touches72MiB of KV alone. Use that explicit count with
`--input-ring-min-bytes=67108864`, verify the native effective count and memory
requirements, and keep the canonical lease through owned shutdown. Physical
bindings also contain unread cache planes and padding; allocation size alone
is not streaming evidence. No new measurement is authorized by these aliases.

H128/GQA1 uses `h128_gqa1_ordinary_c32_{text,bc}` with
`bench_g1_dense_{baseline,baseline_control,selected,forwarded}`. The maintained
complete prepared evaluator includes count/eligibility/native exclusion and the
shared attention body; it excludes Q/K preparation, KV publication and output
projection. Definitions and correctness do not imply a timing result. The dense
case touches288keys at2048KV bytes/key (0.5625MiB); future streaming qualification
needs128 independent effective rotations for72MiB touched KV, with hot1 separate.

H128/GQA3 uses `h128_gqa3_ordinary_c32_{text,bc}` with
`bench_g3_dense_{baseline,baseline_control,selected}`. This includes the maintained
prepared evaluator's count/eligibility/native exclusion and shared attention;
it excludes Q/K preparation, KV publication and output projection. Definitions
and correctness are not timings. The actual Q24/K8 case touches288keys at4096KV
bytes/key (1.125MiB); future streaming qualification needs64 independent effective
rotations for72MiB touched KV, with hot1 separate.


## Muse H128 sixteen-head prepared-factor prefill

`h128_gqa16_element_c32_{text,bc}` exposes the existing selected dense case with
`bench_muse_element_dense_{native,native_control,selected}`. It includes shared
count preparation, complementary native exclusion/fallback, logical G16 in two
G8 WMMA workgroups per KV and one F32 multiply by the already prepared per-element
sigmoid factor. Sigmoid projection/preparation, Q/K normalization/rotary, KV
publication, output projection and oracle/readback are outside repeated timing.
The fixture is QH32/KH2/H128, rows/count32, base256, context512/pool576 with
nonidentity pages and nonzero cache/control/map storage origins. Normal correctness
is the same case in `//lib/kernels/decoder/testing:muse_element_selected_bc_test`;
SOURCE is available explicitly. These aliases run no new timing campaign.

For a separately authorized future comparison, preserve hot ring1 diagnostics.
The visible union is288 keys at1024 K+V bytes per key, so independent ring256 and
batch256 actually touch72MiB of KV alone. Physical bindings include untouched
padding/cache space and are not streaming evidence. Require the native effective
ring/count and minimum67108864 touched bytes, freeze its policy and calibrate A/A
before interleaved A/B while retaining the canonical lease through owned shutdown.
No speedup, optimal tile/count threshold or performance qualification is claimed.


## Learned-sink G8 prefill

`h{64,128}_gqa8_sink_c32_{text,bc}` reuses the focused numerical cases and
`bench_sink_h{64,128}_{native,native_control,candidate,selected}`. Selected includes
count preparation and complementary native/tiled grids, the per-head F32 sink
in the softmax denominator, and the existing window argument. Q/K preparation,
publication, output projection and oracle/readback are outside the evaluator.
Both use rows/count32, QH/KH=8, nonidentity pages and nonzero storage origins;
H128 is QH32/KH4/base63/C128/P256 and H64 is QH64/KH8/base0/C128/P256.
No timing or gain is claimed. A future authorized streaming comparison must
actually touch at least64MiB (not merely bind the padded KV allocation), retain
hot diagnostics and the native calibrated A/A/interleaved A/B policy and lease.
