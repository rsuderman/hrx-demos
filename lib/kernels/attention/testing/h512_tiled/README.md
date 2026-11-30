# H512 tiled attention arithmetic

The scalar path retains F32 prepared queries and F32 softmax probabilities.
The tiled path rounds prepared queries and unnormalized tile probabilities to
F16, with F32 QK/PV accumulation, online max/sum/rescaling and output. K/V cache
contents remain F16; neither path modifies them.

`reference.py` independently computes both policies in logical key order. It
also derives absolute error allowances from the generated inputs, before any
device run. Query-cast logit perturbation is bounded by
`max_key sum(abs(K) * abs(Q - half(Q)))`. Softmax L1 sensitivity is bounded by
`min(2, expm1(2 * delta))`; multiplying by the maximum absolute V component
bounds the corresponding absolute output perturbation, including cancellation.
F16 probability error is at most `2^-11 * p + 2^-25`, including subnormals.
The normalized sum is bounded using a denominator of at least one. F32
contraction and online operations use `gamma_n = n*u/(1-n*u)`, `u=2^-24`,
times the absolute product sums. The exponent bound below follows the native lowering and hardware contract.
These are finite fixture allowances,
not a universal model-accuracy promise or an imported WMMA percentage.

Staged-policy conformance is separate from drift against the original scalar
policy. A larger policy-drift allowance must never be used as the conformance
threshold. Exact single-key and dyadic-score anchors help distinguish layout,
mask and normalization errors from the intentional half rounding.

Reference fixtures bound `abs(Q)<=8`, `abs(K)<=2`, `abs(V)<=1`, and keep active
scores/accumulators finite. Arbitrary finite F32 query values can overflow a
half conversion; that domain has no equivalence claim. Actual model execution
and finite outputs remain required for adoption. Inactive poison queries are
not loaded and their output rows must be exactly zero.

The concrete gfx11 exponent bound uses c1ff's lowering in
`loom/src/loom/target/arch/amdgpu/test/source_low/legalize_math.loom-test`:
F32 multiply by rounded log2(e), then `v_exp_f32`. AMD's
[LLVM AMDGPU intrinsic documentation](https://rocm.docs.amd.com/projects/llvm-project/en/docs-6.4.3/LLVM/llvm/html/AMDGPUUsage.html)
specifies one-ULP F32 hardware exp2 accuracy. The reference accounts for the
log2(e) constant, multiply/subtract rounding and each repeated probability and
alpha exponential in the finite tile sequence. Both device and reference
trajectories enter the rounding envelope. A separate two-sided F16 rounding
term covers discontinuities at half-probability midpoints. The signed numerator
uses an absolute bound scaled by maximum absolute V; the denominator uses its
positive lower bound and relative perturbation before applying the quotient
bound.

Bulk-capacity serving commands may also execute singleton requests. The public
operation therefore launches mutually exclusive `small` and `bulk` wrappers:
signed descriptor counts at most16 use the unchanged scalar body; larger counts
use the shared tiled body. The inactive wrapper does not write output. Static
capacities at most16 retain the original single scalar dispatch. `selected`
fixtures check the paired sequence, including exact16/17 boundaries, invalid
counts/positions and inactive zeros. Standalone `tiled` fixtures independently
exercise the mathematical body at partial counts.

`benchmarks.py` compares the original scalar dispatch with that complete paired
sequence, including the no-op scalar wrapper and all tile staging. Q and cache
are prepared inputs; normalization/publication are unchanged and counted in the
served-model comparison. C128, GQA8:1 cases cover fresh and1024-token appended
history in a2048-token pool. Uniform scores make the independent expected output
the causal mean of dyadic V values. A2^-22 absolute allowance covers final F32
reciprocal/multiply rounding for |V|<=0.5; cache and query remain bitwise unchanged.
Binding-ring1 is deliberately cache-hot and does not establish full-model gain.

## Shared H256 sliding-window specialization

The gfx11 padded tiled owner specializes one QK/online-softmax/PV body to H256
(two wave32 subgroups) or H512 (four). H256 keeps the existing padded F32 query
and output, F16 cache, GQA, independent cache-plane origins and padded row stride.
It admits only the existing windows512/1024; H512 remains global. Every query
keeps its own causal and lower-window mask. Tile loads reject keys below the
earliest retained key before page lookup, so evicted pages can remain unmapped.
This is separate from the Qwen F16-cache/wave64 H256 schedule.

The H256 paired route uses the tiled body only when the signed runtime count
is greater than16. Counts at most16 retain the raw body; declared capacities
at most16 keep their original single launch. The same selector applies to both
full and read-only padded-attention compositions. Projection quantization tags
do not select this attention schedule, so compatible architecture consumers
share it across weight encodings. Actual generated-model qualification remains
separate from component applicability.

`h256_fixtures.py` covers both windows, padded row strides, paged/direct caches,
unequal logical/physical pools, GQA, nonzero origins, poisoned or unmapped
excluded keys, invalid and clipped descriptors, inactive zeros and allocation
guards. The independent online typed oracle shares the finite budgets above;
representative rows also check untruncated F32 and mathematical softmax/PV.
Window-boundary counterfactuals and an exact half-probability-underflow witness
discriminate masking and numerical policy. Cache initialization follows input
copies because it consumes the declared page map.

`h256_{primary,secondary}_benchmarks_{text,bc}_test_module` adds matched raw and
selected subjects at C64/C128. Primary uses QH16/KH8/M2048/window1024/base1088;
secondary uses QH8/KH2/M1024/window512/base576. Benchmark names are
`bench_{raw,selected}_h256_PROFILE_cC_nC_bBASE_mixed_p1`; appending `_control`
selects the exact same scenario for A/A. The selected command includes both
the small no-op and bulk launch. Scores cover complete attention evaluation
over prepared query/cache, with one cache-hot binding ring; unchanged query
preparation/cache publication and setup/readback stay outside this cut.
Component gains do not establish model prefill gains or decode nonregression.
