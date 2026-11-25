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
