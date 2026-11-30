# gfx11 F16 contraction motif

`llm.platform.gfx11.mma_f16_16x32x64` computes one wave32 tile of
`C = A * B^T + initial`: A is 16x64 F16, B is 32x64 F16, and C is 16x32 F32.
The result is two 16x16 accumulator fragments, corresponding to columns 0..15
and 16..31. Supply `vector.fragment<init>` accumulators on the first invocation;
pass the returned fragments back to accumulate another K64 tile.

The arguments are LHS row stride, RHS row stride, fragment pipeline depth,
unroll factor, LHS tile view, RHS tile view, and two initial accumulators.
Strides count F16 elements, independently range 64..256 and must be multiples of 8.
The views have exactly 16 and 32 rows; only columns 0..63 are read. A caller
selects its subgroup's tile origins before constructing those views.

| Owner | Responsibilities |
|---|---|
| Caller kernel | Wave32 target/launch, compressed format and address selection, activation preparation, LDS allocation/staging, readiness and reuse barriers, initial fragments, scale restoration, masks, epilogues and stores. Keep LDS operands immutable throughout the invocation. |
| Contraction motif | Fragment loads and ordered K16 MMA updates; return both F32 accumulators. No allocations, barriers, configuration, format conversion or global memory stores. |

Each application supplies its own schedule through SSA template arguments:

- Depth 1 uses the ordinary serial loop with caller-selected unrolling. The
  native scheduler remains free to schedule its fragment loads and arithmetic.
- Depth 2..4 requests recurrence-scheduled fragment read-ahead. This governs
  reads from the already prepared LDS tiles; it does not pipeline global-to-LDS
  staging or provide double buffering.
- Unroll factors 1..4 are supported in both policies. Existing dense Q8 and
  grouped expert callers select depth 1/factor 4. Measure any policy change with
  its affected kernel and model workloads before adoption.

Depend on `//lib/platforms/amdgpu/gfx11/matrix:sources` through the caller's raw
source closure. Bazel deduplicates that file when dense and expert sources are
composed together. Keep the fragment declaration at the call site; do not copy
the definition or link a serialized provider alongside its raw members.

`testing:motif_text_test` and `testing:motif_bc_test` exercise unequal padded
strides, distinct subgroup origins, nonzero initial values, independently
scheduled calls, chained accumulation and output guards against scalar anchors.
`testing:negative_module` provides compiler rejection fixtures: roots
`reject_0.kernel`, `reject_1.kernel`, and `reject_2.kernel` respectively use a
short LHS stride, depth 0 and unroll 0. Compiling them for `amdgpu:gfx11-generic`
must fail with `LOWERING/045` (`all_rejected`), without executing a GPU kernel.

`mma_f16_16x32x64_nonnegative_parts` is a separate depth1/unroll4 policy.
It splits each operand into nonnegative positive/negative magnitudes, computes
four zero-C K16 products through WMMA, then combines `(PP+NN)-(PN+NP)` and adds
the running accumulator using ordered F32 operations. Both entries share the
fragment-load helper. The original entry retains its carried-C policy.
Select this policy deliberately and measure its fourfold MMA count and extra
arithmetic with the complete consuming operation and model. The fixtures include
full-RHS cancellation, negative activations, bitwise individual products, nonzero
initial accumulators, chained calls, unequal strides, subgroup origins and guards.
