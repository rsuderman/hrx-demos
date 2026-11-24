# Checked shared row reductions

The subjects call existing weighted/unweighted RMS and both stages of the shared
greedy argmax. Provider arithmetic, numerical policy, production selection and the
HRX pin are unchanged. This directory introduces no universal reducer or runner.

| Family | Explicit cells and checks |
| --- | --- |
| `rms` | Width1/257/640/1024/3072/32768; capacity3, active0/1/3; weighted and unweighted, caller epsilon/divisor, F32/F16 publication, zero and finite dynamic range, nonuniform signed rows/gamma, count/output origins, immutable inputs and guards |
| `greedy` | Vocabulary256/4096/4097/8193/248320/262208, rows1/3; both partial and final stages, all tile winners/logits, lowest-ID cross-tile ties, all-negative equal values, distinct row winners, one-element tail and unused owner rows |

Build `//build_tools/performance/kernels/reductions:module_{rms,greedy}_{text,bc}`
with the isolated setup in [the build guide](../../../README.md). The separately
merged SOURCE and true-bytecode providers feed identical authored checks.
`{rms,greedy}_{text,bc}_test` targets use the maintained AMD hardware profile and
are included by the normal `//build_tools/...` suite. Run host anchors with:

```sh
"$LOOMIFY_TEST_PYTHON" build_tools/performance/kernels/reductions/fixtures_test.py
```

Use the pinned public tools under the established shared GPU lease, after building
outside that lease. Select a product as `MODULE` and an external output as `RESULT`:

```sh
"$LOOM_TEST" "$MODULE" --device=amdgpu --target=amdgpu:gfx11-generic \
  --sanitizer=access
"$LOOM_BENCHMARK" "$MODULE" --benchmark=@bench_greedy_v8193_r3_s0 \
  --scenario-correctness=true --device=amdgpu --target=amdgpu:gfx11-generic \
  --measure=dispatch_complete --batch-size=1 --input-ring-count=1 \
  --iterations=5 --warmup-iterations=1 --min-time-ms=0 --max-batches=5 \
  --stable-p90-to-p50-ppm=0 --output="$RESULT"
```

Inspect actual passing trials and zero failures, skips or planning issues.
Generation, dry-run planning and process exit alone do not prove execution.
Every scenario also has an explicitly named `bench_<scenario>` record.

RMS uses one256-thread workgroup per physical row and the existing active-row
predicate. The shared row receives the caller divisor, epsilon, actual input row,
publication type and byte origin16 plus row stride. Inactive rows remain untouched.
Input, gamma and output have disjoint owners; unweighted computation ignores gamma.
The binary64 sum-of-squares oracle then rounds the F32 arithmetic stages, retaining
the existing caller's `5e-5` absolute/relative budget. The F16 witnesses instead
use an exact norm2, epsilon0 and explicitly non-width divisor800 at width640;
dyadic gamma creates nearest-even half rounding ties and outputs are bitwise.
Those divisor/publication cells are policy witnesses, not model configuration
claims. No NaN/Inf is supplied to admitted fast-math arithmetic.

The width3072/full-count weighted F32 recipe additionally invokes the maintained
`llama32_rmsnorm_f32` caller at matching width/divisor/epsilon and checks both
outputs independently. Its source provenance is the registered norm caller;
this is a direct component invocation, not a new full-model result.

Greedy always includes the existing4096-tile partial kernel, its scratch stores,
then the final reduction and token-ID publication. Both stages use their existing
256-thread wave64 target. The host oracle chooses `max(logit, -token_id)` across
the logical vocabulary and independently across every tile. All partial values
and IDs, final IDs, inputs, owner guards and an unused physical row are checked
bitwise. The unused logit row contains dominant poison99. Positive rows are a
provider precondition; no zero-row kernel ABI is invented. Nonzero tensor-view
origins exercise addressing without pretending the core has a count/origin API.
V248320 comes from an existing tied-head fixture; head projection/normalization,
checkpoint admission, sampling/top-p and model execution are outside this cut.

Prepared cuts (`s0`) include only the declared reduction work. The matched `s1`
companions explicitly restore output/scratch seed images inside each invocation,
then run the same provider(s). That restoration is optional subject setup, not
required greedy production work: the partial stage overwrites every scratch cell
consumed by the final stage. Fixture/oracle initialization, allocation and readback
are outside timing. Both prepared and setup-inclusive recipes can repeat from
immutable inputs; all mandatory partial/final work remains inside either cut.

Native reports and exact provider/product identities belong in external gate
evidence. Source callers `programs/output/last_greedy.loom` and
`programs/qwen35/output.loom` use these same two maintained selection symbols.
The100RMS-family and19vocabulary screening counts are reach context, not a required
model sweep. Checked cache-hot synthetic replay is component evidence, with no
optimization gain, universal numerical fidelity or model-throughput claim.
