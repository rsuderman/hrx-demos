# Complete projection

`cases.json` holds workload and checkpoint provenance. The initial case is a Q6_K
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

`//benchmarks/projection:regression` groups the case in both forms, the actual
composed FFN witnesses, existing classic FFN checks and scaled-Q6 matrix controls.
Use this affected hot-region suite for shared changes; full-model throughput is
not part of this routine isolated gate.
