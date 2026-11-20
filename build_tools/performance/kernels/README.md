# Model-shaped kernel workloads

These three independent packs make the observed expensive boundaries runnable
through the pinned public `loom-test` / `loom-benchmark` tools. They author known
workloads; they do not derive execution from reflection or change production
kernels. Keep them on the experimental benchmark branch.

| Pack | Exact subject and physical contract | Build targets |
| --- | --- | --- |
| [Llama3.2-3B](llama3b/README.md) | Residual + RMS + compatible Q8 packing + fused Q4 gate/up/SwiGLU; R128/K3072/N8192, active19/128, packed stride3456 | `//build_tools/performance/kernels/llama3b:module_text`, `:module_bc` |
| [Qwen3-0.6B](qwen3/README.md) | H128, QH16/KVH8, active1 in physical128-row output, visible128/191/254; original attention (historical padding control retained explicitly) | `//build_tools/performance/kernels/qwen3:module_text`, `:module_bc` |
| [Qwen3.5-0.8B](qwen35/README.md) | Canonical multirow gate/up prefill K1024/N3584, R128, actual scratch capacity512; shared pack + 2Q4 + SwiGLU | `//build_tools/performance/kernels/qwen35:prefill_text` |

Each directory has `run.sh OUTPUT_DIR [smoke|benchmark]`. `smoke` is the default:
plan and sanitizer-backed numerical checks before any timing. Read that pack's
README first. The caller supplies `BAZEL`, `LOOM_TEST`, `LOOM_BENCHMARK` from the
**existing sole SDK executor**, using the selected published c1ff revision. The
Bazel wrapper must retain its existing namespace, toolchain and Python action
isolation. Scripts never select a new output base or build a replacement SDK.

The executor must first own the maintained shared GPU lease and source/runtime
custody. Do not run during another model measurement/build/profile or use a
private lock. Build fixture products before taking the GPU lease when possible;
the executor may build the exact listed targets separately before invoking the
script so the script's build is a cache hit. Active resource ownership in Beads
is authoritative. No script stops other processes or steals an existing lease.

Only the explicitly named subjects are timed. `dispatch_complete` includes host
submission through device completion for the complete authored subject; setup,
oracle, comparison and readback are outside that score. Packing kernels and scratch accesses in
the command are included; one-time scratch/device allocation and materialization
remain outside the replay timing. A small report gate requires the requested scenario, executed passing trials and
zero failures/skips/planning issues before timing; process exit alone is insufficient. Each invocation
uses a new external output directory and retains commands, help, source/tool/module
hashes, raw native plans/results and a data/reuse label. A dry run only plans; it
does not establish native correctness or performance.

Synthetic inputs are deterministic correctness witnesses, with independent
anchors and guards/read-only/inactive checks. Some Llama anchors deliberately
use constants. **Synthetic scores are cache-hot diagnostics, never model
speedups or a hardware roofline.** gfx1151 constant data can inflate compute;
working sets at/below32MiB can fit MALL and inflate apparent bandwidth. Even a
larger allocation or requested ring does not prove physical DRAM traffic.
The Llama component's separate A/A/A control also showed9.869% spread; that is
negative/noisy evidence, not permission to relax precision or pick a best run.

For a performance-relevant follow-up use the pack's external NPY+independent
oracle mode, actual captured/model input distributions, matched reuse on both
implementations, and an explicitly requested ring of at least64MiB. Inspect the
native report's **effective** ring count/bytes, full binding footprint, completion
and warnings. Preserve source/parameter/layout/rounding identities and classify
noise under the declared policy. Then confirm on the original whole-model case.
The supplied goldens must implement the exact semantic/numerical contract;
synthetic-generated expected values or a naive incompatible quantized matmul do
not become real-model oracles merely by saving them to NPY.

The source fixtures reuse earlier independent checked experiments. These new
packaging/build products and external-data adapters require their own exact-source
native smoke; older source/BC correctness does not automatically qualify this
composition. Current native smoke disposition and resource/tool blockers are
kept in Beads/external evidence, not replaced by CPU string checks.

Requested ring allocation is not the touched working set: golden buffers are
unused by the measured target, attention accesses only selected pages/layers,
and padding may remain untouched. Verify the actual accessed footprint exceeds
the relevant cache capacity before calling a replay streaming or bandwidth
representative; increase the ring only within the approved memory budget.
