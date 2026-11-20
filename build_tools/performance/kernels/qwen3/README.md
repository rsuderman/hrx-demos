# Qwen3-0.6B H128 attention boundary

This pack reuses an independently checked padding-control fixture: QH16/KVH8,
H128, one active query in a physical128-row bank, visible contexts128/191/254.
The physical cache here is the original two-layer,256-position fixture, with
nonzero origins and a four-page map. It is not a replacement whole-model/C2048
memory benchmark. Production attention comes from the live shared decoder source.

`@decoder.padding.baseline` launches the original128-row attention grid.
`@decoder.padding.compact` launches one active row **plus the complete required
inactive-output clear**. Both preserve output publication. The compact control
is fixture-only, not a model routing optimization or a split-context algorithm.
This measures the actual attention/clear boundary, not dispatch count. An inactive
row does not scan the KV history; the active core still traverses it serially.

Build labels: `//build_tools/performance/kernels/qwen3:module_text` and `:module_bc`.
The synthetic cases are `@decoder.padding.ctx{128,191,254}.{baseline,compact}`;
benchmarks are `@bench_ctx{128,191,254}_{baseline,compact}`. Exact copied fixtures
retain independent F64 softmax anchors, GQA head mapping, origin/map checks,
read-only inputs, bitwise inactive zeros and guards; active atol1e-5/rtol0.
Two command definitions are public only to allow external-data check modules to
call the same subjects. No production attention math or scheduling is changed.

```bash
# Caller supplies BAZEL, LOOM_TEST and LOOM_BENCHMARK from the existing sole SDK,
# owns the maintained shared GPU lease, and chooses new external output dirs.
bash build_tools/performance/kernels/qwen3/run.sh "$OUT" smoke
KERNEL_FORMAT=bc bash build_tools/performance/kernels/qwen3/run.sh "$OTHER_OUT" smoke
bash build_tools/performance/kernels/qwen3/run.sh "$TIMING_OUT" benchmark
```

The script selects only the three baseline attention subjects. The compact cases
remain available for explicit historical control checks; their previous result
was negative and they are excluded from the default iteration loop.

Default timing is batch1/ring1 with five repetitions, explicitly cache-hot and
synthetic. Constants and the small attention footprint can inflate gfx1151 results.
`KERNEL_TIMEOUT_SECONDS` bounds each execution (default120); the owner also enforces
the approved total campaign bound. No comparison or model gain is inferred.

## External inputs and oracle

`QWEN3_DATA_DIR` contains `ctx128`, `ctx191`, `ctx254`. Each holds flat little-endian
C-order NPY plus `provenance.json` (`format_version:1`, nonempty `data_origin` and
`oracle`, `files` mapping each NPY basename to SHA256):

| File | Descriptor and elements |
| --- | --- |
| epoch.npy | `<i4`,12; count1 at element3 and position(context-1) at element4 |
| map.npy | `<i4`,8; elements2..5 permute the four physical pages0..3 |
| query.npy | `<f4`,262144; first2048 active values finite |
| cache.npy | `<f2`,1048592; two-layer physical KV bank including its original byte origins |
| golden.npy | `<f4`,262144; independently evaluated full output, finite active values and exact inactive zeros |

The imported data must use the same F16 KV/GQA/causal/map/scale1/sqrt128 contract.
The full golden is supplied independently, copied by a VM oracle outside timing;
it is read-only and unused by actual attention. Input/output guards and numerical
bounds remain. Actual scenarios are `@qwen3.realistic.ctx{128,191,254}.{baseline,compact}`,
with `.benchmark` appended for benchmark names. Both original and compact clear
costs stay inside their respective subjects.

```bash
QWEN3_DATA_DIR="$REAL_INPUTS" QWEN3_RING_MIN_BYTES=67108864 \
  bash build_tools/performance/kernels/qwen3/run.sh "$REAL_OUT" benchmark
```

External mode also requires `LOOM_LINK` from the matching SDK. A requested ring
must be at least64MiB and is accepted only with external-data benchmark mode.
Inspect effective ring/bytes, aliasing and warnings. External data and ring size
alone do not prove model residency, hardware utilization or an end-to-end gain.
