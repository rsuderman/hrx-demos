# Checked attention subjects

These fixed subjects invoke the maintained complete F32 row or gfx11 H256 wave64
attention provider. They add no production algorithm, numerical policy, selection
route or tuning parameter. Geometry reach is distinct from checkpoint admission,
executed model selection and model throughput.

| Family | Fixed local contract | Finite recipes |
| --- | --- | --- |
| `f32` | H128, QH16/KH8, physical17, C192/P192, ordinal1 of two layers, control12/map8/cache16 byte origins, page permutation `[2,0,1]` | `(active, position)` = `(1,0)`, `(1,62)`, `(3,63)`, `(1,64)`, `(1,126)`, `(1,127)`, `(1,128)`, `(17,175)`; complete and repeat controls at first/third/last |
| `dense` | H256, QH8/KH2, physical17, C192 contiguous K/V, tile16/WG256/wave64 | `(active, position)` = `(1,0)`, `(3,63)`, `(17,127)`, `(1,190)`, plus exact uniform-score `(3,0)` |
| `spans` | Same H256 policy, physical32, C192/P192, capacity3 spans, native resident-row table and distinct per-resident page maps | The four dense counts/positions with packed begins1/2/1/3; two resident spans `(3,63,begin1,row1)` and `(2,127,begin8,row0)`; exact uniform-score `(3,0,begin1,row0)` |

Each H256 recipe has prepared, complete and checked double-complete commands.
`programs.loom` contains only launch composition over existing providers.
Prepared F32 includes full QK/context/PV/stores and existing inactive output zeros;
prepared H256 includes staging, all barriers, causal QK/max/mass/PV/half recurrence,
prepared gate and stores. The spans provider also reads actual span/row bindings.
Prepared H256 leaves inactive output untouched.

Complete F32 adds maintained Q/K RMS/NEOX preparation and F16 KV publication.
Complete dense/spans adds maintained attended-output clear, Q/gate preparation,
Q/K norm/NEOX rotation and KV publication before attention. These cuts start from
projected activations: input/output projections and the outer residual/FFN are
excluded. The prepared buffers/cache are externally observable. Both complete
and prepared use the same immutable input recipe; each complete invocation
rewrites identical cache slots. Double-complete controls prove repeat safety on
the same buffers without advancing epoch/state. Complete replay includes all its
clear/preparation/publication dispatches; no reset or overhead is subtracted.

`fixtures.py` implements independent host mathematical RMS/rotary/softmax and a
separate typed H256 block recurrence. H256 nonuniform Q/K and sparse V witnesses
isolate half probability/PV and full64/tail16 numerator updates without assuming
arbitrary WMMA internal product ordering. A uniform count3 sparse-V witness checks
output bits that distinguish half-reciprocal/product from F32 division followed
by a cast. F32 output retains the stricter absolute `1e-5` anchor; other numerical
checks retain the existing `0.002` absolute/relative bounds. H256 also compares
actual output to an independent F64 logical attention anchor.

Checks observe every output, prepared buffer and whole persistent cache. Readonly
inputs/metadata, all allocation guards, untouched cache regions/other layers,
F16 V publication and inactive/gapped output are bitwise checked. Every recipe
poisons future cache positions beyond its maximum visible prefix with NaNs.
Multiquery logical future positions within that prefix contain finite authored
values; each query is compared to its own causal reference. Inactive query/raw
rows are poisoned. Out-of-domain descriptors are not injected into unchecked
`index.assume` interfaces.

Build with the normal task-owned Bazel/venv environment from
[build tools](../../../README.md). Provider members are merged exactly once in
`provider_text.loom` or the serialized `provider_bc.loombc`. The same checked
recipes consume each separate provider representation:

```sh
"$BAZEL" build --config=opt --features=-thin_lto \
  //build_tools/performance/kernels/attention:f32_text \
  //build_tools/performance/kernels/attention:f32_bc \
  //build_tools/performance/kernels/attention:dense_text \
  //build_tools/performance/kernels/attention:dense_bc \
  //build_tools/performance/kernels/attention:spans_text \
  //build_tools/performance/kernels/attention:spans_bc
```

The paired `f32_{text,bc}_test`, `dense_{text,bc}_test` and
`spans_{text,bc}_test` targets also use separately merged providers through the
maintained hardware-test helper. Text/BC identifies the provider input form;
the helper's final test module is serialized in either case. For direct SOURCE
execution select `f32_text.loom`, `dense_text.loom` or `spans_text.loom`; direct
bytecode execution selects the corresponding `_bc.loombc` file.

After building, take the established shared GPU lock and run the pinned tool:

```sh
"$LOOM_TEST" "$module_dir/spans_text.loom" \
  --device=amdgpu --target=amdgpu:gfx11-generic --sanitizer=access
```

Require positive passing trials and expectations, no skips or planning issues;
process exit or a dry run alone is insufficient. Python oracle witnesses use the
standalone task venv:

```sh
"$LOOMIFY_TEST_PYTHON" -I -m unittest discover \
  -s build_tools/performance/kernels/attention -p '*_test.py'
```

Representative checked replay commands follow the existing
[benchmarking workflow](../../../../lib/docs/benchmarking.md). Select
`@bench_attention_f32_a3_p63_prepared` and `_complete`,
`@bench_attention_dense_case1_prepared` and `_complete`, or
`@bench_attention_spans_case4_prepared` and `_complete`:

```sh
"$LOOM_BENCHMARK" "$module_dir/spans_text.loom" \
  --benchmark=@bench_attention_spans_case4_complete --sample=0 \
  --device=amdgpu --target=amdgpu:gfx11-generic --scenario-correctness=true \
  --measure=dispatch_complete --batch-size=1 --input-ring-count=1 \
  --iterations=10 --min-time-ms=100 --max-batches=1000 \
  --output-format=jsonl --output="$external_results/replay.jsonl"
```

Allocation, recipe materialization, oracle and readback are outside dispatch-complete
timing. This deterministic ring1 replay is a cache-hot component diagnostic,
not a streaming/bandwidth/roofline or model-speedup claim. Prepared and complete
cuts measure different work; their ratio is not an optimization gain. Keep native
compile/dispatch evidence, actual checked trials, source/tool hashes, effective
reuse and score variability in the external task record. No real-model sweep is
implied while production remains unchanged; any future production arithmetic or
selection change retains its own affected-model qualification gates.
