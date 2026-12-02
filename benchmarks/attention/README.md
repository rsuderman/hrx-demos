# H128 GQA2 attention

`h128_gqa2_complete_text` and `_bc` expose the maintained decoder attention
fixture without copying its provider or independent F64 oracle. `regression`
checks both forms, including causal/paged access, inactive rows, guards and reset.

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
