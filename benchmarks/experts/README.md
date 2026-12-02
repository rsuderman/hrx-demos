# Complete routed experts

The GPT-OSS case uses64tokens,32experts, top4 and width/hidden2880. It compares
original raw MXFP4 expert evaluation with the live public
`llm.ffn.grouped_half.mxfp4_experts_selected` wrapper at its unchanged64 cutoff.
`bench_experts_mxfp4_c64_raw`, `_selected64` and identical-code `_same64` support
matched A/B and A/A with the pinned native `loom-benchmark` tool. Assignments
spread over all32experts. Synthetic deterministic nonuniform logical weights and
inputs have independent raw/rounded original-slot oracles; no checkpoint weights
are shipped.

The complete timed region includes grouping, conversion, biased clipped OAI,
down preparation/projection, scatter, complementary small-launch costs and common
weighted combination. Input initialization, router/normalization, oracle and
readback are outside timing. Build and check
`//benchmarks/experts:mxfp4_c64_<text|bc>_test_module` with the existing
[benchmarking workflow](../../lib/docs/benchmarking.md). Use checked native
interleaved comparisons, representative warmup/batching and the canonical GPU
lease through owned shutdown. Streaming uses
`--input-ring-min-bytes=67108864 --input-ring-count=0`; ring1 is the cache-hot
diagnostic. All32experts touch423014400weight bytes, so one set already exceeds
64MiB; inspect effective ring/byte evidence rather than treating a large unused
binding as proof. Scores describe this region, never whole-model throughput.

`gptoss_model_<text|bc>_test_module` executes the actual configured production
FFN command at64/16/0/reset64. Existing GPT-OSS catalog facts derive configuration
with compact synthetic parameter placement. Nonzero varied residuals, independent
nonuniform down-bias gold, exact inactive rows, full parameter preservation and
bitwise replay cover norm/router/selected-expert/combine/residual wiring. Existing
nonuniform expert subjects retain nonlinear/rounded arithmetic coverage. These
bounded functional checks have no benchmark declarations. Other crossover and
consumer experiments are separate from this retained-cutoff case.
