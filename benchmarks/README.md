# Isolated hot-region benchmarks

Keep benchmarks by the code region they exercise, not by model. Cases record the
model, tensor role and geometry that motivated coverage; equivalent workloads
reuse a case. These are complete-operation regression subjects, not model
throughput measurements. Model onboarding and occasional end-to-end confirmation
remain separate from routine affected-region checks.

[Projection](projection/README.md) compares the live shared projection route with
one frozen Loom-fun reference. Use the pinned HRX tools and existing workflow in
[lib/docs/benchmarking.md](../lib/docs/benchmarking.md). Keep generated fixtures,
weights, native reports and private build state outside the source checkout.

[Attention](attention/README.md) reuses the maintained H128 GQA2 complete-operation
subjects and independent oracle for newly visible provider routes.

[Experts](experts/README.md) compares complete raw and selected grouped MXFP4
expert evaluation at the GPT-OSS64-token boundary, including preparation,
grouping, complementary launch guards and scatter.
