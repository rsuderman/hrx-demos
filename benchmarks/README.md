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
