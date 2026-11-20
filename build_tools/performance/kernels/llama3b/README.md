# Llama3.2-3B compatible fused FFN

The observed expensive kernel is already fused:
`@llm.projection.q4k_compat_swiglu` with R128/K3072/N8192, active19 or128.
`@compatible_gated.complete_cut` measures residual-add, RMS(epsilon1e-5), compatible
Q8 packing and that fused kernel together. It is not the obsolete three-dispatch
versus fused comparison and contains no new four-row production optimization.
The Q8 ABI uses3456bytes/row and the **original logical active count** determines
compatible MMQ metadata rounding. Do not substitute a canonical-Q8 or F16-MMA path.

The two synthetic scenarios and oracle blocks are retained from an independently
SOURCE/BC-checked model-shaped fixture. A compact extracted initializer retains
its independent logical packed encoding; the complete-cut oracle does not read
production packed/dequantized values. Guards, read-only inputs and bitwise
inactive preservation remain. These anchors are a correctness witness, not
realistic data: their constant patterns can inflate gfx1151 timing.

```bash
# Set paths to the existing sole SDK owner's tools/wrapper, and coordinate its
# maintained shared GPU lease. OUT must be new and outside the checkout.
bash build_tools/performance/kernels/llama3b/run.sh "$OUT" smoke
KERNEL_FORMAT=bc bash build_tools/performance/kernels/llama3b/run.sh "$OTHER_OUT" smoke
bash build_tools/performance/kernels/llama3b/run.sh "$TIMING_OUT" benchmark
```

Build labels are `//build_tools/performance/kernels/llama3b:module_text` and
`:module_bc`. Exact checked scenarios:

- `@compatible_cut_r128_k3072_n8192_active19`
- `@compatible_cut_r128_k3072_n8192_active128`

Each benchmark appends `.benchmark`. Default `KERNEL_FORMAT=text`; `bc` exercises
the same member closure. `KERNEL_TIMEOUT_SECONDS` defaults120 per native execution;
the SDK owner must also enforce the admitted campaign-wide budget. Timing has
five repetitions, batch1, ring1 by default. No inter-arm or model gain is inferred.

## External data and independent goldens

Set `LLAMA3B_DATA_DIR` to an external directory with subdirectories `active19`
and `active128`. Each contains **flat little-endian C-order NPY** files:

| File | Descriptor and elements |
| --- | --- |
| lhs.npy, rhs.npy | `<f4`,393216 each |
| gamma.npy | `<f4`,3072 |
| gate.npy, up.npy | `|i1`,14155776 each; exact canonical Q4_K weight bytes |
| golden.npy | `<f4`,1048576; oracle output for the exact compatible full cut |

Each subdirectory must contain `provenance.json` with `format_version:1`, nonempty
`data_origin` and `oracle` descriptions, and `files` mapping every NPY basename
to its full SHA256. Header, size/hash and finite active golden values are checked
before generation. Use actual independent MMQ-compatible oracle values, including
F16-rounded scale/sum metadata at active19/128; ordinary dense-Q4 math is not an
interchangeable oracle. The goldens are read-only inputs to a VM copy oracle;
they are not generated from target output. Output guards and the inactive suffix
remain bitwise-checked at the existing atol/rtol1e-4 policy.

External mode requires `LOOM_LINK` from the same SDK. It writes an external check
module and merges it with the live production-provider pack. Packing and scratch
stay inside the actual target subject. The golden buffer is an unused actual
argument and read-only oracle input; staging/readback/oracle are outside timing.
Actual benchmark names are `@llama3b.realistic.active19.benchmark` and
`@llama3b.realistic.active128.benchmark` (case names omit `.benchmark`).

```bash
LLAMA3B_DATA_DIR="$REAL_INPUTS" LLAMA3B_RING_MIN_BYTES=67108864 \
  bash build_tools/performance/kernels/llama3b/run.sh "$REAL_OUT" benchmark
```

A ring minimum is accepted only with external-data benchmark mode and must be
at least64MiB. Check the effective native ring/footprint; do not label a request
for a streaming ring as proven bandwidth or whole-model speedup. Retain the
separate noisy A/A/A result and use matched repeated measurements and model
confirmation before accepting any improvement.
