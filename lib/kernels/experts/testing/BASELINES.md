# Existing expert baselines

`baseline_fixtures.py` authors independent selected-expert scenarios at C1 and
C17. The `baseline_*_fixtures` targets emit checks and benchmark declarations;
link them with `baseline_provider_text` or `baseline_provider_bc`. The provider
closure contains the maintained operations, without fixture copies of their
contraction, reduction, packing or activation bodies.

| Family | Finite profile | Input / weight policy |
| --- | --- | --- |
| indexed | D2048/F768/X128/T8 | split-Q8 activations, independent Q4_K gate/up, Q8_0 down |
| mxfp4 | D2880/F2880/X32/T4 | raw F32 activations, MXFP4 gate/up/down and independent F32 biases |
| gemma4 | D2816/F704/X128/T8 | raw F32, fused Q4_K gate/up, Q5_0 or Q8_0 down |

Every selected expert/channel has meaningful nonuniform encoded data. Four
channel classes bound deterministic setup and independent scalar calculations;
all logical hidden, product and mixed output channels are compared. Selection
includes first/last/middle/repeated IDs, signed/zero slot weights and distinct
per-expert scales. Unselected expert storage remains zero. This periodic synthetic
recipe is a cache-hot component diagnostic, not a model distribution or a DRAM
throughput claim. No checkpoints are required.

For each family, `gate_up_prepared` measures the maintained complete gate/up
provider, including its activation and stores. Indexed inputs are independently
prepared split-Q8 packets; other families consume raw F32. `down_prepared_mix`
measures down plus ordered slot mix from independently prepared hidden inputs.
Indexed hidden inputs are already split-Q8. `down_pack_mix` is the indexed
companion including hidden packing. `selected` includes input packing where
required, gate/up, hidden packing where required, down and ordered mix. Gemma4
down/mix cuts also include a replay-local slot-weight copy and the maintained
expert-scale operation; the read-only fused gate/up tensor aliases intentionally.
The fixture's copy kernel only initializes replay-local slot-weight storage.

Full-active cases declare `bench_<family>[_q<tag>]_<cut>_c<C>`. Scenario setup,
oracle and readback are outside timing; every required pack, copy, scale and
launch in the cut remains inside dispatch replay. Scratch allocation/materialization
is separate from dispatch latency. Outputs are overwritten each replay; no
previous dispatch's hidden output or scaled weights are reused as inputs.

These subjects exclude router selection, normalization, dense branches and
residuals. They prove a selected-expert computation, not a full routed FFN.
`routed/subjects.py` separately declares sparse selected Q4/Q4/Q8 public-operation
and prepared-down anchors. Existing routed format-pair/down/wire/activation tests,
larger-K profile tests, MXFP4 stage/codec tests and Gemma4 adapter tests retain
their distinct contracts. The dense indexed subject does not claim every format
pair or dimension; the larger-K profile does not admit every down encoding.

Run correctness against both provider representations with the pinned
`loom-test`, including access sanitization, before bounded `loom-benchmark`
replay. Follow `lib/docs/benchmarking.md` for matching tools, correctness report
validation, reuse policy and native artifact receipts. Production providers and
model selection are unchanged; component results imply no model adoption or gain.
