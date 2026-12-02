# Per-head wide decode checks

The shared gfx11 wide backend ports the per-head U16 traversal from
`gen_llm.py::attention_text` at loom-skills revision
`9df25ce99b1ea7c9ad5c4a1ead3a2e6d57459f5a`. It uses one Wave32 per query head,
block butterfly sums, block-max rescaling, ordered F32 value FMA and a separately
named global-max two-pass combine. Existing sequential merge policies remain
unchanged. Qwen singleton H256/QH8/KH2 callers select this evaluator;
other geometries retain their native paths.

The Qwen adapter preserves its span/row records and 64-position cache pages.
Masked keys and values are not loaded. Every consumed partial is overwritten,
including an empty interval inside the active partition count. The combine owns
full C1 publication and zeros rejected/empty work without stale operand reads;
other static shapes retain clear plus native WMMA. Prepared sigmoid factors are
multiplied once. The caller retains query/KV preparation and persistent state.

`qwen_q{8,16}_{paged,dense,long}_{component,evaluator}_{text,bc}_test` checks
independent F64 logical anchors, raw partials, dirty state, allocation guards,
nonuniform gates and invalid packets with access checking. Paged controls use
unequal logical/physical capacities and reversed maps; dense65 checks a physical
tail. The long2049 raw case checks the neutral record at consumed part63/P64.
QH16 evaluator checks compose the private backend directly, without selecting it
in normal operation. `qwen_native_q16_{text,bc}_test` checks that normal fallback.
`qwen_native_c4_{text,bc}_test` retains the native finite oracle/budget, adapting
only packet routing and the complete evaluator's inactive-row zero definition.

`qwen_prepared_{long,short_single,short_hot,short_streaming}_module_{text,bc}`
exports matched analytic Q0 baseline/candidate benchmarks. The candidate includes
private partial storage and both actual submissions. Caller query/KV preparation
is outside this cut; these are operation fixtures, not model throughput proof.
Actual model selection/state/reset/serving and other wide consumers require
separate qualification. The H512 body parameter has no qualification from these
H256 fixtures alone.
