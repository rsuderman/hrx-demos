# Per-head wide decode checks

The shared gfx11 wide backend ports the per-head U16 traversal from
`gen_llm.py::attention_text` at loom-skills revision
`9df25ce99b1ea7c9ad5c4a1ead3a2e6d57459f5a`. It uses one Wave32 per query head,
block butterfly sums, block-max rescaling, ordered F32 value FMA and a separately
named global-max two-pass combine. Existing sequential merge policies remain
unchanged. Qwen singleton H256 callers satisfying the structural admission contract below
select this evaluator; other geometries retain their native paths.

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
QH16 evaluator checks exercise the selected normal operation.
`qwen_native_q24_{text,bc}_test` checks the remaining native fallback.
`qwen_native_c4_{text,bc}_test` retains the native finite oracle/budget, adapting
only packet routing and the complete evaluator's inactive-row zero definition.

`qwen_prepared_{long,short_single,short_hot,short_streaming}_module_{text,bc}`
exports matched analytic Q0 baseline/candidate benchmarks. The candidate includes
private partial storage and both actual submissions. Caller query/KV preparation
is outside this cut; these are operation fixtures, not model throughput proof.
Actual model selection/state/reset/serving and other wide consumers require
separate qualification. The H512 body parameter has no qualification from these
H256 fixtures alone.

## Grouped padded and scaled singletons

`shared_*_{text,bc}_test` covers the separate H256/H512 grouped evaluator for
Gemma4, Gemma3 and Spark. It shares each KV load across up to four query heads,
keeps F32 query/partial/output arithmetic and reads F16 cache planes at explicit
strides and origins. Signed count/base admission selects one active row. Native
fallback preserves the caller's other count policies and bulk operation.

The complete adapter checks windows and page mapping, defines every inactive
output row, and applies Spark's sigmoid factor once after normalization. Tests
cover all nine Gemma4 head geometries, short and long contexts, larger output
capacities, poisoned inactive inputs, exact guards and unsupported width/stride
admission. Existing direct split-operation arguments remain supported.

The actual Gemma3/Spark command fixtures additionally cover preparation,
publication, projection, local/global attention and dependent page-boundary
steps with repeated fresh state. Gemma4 materialization checks reparse both
SOURCE and bytecode for all admitted profiles and shared-cache read roles.
These checks make no model-throughput claim. Historical W2/W3 region scores
remain tied to their original operations; the newly selected wrapper has no
new performance score.

`qwen_q24_k4_{paged,long,dense}_{text,bc}_test` extends the same independent
normal-operation oracle to the actual dense27B head geometry. The generator's
optional KV-head argument defaults to two, preserving prior input banks.
Paired SOURCE checks remain manual and bytecode checks run by default.
The bounded Qwen block helper's `--attention-only` mode uses the unedited
production attention command with an exclusive neutral final FFN provider.
It reflects only the seven actual attention tensors and validates page feedback
and replay for the admitted dense/MoE geometry tuples. This tests attention
composition and state ownership; it does not certify FFN or whole-model serving.

## Structural Qwen admission

The singleton H256 span adapter admits positive `QH <= 32`, `KH <= 4`,
exact `QH % KH == 0` and `QH / KH <= 8`. This preserves the existing backend
head bounds and its qualified 32–256 thread launch envelope. It also requires
packed F16 KV stride, coherent query width and cache capacity in 1–262144.
All span/header/map/origin validation and the native bulk fallback remain.
The earlier 8/2, 16/2 and 24/4 names record concrete qualification; they are
not backend mathematical restrictions. The 24/2 control still uses native WMMA
because its ratio exceeds eight.

Maintained fixtures cover actual 4B 16/4 paged, long and dense cases plus
structural 1/1 and 32/4 paged edges in SOURCE and bytecode with access checking.
Actual attention-only validation uses descriptor/layout coherence and a total
512 MiB parameter/buffer/scratch admission budget; it does not load whole FFN
banks or claim full-model or Serve correctness. Untimed newly admitted shapes
carry no inherited performance score.
