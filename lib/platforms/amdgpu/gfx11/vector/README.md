# gfx11 direct F32 contraction

`dot32_f32_accumulate` owns one lane-local vector32 F32 dot with its supplied
accumulator. Chain groups locally, then call `dot_f32_subgroup_sum` exactly once.
A subgroup result is broadcast; feeding it back into lane-local accumulation
would multiply earlier contributions by32.

After each wave leader writes its partial and the caller completes a workgroup
barrier, one designated writer calls `dot_f32_wave_sum`: ascending wave order,
1..4 waves and one row in a fixed8-row tile. Both direct gate/up and down use
this same core. Caller owns packed formats/addresses, launch/traversal, LDS,
barriers, masking, scales, SITU and stores. No global policy or allocations live
in the motif. The initial expert schedule uses3waves gate/up and2waves down.

Paired SOURCE/bytecode fixtures cover all wave counts, nonzero/chained initials,
exact dyadic anchors, cancellation and tiny normal values. Binary64 reference
products and math.fsum retain an independent oracle; the general absolute error
bound is1e-5+1e-5*S, with every original lane initial counted once plus absolute
products for every contributing group/lane/wave. F32 reassociation/FMA is allowed
within that bound. Compiler-only negative roots reject5waves and row8.

The expert kernels consume F32 activations and register-decoded F32 weights.
NVFP4 reuses its exact existing codec; Q8_0 shares packed access with prefill but
uses F32 multiplication. Prefill's half-rounded product remains separate.
The optional raw gate/up flag exposes scaled projections for stage qualification;
normal FFN passes false and fuses SITU without extra scratch or dispatch.
No whole-model selection, performance or fidelity follows from component proof.
