# Shared-weight call interleaving

`compile --interleave-shared-calls` is an opt-in offline scheduling policy.
It places corresponding sites of independent calls near each other, making
shared-weight cache reuse possible. It does **not** batch GEMMs, change tensor
shapes or arithmetic, introduce copies, prune inputs, or replace algorithms.
The runtime receives the usual static command stream and has no new scheduler.

The compiler matches 2..8 contiguous leaf invocations of the same function,
with identical static sites and immutable linear weights resolving to the
same constant identities. The function name is an equality key for the same
program body, not a model-ID whitelist. A function with dynamic weights,
cross-invocation input dependencies, nested calls, unknown/stateful operations,
or an intervening unrelated invocation is not selected. Partial/in-place
commands and unknown provider ABIs are also left unchanged.

The pass runs after dead-command elimination. Each selected `CommandPlacement`
receives a nonnegative `scheduling_priority`; source anchors and fused coverage
remain unchanged. The existing operand/state dependency sorter always takes
precedence over the priority. The same hint survives constant folding and
constant widening, and command-level liveness is replanned before serializing
the final stream. Reordering commands while retaining old arena offsets is
not a supported operation. Peak temporary memory can increase.

The candidate build records policy
`independent-shared-constant-calls.layer-major.v1`, selected invocation IDs and
the prioritized command count **before constant folding**. The actual command
order and recomputed allocations are bound by the existing command/memory
digests; this scheduling receipt is not a fidelity or cache-counter claim.

`tests/test_call_interleave.py` covers deterministic ordering, command/payload
preservation, increased overlapping liveness, dependency precedence and
negative dispatch cases. Synthetic names/inputs are contract tests, not
cross-model performance evidence. Real model acceptance must compare identical
inputs, arithmetic and Graph policy, including changed-input/restored replay.
No performance gain follows merely from selecting the policy.

## Initial full-profile pi0.5 check

One RTX 5090 check used the accepted nonquantized F32-QKV candidate as baseline:
three 224×224 images, prefix 968, suffix 50 and ten denoising steps. The compiled
artifacts had identical weights, source program, fixed algorithms, AOT module
and complete multisets of command payloads/operands. Only command order and
temporary allocation changed. The pass prioritized 1887 pre-fold commands in
three invocations. The final stream remained 2911 commands / 4155 Graph nodes;
arena increased from 112,230,400 to 121,667,584 bytes, workspace stayed 14,992,384.

With Graph on for both arms, original and changed-mask actions were bit-identical
to baseline; repeat/restore/poison checks passed with zero fallback. Official
action cosine/max/p99 were 0.999996354354 / 0.003939121962 / 0.003015001118,
passing the unchanged gates. The short AB/BA model pairs were respectively
51.341824 / 51.063297 ms and 51.176640 / 51.379200 ms (baseline / candidate).
The mean difference was only -0.038 ms, with one pair slower: **no reliable model
speedup is established**. Ten total Enqueues were used, not a percentile study.
The policy remains opt-in and does not replace the deployment baseline. No
hardware-counter evidence of increased cache reuse or cross-model benchmark
is claimed. The separate opt-in [row-packed GEMM form](packed-linears.md)
now has its own copy-inclusive model acceptance; it does not change these
interleaving-only results.
