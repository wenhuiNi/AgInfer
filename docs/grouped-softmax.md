# Grouped BF16 softmax

`select-algorithms --grouped-softmax` selects four warps per CTA only for the
small-row BF16 materialized attention form (Q50/K1018). Compilation consumes
the resulting fixed algorithm file without an additional flag. Prefix Q968
and F32 vision retain the original single-warp form: prefix's grouped candidate
was numerically correct but regressed in the local kernel experiment.

One warp still owns one row. Lane-to-key mapping, finite mask fill, BF16 score
scaling and probability rounding, exp and XOR-shuffle reduction order are
unchanged. Four independent rows now share a CTA; no cross-warp reduction or
shared-memory communication is introduced. QK/PV algorithms, score workspace,
GQA layout and output layout remain unchanged. This is not FlashAttention or
an online-softmax approximation.

The 192-byte `AIRAT3` payload explicitly selects the four-warp form (major3,
minor0); its other fields match `AIRAT2`. It is legal only for library-backed
BF16 variants. Old `AIRAT1`/`AIRAT2` payloads, kernel symbols and launch shapes
remain supported; changing the launch shape of an old AIM's embedded kernel
would not be safe. Prepare resolves the selected symbol and fixed launch once.
There is no runtime tuning or fallback. The low-level Q968 grouped form remains
available for experiments but is not selected by the public switch.

CPU gates cover canonical parsing, illegal vision/legacy combinations and
algorithm-report compatibility. Local GPU gates compare old/new outputs on
both lengths, pad-mask holes, fully masked rows, mask changes/restoration,
Graph replay and a deliberately ignored-mask negative control. The timing
fixture uses eight independent original-score buffers per Graph; upload and
download are outside timing. Synthetic scores are only a local kernel test.
Real-input full-model parity and paired E2E timing remain separate gates;
small local improvements do not establish an E2E gain.

## Prefix uniform-row folding: parity verified, speedup unproven

The single-warp Q968 kernel can fold a fully masked query row: finite mask
fill makes all 968 in-range exponentials exactly one and the padded ones
zero, so it writes BF16(1/968) directly. This skips only score reads, exp and
reduction within that softmax row. QK/PV, all physical query/key lengths,
camera inputs, output layout and normal-query arithmetic remain unchanged.
Mask values are evaluated for each invocation, not baked into the artifact.
The symbol/ABI remains compatible because the output semantics are identical.

Local GPU contracts pass against the existing grouped reference, including
masked NaN/Inf raw scores, all-masked inputs, mask changes/restoration and
Graph replay. A separate real-input pi0.5 check compared the original prefix
kernel with the folded kernel using the same AIM, other kernels, algorithms,
inputs and Graph-on policy. The diagnostic bound 17 prefix sites; both arms
had 4398 Graph nodes. Original-input, changed-token-mask, restored-input and
output-poison checks passed with bit-identical outputs and zero fallback.
The changed input changed the output, and restoring it restored the output.

The single diagnostic round used 12 Enqueues including warmups, three
AB/BA/AB timing pairs and changed/restored-input checks. Baseline/folded
latencies were 49.7828/50.1188, 50.0798/49.7517 and 49.7884/50.1153 ms.
Pair directions varied: **no independent model speedup was established**.
These historical results are not a benchmark of the latest optimized model.

The accepted local AOT baseline already contains this folded kernel. Landing
the implementation, regression tests and this evidence aligns tracked source
with that baseline; it is not a newly measured performance improvement.
Heavy model artifacts and diagnostic harnesses remain outside Git. No GPU
rerun was performed for this source/documentation reconciliation.
