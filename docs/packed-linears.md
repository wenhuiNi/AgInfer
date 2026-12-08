# Shared-weight row-packed linears

`compile --packed-linears FILE` opts into a fixed row-packed linear form. It
combines independent inputs sharing immutable weights **and bias** into rows
of one GEMM, then copies each output back to its planned tensor. It is not
quantization, strided-batched GEMM, or merely shared-call interleaving. It
currently cannot be combined with `--interleave-shared-calls`.

The compiler reuses the independent, pure, contiguous leaf-call proof in
[shared-call interleaving](shared-call-interleaving.md). Corresponding linear
sites must have identical original payloads and shared constant expressions;
dynamic/different weights or biases, partial offsets and dependent calls do
not qualify. The normal dependency sorter remains authoritative and liveness
is replanned. No model name or layer index selects the provider. Each requested
shape must match an eligible group or compilation fails.

## Offline selection and execution contract

The JSON file has exactly `schema: "aginfer.packed-linear-algorithms.v1"` and
`payloads`: 1..32 canonical lowercase hex strings, each encoding one 256-byte
`aginfer.providers.packed_linear.PackedLinearPayload`. Duplicate batch/problem
keys are refused. Construct a payload from an independently AlgoCheck-validated
`CublasLtLinearPayload` with total M equal to batch times per-input rows:

```python
packed = PackedLinearPayload(batch, validated_total_rows_linear)
selection = {
    "schema": "aginfer.packed-linear-algorithms.v1",
    "payloads": [packed.to_bytes().hex()],
}
```

`aginfer_cublaslt_select --check-fixed` performs that AlgoCheck without any
search: each `AGINFER_LT_SELECT_V1` request line carries nine trailing
algorithm configuration fields, which must reconstruct exactly and pass
AlgoCheck within the declared workspace limit. The result reports the exact
workspace for that M; a refusal is final, never a heuristic substitute.

This is a fixed-payload input, not an autotuner or numerical certification.
Changing M requires fresh offline AlgoCheck, copy-inclusive boundary timing
and model acceptance; copying an original payload and guessing its workspace
is not valid. Compute mode and library version must match the original form.
The build receipt stores payloads and group count with `model_validation:
"not_run"`; model evidence is separate.

The envelope is SM89, F32/BF16, batch 2..8, per-input M 1..2048, total M
at most 8192, N/K at most 32768, inner alignment at most 256 bytes, inner
workspace at most 64 MiB and padded packed tensors at most 256 MiB. A shape
inside those bounds still needs a valid exact cuBLASLt algorithm. This is not
a claim of performance or E2E coverage throughout the envelope.

The wire format is a 64-byte little-endian header followed by the existing
192-byte cuBLASLt payload. Header fields are magic `AIBLM1\0\0` at offset 0,
u16 major/minor 1/0 at 8/10, u32 batch at 12, u64 per-input rows at 16, u64
total workspace bytes at 24 and 32 zero reserved bytes. Provider/tag/ABI are
1 / cuBLASLt matmul / 1.0. Operand order is B input reads, shared weight read,
shared bias read, B output writes. Inputs/outputs are dense row-major;
weights are `[N,K]`, bias `[N]`, and the computation is `X @ W.T + bias`.

For minor version 0, caller-owned workspace is 256-byte aligned and exactly the declared size.
Packed X starts at zero; packed Y starts after the 256-byte-rounded total X
bytes; inner GEMM workspace follows the rounded total Y bytes. Only the inner
workspace bytes are passed to cuBLASLt. The provider validates device ownership,
sizes, alignment, access and all output/workspace aliasing before binding.
Prepare resolves descriptors and checks architecture, library version and the
fixed algorithm. Execute only issues B D2D copies, the prepared GEMM and B D2D
copies on the caller stream. There is no allocation, heuristic search, weight
repacking, synchronization or JIT in Execute. Capture retains stable addresses.

## Direct contiguous rows (payload minor version 1)

`PackedLinearPayload(batch, linear, direct_io=True)` uses the **same inner
GEMM** but requires inputs and outputs to already occupy consecutive slices.
The header minor version at offset 10 becomes 1; no other reserved fields are
repurposed. Its workspace is exactly the inner GEMM workspace, including zero
when the fixed algorithm needs none. Old minor-0 packages keep their copies;
older runtimes refuse minor 1 instead of interpreting it as the old form.

The offline planner coallocates each input group and output group into separate
arena blocks. Every slice must have a byte size divisible by 256. The whole
block is reserved from the earliest member write to the latest member use;
not-yet-produced and already-consumed slices cannot be lent to another command.
Members retain distinct SSA roots, tensor sizes and operands, with contiguous
offsets. Producers and consumers use those planned addresses directly. This
is layout planning, not an in-place alias between live tensors.

Only complete equally-sized temporary roots qualify. External inputs, terminal
outputs, state, byte-offset slices, repeated roots, roots shared between groups,
and non-256-byte arena alignment are refused. These conservative constraints
are explicit limitations, not implicit fallback. Each liveness replan derives
the same grouping from the direct payload, including after constant folding.
Prepare verifies every neighbor address and retains the existing device, extent,
overlap and inner GEMM alignment checks. It does not infer direct mode from
accidentally adjacent buffers. The prepared direct Execute has no pack/unpack
copies; only the fixed GEMM runs. No kernel arithmetic, weights or input profile
changes are implied by this form. Model acceptance is recorded separately below.

Public tests cover Python packing/liveness/refusals and CPU wire parsing
(including no-CUDA builds). GPU cases cover F32 batch 2/3/8 and BF16 batch 2
with M50, nonzero bias, full bitwise output, captured replay, changed input,
restore and malformed bindings. Synthetic inputs are contract tests, not
calibration data. Heavy AIMs, real inputs and performance harnesses stay local.

## SM89 direct down + attention output acceptance

The [combined direct selection](../examples/pi05-vision-direct-down-attn.sm89.json)
(cuBLASLt 120805) batches the 27 vision down and 27 attention-output groups.
Each group keeps its original M256 algorithm and `--check-fixed` supplied the
M768 workspace. Down (N1152/K4304) keeps FAST_TF32 algorithm 21, tile 20, split-K 7,
reduction 1, stage 9 and needs 216 bytes (M256 needed 72). Attention output
(N1152/K1152) keeps algorithm 21, tile 15, split-K 1, reduction 0, stage 12
with zero workspace at both M.

Both arms used the same SM89 CUBIN, weights, original fixed selection, Graph
on and the full three-camera profile; the candidate only adds
`--packed-linears`.

| Metric | SM89 baseline | Direct down + attention output |
|---|---:|---:|
| Commands per Enqueue | 2911 | 2803 |
| Graph nodes | 4164 | 4002 |
| Arena bytes | 112,230,400 | 126,943,232 |
| Workspace bytes | 14,992,384 | 14,992,384 |
| A/B pair, median of 10 Enqueues, ms | 77.744 | 74.955 |
| B/A pair, median of 10 Enqueues, ms | 79.976 | 76.303 |

Mean of medians went from 78.860 to 75.629 ms, about **4.1%** lower. Both
pair directions improved by more than the same-arm spread (2.23 ms baseline,
1.35 ms candidate). This is one short round on an unlocked GPU that also drives
the desktop: one baseline Enqueue (72.67 ms) was faster than every candidate
Enqueue, so no tail-latency gain is claimed. The candidate's action output is
bit-identical to the baseline (SHA-256 `0cad3e0d…`); official action gates
(cosine 0.9999940 / max 0.00421 / p99 0.00387), repeat, changed input, restore,
output poison and Python/C++ runner equality passed, with zero fallback.
Intermediate-boundary gates are not exported by the AIM and were not checked.
