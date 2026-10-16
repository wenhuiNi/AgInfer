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

The envelope is SM89 or SM120, F32/BF16, batch 2..8, per-input M 1..2048, total M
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

## First full-profile pi0.5 acceptance

Only the 27 shared vision down groups were selected: three M256/N1152/K4304
F32 linears become M768, retaining FAST_TF32 and original algorithm 21,
tile 20, split-K 9, reduction 1, stage 9. This preserves the existing widened
F32 vision path; it does not silently turn a BF16 path into F32. The new inner
workspace is 216 bytes. Both arms retain all three 224-square cameras, prefix
968, suffix 50 and ten denoising steps. Source program, weights, original fixed
selection and AOT module identities are unchanged.

| Metric | Baseline | Packed down |
|---|---:|---:|
| Commands / GEMM submissions per Enqueue | 2911 / 1171 | 2857 / 1117 |
| CUDA Graph nodes | 4155 | 4209 |
| Arena bytes | 112,230,400 | 122,224,640 |
| Workspace bytes | 14,992,384 | 16,761,048 |
| Graph-on pair A/B, ms | 49.816864 | 48.833889 |
| Graph-on pair B/A, ms | 50.824577 | 48.882881 |

One lightweight RTX 5090 AB/BA round used ten total Enqueues, including warm,
changed-mask and restored-input checks. Mean latency decreased 2.91%; this is
a short paired observation, not stable tail-latency or SOTA evidence. More
Graph nodes are expected because packing adds copies despite fewer GEMMs.
Original and changed-mask actions were bit-identical to baseline; repeat,
restore and output-poison checks passed, fallback was zero. Original official
action cosine/max/p99 remained 0.999996354354 / 0.003939121962 / 0.003015001118,
passing unchanged gates of cosine >= .99999, max <= .006 and p99 <= .005.
There is no new held-out or second-model certification. The form is opt-in;
all other GEMM shapes remain unchanged.

### Direct down acceptance

The [direct down selection](../examples/pi05-vision-direct-rows.json) differs
from the copy-based down selection only in the explicit minor-1 layout form.
All 27 groups keep their identical inner algorithm. Serialized inspection
confirmed contiguous input/output groups and nonoverlapping live arena ranges
for 3786 values; all other command payloads and logical operands stayed fixed.

| Metric | Copy-based down | Direct down |
|---|---:|---:|
| Commands / GEMMs per Enqueue | 2857 / 1117 | 2857 / 1117 |
| Graph nodes | 4209 | 4047 |
| Arena bytes | 122,224,640 | 135,446,528 |
| Workspace bytes | 16,761,048 | 14,992,384 |
| Graph-on A/B pair, ms | 44.379936 | 44.075840 |
| Graph-on B/A pair, ms | 44.968895 | 44.126816 |

This removes 162 D2D copies per Enqueue, totaling 452,542,464 copied bytes
(twice that amount for logical reads plus writes). Union lifetime reservations
increase total arena-plus-workspace by 11,453,224 bytes, about 10.92 MiB.
Copy-free does not mean a smaller arena. The single short model AB/BA round
improved mean latency from 44.674416 to 44.101328 ms, about **1.28%**.
The prior experiment's different absolute latency is not an additional gain.
Both arms used Graph on, all three cameras and the full original profile.
Original and changed-mask outputs remained bit-identical; original official
action metrics/gates above, repeat, restore and output-poison passed, with
zero fallback and ten total Enqueues. No new held-out certification is claimed.

The preceding eight-boundary Graph microcheck measured 90.386/90.482 versus
81.930/82.008 microseconds, with 8 versus 2 nodes per boundary. This is a
synthetic timing diagnostic, not model accuracy evidence. Ten public GPU
cells (copy/direct across F32 batches 2/3/8, attention-output shape, BF16
batch 2/M50) passed full-output, nonzero-bias and replay/change/restore gates.
CPU wire tests also pass with CUDA disabled. The direct selection is explicit;
the old copy-based recipe is retained for compatibility and comparison.

The public [pi0.5 selection](../examples/pi05-vision-packed-linears.json)
contains **only down**. Pass it as `--packed-linears
examples/pi05-vision-packed-linears.json` alongside the accepted nonquantized
F32-QKV compilation flags and original fixed-algorithm selection. It pins
SM120/cuBLASLt 120803, not a portable library-independent tactic. Other
library versions require fresh offline selection and numerical acceptance.

### Copy-based attention output extension: not promoted

The next isolated experiment added 27 three-input M256/N1152/K1152 attention
output groups. It retained their original FAST_TF32 algorithm 21, tile 17,
split-K 4, reduction 1, stage 9; M768 AlgoCheck required 432 bytes. Synthetic
copy-inclusive Graph boundaries improved from 52.220/52.184 to 37.228/36.858
microseconds. Source, weights, original selection and AOT module stayed fixed.

Against down-only, the model changed from 2857 to 2803 commands, 1117 to 1063
GEMMs per Enqueue, 4209 to 4263 Graph nodes and 122,224,640 to 121,356,288 arena
bytes. Maximum workspace remained 16,761,048 bytes. Original/changed-mask
actions were bit-identical, unchanged official gates passed, repeat/restore/
poison passed and fallback remained zero.

The single Graph-on AB/BA model round measured baseline/candidate
48.902145/47.736607 ms and 47.941185/49.397793 ms. Mean latency was
48.421665/48.567200 ms, about 0.30% slower, with opposing pair directions.
**No model speedup is established**, despite the boundary win. The ten-Enqueue
check was not rerun to seek a favorable result; this form is excluded from the
public selection and does not replace the down-only baseline. The generic
provider still supports an explicit validated selection of this shape. Its
additional public GPU test pins full-output and state/replay correctness, not
a performance guarantee.

### Direct attention output extension

After direct-down acceptance, a separate experiment added the 27 attention
output groups in **direct** form. The new
[combined direct selection](../examples/pi05-vision-direct-down-attn.json)
keeps the exact two previously checked inner algorithms and neither quantizes
nor batches up/projector/QKV. It does not rehabilitate the copy-based result:
the layout/execution form has changed and received its own model check.

Against direct-down, commands/GEMMs changed from 2857/1117 to 2803/1063,
Graph nodes from 4047 to 3939, and arena from 135,446,528 to 126,943,232 bytes.
Workspace stayed 14,992,384 bytes. The larger batched commands also change
topological scheduling and arena reuse; the smaller arena is an observed
plan result, not a universal property of direct layout. Source/weight/AOT
module/original fixed-selection identities remained unchanged.

One Graph-on AB/BA round measured direct-down/combined:
43.862751/43.232834 ms and 43.859425/43.799297 ms. Means were
43.861088/43.516066 ms, about **0.79%** lower. Both pairs improved, but the
second margin was small; no stable percentile gain is established. Do not
subtract absolute times from older runs. Original and changed-mask actions
were bit-identical, original official gates and repeat/restore/poison passed,
fallback was zero, and the candidate submitted 5×1063 GEMMs over five of the
ten total Enqueues. Full profile and precision were unchanged; this adds no
held-out or second-model certification. The preceding synthetic copy/direct
Graph microcheck was 37.178/30.716 and 37.110/30.804 microseconds per boundary.

Public tests cover Python packing/liveness/refusals and CPU wire parsing
(including no-CUDA builds). GPU cases cover F32 batch 2/3/8 and BF16 batch 2
with M50, nonzero bias, full bitwise output, captured replay, changed input,
restore and malformed bindings. Synthetic inputs are contract tests, not
calibration data. Heavy AIMs, real inputs and performance harnesses stay local.

## SM89 direct down + attention output acceptance

The SM120 selections above cannot run on SM89 (cuBLASLt 120805). The
[SM89 combined direct selection](../examples/pi05-vision-direct-down-attn.sm89.json)
was rebuilt from the SM89 fixed selection, not from the SM120 payloads: each
group keeps its **SM89** M256 algorithm and `--check-fixed` supplied the M768
workspace. Down (N1152/K4304) keeps FAST_TF32 algorithm 21, tile 20, split-K 7,
reduction 1, stage 9 and needs 216 bytes (M256 needed 72). Attention output
(N1152/K1152) keeps algorithm 21, tile 15, split-K 1, reduction 0, stage 12
with zero workspace at both M. These differ from the SM120 algorithms; no
SM120 tactic was carried over.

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
