# Shared-weight row-packed linears

`compile --packed-linears FILE` opts into a fixed pack/GEMM/unpack form. It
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

This is a fixed-payload input, not an autotuner or numerical certification.
Changing M requires fresh offline AlgoCheck, copy-inclusive boundary timing
and model acceptance; copying an original payload and guessing its workspace
is not valid. Compute mode and library version must match the original form.
The build receipt stores payloads and group count with `model_validation:
"not_run"`; model evidence is separate.

The envelope is SM120, F32/BF16, batch 2..8, per-input M 1..2048, total M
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

Caller-owned workspace is 256-byte aligned and exactly the declared size.
Packed X starts at zero; packed Y starts after the 256-byte-rounded total X
bytes; inner GEMM workspace follows the rounded total Y bytes. Only the inner
workspace bytes are passed to cuBLASLt. The provider validates device ownership,
sizes, alignment, access and all output/workspace aliasing before binding.
Prepare resolves descriptors and checks architecture, library version and the
fixed algorithm. Execute only issues B D2D copies, the prepared GEMM and B D2D
copies on the caller stream. There is no allocation, heuristic search, weight
repacking, synchronization or JIT in Execute. Capture retains stable addresses.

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

The public [pi0.5 selection](../examples/pi05-vision-packed-linears.json)
contains **only down**. Pass it as `--packed-linears
examples/pi05-vision-packed-linears.json` alongside the accepted nonquantized
F32-QKV compilation flags and original fixed-algorithm selection. It pins
SM120/cuBLASLt 120803, not a portable library-independent tactic. Other
library versions require fresh offline selection and numerical acceptance.

### Attention output extension: not promoted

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

Public tests cover Python packing/liveness/refusals and CPU wire parsing
(including no-CUDA builds). GPU cases cover F32 batch 2/3/8 and BF16 batch 2
with M50, nonzero bias, full bitwise output, captured replay, changed input,
restore and malformed bindings. Synthetic inputs are contract tests, not
calibration data. Heavy AIMs, real inputs and performance harnesses stay local.
