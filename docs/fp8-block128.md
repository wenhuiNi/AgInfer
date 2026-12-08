# Experimental SM120 block128 FP8 components

SM120 is no longer a deployment target. This is the only SM120 build still kept,
as a reference until per-tensor FP8 for SM89 replaces it.

This is a native C++/CUDA component with an **experimental AIM provider, not a
validated pi0.5 precision policy**. Enabling its build does not change existing inference.
It does not depend on FlashRT, Python, PyTorch, JIT, or a runtime autotuner.

The GEMM follows the blockwise form of CUTLASS example 87b and the layout used
by FlashRT's `cutlass_sm120_block128_fp8_gemm`. It consumes the existing pinned
FlashInfer CUTLASS submodule (`b46b16d003484063bca4ed365e44095c4c6ed633`).
CUDA 12.8 compiles real SM120a SASS; no PTX fallback is requested. CUTLASS's
BSD-3-Clause notice applies to the adapted template construction.
Disassembly contains `QMMA.16832.F32.E4M3.E4M3`: the actual multiply inputs
are FP8, not BF16 values dequantized before a BF16 GEMM.

## Contract

`Fp8BlockGemm` in `cpp/providers/fp8_block_gemm.h` prepares one fixed cooperative
128×128×128 TMA GEMM. It multiplies E4M3FN A[M,K] by E4M3FN W[N,K] transposed,
accumulates in FP32, and emits BF16 [M,N], without bias. N and K are multiples
of 128, at most 32768; M is 1..2048. This bounded envelope is not a claim of
optimal small-M performance.

Dequantization scales are positive finite FP32 multipliers, contiguous
A[M,K/128] and W[N/128,K/128], both row-major. They are **not** reciprocal
quantization scales, MXFP8 UE8M0 scales, or a swizzled scale layout. FP8 data
must be finite. Content validity is a producer/offline-packer contract;
Prepare checks shape, buffer extents/alignment/overlap, device ownership, exact
SM120, capture state and CUTLASS `can_implement`, not every tensor element.

Call `WorkspaceBytes`, allocate caller-owned buffers, then `Prepare` outside
capture. Input/output/scale/workspace addresses remain fixed. In-place content
updates work across graph replays. `Execute` only runs the prepared adapter:
no descriptor initialization, allocation, tactic search or fallback. The caller
must keep the device current, buffers alive, and shared workspace stream-ordered.

## Build and verification

Build with `AGINFER_ENABLE_EXPERIMENTAL_FP8=ON`, `AGINFER_BUILD_CUDA_TESTS=ON`
and `AGINFER_CUDA_ARCH=120`, then build/run `fp8_block_gemm_test`. The feature
is off by default until the AIM operand/precision path is complete. The test
uses small synthetic exact FP8 values and power-of-two scales, an independent
CPU dot product, nonempty capture, poisoned outputs, dynamic scale changes and
restore, and shape/short-buffer/alignment/alias/owner refusal checks.

RTX 5090, CUDA 12.8: M/N/K = 1/128/256, 50/256/256, 129/256/384 all passed
bit-exact CPU comparison and graph replay; each capture has one kernel node
and zero GEMM workspace. These are component gates, not model E2E or speedups.

## Remaining integration gates

Next: held-out region selection and runtime enforcement of static-provider identity;
per-region real-input sensitivity; original action accuracy gates,
changed-input/restore and held-out controls; one short alternating paired
E2E timing. Keep the full three-image/968-token/ten-step input profile. Do not
replace existing BF16 execution or report model acceleration before these pass.

## Experimental AIM command path

Provider 6 / ABI 1.0 executes three explicit forms: block128 GEMM, BF16
quantization, and packed GELU-mul quantization. The 128-byte little-endian
`AIF8B1` payload fixes SM120, form, M/N/K and zero workspace; all remaining
bytes are reserved and must be zero. GEMM reads A/W/A-scale/W-scale and writes
BF16 output; producers read BF16 and write E4M3 bytes plus FP32 scales.
No model name participates in dispatch. The provider is statically linked
from the pinned CUTLASS component, not loaded from the AIM's AOT kernel module.
A build without `AGINFER_ENABLE_EXPERIMENTAL_FP8` refuses provider 6 cleanly.
The experimental compiler records explicit FP8 site selection and the static
archive identity. Runtime enforcement of that archive identity is still pending;
the record is provenance, not a binary attestation or numerical certification.

`aginfer.providers.fp8.lower_fp8(schedule, target_arch=...)` lowers explicit
FP8 operations to validated placements/capabilities. It does not insert
quantization or select a precision policy. Already-quantized `F8_E4M3`
constant weights and FP32 block scales use the existing ConstantStore,
streaming packed-weights writer and AIM executable plan. They are resident
weights, not runtime input ports. The resident-weight GPU fixture exercises
one BF16 input, one BF16 output, two graph nodes, changed/restored inputs,
poisoned output and zero fallback. Its synthetic exact dot product verifies
packaging/execution only, not checkpoint quantization or model fidelity.

## Explicit model candidates

`compile --fp8-recipe RECIPE.json --fp8-library libaginfer_fp8.a` enables an
explicit, experimental offline transformation. Install the `quantization`
extra for NumPy in the build environment; deployment still has no Python
dependency. A recipe has `schema="aginfer.fp8-linear-recipe.v1"`,
`program_sha256` (the exact post-projection-fusion/resident/BF16-policy IR),
and `sites=[{"function":"...", "output":"..."}]`. Missing, duplicate,
stale, non-BF16, nonzero-bias or out-of-envelope sites fail rather than being
silently skipped. Existing BF16 selection receipts cannot be reused as FP8
selection receipts; fixed algorithms for the unchanged operations remain usable.

The transform preserves boundary shapes, makes dynamic activation quantization
explicit, and derives immutable E4M3FN weights and FP32 dequantization scales.
Weight amax is per 128x128 block, with RNE/saturating conversion, scale one for
zero blocks and a positive FP32 normal floor; nonfinite weights are refused.
This is weight quantization, not activation calibration. It streams 128 rows
at a time through the existing weight packer and never rewrites the checkpoint.
The build records the recipe, derived identities, NumPy version and static
archive digest. No precision change is enabled without the explicit recipe.

First pi0.5 diagnostic selected only prefix layer 16's down projection:
two provider-6 commands actually ran per inference, with zero fallback. One
real-input sample passed the existing action gate (cosine 0.999996666,
max 0.003341809, p99 0.002714813); changed-mask, restore and poisoned replay
checks passed. Two short alternating E2E pairs measured baseline/candidate
51.045/50.375 and 51.195/50.893 ms. This is a small, unlocked-clock diagnostic,
not held-out fidelity, a default precision policy, or a robust speedup claim.

The development example `examples/pi05-prefix-down16.fp8.json` targets the
full-profile IR with `--fuse-projections --fuse-ffn --fuse-f32-projections`.
It is not a universal pi0.5 precision recommendation. Supply the exact
validated fixed algorithms for all remaining operations; in particular,
heuristic-first F32 QKV selection previously failed the action gate. A changed
IR deliberately rejects the example's digest rather than guessing new sites.

After composition with validated F32 QKV fusion, a second real observation
was held out from layer selection. Both camera images differed, while state,
tokens, masks and initial noise stayed fixed. Inputs came through the original
host preprocessor. The unmodified official host generated its reference, with
all 81 captured tensors bit-identical on a null rerun. Original/held-out FP8
actions respectively met the unchanged cosine/max/p99 gates at
`0.999996666 / 0.003341809 / 0.002714813` and
`0.999995303 / 0.004118666 / 0.003613354`. Changed-mask comparisons, repeat,
restore and poisoned outputs passed; two FP8 commands ran per inference with
zero fallback. The nonquantized baseline also passed the held-out reference.

Each observation used one short Graph-on AB/BA round (10 total Enqueues
including warmup and state checks). Mean savings were about 0.70 ms and
0.39 ms; individual pairs were noisy. This is narrow held-out evidence from
two initial observations of the same task, not cross-task quality, closed-loop
success, a robust percentile speedup, or static-provider binary attestation.
Checkpoints, observations, oracle tensors, AIMs and benchmark harnesses remain
outside Git. Users must validate their own checkpoint and input distribution.

`examples/pi05-prefix-down15-16.fp8.json` adds only layer 15's down projection
to that same digest-bound candidate. This is another **opt-in development
recipe**, not a new default or a blanket FFN precision policy. Its matched
baseline is the single-down FP8 candidate, keeping all other algorithms,
inputs and the AOT module unchanged.

| Observation | Two-down official action cosine / max / p99 | Single / two-down AB (ms) | Single / two-down BA (ms) |
|---|---|---|---|
| Original | 0.999994479 / 0.003928550 / 0.003714332 | 55.599743 / 54.695232 | 51.867519 / 53.120319 |
| Second real observation | 0.999993447 / 0.005079895 / 0.004016205 | 54.819649 / 53.674786 | 52.673920 / 52.326080 |

Both meet the original gates. Changed-mask comparisons, repeat, restoration
and poisoned outputs passed, with four actual FP8 commands per inference and
zero fallback. Each observation used 10 Enqueues with Graph on for both arms;
both had 4155 Graph nodes. The AIM shrank by another 33,544,192 bytes, with
unchanged arena/workspace. Timing is inconclusive overall: the original
observation's mean was 0.174 ms slower, the second's 0.746 ms faster. Do not
claim a stable incremental model speedup or prefer this recipe by default.
The second observation was not used to choose the added site; this remains
two-observation, same-task evidence, not broad held-out or closed-loop quality.
Static-provider runtime identity enforcement remains pending for both recipes.

`--fuse-fp8-producers` additionally composes the existing packed GELU/mul
matcher with the explicit quantizer. It requires `--fuse-ffn` and an FP8
recipe. Shared or exported intermediate views are retained; eligible private
BF16 activation storage and its materialization kernel disappear. GELU and
multiply still round to BF16 before quantization; this is not a new format.
The single-down pi0.5 candidate was bit-identical to unfused FP8 execution
including changed-mask and restore, and had 4397 versus 4398 graph nodes.
Two alternating pairs were inconclusive (55.315/54.977, 52.942/55.322 ms).
This compiler form remains opt-in; no model latency improvement is claimed.

ProgramIR uses explicit `fp8_block_quantize` / `fp8_block_gemm` operations.
`f8_e4m3` is storage: implicit casts and ordinary arithmetic are refused,
preventing accidental omission of scale operands. GEMM inputs and output are
rank two, with the component envelope above. `producer=bf16` or `gelu_mul`
selects the quantizer's existing rounding contract, not a new precision policy.
Memory/executable plans account for one-byte FP8 storage. Executable dtype ID
6 is new; it maps to existing public C dtype ID 4 without renumbering old
executable I32/BOOL IDs. Old readers reject the unsupported executable dtype.

`fp8_aim_test` loads a tiny generated AIM through the public C++ API and runs
BF16 input → dynamic quantize → actual FP8 GEMM → BF16 output. It requires
exactly two Graph nodes and checks six provider submissions over three
changed-input/restored/poisoned replays, zero fallback, FP8 public port metadata,
and malformed-payload partial-Prepare cleanup. Synthetic weights/scales are
input ports in this initial contract, not a model checkpoint or calibration.
The lightweight fixture source is public; generated AIMs stay in the build
directory. This proves native AIM execution, not pi0.5 FP8 E2E or a speedup.

## Fused activation producer

`Fp8BlockQuantize` accepts BF16 [M,K], or packed gate/up BF16 [M,2K]. The
packed mode computes GELU-tanh, rounds to BF16, multiplies by up, rounds to
BF16 again, and quantizes the register values directly. It preserves the
existing activation rounding before the explicitly new FP8 quantization.
One warp owns a 128-element scale block (four values per lane); it computes
amax with warp shuffles, without shared-memory barriers. Both modes emit
contiguous E4M3FN [M,K] and row-major FP32 [M,K/128] dequantization scales.

The scale is `max(amax/448, FLT_MIN)`, or 1 for an all-zero block. Conversion
is round-to-nearest-even with finite saturation. A block containing a NaN or
infinity produces NaN scale and data, rather than silently ignoring the bad
value during amax reduction. The downstream finite-data contract still applies.
Prepare validates buffers and shape; caller-owned addresses stay fixed.
Execute needs no workspace, allocation, synchronization or data-dependent
dispatch. Build/run `fp8_block_quantize_test` for exhaustive BF16 quantization,
independent CPU byte/scale comparison, original materialized GELU×up comparison,
zero/invalid handling and poisoned Graph input-change/restore tests.
Finite blocks compare exactly; invalid blocks check NaN propagation rather
than requiring a particular NaN payload.

For M968/K16384, removing the intermediate BF16 activation eliminates one
31,719,424-byte write and its reread per producer. This saving is relative to
**materialized BF16 activation followed by FP8 quantization**, not the currently
deployed BF16-only path.

### Local real-input result (not model E2E)

One prefix layer-0 norm2 capture and checkpoint weights were used to form the
real packed gate/up input. Down weights were quantized offline per 128×128
block. Baseline and candidate use the **same FP8 down GEMM**; only producer
fusion changes. The unfused baseline uses the existing tiled prefill GELU
kernel followed by the new standalone block quantizer. Full FP8 activation
bytes, scales and 1,982,464 down-output elements match bit-for-bit. Captures
contain 3 and 2 kernel nodes respectively, with output poisoning verified.

One short RTX 5090/CUDA 12.8 alternating trial (8 graph replays per arm per
round) measured the activation + quantization + down-GEMM boundary:

| Round order | Materialized (µs) | Fused (µs) |
|---|---:|---:|
| A/B | 252.532 | 225.828 |
| B/A | 253.948 | 225.276 |
| A/B | 253.368 | 225.748 |

Median 253.368 → 225.748 µs, a 10.90% local reduction. These hot-buffer,
unlocked-clock results are not model P50/P95 or a promised E2E speedup.

Separately, the FP8 down output versus the BF16 down output on this input has
cosine 0.9997978915, relative L2 0.02010415, max absolute error 4.0 and p99
absolute error 0.3125. This diagnoses **quantization error**, not fusion error;
it does not pass or replace the model's action gates. Do not enable blanket
FP8 conversion based on this local performance result. Region selection and
final-action/held-out accuracy remain required before deployment.
