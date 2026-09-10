# Experimental SM120 block128 FP8 components

This is a native C++/CUDA component, **not yet an AIM provider or a validated
pi0.5 precision policy**. Enabling its build does not change existing inference.
It does not depend on FlashRT, Python, PyTorch, JIT, or a runtime autotuner.

The GEMM follows the blockwise form of CUTLASS example 87b and the layout used
by FlashRT's `cutlass_sm120_block128_fp8_gemm`. It consumes the existing pinned
FlashInfer CUTLASS submodule (`b46b16d003484063bca4ed365e44095c4c6ed633`).
CUDA 12.8 compiles real SM120a SASS; no PTX fallback is requested. CUTLASS's
BSD-3-Clause notice applies to the adapted template construction.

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

Next: dynamic activation quantization and fused GELU×up producer; offline
weight/scale packing; explicit FP8 physical operands and provider payload in
AIM; per-region real-input sensitivity; original action accuracy gates,
changed-input/restore and held-out controls; one short alternating paired
E2E timing. Keep the full three-image/968-token/ten-step input profile. Do not
replace existing BF16 execution or report model acceleration before these pass.
