# Offline horizontal projection fusion

`select-algorithms --fuse-projections` and `compile --fuse-projections` enable an
opt-in IR transformation. Use the flag for both commands: selection receipts
bind the transformed program digest, so mixing modes with a selection report
is rejected. Existing compilation remains unchanged without the flag.

The initial envelope is three linear operations sharing one SSA input:

- CUDA row-major BF16 input `[1,M,K]`, `1 <= M <= 128`;
- source constant weights `[N0,K]`, `[N1,K]`, `[N2,K]`;
- biases statically proven to be positive zero;
- each output width divisible by eight, total width at most 65536.

The compiler concatenates weights on the output-channel dimension while
streaming the checkpoint into packed weights. A single existing cuBLASLt
projection produces `[1,M,N0+N1+N2]`. Three contiguous partitions lower to one
vectorized BF16 copy kernel, restoring the original output IDs and contiguous
layouts. Runtime does no concatenation, weight repacking, algorithm search, or
fallback. Precision is unchanged, but a different GEMM shape can change floating
point accumulation, so each new artifact still requires numerical validation.

Matching uses dataflow, shapes, and constant semantics, not model or module
names. Unsupported patterns retain the existing independent projections.
Derived constant descriptors and the source program digest are recorded in the
candidate build manifest. Selection defaults to heuristic-first-reconstructable;
projection fusion alone does not enable timing. The separate offline
`select-algorithms --benchmark-small-gemm` policy can benchmark eligible shapes.

The split payload is 128-byte little-endian `AIPSP1`, ABI 1.0, SM120, with rows,
three widths, exact CUBIN size/SHA-256, and zero reserved bytes. Prepare rejects
short/misaligned/overlapping tensors and module mismatches. Execute launches one
copy kernel on the caller stream. Candidate capture flags remain uncertified;
the synthetic CUDA test's successful capture is not a model capture receipt.

Design references (no upstream implementation copied):

- [vLLM QKVParallelLinear](https://github.com/vllm-project/vllm/blob/6fbb00b18874e27ba7d7adc0a3b8e93fee763ab1/vllm/model_executor/layers/linear.py): concatenated projection weights.
- [SGLang QKVParallelLinear](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/linear.py): the same shared-input projection form.
- [vLLM-Omni QwenImageCrossAttention](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/models/qwen_image/qwen_image_transformer.py): combined projection followed by Q/K/V splitting.

These are design references, not runtime dependencies. The initial PI0.5 use
case covers denoise projections only; vision and prefix are unchanged. Existing
RoPE already fuses the BSHD-to-BHSD transpose. This change does not implement
fused attention or remove the separate split memory traffic.

`--fuse-prefill-qkv` on both selection and compilation extends the BF16
shared-input form to `1 <= M <= 2048`, including small rows. The existing
`--fuse-projections` envelope stays unchanged. F32 vision projections and
nonzero biases are not covered. The same vectorized split kernel and 128-byte
payload are reused; the parser now accepts up to 2048 rows. Older runtimes
reject out-of-envelope payloads, so a newly compiled prefill artifact requires
an updated runtime. This flag does not enable QKV/RoPE/cache-write fusion for
prefill: split traffic and downstream rotary/cache work remain. Offline packed
weights and GEMM shapes change, and selection/accuracy receipts must be renewed.
Treat this as an opt-in candidate until same-policy full-model paired timing
shows a net benefit, including the split and any otherwise-dead output channels.

In the initial SM120 full-profile model check, the heuristic-first merged GEMM
failed the existing action accuracy gate. A second, explicitly AlgoChecked
split-K configuration passed the original and changed-mask gates, repeat,
restore and poisoned-output checks with zero fallback, but short AB/BA timing
did not establish a net speedup. Therefore prefill fusion remains off by
default and is not an accepted performance baseline. Equal BF16 storage does
not imply equal accumulation order: separate Q and K/V can use different
split-K policies which one merged GEMM cannot retain simultaneously.

## Narrow-pair prefill candidate

`--fuse-prefill-kv` (selection and compile) is mutually exclusive with
`--fuse-prefill-qkv`. For BF16 `[1,M,K]`, `129 <= M <= 2048`, it selects the
two equal, narrower outputs from three shared-input projections. The wider
projection remains untouched, including its independent algorithm and dead-code
elimination. All constant-weight, positive-zero-bias and vector-width guards
above still apply. Matching does not depend on Q/K/V names or model identity;
equal-width QKV and two wider equal outputs are not this subgroup. Small-row
QKV and gated-FFN transformations retain their existing separate switches.

Two contiguous partitions use distinct 128-byte magic `AIPSP2`, ABI 1.0,
with two positive widths and the third serialized width exactly zero. Operand
access is `rww`, not `rwww`; older runtimes refuse the new form. The existing
split CUBIN entry receives a null third pointer and zero third width: all valid
columns fall into the first two branches, so no third pointer is accessed.
No new CUBIN, runtime packing, allocation, search, or fallback is introduced.
Selection must cover the new merged GEMM shape; retaining algorithm fields is
not proof that a larger shape has the same workspace requirement or rounding.
Account for the split and split-K reduction in full-model acceptance.
Packed GELU/multiply (including its FP8 producer fusion) takes precedence:
partition instructions it already covers are excluded from the generic split
lowering, so existing FFNs are not split or executed twice.

The initial full-profile SM120 narrow-pair model check preserved baseline
actions bit-for-bit for both original and changed-mask inputs, with repeat,
restore, poisoned outputs and zero fallback verified. It removed 18 GEMMs but
added 18 split commands; CUDA Graph nodes decreased by 18, not the command
count. Short AB/BA timing did not establish a benefit. This form therefore
remains opt-in and is not a replacement performance baseline.

## Widened-parameter F32 projection candidate

`--fuse-f32-projections` enables three shared-input F32 projections at
`1 <= M <= 2048`. It requires each weight and bias to be a source BF16
constant explicitly widened to F32 by the original IR. Unlike the BF16 form,
nonzero biases are retained and concatenated in projection order. Packed
BF16 constants are widened through the existing offline constant-cast pass;
F32 inputs, GEMM compute policy, output types and intermediate rounding
boundaries are not narrowed. Direct F32 parameter sources are outside this
initial form. The same flag must be used for algorithm selection and compile.

The distinct `AIPSF1` 128-byte payload represents three F32 outputs with
positive widths divisible by eight (total at most 65536). The native adapter
validates buffers at four bytes per value and translates widths into the
existing copy entry's 16-bit address units. That entry copies `uint4` without
floating-point arithmetic, so this is bit-preserving layout conversion, not
BF16 computation. No new CUBIN is needed; old runtimes reject the new magic.
Full-model numerical and Graph timing validation is still required: widening
the projection can change the selected GEMM's accumulation order.

The initial full-profile SM120 test rejected the heuristic-first configuration
on the original action gate. A separately AlgoChecked configuration preserving
the original projection's complete split-K/tile/stages configuration produced
bit-identical actions for original and changed-mask inputs, with repeat,
restore and poisoned outputs verified and zero fallback. Two alternating
Graph-timed pairs showed about 2.95% model latency reduction; this is a short
unlocked-clock observation, not a tail-latency guarantee. The flag remains
explicit because shape fusion alone does not select that validated algorithm.

Lightweight tests are in `tests/test_projection_fusion.py` and
`tests/projection_split_test.cc`. Enable `AGINFER_BUILD_CUDA_TESTS` for the
optional real-GPU split test. Checkpoints, real-model fixtures, AIMs and model
benchmark outputs belong outside the repository. Performance acceptance should
use identical inputs, the same runtime, a clean command ledger, numerical
gates, and short alternating baseline/candidate timing before larger studies.
