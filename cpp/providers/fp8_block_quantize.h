#pragma once

#include "providers/fp8_block_gemm.h"

namespace aginfer::internal {
enum class Fp8Producer { kBf16 = 0, kPackedGeluMul = 1 };

class Fp8BlockQuantize {
 public:
  // Input BF16 [M,K], or packed BF16 [M,2*K] (gate then up per row).
  // GELU-tanh rounds to BF16, then multiplication rounds to BF16, before
  // quantization. Output E4M3FN [M,K], FP32 dequant scales [M,K/128].
  // Scale=max(amax/448, FLT_MIN), or 1 for an all-zero 128-element block.
  // Each NaN/Inf-containing block emits NaN scale/data (never hides invalid
  // values). Finite producer results are required by the downstream GEMM.
  // M1..2048, K128..32768, K multiple128. Caller-owned device buffers cannot
  // overlap and must remain alive at fixed addresses through graph replay.
  static Status Prepare(Fp8Producer producer, int m, int k,
                        Fp8ReadBuffer input, Fp8WriteBuffer output,
                        Fp8WriteBuffer scales,
                        std::unique_ptr<Fp8BlockQuantize>* result);
  Status Execute(void* stream);

 private:
  Fp8BlockQuantize(Fp8Producer producer, int m, int k, const void* input,
                   void* output, void* scales)
      : producer_(producer), m_(m), k_(k), input_(input), output_(output), scales_(scales) {}
  Fp8Producer producer_;
  int m_, k_;
  const void* input_;
  void* output_;
  void* scales_;
};
}  // namespace aginfer::internal
