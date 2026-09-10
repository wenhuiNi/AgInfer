#pragma once

#include "status.h"

#include <cstddef>
#include <memory>

namespace aginfer::internal {

// Experimental component, not an AIM provider or a precision-policy switch.
struct Fp8BlockShape { int m = 0, n = 0, k = 0; };
struct Fp8ReadBuffer { const void* data = nullptr; std::size_t bytes = 0; };
struct Fp8WriteBuffer { void* data = nullptr; std::size_t bytes = 0; };
struct Fp8BlockBindings {
  Fp8ReadBuffer activation, weight, activation_scale, weight_scale;
  Fp8WriteBuffer output, workspace;
};

class Fp8BlockGemm {
 public:
  ~Fp8BlockGemm();
  Fp8BlockGemm(const Fp8BlockGemm&) = delete;
  Fp8BlockGemm& operator=(const Fp8BlockGemm&) = delete;

  // A[M,K] and W[N,K]: contiguous E4M3FN bytes. Scales are FP32
  // dequantization multipliers, A[M,K/128], W[N/128,K/128], row-major.
  // Output[M,N]: BF16, FP32 accumulation; no bias, alpha=1, beta=0.
  // M in [1,2048], N/K in [128,32768], N/K multiples of 128.
  // All tensors and workspace belong to the caller on the current SM120
  // device, must not overlap, and must outlive all launches/graph replays.
  // Input/scales must be finite; scales must be positive. Buffer contents
  // may change in place; addresses/shape are frozen by Prepare.
  static Status WorkspaceBytes(Fp8BlockShape shape, std::size_t* bytes);
  static Status Prepare(Fp8BlockShape shape, const Fp8BlockBindings& bindings,
                        void* stream, std::unique_ptr<Fp8BlockGemm>* output);
  // No allocation, descriptor construction, tactic selection, or fallback.
  // Caller uses the bound device and orders shared workspace on its stream.
  Status Execute(void* stream);

 private:
  struct Impl;
  explicit Fp8BlockGemm(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};
}  // namespace aginfer::internal
