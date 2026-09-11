#pragma once
#include "cublaslt_payload.h"
namespace aginfer::internal {
struct PackedLinearPayloadView {
  CublasLtLinearPayloadView linear;
  std::uint32_t batch = 0;
  bool direct_io = false;
  std::uint64_t input_bytes = 0, output_bytes = 0;
  std::uint64_t output_offset = 0, gemm_offset = 0, workspace_bytes = 0;
};
Status ParsePackedLinearPayload(const std::uint8_t*, std::size_t, PackedLinearPayloadView*);
}
