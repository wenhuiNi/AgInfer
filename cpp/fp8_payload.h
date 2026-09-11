#pragma once
#include "status.h"
#include <cstddef>
#include <cstdint>
namespace aginfer::internal {
struct Fp8PayloadView {
  std::uint32_t kind=0, m=0, n=0, k=0;
  std::uint64_t workspace_bytes=0;
};
Status ParseFp8Payload(const std::uint8_t*, std::size_t, Fp8PayloadView*);
}
