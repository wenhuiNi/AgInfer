// Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its contributors
//    may be used to endorse or promote products derived from this software
//    without specific prior written permission.
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
//
// CUTLASS blockwise form follows NVIDIA example 87b and is informed by FlashRT's
// cutlass_sm120_block128_fp8_gemm (Apache-2.0). No FlashRT runtime dependency.
#include "providers/fp8_block_gemm.h"

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/detail/blockwise_scale_layout.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>

#include <array>
#include <cstdint>
#include <limits>

namespace aginfer::internal {
namespace {
using namespace cute;
using Scale = cutlass::detail::Sm120BlockwiseScaleConfig<
    1, 128, 128, UMMA::Major::K, UMMA::Major::K>;
using Tile = Shape<_128, _128, _128>;
using Cluster = Shape<_1, _1, _1>;
using Fp8 = cutlass::float_e4m3_t;
using Bf16 = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp, Tile, Cluster,
    cutlass::epilogue::collective::EpilogueTileAuto, float, float,
    Bf16, Row, 8, Bf16, Row, 8,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp,
    Fp8, tuple<Row, decltype(Scale::deduce_layoutSFA())>, 16,
    Fp8, tuple<Col, decltype(Scale::deduce_layoutSFB())>, 16,
    float, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<sizeof(Epilogue::SharedStorage)>,
    cutlass::gemm::KernelScheduleSm120Blockwise>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>, Mainloop, Epilogue, void>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

Status Invalid(const char* message) { return {StatusCode::kInvalidArgument, message}; }
Status CheckShape(Fp8BlockShape s) {
  if (s.m < 1 || s.m > 2048 || s.n < 128 || s.n > 32768 ||
      s.k < 128 || s.k > 32768 || s.n % 128 || s.k % 128)
    return Invalid("FP8 block128 shape outside declared envelope");
  return Status::Ok();
}
Status CutlassStatus(cutlass::Status s, const char* context) {
  if (s == cutlass::Status::kSuccess) return Status::Ok();
  return {StatusCode::kCudaError, std::string(context) + ": " + cutlassGetStatusString(s)};
}
Gemm::Arguments Arguments(Fp8BlockShape s, const Fp8BlockBindings& b) {
  return {cutlass::gemm::GemmUniversalMode::kGemm, {s.m, s.n, s.k, 1},
    {static_cast<const Fp8*>(b.activation.data),
     cutlass::make_cute_packed_stride(Kernel::StrideA{}, make_shape(s.m, s.k, 1)),
     static_cast<const Fp8*>(b.weight.data),
     cutlass::make_cute_packed_stride(Kernel::StrideB{}, make_shape(s.n, s.k, 1)),
     static_cast<const float*>(b.activation_scale.data),
     Scale::tile_atom_to_shape_SFA(make_shape(s.m, s.n, s.k, 1)),
     static_cast<const float*>(b.weight_scale.data),
     Scale::tile_atom_to_shape_SFB(make_shape(s.m, s.n, s.k, 1))},
    {{1.0f, 0.0f}, nullptr,
     cutlass::make_cute_packed_stride(Kernel::StrideC{}, make_shape(s.m, s.n, 1)),
     static_cast<Bf16*>(b.output.data),
     cutlass::make_cute_packed_stride(Kernel::StrideD{}, make_shape(s.m, s.n, 1))}};
}
}  // namespace

struct Fp8BlockGemm::Impl { Gemm gemm; };
Fp8BlockGemm::Fp8BlockGemm(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Fp8BlockGemm::~Fp8BlockGemm() = default;

Status Fp8BlockGemm::WorkspaceBytes(Fp8BlockShape s, std::size_t* bytes) {
  if (!bytes) return Invalid("null FP8 workspace-size output");
  auto status = CheckShape(s);
  if (!status.ok()) return status;
  *bytes = Gemm::get_workspace_size(Arguments(s, {}));
  return Status::Ok();
}

Status Fp8BlockGemm::Prepare(Fp8BlockShape s, const Fp8BlockBindings& b,
                           void* stream, std::unique_ptr<Fp8BlockGemm>* output) {
  if (!output || *output) return Invalid("FP8 output must be an empty owner");
  std::size_t workspace = 0;
  auto status = WorkspaceBytes(s, &workspace);
  if (!status.ok()) return status;
  const std::size_t m = s.m, n = s.n, k = s.k;
  const std::array<Fp8ReadBuffer, 6> buffers{{b.activation, b.weight,
      b.activation_scale, b.weight_scale, {b.output.data, b.output.bytes},
      {b.workspace.data, b.workspace.bytes}}};
  const std::array<std::size_t, 6> sizes{{m*k, n*k, m*(k/128)*4,
      (n/128)*(k/128)*4, m*n*2, workspace}};
  const std::array<std::size_t, 6> alignments{{16, 16, 16, 16, 16, 256}};
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    if (!sizes[i]) continue;
    const auto address = reinterpret_cast<std::uintptr_t>(buffers[i].data);
    if (!address || address % alignments[i] || buffers[i].bytes < sizes[i] ||
        address > std::numeric_limits<std::uintptr_t>::max() - sizes[i])
      return Invalid("FP8 null, misaligned, short, or overflowing buffer");
    for (std::size_t j = 0; j < i; ++j) {
      const auto other = reinterpret_cast<std::uintptr_t>(buffers[j].data);
      if (sizes[j] && address < other + sizes[j] && other < address + sizes[i])
        return Invalid("FP8 buffers must not overlap");
    }
  }
  int device = 0;
  cudaDeviceProp prop{};
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaGetDeviceProperties(&prop, device) != cudaSuccess)
    return {StatusCode::kCudaError, "cannot query FP8 device"};
  if (prop.major != 12 || prop.minor != 0)
    return {StatusCode::kIncompatibleArchitecture, "FP8 requires exact SM120"};
  cudaStreamCaptureStatus capture{};
  if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &capture) != cudaSuccess ||
      capture != cudaStreamCaptureStatusNone)
    return Invalid("FP8 Prepare must run outside stream capture");
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    if (!sizes[i]) continue;
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, buffers[i].data) != cudaSuccess ||
        attr.type != cudaMemoryTypeDevice || attr.device != device)
      return Invalid("FP8 buffers must be device memory on the bound device");
  }
  auto args = Arguments(s, b);
  status = CutlassStatus(Gemm::can_implement(args), "FP8 can_implement");
  if (!status.ok()) return status;
  auto impl = std::make_unique<Impl>();
  status = CutlassStatus(impl->gemm.initialize(args, b.workspace.data,
      static_cast<cudaStream_t>(stream)), "FP8 initialize");
  if (!status.ok()) return status;
  output->reset(new Fp8BlockGemm(std::move(impl)));
  return Status::Ok();
}

Status Fp8BlockGemm::Execute(void* stream) {
  return CutlassStatus(impl_->gemm.run(static_cast<cudaStream_t>(stream)), "FP8 run");
}
}  // namespace aginfer::internal
