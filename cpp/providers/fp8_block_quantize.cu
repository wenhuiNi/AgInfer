#include "providers/fp8_block_quantize.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <array>
#include <cfloat>
#include <cstdint>
#include <limits>

namespace aginfer::internal {
namespace {
template<bool Packed>
__global__ void BlockQuantize(const __nv_bfloat16* input, __nv_fp8_e4m3* output,
                             float* scales, int m, int k) {
  const int lane = threadIdx.x % 32;
  const int blocks = m * (k / 128);
  // One warp per scale block; four values per lane remain in registers.
  // No shared-memory reduction or BF16 activation materialization.
  for (int block = blockIdx.x * 4 + threadIdx.x / 32;
       block < blocks; block += gridDim.x * 4) {
    const int first = block * 128;
    float values[4];
    float amax = 0.f;
    bool invalid = false;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int index = first + lane + 32*j;
      float value;
      if constexpr (Packed) {
        const int packed_index = (index / k) * (2*k) + index % k;
        const float gate = __bfloat162float(input[packed_index]);
        const float cube = gate * gate * gate;
        const float gelu = 0.5f * gate * (1.f + tanhf(0.7978845608f *
            (gate + 0.044715f * cube)));
        const auto rounded = __float2bfloat16_rn(gelu);
        value = __bfloat162float(__float2bfloat16_rn(
            __bfloat162float(rounded) * __bfloat162float(input[packed_index+k])));
      } else {
        value = __bfloat162float(input[index]);
      }
      values[j] = value;
      invalid |= !isfinite(value);
      amax = fmaxf(amax, fabsf(value));
    }
    #pragma unroll
    for (int offset=16; offset>0; offset/=2)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset));
    const bool bad = __any_sync(0xffffffff, invalid);
    const float scale = bad ? CUDART_NAN_F :
        (amax == 0.f ? 1.f : fmaxf(__fdiv_rn(amax, 448.f), FLT_MIN));
    if (lane == 0) scales[block] = scale;
    #pragma unroll
    for (int j=0; j<4; ++j)
      output[first+lane+32*j] = __nv_fp8_e4m3(bad ? CUDART_NAN_F : __fdiv_rn(values[j], scale));
  }
}
Status Invalid(const char* message) { return {StatusCode::kInvalidArgument, message}; }
}  // namespace

Status Fp8BlockQuantize::Prepare(Fp8Producer producer, int m, int k,
    Fp8ReadBuffer input, Fp8WriteBuffer output, Fp8WriteBuffer scales,
    std::unique_ptr<Fp8BlockQuantize>* result) {
  if (!result || *result) return Invalid("FP8 producer output must be an empty owner");
  if ((producer != Fp8Producer::kBf16 && producer != Fp8Producer::kPackedGeluMul) ||
      m < 1 || m > 2048 || k < 128 || k > 32768 || k % 128)
    return Invalid("FP8 producer outside declared envelope");
  const std::size_t size = std::size_t(m)*k;
  const std::array<Fp8ReadBuffer,3> buffers{{input, {output.data, output.bytes},
      {scales.data, scales.bytes}}};
  const std::array<std::size_t,3> sizes{{size*(producer == Fp8Producer::kBf16 ? 2 : 4),
      size, size/128*4}};
  for (std::size_t i=0; i<3; ++i) {
    const auto p = reinterpret_cast<std::uintptr_t>(buffers[i].data);
    if (!p || p%16 || buffers[i].bytes < sizes[i] ||
        p > std::numeric_limits<std::uintptr_t>::max()-sizes[i])
      return Invalid("FP8 producer null, short, misaligned or overflowing buffer");
    for (std::size_t j=0; j<i; ++j) {
      const auto q = reinterpret_cast<std::uintptr_t>(buffers[j].data);
      if (p < q+sizes[j] && q < p+sizes[i]) return Invalid("FP8 producer buffer overlap");
    }
  }
  int device=0;
  cudaDeviceProp prop{};
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaGetDeviceProperties(&prop, device) != cudaSuccess)
    return {StatusCode::kCudaError, "cannot query FP8 producer device"};
  if (prop.major != 12 || prop.minor != 0)
    return {StatusCode::kIncompatibleArchitecture, "FP8 producer requires exact SM120"};
  for (const auto& buffer : buffers) {
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, buffer.data) != cudaSuccess ||
        attr.type != cudaMemoryTypeDevice || attr.device != device)
      return Invalid("FP8 producer buffers must reside on current device");
  }
  result->reset(new Fp8BlockQuantize(producer, m, k, input.data, output.data, scales.data));
  return Status::Ok();
}

Status Fp8BlockQuantize::Execute(void* stream) {
  const int blocks = m_ * (k_/128);
  const int grid = (blocks+3)/4 < 4096 ? (blocks+3)/4 : 4096;
  if (producer_ == Fp8Producer::kPackedGeluMul)
    BlockQuantize<true><<<grid,128,0,static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(input_), static_cast<__nv_fp8_e4m3*>(output_),
        static_cast<float*>(scales_), m_, k_);
  else
    BlockQuantize<false><<<grid,128,0,static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(input_), static_cast<__nv_fp8_e4m3*>(output_),
        static_cast<float*>(scales_), m_, k_);
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) return {StatusCode::kCudaError, cudaGetErrorString(status)};
  return Status::Ok();
}
}  // namespace aginfer::internal
