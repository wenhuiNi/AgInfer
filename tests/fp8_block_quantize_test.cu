#include "providers/fp8_block_quantize.h"
#include "../kernels/activation.cu"
#include <cuda_fp8.h>

#include <cfloat>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace aginfer::internal;
void Check(cudaError_t s) { if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s)); }
void Check(Status s) { if (!s.ok()) throw std::runtime_error(s.message()); }
void Require(bool b, const char* s) { if (!b) throw std::runtime_error(s); }
struct Buffer {
  void* data=nullptr; std::size_t bytes;
  explicit Buffer(std::size_t n): bytes(n) { Check(cudaMalloc(&data,n)); }
  ~Buffer() { cudaFree(data); }
  Fp8ReadBuffer Read() { return {data,bytes}; }
  Fp8WriteBuffer Write() { return {data,bytes}; }
};
void Run(bool packed, cudaStream_t stream) {
  const int m=packed ? 5 : 128, k=512, count=m*k;
  std::vector<__nv_bfloat16> input(packed ? count*2 : count);
  for (std::size_t i=0; i<input.size(); ++i) {
    if (packed) input[i] = __float2bfloat16_rn(float(int(i*17%257)-128)/16.f);
    else {
      const std::uint16_t bits = i;
      std::memcpy(&input[i], &bits, 2);  // Every BF16 bit pattern, including invalid blocks.
    }
  }
  Buffer in(input.size()*2), material(count*2), out(count), scales(count/128*4);
  std::unique_ptr<Fp8BlockQuantize> quant;
  const auto mode = packed ? Fp8Producer::kPackedGeluMul : Fp8Producer::kBf16;
  auto short_input=in.Read(); --short_input.bytes;
  Require(!Fp8BlockQuantize::Prepare(mode,m,k,short_input,out.Write(),scales.Write(),&quant).ok(),"short input");
  Require(!Fp8BlockQuantize::Prepare(mode,m,k,in.Read(),in.Write(),scales.Write(),&quant).ok(),"alias");
  Require(!Fp8BlockQuantize::Prepare(mode,m,k-1,in.Read(),out.Write(),scales.Write(),&quant).ok(),"shape");
  Require(!Fp8BlockQuantize::Prepare(static_cast<Fp8Producer>(2),m,k,in.Read(),out.Write(),scales.Write(),&quant).ok(),"mode");
  Check(Fp8BlockQuantize::Prepare(mode,m,k,in.Read(),out.Write(),scales.Write(),&quant));
  Check(cudaMemcpyAsync(in.data,input.data(),in.bytes,cudaMemcpyHostToDevice,stream));
  Check(quant->Execute(stream));
  cudaGraph_t graph{}; cudaGraphExec_t exec{};
  Check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
  Check(quant->Execute(stream));
  Check(cudaStreamEndCapture(stream,&graph));
  std::size_t nodes=0; Check(cudaGraphGetNodes(graph,nullptr,&nodes)); Require(nodes==1,"not one fused kernel");
  Check(cudaGraphInstantiate(&exec,graph,0));
  std::vector<__nv_bfloat16> reference(count);
  std::vector<__nv_fp8_e4m3> actual(count);
  std::vector<float> actual_scales(count/128);
  auto verify = [&] {
    if (packed) {
      aginfer_gelu_tanh_mul_packed_bf16<<<(count+255)/256,256,0,stream>>>(
          static_cast<const __nv_bfloat16*>(in.data),static_cast<__nv_bfloat16*>(material.data),count,k);
      Check(cudaMemcpyAsync(reference.data(),material.data,material.bytes,cudaMemcpyDeviceToHost,stream));
    } else reference=input;
    Check(cudaMemcpyAsync(actual.data(),out.data,out.bytes,cudaMemcpyDeviceToHost,stream));
    Check(cudaMemcpyAsync(actual_scales.data(),scales.data,scales.bytes,cudaMemcpyDeviceToHost,stream));
    Check(cudaStreamSynchronize(stream));
    for (int block=0; block<count/128; ++block) {
      float amax=0; bool invalid=false;
      for (int i=0; i<128; ++i) {
        const float x=__bfloat162float(reference[block*128+i]);
        invalid |= !std::isfinite(x); amax=std::fmax(amax,std::fabs(x));
      }
      const float scale=amax==0 ? 1.f : std::fmax(amax/448.f,FLT_MIN);
      if (invalid) Require(std::isnan(actual_scales[block]),"invalid block hidden");
      else Require(actual_scales[block]==scale,"CPU scale mismatch");
      for (int i=0; i<128; ++i) {
        const auto index=block*128+i;
        if (invalid) Require(std::isnan(float(actual[index])),"invalid data hidden");
        else {
          const __nv_fp8_e4m3 expected(__bfloat162float(reference[index])/scale);
          Require(std::memcmp(&actual[index],&expected,1)==0,"CPU FP8 mismatch");
        }
      }
    }
  };
  verify();
  auto saved=input;
  for (int phase=0; phase<2; ++phase) {
    if (phase==0) for (auto& x : input) x=__float2bfloat16_rn(0.f);
    else input=saved;
    Check(cudaMemcpyAsync(in.data,input.data(),in.bytes,cudaMemcpyHostToDevice,stream));
    Check(cudaMemsetAsync(out.data,0x55,out.bytes,stream));
    Check(cudaMemsetAsync(scales.data,0xff,scales.bytes,stream));
    Check(cudaGraphLaunch(exec,stream)); verify();
  }
  Check(cudaGraphExecDestroy(exec)); Check(cudaGraphDestroy(graph));
  std::cout << (packed ? "GELU-mul fused" : "BF16 exhaustive") << " quantization: CPU bytes/scales, invalid/zero, graph change/restore passed\n";
}
int main() {
  try {
    cudaStream_t stream{}; Check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    Run(false,stream); Run(true,stream); Check(cudaStreamDestroy(stream));
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
