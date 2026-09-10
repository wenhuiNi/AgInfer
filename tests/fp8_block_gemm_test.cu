#include "providers/fp8_block_gemm.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace aginfer::internal;
void Check(cudaError_t s) {
  if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
void Check(Status s) { if (!s.ok()) throw std::runtime_error(s.message()); }
void Require(bool ok, const char* text) { if (!ok) throw std::runtime_error(text); }
struct Buffer {
  void* data = nullptr;
  std::size_t bytes;
  explicit Buffer(std::size_t n) : bytes(n) { if (n) Check(cudaMalloc(&data, n)); }
  ~Buffer() { if (data) cudaFree(data); }
  Fp8ReadBuffer Read() const { return {data, bytes}; }
  Fp8WriteBuffer Write() const { return {data, bytes}; }
  template<class T> void Upload(const std::vector<T>& v, cudaStream_t stream) {
    Require(v.size()*sizeof(T) == bytes, "upload size");
    Check(cudaMemcpyAsync(data, v.data(), bytes, cudaMemcpyHostToDevice, stream));
  }
};

// Integer FP8 values and power-of-two scales make the independent CPU dot
// product exact, including cancellation. This is a kernel contract fixture,
// not calibration data or a model numerical oracle.
void Run(int m, int n, int k, cudaStream_t stream) {
  std::vector<__nv_fp8_e4m3> a(m*k), w(n*k);
  std::vector<float> sa(m*(k/128)), sw((n/128)*(k/128));
  for (int i=0; i<m; ++i) for (int j=0; j<k; ++j)
    a[i*k+j] = __nv_fp8_e4m3(float((i*3+j*7)%9-4));
  for (int i=0; i<n; ++i) for (int j=0; j<k; ++j)
    w[i*k+j] = __nv_fp8_e4m3(float((i*5+j*3+j/128)%7-3));
  for (std::size_t i=0; i<sa.size(); ++i) sa[i] = std::ldexp(1.f, int(i%5)-3);
  for (std::size_t i=0; i<sw.size(); ++i) sw[i] = std::ldexp(1.f, int(i%3)-2);
  Buffer da(a.size()), dw(w.size()), dsa(sa.size()*4), dsw(sw.size()*4), out(m*n*2);
  std::size_t workspace = 0;
  Check(Fp8BlockGemm::WorkspaceBytes({m,n,k}, &workspace));
  Buffer scratch(workspace);
  da.Upload(a, stream); dw.Upload(w, stream); dsa.Upload(sa, stream); dsw.Upload(sw, stream);
  Fp8BlockBindings b{da.Read(), dw.Read(), dsa.Read(), dsw.Read(), out.Write(), scratch.Write()};
  std::unique_ptr<Fp8BlockGemm> op;
  auto bad = b; --bad.activation.bytes;
  Require(!Fp8BlockGemm::Prepare({m,n,k}, bad, stream, &op).ok(), "short accepted");
  bad = b; bad.activation.data = static_cast<char*>(da.data)+1;
  Require(!Fp8BlockGemm::Prepare({m,n,k}, bad, stream, &op).ok(), "alignment accepted");
  bad = b; bad.output = {da.data, out.bytes};
  Require(!Fp8BlockGemm::Prepare({m,n,k}, bad, stream, &op).ok(), "alias accepted");
  Require(!Fp8BlockGemm::Prepare({m,n,k-1}, b, stream, &op).ok(), "shape accepted");
  Check(Fp8BlockGemm::Prepare({m,n,k}, b, stream, &op));
  Require(!Fp8BlockGemm::Prepare({m,n,k}, b, stream, &op).ok(), "owner overwritten");
  Check(op->Execute(stream));
  cudaGraph_t graph{};
  cudaGraphExec_t exec{};
  Check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  Check(op->Execute(stream));
  Check(cudaStreamEndCapture(stream, &graph));
  std::size_t nodes=0; Check(cudaGraphGetNodes(graph, nullptr, &nodes));
  Require(nodes > 0, "empty capture");
  Check(cudaGraphInstantiate(&exec, graph, 0));
  std::vector<__nv_bfloat16> actual(m*n), expected(m*n), original;
  auto verify = [&] {
    for (int i=0; i<m; ++i) for (int j=0; j<n; ++j) {
      float sum=0;
      for (int t=0; t<k; ++t)
        sum += float(a[i*k+t])*float(w[j*k+t])*sa[i*(k/128)+t/128]*sw[(j/128)*(k/128)+t/128];
      expected[i*n+j] = __float2bfloat16_rn(sum);
    }
    Check(cudaMemcpyAsync(actual.data(), out.data, out.bytes, cudaMemcpyDeviceToHost, stream));
    Check(cudaStreamSynchronize(stream));
    Require(std::memcmp(actual.data(), expected.data(), out.bytes)==0, "CPU reference mismatch");
  };
  verify(); original = actual;
  const float saved = sa[0];
  for (int phase=0; phase<3; ++phase) {
    sa[0] = phase == 1 ? saved*2 : saved;
    dsa.Upload(sa, stream);
    Check(cudaMemsetAsync(out.data, 0xff, out.bytes, stream));
    Check(cudaGraphLaunch(exec, stream));
    verify();
    Require((std::memcmp(original.data(),actual.data(),out.bytes)==0) == (phase!=1),
            "scale change/restore control failed");
  }
  Check(cudaGraphExecDestroy(exec)); Check(cudaGraphDestroy(graph));
  std::cout << "FP8 exact/capture/dynamic-scale passed M=" << m << " N=" << n
            << " K=" << k << " workspace=" << workspace << " graph_nodes=" << nodes << '\n';
}

int main() {
  try {
    std::size_t bytes=0;
    Require(!Fp8BlockGemm::WorkspaceBytes({0,128,128}, &bytes).ok(), "zero M");
    Require(!Fp8BlockGemm::WorkspaceBytes({2049,128,128}, &bytes).ok(), "oversize M");
    cudaStream_t stream{}; Check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    Run(1,128,256,stream); Run(50,256,256,stream); Run(129,256,384,stream);
    Check(cudaStreamDestroy(stream));
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
