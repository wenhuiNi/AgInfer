#include "projection_split_payload.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#ifdef TEST_CUDA
#include "providers/projection_split.h"
#include "sha256.h"
#include <cuda_runtime_api.h>
#endif
using namespace aginfer::internal;
void Check(bool ok) { if (!ok) throw std::runtime_error("projection split contract failed"); }
std::vector<std::uint8_t> Read(const char* path) {
  std::ifstream f(path, std::ios::binary); Check(bool(f));
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}
int main(int argc, char** argv) { try {
  Check(argc >= 2);
  auto payload = Read(argv[1]);
  ProjectionSplitPayloadView p;
  Check(ParseProjectionSplitPayload(payload.data(), payload.size(), &p).ok());
  Check(p.rows == 50 && p.widths == std::array<std::uint32_t,3>{2048,256,256});
  auto unaligned = payload; unaligned.insert(unaligned.begin(), 0);
  Check(ParseProjectionSplitPayload(unaligned.data()+1, 128, &p).ok());
  for (unsigned offset : {0,8,10,12,18,20,72,127}) {
    auto bad = payload; bad[offset] ^= offset == 20 ? 1 : 128;
    Check(!ParseProjectionSplitPayload(bad.data(), bad.size(), &p).ok());
  }
  Check(!ParseProjectionSplitPayload(payload.data(), 127, &p).ok());
  for (unsigned rows : {0U, 129U, 968U, 2048U, 2049U}) {
    auto extended = payload;
    for (unsigned i=0;i<4;++i) extended[16+i]=(rows>>(8*i))&255;
    auto status = ParseProjectionSplitPayload(extended.data(), extended.size(), &p);
    Check(status.ok() == (rows>0 && rows<=2048));
    if (status.ok()) Check(p.rows==rows);
  }
  Check(ParseProjectionSplitPayload(payload.data(), payload.size(), &p).ok());
  auto pair_payload = payload;
  std::memcpy(pair_payload.data(), "AIPSP2\0", 8);
  Check(!ParseProjectionSplitPayload(pair_payload.data(), pair_payload.size(), &p).ok());
  std::fill(pair_payload.begin()+28,pair_payload.begin()+32,0);
  Check(ParseProjectionSplitPayload(pair_payload.data(), pair_payload.size(), &p).ok());
  Check(p.pair && !p.rope_pack && p.widths[2]==0);
  std::memcpy(pair_payload.data(), "AIPSP1\0", 8);
  Check(!ParseProjectionSplitPayload(pair_payload.data(), pair_payload.size(), &p).ok());
#ifdef TEST_CUDA
  Check(argc == 3);
  auto cubin = Read(argv[2]);
  auto made = CudaDriver::Create(120); Check(made.ok()); auto driver = std::move(made.value());
  auto loaded = driver.LoadModule(cubin.data()); Check(loaded.ok());
  Sha256 hasher; hasher.Update(cubin.data(), cubin.size()); auto sha = hasher.Final();
  std::uint64_t size = cubin.size();
  for (unsigned i=0;i<8;++i) payload[32+i] = (size >> (8*i)) & 255;
  std::copy(sha.begin(), sha.end(), payload.begin()+40);
  CommandModule module{120,size,sha,&driver,loaded.value()};
  for (bool pair : {false, true}) {
  std::memcpy(payload.data(), pair ? "AIPSP2\0" : "AIPSP1\0", 8);
  const std::array<unsigned,3> widths = pair ? std::array<unsigned,3>{256,256,0} : std::array<unsigned,3>{2048,256,256};
  const unsigned total = widths[0]+widths[1]+widths[2];
  for (unsigned j=0;j<3;++j) for(unsigned i=0;i<4;++i) payload[20+4*j+i]=(widths[j]>>(8*i))&255;
  for (unsigned rows : {50U, 129U, 968U, 2048U}) {
  for (unsigned i=0;i<4;++i) payload[16+i]=(rows>>(8*i))&255;
  Check(ParseProjectionSplitPayload(payload.data(), payload.size(), &p).ok());
  Check(p.pair == pair);
  std::vector<CommandBuffer> b(pair ? 3 : 4);
  std::vector<std::uint16_t> input(rows*total);
  for (std::size_t i=0;i<input.size();++i) input[i] = (i*7919) & 65535;
  for (unsigned i=0;i<b.size();++i) {
    b[i].bytes = (i==0 ? input.size() : std::size_t(rows)*p.widths[i-1])*2;
    Check(cudaMalloc(&b[i].data,b[i].bytes)==cudaSuccess);
    b[i].access = i==0 ? CommandOperandAccess::kRead : CommandOperandAccess::kWrite;
  }
  Check(cudaMemcpy(b[0].data,input.data(),b[0].bytes,cudaMemcpyHostToDevice)==cudaSuccess);
  std::unique_ptr<PreparedCommand> command;
  Check(PrepareProjectionSplit(payload,b,module,&command).ok());
  cudaStream_t stream; Check(cudaStreamCreate(&stream)==cudaSuccess);
  Check(command->Execute(stream).ok()); Check(cudaStreamSynchronize(stream)==cudaSuccess);
  auto check = [&] {
    unsigned start=0;
    for(unsigned j=1;j<b.size();++j) {
      std::vector<std::uint16_t> output(b[j].bytes/2);
      Check(cudaMemcpy(output.data(),b[j].data,b[j].bytes,cudaMemcpyDeviceToHost)==cudaSuccess);
      for(unsigned row=0;row<rows;++row) for(unsigned col=0;col<p.widths[j-1];++col)
        Check(output[row*p.widths[j-1]+col]==input[row*total+start+col]);
      start+=p.widths[j-1];
    }
  };
  check();
  cudaGraph_t graph; cudaGraphExec_t executable;
  Check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal)==cudaSuccess);
  Check(command->Execute(stream).ok());
  Check(cudaStreamEndCapture(stream,&graph)==cudaSuccess);
  Check(cudaGraphInstantiate(&executable,graph,0)==cudaSuccess);
  for (unsigned j=1;j<b.size();++j) Check(cudaMemset(b[j].data,0xff,b[j].bytes)==cudaSuccess);
  Check(cudaGraphLaunch(executable,stream)==cudaSuccess); Check(cudaStreamSynchronize(stream)==cudaSuccess); check();
  auto original = input;
  for (auto& value : input) value ^= 0x5555;
  Check(cudaMemcpy(b[0].data,input.data(),b[0].bytes,cudaMemcpyHostToDevice)==cudaSuccess);
  Check(cudaGraphLaunch(executable,stream)==cudaSuccess); Check(cudaStreamSynchronize(stream)==cudaSuccess); check();
  input = std::move(original);
  Check(cudaMemcpy(b[0].data,input.data(),b[0].bytes,cudaMemcpyHostToDevice)==cudaSuccess);
  Check(cudaGraphLaunch(executable,stream)==cudaSuccess); Check(cudaStreamSynchronize(stream)==cudaSuccess); check();
  for(int variant=0;variant<3;++variant) {
    auto bad=b;
    if(variant==0) bad[1].data=b[0].data;
    if(variant==1) bad[1].bytes-=2;
    if(variant==2) bad[1].data=static_cast<char*>(bad[1].data)+2;
    std::unique_ptr<PreparedCommand> rejected;
    Check(!PrepareProjectionSplit(payload,bad,module,&rejected).ok());
  }
  cudaGraphExecDestroy(executable); cudaGraphDestroy(graph); cudaStreamDestroy(stream);
  command.reset(); for(auto item:b) cudaFree(item.data);
  }
  }
  Check(driver.UnloadModule(module.module).ok());
#endif
  std::cout << "projection split contract passed\n";
  return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; } }
