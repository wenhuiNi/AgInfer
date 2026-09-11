#include "packed_linear_payload.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#ifdef TEST_CUDA
#include "providers/packed_linear.h"
#include "providers/cublaslt_linear.h"
#include <cuda_runtime_api.h>
#endif
using namespace aginfer::internal;
void Check(bool ok){if(!ok)throw std::runtime_error("packed linear contract failed");}
std::vector<std::uint8_t> Read(const char* path){
  std::ifstream f(path,std::ios::binary);Check(bool(f));return {std::istreambuf_iterator<char>(f),{}};
}
#ifdef TEST_CUDA
void Cuda(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
void Ok(Status s){if(!s.ok())throw std::runtime_error(s.message());}
#endif
int main(int argc,char**argv){try{
  Check(argc==3);auto original=Read(argv[1]),payload=Read(argv[2]);PackedLinearPayloadView p;
  Check(ParsePackedLinearPayload(payload.data(),payload.size(),&p).ok());
  for(unsigned i:{0,8,10,12,16,24,32,63,64,255}){
    auto bad=payload;bad[i]^=128;Check(!ParsePackedLinearPayload(bad.data(),bad.size(),&p).ok());
  }
  auto unaligned=payload;unaligned.insert(unaligned.begin(),0);
  Check(ParsePackedLinearPayload(unaligned.data()+1,256,&p).ok());
  Check(!ParsePackedLinearPayload(payload.data(),255,&p).ok());
  Check(!ParsePackedLinearPayload(payload.data(),256,nullptr).ok());
#ifdef TEST_CUDA
  CublasLtLinearPayloadView old;Ok(ParseCublasLtLinearPayload(original.data(),original.size(),&old));
  Check(old.m*p.batch==p.linear.m && old.n==p.linear.n && old.k==p.linear.k);
  const auto scalar=old.dtype==CublasLtDType::kF32?4U:2U;
  std::vector<void*> allocations;
  auto alloc=[&](std::uint64_t n){void* ptr=nullptr;if(n){Cuda(cudaMalloc(&ptr,n));allocations.push_back(ptr);}return ptr;};
  std::vector<CommandBuffer> b(2*p.batch+2);
  auto direct_x=p.direct_io?alloc(p.batch*p.input_bytes):nullptr;
  auto direct_y=p.direct_io?alloc(p.batch*p.output_bytes):nullptr;
  for(unsigned i=0;i<b.size();++i){
    b[i].bytes=i<p.batch?p.input_bytes:i==p.batch?old.n*old.k*scalar:i==p.batch+1?old.n*scalar:p.output_bytes;
    b[i].data=p.direct_io && i<p.batch?static_cast<char*>(direct_x)+i*p.input_bytes:
      p.direct_io && i>=p.batch+2?static_cast<char*>(direct_y)+(i-p.batch-2)*p.output_bytes:alloc(b[i].bytes);
    b[i].access=i<p.batch+2?CommandOperandAccess::kRead:CommandOperandAccess::kWrite;
  }
  std::vector<std::uint8_t> original_x;
  for(unsigned i=0;i<p.batch+2;++i){
    std::vector<std::uint8_t> data(b[i].bytes);
    for(std::size_t j=0;j<data.size()/scalar;++j){
      float value=(int((j*7919+i*137)%255)-127)/64.0F;
      std::uint32_t bits;std::memcpy(&bits,&value,4);
      if(scalar==4)std::memcpy(data.data()+j*4,&bits,4);
      else {std::uint16_t bf=bits>>16;std::memcpy(data.data()+j*2,&bf,2);}
    }
    Cuda(cudaMemcpy(b[i].data,data.data(),data.size(),cudaMemcpyHostToDevice));
    if(i==0)original_x=data;
  }
  CommandBuffer work{alloc(p.workspace_bytes),p.workspace_bytes,CommandOperandAccess::kReadWrite};
  CommandModule module;module.arch=120;
  std::unique_ptr<PreparedCommand> command;
  Ok(PreparePackedLinear(payload,b,work,module,&command));Check(command->NeedsLibraryPreflight());
  std::vector<std::unique_ptr<CublasLtLinearCommand>> baseline(p.batch);
  std::vector<void*> expected(p.batch);auto old_work=alloc(old.workspace_bytes);
  for(unsigned i=0;i<p.batch;++i){
    expected[i]=alloc(p.output_bytes);
    Ok(CublasLtLinearCommand::Prepare(original.data(),original.size(),
      {b[i].data,b[p.batch].data,b[p.batch+1].data,expected[i],old_work,old.workspace_bytes},&baseline[i]));
  }
  cudaStream_t stream;Cuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  Ok(command->Execute(stream));for(auto& c:baseline)Ok(c->Execute(stream));Cuda(cudaStreamSynchronize(stream));
  cudaGraph_t graph;cudaGraphExec_t exec;
  Cuda(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));Ok(command->Execute(stream));
  Cuda(cudaStreamEndCapture(stream,&graph));std::size_t nodes=0;Cuda(cudaGraphGetNodes(graph,nullptr,&nodes));
  Check(p.direct_io ? nodes>0 && nodes<=2 : nodes>2*p.batch);Cuda(cudaGraphInstantiate(&exec,graph,0));
  std::vector<std::vector<std::uint8_t>> initial(p.batch);
  for(int variant=0;variant<3;++variant){
    if(variant==1)Cuda(cudaMemsetAsync(b[0].data,0,b[0].bytes,stream));
    if(variant==2)Cuda(cudaMemcpyAsync(b[0].data,original_x.data(),original_x.size(),cudaMemcpyHostToDevice,stream));
    for(unsigned i=0;i<p.batch;++i)Cuda(cudaMemsetAsync(b[p.batch+2+i].data,0xff,p.output_bytes,stream));
    Cuda(cudaGraphLaunch(exec,stream));for(auto& c:baseline)Ok(c->Execute(stream));Cuda(cudaStreamSynchronize(stream));
    for(unsigned i=0;i<p.batch;++i){
      std::vector<std::uint8_t> a(p.output_bytes),e(p.output_bytes);
      Cuda(cudaMemcpy(a.data(),b[p.batch+2+i].data,p.output_bytes,cudaMemcpyDeviceToHost));
      Cuda(cudaMemcpy(e.data(),expected[i],p.output_bytes,cudaMemcpyDeviceToHost));Check(a==e);
      if(variant==0)initial[i]=a;
      if(variant==1 && i==0)Check(a!=initial[i]);
      if(variant==2)Check(a==initial[i]);
    }
  }
  for(int variant=0;variant<(p.direct_io?11:9);++variant){
    auto bad=b;auto ws=work;auto mod=module;
    if(variant==0)bad.back().data=bad.front().data;
    if(variant==1)--bad.front().bytes;
    if(variant==2)--ws.bytes;
    if(variant==3)ws.data=static_cast<char*>(bad.front().data)+1;
    if(variant==4)bad.back().data=static_cast<char*>(bad[0].data)+scalar;
    if(variant==5)bad[1].access=CommandOperandAccess::kWrite;
    if(variant==6)mod.arch=90;
    if(variant==7)bad[0].data=original_x.data();
    if(variant==8)bad.back().data=bad[bad.size()-2].data;
    if(variant==9)std::swap(bad[0].data,bad[1].data);
    if(variant==10)std::swap(bad.back().data,bad[bad.size()-2].data);
    std::unique_ptr<PreparedCommand> rejected;Check(!PreparePackedLinear(payload,bad,ws,mod,&rejected).ok());Check(!rejected);
  }
  Cuda(cudaGraphExecDestroy(exec));Cuda(cudaGraphDestroy(graph));Cuda(cudaStreamDestroy(stream));
  command.reset();baseline.clear();for(auto ptr:allocations)Cuda(cudaFree(ptr));
  std::cout<<"batch="<<p.batch<<" scalar="<<scalar<<" rows="<<old.m<<" graph_nodes="<<nodes
           <<" full-bitexact/poison/change/restore/negative gates passed\n";
#endif
  std::cout<<"packed linear payload passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
