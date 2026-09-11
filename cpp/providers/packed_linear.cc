#include "providers/packed_linear.h"
#include "providers/cublaslt_linear.h"
#include "packed_linear_payload.h"
#include <cuda_runtime_api.h>
#include <vector>
namespace aginfer::internal {
namespace {
bool Overlap(const void* a,std::uint64_t an,const void* b,std::uint64_t bn) {
  auto x=reinterpret_cast<std::uintptr_t>(a),y=reinterpret_cast<std::uintptr_t>(b);
  return x<=y ? y-x<an : x-y<bn;
}
class PackedLinear final: public PreparedCommand {
 public:
  std::unique_ptr<CublasLtLinearCommand> linear;
  std::vector<void*> inputs,outputs;
  char *packed_x=nullptr,*packed_y=nullptr;
  std::uint64_t input_bytes=0,output_bytes=0;
  bool NeedsLibraryPreflight() const override {return true;}
  Status Execute(CudaStream stream) override {
    auto copy=[&](void* dst,const void* src,std::uint64_t bytes) {
      auto s=cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToDevice,static_cast<cudaStream_t>(stream));
      return s==cudaSuccess?Status::Ok():Status(StatusCode::kCudaError,cudaGetErrorString(s));
    };
    for(std::size_t i=0;i<inputs.size();++i){auto s=copy(packed_x+i*input_bytes,inputs[i],input_bytes);if(!s.ok())return s;}
    auto s=linear->Execute(stream);if(!s.ok())return s;
    for(std::size_t i=0;i<outputs.size();++i){s=copy(outputs[i],packed_y+i*output_bytes,output_bytes);if(!s.ok())return s;}
    return Status::Ok();
  }
};
}
Status PreparePackedLinear(std::span<const std::uint8_t> payload,std::span<const CommandBuffer> b,
    const CommandBuffer& workspace,const CommandModule& module,std::unique_ptr<PreparedCommand>* out) {
  auto bad=[] {return Status(StatusCode::kInvalidArgument,"packed linear binding/device/workspace mismatch");};
  if(!out)return bad();
  out->reset();
  PackedLinearPayloadView p;
  auto status=ParsePackedLinearPayload(payload.data(),payload.size(),&p);if(!status.ok())return status;
  if(module.arch!=p.linear.target_arch || b.size()!=2*p.batch+2 || (!workspace.data && p.workspace_bytes)
      || reinterpret_cast<std::uintptr_t>(workspace.data)%256 || workspace.bytes!=p.workspace_bytes)return bad();
  int device=0;auto cs=cudaGetDevice(&device);if(cs!=cudaSuccess)return bad();
  auto owns=[&](const void* pointer) {
    cudaPointerAttributes attr{};auto s=cudaPointerGetAttributes(&attr,pointer);
    return s==cudaSuccess && attr.type==cudaMemoryTypeDevice && attr.device==device;
  };
  if(p.workspace_bytes && !owns(workspace.data))return bad();
  const auto scalar=p.linear.dtype==CublasLtDType::kF32?4U:2U;
  std::vector<std::uint64_t> sizes;
  for(std::size_t i=0;i<b.size();++i) {
    auto bytes=i<p.batch?p.input_bytes:i==p.batch?p.linear.n*p.linear.k*scalar:i==p.batch+1?p.linear.n*scalar:p.output_bytes;
    auto access=i<p.batch+2?CommandOperandAccess::kRead:CommandOperandAccess::kWrite;
    if(!b[i].data || b[i].bytes<bytes || b[i].access!=access
        || reinterpret_cast<std::uintptr_t>(b[i].data)%scalar || !owns(b[i].data)
        || (workspace.bytes && Overlap(b[i].data,bytes,workspace.data,workspace.bytes)))return bad();
    sizes.push_back(bytes);
  }
  for(std::size_t i=p.batch+2;i<b.size();++i)
    for(std::size_t j=0;j<i;++j)
      if(Overlap(b[i].data,sizes[i],b[j].data,sizes[j]))return bad();
  auto command=std::make_unique<PackedLinear>();
  if(p.direct_io) {
    for(unsigned i=0;i<p.batch;++i) {
      if(reinterpret_cast<std::uintptr_t>(b[i].data)!=reinterpret_cast<std::uintptr_t>(b[0].data)+i*p.input_bytes
          || reinterpret_cast<std::uintptr_t>(b[p.batch+2+i].data)!=reinterpret_cast<std::uintptr_t>(b[p.batch+2].data)+i*p.output_bytes)return bad();
    }
    command->packed_x=static_cast<char*>(b[0].data);
    command->packed_y=static_cast<char*>(b[p.batch+2].data);
  } else {
    command->packed_x=static_cast<char*>(workspace.data);command->packed_y=command->packed_x+p.output_offset;
    for(unsigned i=0;i<p.batch;++i){command->inputs.push_back(b[i].data);command->outputs.push_back(b[p.batch+2+i].data);}
  }
  command->input_bytes=p.input_bytes;command->output_bytes=p.output_bytes;
  status=CublasLtLinearCommand::Prepare(payload.data()+64,192,
    {command->packed_x,b[p.batch].data,b[p.batch+1].data,command->packed_y,
     p.linear.workspace_bytes?(p.direct_io?static_cast<char*>(workspace.data):command->packed_x+p.gemm_offset):nullptr,
     p.linear.workspace_bytes},&command->linear);
  if(status.ok())*out=std::move(command);
  return status;
}
}
