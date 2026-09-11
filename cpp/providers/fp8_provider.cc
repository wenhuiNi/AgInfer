#include "providers/fp8_provider.h"
#include "providers/fp8_block_gemm.h"
#include "providers/fp8_block_quantize.h"
#include "fp8_payload.h"
namespace aginfer::internal {
namespace {
template<class T> class Command final : public PreparedCommand {
 public:
  std::unique_ptr<T> op;
  Status Execute(CudaStream stream) override { return op->Execute(stream); }
};
}
Status PrepareFp8Provider(std::span<const std::uint8_t> payload,
    std::span<const CommandBuffer> b, const CommandBuffer& workspace,
    const CommandModule& module, std::unique_ptr<PreparedCommand>* out) {
  auto bad=[] {return Status(StatusCode::kInvalidArgument,"FP8 provider operand/workspace mismatch");};
  if(!out || *out)return bad();
  Fp8PayloadView p;auto status=ParseFp8Payload(payload.data(),payload.size(),&p);
  if(!status.ok())return status;
  if(module.arch!=120 || workspace.bytes!=0 || b.size()!=(p.kind==1?5U:3U))return bad();
  for(std::size_t i=0;i<b.size();++i){
    const bool read=p.kind==1?i<4:i==0;
    if(b[i].access!=(read?CommandOperandAccess::kRead:CommandOperandAccess::kWrite))return bad();
  }
  if(p.kind==1){
    std::size_t bytes=0;status=Fp8BlockGemm::WorkspaceBytes({int(p.m),int(p.n),int(p.k)},&bytes);
    if(!status.ok())return status;
    if(bytes!=workspace.bytes)return bad();
    auto cmd=std::make_unique<Command<Fp8BlockGemm>>();
    status=Fp8BlockGemm::Prepare({int(p.m),int(p.n),int(p.k)},
      {{b[0].data,b[0].bytes},{b[1].data,b[1].bytes},{b[2].data,b[2].bytes},
       {b[3].data,b[3].bytes},{b[4].data,b[4].bytes},{workspace.data,workspace.bytes}},nullptr,&cmd->op);
    if(status.ok())*out=std::move(cmd);
    return status;
  }
  auto cmd=std::make_unique<Command<Fp8BlockQuantize>>();
  status=Fp8BlockQuantize::Prepare(p.kind==2?Fp8Producer::kBf16:Fp8Producer::kPackedGeluMul,
    p.m,p.k,{b[0].data,b[0].bytes},{b[1].data,b[1].bytes},{b[2].data,b[2].bytes},&cmd->op);
  if(status.ok())*out=std::move(cmd);
  return status;
}
}
