#include "packed_linear_payload.h"
#include "target_arch.h"
#include <algorithm>
#include <cstring>
namespace aginfer::internal {
namespace {
std::uint64_t U64(const std::uint8_t* p) {
  std::uint64_t v=0;for(unsigned i=0;i<8;++i)v|=std::uint64_t(p[i])<<(8*i);return v;
}
std::uint64_t Align(std::uint64_t n) {return (n+255)/256*256;}
}
Status ParsePackedLinearPayload(const std::uint8_t* d,std::size_t n,PackedLinearPayloadView* out) {
  auto bad=[] {return Status(StatusCode::kCorruptPackage,"invalid packed linear payload");};
  if(!d || !out || n!=256 || std::memcmp(d,"AIBLM1\0",8) || d[8]!=1 || d[9] || d[10]>1 || d[11]
      || d[12]<2 || d[12]>8 || d[13] || d[14] || d[15]
      || !std::all_of(d+32,d+64,[](auto v){return v==0;}))return bad();
  PackedLinearPayloadView p;p.batch=d[12];p.direct_io=d[10]==1;
  auto s=ParseCublasLtLinearPayload(d+64,192,&p.linear);if(!s.ok())return s;
  const auto& l=p.linear;
  if(!IsAotArch(l.target_arch) || l.m%p.batch || l.m/p.batch<1 || l.m/p.batch>2048 || l.m>8192
      || l.n>32768 || l.k>32768 || l.workspace_bytes>64ULL*1024*1024
      || std::max({l.x_alignment,l.weight_alignment,l.bias_alignment,l.output_alignment,l.workspace_alignment})>256
      || U64(d+16)!=l.m/p.batch)return bad();
  const auto scalar=l.dtype==CublasLtDType::kF32?4U:2U;
  p.input_bytes=(l.m/p.batch)*l.k*scalar;p.output_bytes=(l.m/p.batch)*l.n*scalar;
  p.output_offset=Align(p.batch*p.input_bytes);
  p.gemm_offset=p.output_offset+Align(p.batch*p.output_bytes);
  if(p.direct_io && (p.input_bytes%256 || p.output_bytes%256))return bad();
  p.workspace_bytes=(p.direct_io?0:p.gemm_offset)+l.workspace_bytes;
  if(p.gemm_offset>256ULL*1024*1024 || U64(d+24)!=p.workspace_bytes)return bad();
  *out=p;return Status::Ok();
}
}
