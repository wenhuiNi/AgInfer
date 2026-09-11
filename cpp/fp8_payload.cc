#include "fp8_payload.h"
#include <cstring>
namespace aginfer::internal {
Status ParseFp8Payload(const std::uint8_t* data, std::size_t size, Fp8PayloadView* out) {
  auto bad=[] {return Status(StatusCode::kCorruptPackage,"invalid SM120 block128 FP8 payload");};
  if(!data || !out || size!=128 || std::memcmp(data,"AIF8B1\0",8))return bad();
  auto u32=[&](int off){return std::uint32_t(data[off]) | std::uint32_t(data[off+1])<<8 |
      std::uint32_t(data[off+2])<<16 | std::uint32_t(data[off+3])<<24;};
  if(u32(8)!=1 || u32(12)!=120)return bad();
  Fp8PayloadView p;
  p.kind=u32(16);p.m=u32(20);p.n=u32(24);p.k=u32(28);
  // Current fixed forms all require zero workspace. Reserved bytes must be zero.
  for(int i=32;i<128;++i)if(data[i])return bad();
  if(p.kind<1 || p.kind>3 || p.m<1 || p.m>2048 || p.k<128 || p.k>32768 || p.k%128)return bad();
  if(p.kind==1 ? (p.n<128 || p.n>32768 || p.n%128) : p.n!=0)return bad();
  *out=p;return Status::Ok();
}
}
