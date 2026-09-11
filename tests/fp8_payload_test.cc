#include "fp8_payload.h"
#include <array>
#include <cstring>
#include <iostream>
using namespace aginfer::internal;
int main(){
  std::array<std::uint8_t,128> bytes{};
  std::memcpy(bytes.data(),"AIF8B1\0",8);
  bytes[8]=1;bytes[12]=120;bytes[16]=1;bytes[20]=1;bytes[24]=128;bytes[28]=128;
  Fp8PayloadView p;
  if(!ParseFp8Payload(bytes.data(),128,&p).ok() || p.m!=1 || p.n!=128 || p.k!=128)return 1;
  for(int i=32;i<128;++i){bytes[i]=1;if(ParseFp8Payload(bytes.data(),128,&p).ok())return 2;bytes[i]=0;}
  for(int i:{0,8,10,12,16,24,28}){
    auto bad=bytes;bad[i]=255;if(ParseFp8Payload(bad.data(),128,&p).ok())return 3;
  }
  {auto bad=bytes;bad[20]=0;if(ParseFp8Payload(bad.data(),128,&p).ok())return 7;}
  if(ParseFp8Payload(nullptr,128,&p).ok() || ParseFp8Payload(bytes.data(),127,&p).ok() ||
     ParseFp8Payload(bytes.data(),128,nullptr).ok())return 4;
  bytes[16]=2;bytes[24]=0;if(!ParseFp8Payload(bytes.data(),128,&p).ok())return 5;
  bytes[16]=3;if(!ParseFp8Payload(bytes.data(),128,&p).ok())return 6;
  std::cout<<"FP8 payload ABI/shape/reserved/negative contracts passed\n";
}
