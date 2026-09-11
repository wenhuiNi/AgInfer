#include "aginfer/runtime.hpp"
#include <cuda_runtime_api.h>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
void Check(bool x){if(!x)throw std::runtime_error("FP8 AIM contract failed");}
void Ai(ai_status s){if(s)throw std::runtime_error(ai_last_error());}
void Cu(cudaError_t s){if(s)throw std::runtime_error(cudaGetErrorString(s));}
struct Bound {
  aginfer::Session session;
  std::vector<void*> buffers;
  Bound(aginfer::Runtime& rt,aginfer::Model& model){
    Ai(aginfer::Session::Create(rt,model,nullptr,&session));
    for(auto kind:{AI_PORT_INPUT,AI_PORT_OUTPUT}){
      uint32_t count=0;Ai(ai_session_get_port_count(session.get(),kind,&count));
      for(uint32_t i=0;i<count;++i){
        ai_port_info p;ai_port_info_init(&p);Ai(ai_session_get_port_info(session.get(),kind,i,&p));
        Check(p.port_id==buffers.size());
        void* ptr=nullptr;Cu(cudaMalloc(&ptr,p.byte_size));buffers.push_back(ptr);
        if(p.port_id==1 && kind==AI_PORT_INPUT)Check(p.dtype==AI_DTYPE_F8_E4M3 && p.byte_size==128*128);
        ai_tensor_view v;ai_tensor_view_init(&v);v.dtype=p.dtype;v.location=p.location;v.rank=p.rank;
        v.shape=p.shape;v.stride=p.stride;v.data=ptr;v.byte_size=p.byte_size;
        Ai(kind==AI_PORT_INPUT?session.BindInput(p.port_id,v):session.BindOutput(p.port_id,v));
      }
    }
    Check(buffers.size()==4 || buffers.size()==2);
  }
  ~Bound(){session=aginfer::Session{};for(auto p:buffers)cudaFree(p);}
};
int main(int argc,char**argv){try{
  Check(argc==4);
  aginfer::Runtime rt;Ai(aginfer::Runtime::Create(nullptr,&rt));
  aginfer::Model model,bad;Ai(aginfer::Model::Load(argv[1],&model));Ai(aginfer::Model::Load(argv[2],&bad));
  {
    Bound refused(rt,bad);
    Check(refused.session.Prepare()!=AI_STATUS_OK); // malformed second command cleans partial Prepare
  }
  Bound b(rt,model);Ai(b.session.Prepare());
  ai_cuda_graph_info g;ai_cuda_graph_info_init(&g);Ai(ai_session_get_cuda_graph_info(b.session.get(),&g));
  Check(g.enabled && g.instantiated && g.node_count==2);
  cudaStream_t stream;Cu(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  // Exact synthetic contract, not calibration or a model fidelity reference.
  // E4M3 0x38 = 1. BF16 input 1 => sum_K=128; input 2 => sum_K=256.
  Cu(cudaMemsetAsync(b.buffers[1],0x38,128*128,stream));
  float sw=1;
  Cu(cudaMemcpyAsync(b.buffers[2],&sw,sizeof(sw),cudaMemcpyHostToDevice,stream));
  for(int phase=0;phase<3;++phase){
    std::vector<std::uint16_t> x(256,phase==1?0x4000:0x3f80),out(256);
    Cu(cudaMemcpyAsync(b.buffers[0],x.data(),512,cudaMemcpyHostToDevice,stream));
    Cu(cudaMemsetAsync(b.buffers[3],0xff,512,stream));
    Ai(b.session.Enqueue(stream));Cu(cudaStreamSynchronize(stream));
    Cu(cudaMemcpy(out.data(),b.buffers[3],512,cudaMemcpyDeviceToHost));
    for(auto value:out)Check(value==(phase==1?0x4380:0x4300));
  }
  ai_execution_info info;ai_execution_info_init(&info);
  Ai(ai_session_get_execution_info(b.session.get(),6,&info));
  Check(info.enqueues==3 && info.commands_per_enqueue==2 && info.commands_submitted==6 && !info.fallback_count);
  Cu(cudaStreamDestroy(stream));
  std::cout<<"FP8 AIM: 2 actual graph nodes, 6 provider submissions, changed/restored/poison exact, fallback=0\n";
  aginfer::Model resident;Ai(aginfer::Model::Load(argv[3],&resident));
  Bound weights(rt,resident);Check(weights.buffers.size()==2);Ai(weights.session.Prepare());
  Ai(ai_session_get_cuda_graph_info(weights.session.get(),&g));Check(g.node_count==2);
  // No weight/scale input ports: they must come from the AIM's immutable section.
  for(int phase=0;phase<3;++phase){
    std::vector<std::uint16_t> x(256,phase==1?0x4000:0x3f80),out(256);
    Cu(cudaMemcpy(weights.buffers[0],x.data(),512,cudaMemcpyHostToDevice));
    Cu(cudaMemset(weights.buffers[1],0xff,512));
    Ai(weights.session.Enqueue());Cu(cudaDeviceSynchronize());
    Cu(cudaMemcpy(out.data(),weights.buffers[1],512,cudaMemcpyDeviceToHost));
    for(auto v:out)Check(v==(phase==1?0x4380:0x4300));
  }
  Ai(ai_session_get_execution_info(weights.session.get(),6,&info));
  Check(info.commands_submitted==6 && !info.fallback_count);
  std::cout<<"AIM-resident FP8 weight/scales: 1 input + 1 output, restored exact, fallback=0\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
