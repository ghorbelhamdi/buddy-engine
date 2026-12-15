// SPDX-License-Identifier: Apache-2.0
#include "../src/forward.hpp"
#include <iostream>
#define BUDDY_HVX_TEST
#include "../dsp/buddy_q8.c"

using namespace buddy;
namespace hx=buddy::hexagon;
struct Fake final : hx::Channel {
    enum Failure {none,allocation,io,bad,nonfinite};
    Failure fault=none;
    uint64_t handle=0;
    static inline size_t allocated=0;
    Fake() {
        BuddyRpcArg a{};
        require(!buddy_q8_skel_handle_invoke(0,1,&a),"open");
        handle=a.handle;
    }
    ~Fake() override {buddy_q8_skel_handle_invoke(handle,1u<<24,nullptr);}
    void* allocate(size_t n) override {
        if(fault==allocation) return nullptr;
        void* p=nullptr;
        if(posix_memalign(&p,128,n)!=0) return nullptr;
        if(p) ++allocated;
        return p;
    }
    void release(void* ptr) noexcept override {--allocated;std::free(ptr);}
    int invoke(BuddyRpcArg* args) noexcept override {
        if(fault==io) return 7;
        int rc=buddy_q8_skel_handle_invoke(handle,BUDDY_Q8_METHOD,args);
        if(!rc && fault==bad) std::fill_n((float*)args[2].buffer.ptr,args[2].buffer.len/4,999.f);
        if(!rc && fault==nonfinite) ((float*)args[2].buffer.ptr)[13]=NAN;
        return rc;
    }
};

int main(int argc,char** argv) try {
    bool full=argc==4 && View(argv[3])=="--full";
    require(argc==3 || full,"provide two GGUF shards [--full]");
    Model m(argv[1],argv[2]);
    gguf_dot::enabled=true;
    auto& a=m.at("blk.0.hc_attn_down_inject.weight");
    auto& b=m.at("blk.39.hc_ffn_down_inject.weight");
    auto& other=m.at("blk.0.hc_attn_up.weight");
    require(buddy_q8_skel_handle_invoke(0,BUDDY_Q8_METHOD,nullptr)!=0,"invalid handle");
    {
        Fake f;
        hx::Buffer buf(f,hx::weight_bytes);
        BuddyRpcArg args[3]{};
        args[0].buffer={buf.ptr,hx::weight_bytes};
        args[1].buffer={buf.ptr,hx::input_bytes};
        args[2].buffer={buf.ptr,hx::output_bytes-1};
        require(f.invoke(args)!=0,"short result accepted");
        args[2].buffer={buf.ptr,hx::output_bytes};
        args[1].buffer.len=hx::input_bytes*65;
        require(f.invoke(args)!=0,"oversized batch accepted");
        args[1].buffer={(uint8_t*)buf.ptr+1,hx::input_bytes};
        require(f.invoke(args)!=0,"misaligned buffer accepted");
    }
    uint32_t seed=123;
    hx::Batch input(64,std::vector<float>(8192)),actual;
    for(size_t c=1;c<input.size();c++) for(auto& v:input[c])
        v=float(int((seed=1664525u*seed+1013904223u)>>16)-32768)/1024;
    {
        hx::Mixer mixer(std::make_unique<Fake>());
        auto compare=[&](const Tensor& t,size_t n) {
            hx::Batch x(input.begin(),input.begin()+n);
            hx::Batch reference(n,std::vector<float>(260));
            require(gguf_dot::project(t,x,reference,0),"missing CPU reference");
            require(mixer.run(t,x,actual),"offload rejected");
            float worst=0;
            for(size_t c=0;c<n;c++) for(size_t r=0;r<260;r++) {
                float expected=reference[c][r];
                float error=std::abs(actual[c][r]-expected)/(1+std::abs(expected));
                require(std::isfinite(error) && error<0.0001f,"wrong projection");
                if(r>=hx::rows) require(actual[c][r]==expected,"CPU rows changed");
                worst=std::max(worst,error);
            }
            std::cout<<t.name<<" columns="<<n<<" max_scaled_error="<<worst<<'\n';
        };
        compare(a,4);compare(b,5);compare(a,64);
        require(mixer.calls==3 && mixer.tokens==73 && mixer.allocated()==2*hx::weight_bytes,"reuse");
        require(!mixer.run(other,input,actual),"wrong type accepted");
        hx::Batch small(input.begin(),input.begin()+2);
        require(!mixer.run(a,small,actual),"decode unexpectedly offloaded");
    }
    hx::Batch small(input.begin(),input.begin()+4);
    for(auto fault:{Fake::io,Fake::bad,Fake::nonfinite,Fake::allocation}) {
        auto channel=std::make_unique<Fake>();
        auto* raw=channel.get();
        hx::Mixer mixer(std::move(channel));
        raw->fault=fault;
        require(!mixer.run(a,small,actual) && !mixer.available() && !mixer.allocated(),"failed offload reused");
    }
    auto broken=std::make_unique<Fake>();
    broken->fault=Fake::bad;
    bool refused=false;
    try {hx::Mixer probe(std::move(broken));} catch(const std::runtime_error&) {refused=true;}
    require(refused && Fake::allocated==0,"probe failure or allocation leak");
    std::cout<<"Simulated HVX kernel and CPU split checks passed\n";
    if(full) {
        std::array<uint32_t,4> prompt{760,6511,314,760};
        auto forward=[&](hx::Mixer* mixer) {
            Reference ref(m);
            ref.parallel_experts=true;
            ref.enable_thermal();
            ref.npu=mixer;
            return ref.forward(prompt,Reference::Scores::last).front();
        };
        auto cpu=forward(nullptr);
        {
            hx::Mixer simulated(std::make_unique<Fake>());
            auto scores=forward(&simulated);
            require(simulated.calls==80 && simulated.tokens==320,"not all 80 mixer matrices ran");
            require(simulated.allocated()==90u*1024*1024,"wrong memory bound");
            require(scores==cpu,"simulated forward logits differ from CPU");
            simulated.report();
        }
        {
            auto channel=std::make_unique<Fake>();
            auto* raw=channel.get();
            hx::Mixer interrupted(std::move(channel));
            raw->fault=Fake::io;
            auto scores=forward(&interrupted);
            require(!interrupted.available() && scores==cpu,"RPC failure changed forward results");
        }
        require(Fake::allocated==0,"full forward buffer leak");
        std::cout<<"40 layers, 80 split matrices and RPC failure fallback matched "<<cpu.size()<<" logits\n";
    }
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
