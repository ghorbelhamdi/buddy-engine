// SPDX-License-Identifier: Apache-2.0
#include "../src/prefix.hpp"
#include <chrono>
#include <iostream>

using namespace buddy;

static void check(const LayerState& a,const LayerState& b) {
    require(a.conv==b.conv && a.memory==b.memory && a.keys==b.keys && a.values==b.values &&
            a.index.pending==b.index.pending && a.index.pooled==b.index.pooled,
            "restored layer mismatch");
}

// Generate nonuniform finite data of realistic prefix size without replaying
// thousands of tokens. This measures file I/O only. See prefix_state.py
// for real prompt evaluation with independent processes.
static void populate(Reference& ref,Speculator& spec,size_t n) {
    uint32_t seed=123;
    auto fill=[&](auto& values) {
        for(auto& x:values) x=float((seed=1664525u*seed+1013904223u)>>8)*0x1p-24f;
    };
    auto attention=[&](LayerState& layer) {
        layer.keys.resize(n*512); layer.values.resize(n*512);
        layer.index.pooled.resize(n/4*128);
        fill(layer.keys);fill(layer.values);fill(layer.index.pooled);fill(layer.index.pending);
    };
    ref.history.resize(n);
    std::iota(ref.history.begin(),ref.history.end(),0);
    ref.ple_history.resize(8192*9);
    fill(ref.ple_history);
    for(size_t i=0;i<ref.states.size();i++) {
        auto& layer=ref.states[i];
        if(i%4==3) attention(layer);
        else {
            layer.conv.resize(3*8192);
            layer.memory.resize(32*128*128);
            fill(layer.conv); fill(layer.memory);
        }
    }
    spec.draft.position=n;
    attention(spec.draft.state);
    fill(spec.previous);
}

int main(int argc,char** argv) try {
    require(argc==4,"provide two shards and an unused temporary file path");
    prefix::Checksum crc;
    crc.update("123456789",9);
    require(crc.finish()==0xe3069283,"CRC32C mismatch");
    Model m(argv[1],argv[2]);
    Reference a(m),b(m);
    Speculator x(a),y(b);
    populate(a,x,2986);
    auto prompt=a.history;
    prompt.push_back(314);
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    prefix::save(argv[3],a,&x);
    struct Cleanup {
        const char* path;
        ~Cleanup(){unlink(path);}
    } cleanup{argv[3]};
    auto saved=Clock::now();
    auto n=prefix::Snapshot::read_file(argv[3],m,true,prompt).install(b,&y);
    auto restored=Clock::now();
    require(n==2986 && a.history==b.history && a.ple_history==b.ple_history,"history mismatch");
    for(size_t i=0;i<a.states.size();i++) check(a.states[i],b.states[i]);
    require(y.draft.position==n && x.previous==y.previous,"draft mismatch");
    check(x.draft.state,y.draft.state);
    struct stat st{};
    require(stat(argv[3],&st)==0,"missing state");
    std::cout<<"Synthetic state round trip matched tokens="<<n<<" bytes="<<st.st_size
             <<" save_s="<<std::chrono::duration<double>(saved-start).count()
             <<" restore_s="<<std::chrono::duration<double>(restored-saved).count()<<'\n';
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
