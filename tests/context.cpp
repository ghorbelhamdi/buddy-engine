// SPDX-License-Identifier: Apache-2.0
#include "../src/forward.hpp"
#include <random>
using namespace buddy;

// Construct blocks whose known ranking is independent of rotary position.
// The fourth query head decides which block to omit. Negative responses on
// the first head must be rectified before summing across heads.
static void selection() {
    SparseKeys keys;
    Vec weights(128,1.f);
    for(size_t i=0;i<Reference::context;i++) {
        Vec raw(128);
        raw[67]=(i/4==100 ? -1.f : 1.f);
        raw[68]=(i/4==100 ? 0.f : -3.f);
        keys.append(i,raw,weights);
        size_t n=i+1;
        if(n<2047 || (n>2056 && n<Reference::context-3)) continue;
        Vec q(512);
        q[68]=1; q[384+67]=1;
        auto ids=keys.select(n,q,weights);
        if(n<=2051) require(ids.empty(),"dropped visible dense token");
        else {
            require(ids.size()==2048+n%4,"wrong number of visible tokens");
            for(size_t j=0;j<2048;j++)
                require(ids[j]==(j<400?j:j+4),"wrong block, tie order or sign");
            for(size_t j=2048;j<ids.size();j++)
                require(ids[j]==n-n%4+j-2048,"incomplete tail lost");
        }
    }
    SparseKeys angle;
    for(size_t i=0;i<8;i++) {
        Vec raw(128);
        raw[0]=float(i%4+1);
        raw[64]=1;
        angle.append(i,raw,weights);
    }
    float inv=1/std::sqrt((2.5f*2.5f+1)/128+1e-6f);
    require(std::abs(angle.pooled[128]-2.5f*inv*std::cos(4.f))<1e-5f &&
            std::abs(angle.pooled[160]-2.5f*inv*std::sin(4.f))<1e-5f &&
            std::abs(angle.pooled[192]-inv)<1e-5f,"pooling, norm or rotary phase");
    std::cout<<"Selection, ties, tail and rotary checks passed\n";
}

// Run a real full-attention layer on both sides of the sparse boundary
// using the same synthetic prior state, once batched and once token by token.
static void transition(const Model& m) {
    Reference ref(m);
    ref.prefix="blk.3.";
    std::mt19937 rng(123);
    std::normal_distribution<float> d;
    auto randomize=[&](auto& v){for(auto& x:v) x=d(rng);};
    constexpr size_t base=2050;
    LayerState a;
    a.keys.resize(base*512);
    a.values.resize(base*512);
    a.index.pooled.resize(base/4*128);
    randomize(a.keys);randomize(a.values);randomize(a.index.pooled);randomize(a.index.pending);
    LayerState b=a;
    Batch x(5,Vec(2048));
    for(auto& col:x) randomize(col);
    auto y=ref.process_attention(x,a,base,true);
    for(size_t j=0;j<x.size();j++) {
        auto z=ref.process_attention({x[j]},b,base+j,true);
        require(y[j]==z[0],"sparse attention depends on batch split");
        for(float v:y[j]) require(std::isfinite(v),"nonfinite attention");
    }
    require(a.keys==b.keys && a.values==b.values && a.index.pooled==b.index.pooled &&
            a.index.pending==b.index.pending,"state depends on batch split");
    std::cout<<"Real layer 3 crossed 2051/2052 with identical batched and sequential outputs\n";
}
int main(int argc,char** argv) try {
    selection();
    if(argc==3) {
        Model model(argv[1],argv[2]);
        transition(model);
        if(gguf_dot::available) {gguf_dot::enabled=true;transition(model);}
    } else require(argc==1,"provide both model shards");
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
