// SPDX-License-Identifier: Apache-2.0
#include "../src/forward.hpp"
#include <random>
using namespace buddy;

// Independent of the native code/NEON path: reconstruct weights then use
// float dot products against explicitly rounded activations.
int main(int argc,char** argv) {
    require(argc==3 || argc==4,"provide both model shards and optional overlay");
    Model m(argv[1],argv[2],argc==4?argv[3]:nullptr);
    std::mt19937 rng(123);
    std::normal_distribution<float> d;
    bool seen2=false,seen4=false;
    for(auto [name,t]:m.index) if(t->packed()) {
        seen2|=t->type==block2;
        seen4|=t->type==block4;
        Batch x(3,Vec(t->dim[0]));
        for(auto& col:x) for(auto& v:col) v=d(rng);
        size_t e=t->dim[2]-1;
        auto y=project(*t,x,e);
        require(matvec(*t,x[0],e)==y[0],"inconsistent single path");
        for(size_t c=0;c<x.size();++c) {
            for(size_t k=0;k<t->dim[0];k+=64) {
                auto a=packed::quantize(std::span<const float,64>(x[c].data()+k,64));
                for(int i=0;i<64;i++) x[c][k+i]=a.q[i]*a.scale;
            }
            for(size_t r=0;r<t->dim[1];r+=std::max(size_t(1),t->dim[1]/20)) {
                Vec w=row(*t,e*t->dim[1]+r);
                double sum=0,mag=0;
                for(size_t k=0;k<w.size();k++) {
                    double p=double(w[k])*x[c][k];
                    sum+=p;
                    mag+=std::abs(p);
                }
                require(std::abs(y[c][r]-sum)<1e-6*(1+mag),"bad packed dot");
            }
        }
    }
    require(seen2 && seen4,"expected both packed types");
    std::cout<<"Packed matrix and expert checks passed\n";
}
