// SPDX-License-Identifier: Apache-2.0
#include "../src/forward.hpp"
#include <random>
#include <set>
using namespace buddy;

// Independent of the native code/NEON path: reconstruct weights then use
// float dot products against explicitly rounded activations.
int main(int argc,char** argv) {
    require(argc==3 || argc==4,"provide both model shards and optional overlay");
    Model m(argv[1],argv[2],argc==4?argv[3]:nullptr);
    std::mt19937 rng(123);
    std::normal_distribution<float> d;
    std::set<uint32_t> seen;
    for(auto [name,t]:m.index) if(t->packed() || t->type==bank) for(size_t e=t->type==bank?0:t->dim[2]-1;e<t->dim[2];e++) {
        const auto one=t->expert(e);
        seen.insert(one.type);
        Batch x(3,Vec(t->dim[0]));
        for(auto& col:x) for(auto& v:col) v=d(rng);
        auto y=project(*t,x,e);
        require(project(one,x)==y,"an expert differs from its place in the tensor");
        require(matvec(*t,x[0],e)==y[0],"inconsistent single path");
        for(size_t c=0;c<x.size();++c) {
            for(size_t k=0;k<t->dim[0];k+=64) {
                auto a=packed::quantize(std::span<const float,64>(x[c].data()+k,64));
                for(int i=0;i<64;i++) x[c][k+i]=a.q[i]*a.scale;
            }
            // rotated weights: the same product in the plain basis
            if(one.rotated()) packed::unrotate(x[c],m.signs.at(x[c].size()));
            for(size_t r=0;r<t->dim[1];r+=std::max(size_t(1),t->dim[1]/20)) {
                Vec w=row(*t,e*t->dim[1]+r);
                require(w==row(one,r),"a row differs from its place in the tensor");
                if(one.rotated()) packed::unrotate(w,m.signs.at(w.size()));
                double sum=0,mag=0;
                for(size_t k=0;k<w.size();k++) {
                    double p=double(w[k])*x[c][k];
                    sum+=p;
                    mag+=std::abs(p);
                }
                require(std::abs(y[c][r]-sum)<(one.rotated()?2e-6:1e-6)*(1+mag),"bad packed dot");
            }
        }
    }
    std::cout<<"Packed matrix and expert checks passed for"<<std::hex;
    for(auto type:seen) std::cout<<" 0x"<<type;
    std::cout<<'\n';
}
