// SPDX-License-Identifier: Apache-2.0
#include "../src/forward.hpp"
#include <random>
#include <set>
using namespace buddy;
int main(int argc,char** argv) try {
    require(argc==3,"give both shards");
    Model m(argv[1],argv[2]);
    std::mt19937 rng(123);
    std::normal_distribution<float> d;
    std::set<int> seen;
    gguf_dot::enabled=true;
    for(auto [name,t]:m.index) {
        if(!gguf_dot::kernel(t->type)) continue;
        if(!seen.insert(t->type).second && name!="output.weight") continue;
        Batch x(5,Vec(t->dim[0]));
        for(size_t c=1;c<x.size();c++) for(float& v:x[c]) v=d(rng);
        const size_t expert=t->dim[2]-1;
        Tensor sample=*t;
        sample.data=t->data.subspan(expert*t->dim[1]*t->stride);
        sample.dim[2]=1;
        sample.rows=sample.dim[1]=std::min(size_t(128),t->dim[1]);
        auto y=project(sample,x);
        for(size_t c=0;c<x.size();c++) {
            auto single=matvec(sample,x[c]);
            if(single!=y[c]) {
                std::cerr<<name<<" column="<<c<<" mismatch\n";
                throw std::runtime_error("single vs batch");
            }
        }
        double maxerr=0;
        for(size_t c=0;c<x.size();c++) {
            for(size_t i=0;i<x[c].size();i+=32) {
                float peak=0;
                for(size_t j=i;j<i+32;j++) peak=std::max(peak,std::abs(x[c][j]));
                if(peak) for(size_t j=i;j<i+32;j++)
                    x[c][j]=std::round(x[c][j]/(peak/127))*(peak/127);
            }
            for(size_t r=0;r<sample.rows;r++) {
                Vec w=row(*t,expert*t->dim[1]+r);
                double sum=0,mag=0;
                for(size_t j=0;j<w.size();j++) {
                    double p=double(w[j])*x[c][j];
                    sum+=p; mag+=std::abs(p);
                }
                double err=std::abs(sum-y[c][r])/(1+mag);
                require(err<1e-6,"dot disagrees with decoded weights");
                maxerr=std::max(maxerr,err);
            }
        }
        std::cout<<name<<" type="<<t->type<<" max normalized error="<<maxerr<<std::endl;
    }
    require(seen.size()==7,"missing dot format");
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
