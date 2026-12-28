// SPDX-License-Identifier: Apache-2.0
// The CPU projection of many columns (the per-layer embeddings of a prompt chunk) against one dot product after the
// other: the same bits for every column count. Needs no model. An argument (columns): times both instead.
#include "../src/forward.hpp"
#include <iostream>
#include <random>
using namespace buddy;

static Tensor tensor(uint32_t type,size_t width,size_t rows,const std::vector<uint8_t>& data) {
    std::vector<uint8_t> header;
    auto put=[&](auto v) {
        auto p=reinterpret_cast<const uint8_t*>(&v);
        header.insert(header.end(),p,p+sizeof v);
    };
    put(uint64_t(1)); put('w'); put(2u); put(uint64_t(width)); put(uint64_t(rows)); put(type); put(uint64_t(0));
    Cursor cursor{header};
    Tensor t(cursor);
    require(t.bytes==data.size(),"test tensor size");
    t.data=data;
    return t;
}
int main(int argc,char** argv) try {
    std::mt19937 rng(11);
    std::normal_distribution<float> normal;
    auto check=[&](uint32_t type,size_t width,size_t rows,size_t columns,bool timed) {
        std::vector<uint8_t> data(width*rows*(type==30?2:4));
        for(size_t i=0;i<width*rows;i++) {
            const float v=normal(rng)*0.02f;
            if(type==30) std::memcpy(data.data()+2*i,reinterpret_cast<const char*>(&v)+2,2);
            else std::memcpy(data.data()+4*i,&v,4);
        }
        const auto t=tensor(type,width,rows,data);
        Batch x(columns,Vec(width)),want(columns,Vec(rows));
        for(auto& c:x) for(auto& v:c) v=normal(rng);
        auto plain=[&](size_t begin,size_t end) {
            Vec w(width);
            for(size_t r=begin;r<end;r++) {
                decode(t,r,w);
                for(size_t c=0;c<columns;c++) want[c][r]=dot(x[c],w);
            }
        };
        std::array<double,2> best{1e9,1e9};
        for(int rep=0;rep<(timed?5:1);rep++) {
            auto t0=std::chrono::steady_clock::now();
            workers().parallel(rows,plain);
            auto t1=std::chrono::steady_clock::now();
            const auto y=project(t,x);
            auto t2=std::chrono::steady_clock::now();
            for(size_t c=0;c<columns;c++) require(!std::memcmp(y[c].data(),want[c].data(),rows*4),"projection in blocks differs");
            best[0]=std::min(best[0],std::chrono::duration<double,std::milli>(t1-t0).count());
            best[1]=std::min(best[1],std::chrono::duration<double,std::milli>(t2-t1).count());
        }
        if(timed) std::cout<<columns<<" columns, "<<rows<<" x "<<width<<": "<<best[0]<<" -> "<<best[1]<<" ms\n";
    };
    gguf_dot::enabled=true;
    if(argc>1) {
        for(size_t rows:{8192,2048}) check(30,2048,rows,size_t(std::atoi(argv[1])),true);
        return 0;
    }
    for(size_t columns:{1,2,3,4,5,28,63,64,65,67,130}) for(auto [width,rows]:{std::pair{size_t(2048),size_t(257)},{size_t(100),size_t(33)},{size_t(64),size_t(1)}})
        for(uint32_t type:{30u,0u}) check(type,width,rows,columns,false);
    std::cout<<"Projections in blocks: the same bits for 1 to 130 columns\n";
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
