// SPDX-License-Identifier: Apache-2.0
#include "../src/packed.hpp"
#include "../src/profile.hpp"
#include <numeric>
#include <random>
#include <sstream>
using namespace buddy;

int main() {
    using Block=std::array<float,64>;
    std::vector<Block> x(1024*32);
    std::mt19937 rng(37);
    std::normal_distribution<float> next;
    for(auto& row:x) for(auto& v:row) v=next(rng);
    x[0].fill(0);
    for(int i=0;i<64;i++) x[1][i]=i-31.5f;
    x[1][63]=127;
    x[2].fill(std::numeric_limits<float>::denorm_min());
    x[3].fill(-std::numeric_limits<float>::max());
    std::vector<packed::Activation> a(x.size()),b(x.size());
    std::vector<int32_t> as(x.size()),bs(x.size());
    auto run=[&](bool fast) {
        auto start=PromptTimes::Clock::now();
        for(size_t i=0;i<x.size();i++) {
            if(fast) b[i].scale=packed::quantize_sum(x[i],b[i].q.data(),bs[i]);
            else {
                a[i]=packed::quantize(x[i]);
                as[i]=std::accumulate(a[i].q.begin(),a[i].q.end(),0);
            }
        }
        return std::chrono::duration<double,std::milli>(PromptTimes::Clock::now()-start).count();
    };
    std::vector<double> ms[2];
    for(int i=0;i<18;i++) for(int j=0;j<2;j++) {
        int f=(i+j)%2;
        double t=run(f);
        if(i>=2) ms[f].push_back(t);
    }
    require(as==bs && !std::memcmp(a.data(),b.data(),a.size()*sizeof(a[0])),"expert input mismatch");
    for(auto& v:ms) std::sort(v.begin(),v.end());
    printf("1024 expert inputs: %.3f -> %.3f ms, identical\n",(ms[0][7]+ms[0][8])/2,(ms[1][7]+ms[1][8])/2);
    for(float bad:{NAN,INFINITY,-INFINITY}) {
        x[0][7]=bad;
        bool rejected=false;
        try {packed::quantize_sum(x[0],b[0].q.data(),bs[0]);} catch(const std::runtime_error&) {rejected=true;}
        require(rejected,"nonfinite input accepted");
    }
    double gpu=3,reads=4;
    PromptTimes p(PromptTimes::Clock::now(),&gpu,&reads);
    p.enter(PromptTimes::layer_submit);
    p.last-=std::chrono::seconds(7);
    gpu+=5; reads+=1;
    p.enter(PromptTimes::session);
    require(p.seconds[PromptTimes::layer_submit]>=1 && p.seconds[PromptTimes::layer_submit]<2 &&
            p.seconds[PromptTimes::read_wait]==1,"wait accounting");
    std::ostringstream out;
    p.report(out);
    printf("%s",out.str().c_str());
}
