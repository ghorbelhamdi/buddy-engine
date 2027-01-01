// SPDX-License-Identifier: Apache-2.0
// Checks the sampler: greedy at temperature 0, presence penalty, top_k, top_p and the drawn frequencies.
#include "../src/sample.hpp"
#include <cstdio>
#include <cstdlib>
#include <map>
using namespace buddy;
static void check(bool ok,const char* what) {if(!ok) {std::fprintf(stderr,"FAIL: %s\n",what); std::exit(1);}}
int main() {
    std::vector<float> s{1.0f,3.0f,2.0f,0.5f};
    Sampler greedy;
    check(greedy.pick(s)==1,"greedy picks the best");
    Sampler pen({0,1,1.5f,0,1});
    check(pen.pick(s)==1,"first pick");
    check(pen.pick(s)==2,"presence moves the next pick off a token already written");
    // a temperature next to zero, without a top_k: the best one
    for(float temperature:{1e-40f,1e-20f,1e-5f}) {
        Sampler cold({temperature,0.95f,0,0,3});
        const std::vector<float> few{0.5f,2.0f,1.9f,-3.0f};
        if(cold.pick(few)!=1) {std::puts("sample: a temperature next to zero"); return 1;}
    }
    // top_k 1 at any temperature: the best only
    Sampler k1({1.0f,1,0,1,7});
    for(int i=0;i<200;i++) check(k1.pick(s)==1,"top_k 1");
    // top_p: probabilities at T=1 of {3,2,1,0.5} ~ .61 .23 .08 .05; top_p .8 keeps the first two
    Sampler p({1.0f,0.8f,0,0,42});
    std::map<uint32_t,int> n;
    for(int i=0;i<20000;i++) n[p.pick(s)]++;
    check(n[0]==0 && n[3]==0,"top_p keeps only the first two");
    double share=n[1]/20000.0;   // .61/(.61+.23) ~ .73
    check(share>0.70 && share<0.76,"drawn in proportion");
    // same seed, same choices
    Sampler a({0.7f,0.8f,1.5f,20,9}),b({0.7f,0.8f,1.5f,20,9});
    for(int i=0;i<50;i++) check(a.pick(s)==b.pick(s),"seeded draws repeat");
    // without top_k only a part of the scores is sorted: the same draws as with all of them sorted
    std::mt19937 random(5);
    std::normal_distribution<float> normal(0,4);
    for(float top_p:{0.5f,0.9f,0.95f,0.999f}) for(float temperature:{0.5f,1.0f,1.7f}) {
        Sampler some({temperature,top_p,0,0,11});
        std::mt19937_64 same(11);
        for(int round=0;round<40;round++) {
            std::vector<float> many(5003);
            for(auto& v:many) v=normal(random);
            std::vector<uint32_t> order(many.size());
            for(uint32_t i=0;i<order.size();i++) order[i]=i;
            std::sort(order.begin(),order.end(),[&](auto a,auto b) {return many[a]>many[b];});
            double sum=0,run=0,total=0;
            auto weight=[&](uint32_t i) {return std::exp((double(many[i])-double(many[order[0]]))/double(temperature));};
            for(auto i:order) sum+=weight(i);
            size_t keep=0;
            while(run<double(top_p)*sum) run+=weight(order[keep++]);
            for(size_t i=0;i<keep;i++) total+=weight(order[i]);
            double r=std::uniform_real_distribution<double>(0,total)(same);
            size_t i=0;
            while(i+1<keep && (r-=weight(order[i]))>0) ++i;
            check(some.pick(many)==order[i],"top_p without top_k");
        }
    }
    std::puts("sample: ok");
}
