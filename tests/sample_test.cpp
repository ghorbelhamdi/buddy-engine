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
    std::puts("sample: ok");
}
