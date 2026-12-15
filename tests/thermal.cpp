// SPDX-License-Identifier: Apache-2.0
#include "../src/thermal.hpp"
#include <array>
#include <cassert>
#include <iostream>

using namespace buddy;
using namespace buddy::thermal;
int main() {
    HvxPolicy hvx;
    Reading sample;
    hvx.update(sample,{2,false}); assert(!hvx.allowed);
    sample.hvx=64;
    hvx.update(sample,{2,false}); assert(hvx.allowed);
    sample.hvx=75;
    hvx.update(sample,{4,false}); assert(!hvx.allowed);
    sample.hvx=69;
    hvx.update(sample,{4,false}); assert(!hvx.allowed);
    sample.hvx=64;
    hvx.update(sample,{4,false}); assert(hvx.allowed);
    hvx.update(sample,{1,false}); assert(!hvx.allowed);
    Policy p;
    auto check=[&](Reading r,Placement expected,bool hardware=true) {
        assert(p.update(r,hardware)==expected);
    };
    check({}, {2,false});
    Reading cool{0,0.5f,38,51,43};
    check(cool,{2,false},false);
    check(cool,{2,true});
    check(cool,{4,false});
    check({2,NAN,41,59,48},{2,true});
    check({2,NAN,41,53,48},{2,true});
    check({2,NAN,41,51,48},{2,false});
    check({0,0.96f,41,59,48},{1,false});
    check({}, {1,false});
    for(int i=0;i<6;i++) check(cool,i<2?Placement{1,false}:i<5?Placement{2,true}:Placement{4,false});
    check({0,0.8f,40,82,71},{2,false});
    check({0,NAN,50,63,43},{1,false});   // (limit 53: one lane from 3 below it, two from 6 below)
    check({3,NAN,38,65,41},{1,false,true});
    check(cool,{1,false,true});
    p={};
    check({-1,NAN,53},{1,false,true});
    p={};
    check({-1,NAN,47},{2,false});
    setenv("BUDDY_CPUS","-7,frog,2-3,73,4",1);
    assert(WorkerConfig::from_env().cpus==std::vector<int>({2,3,4}));
    unsetenv("BUDDY_CPUS");
    setenv("BUDDY_THREADS","6",1);
    for(int i=0;i<12;i++) for(size_t n:{6,4,2,1,2,4}) {
        worker_limit=n;
        assert(workers().size()==n);
        for(int pass=0;pass<40;pass++) {
            std::array<std::atomic<int>,73> seen{};
            std::atomic<size_t> calls{};
            workers().parallel(seen.size(),[&](size_t begin,size_t end) {
                ++calls;
                for(size_t k=begin;k<end;k++) ++seen.at(k);
            });
            assert(calls==n);
            for(auto& x:seen) assert(x==1);
        }
        bool propagated=false;
        try {
            workers().parallel(13,[](size_t,size_t end) {if(end==13) throw 42;});
        } catch(int e) {propagated=e==42;}
        assert(propagated);
    }
    worker_limit=6;
    auto r=Sensors().read();
    std::cout<<"Thermal policy and 2880 worker passes matched. Live skin="<<r.skin
             <<" cpu="<<r.cpu<<" gpu="<<r.gpu<<" status="<<r.status<<" forecast="<<r.forecast<<"\n";
    try {
        Scheduler scheduler(false,false);
        scheduler.poll();
        assert(worker_limit<=4 && !scheduler.use_gpu());
    } catch(const std::runtime_error& e) {assert(std::string(e.what())=="thermal stop");}
    assert(worker_limit==6);
}
