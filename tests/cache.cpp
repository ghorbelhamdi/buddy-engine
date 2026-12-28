// SPDX-License-Identifier: Apache-2.0
#include "../src/cache.hpp"
#include <numeric>
#include <set>
#include <cstdlib>
using namespace buddy;
static void check(ExpertCache& cache,const Model& model,int layer,std::vector<int> ids,size_t width=1) {
    auto bank=bank_for(model,layer);
    bool shared=false;
    std::array<int,256> count{};
    cache.visit_groups(layer,ids,[&] { require(!shared,"shared repeated");shared=true; },width,
        [&](ExpertCache::Group group) {
          require(!group.empty() && group.size()<=width,"bad group width");
          for(auto [i,got]:group) {
            require(shared && !count.at(i)++,"callback order or duplicate");
            auto verify=[&](auto input,auto output) {
                const auto want=input->expert(size_t(i));
                require(output->dim[2]==1 && output->rows==output->dim[1] && output->type==want.type &&
                        output->data.size()==want.data.size(),"cached tensor dimensions");
                require(std::memcmp(want.data.data(),output->data.data(),want.data.size())==0,
                        "cached tensor contents");
            };
            verify(bank.gate,got.gate);verify(bank.up,got.up);verify(bank.down,got.down);
          }
        });
    require(shared && std::accumulate(count.begin(),count.end(),0)==int(ids.size()),"missing selection");
    for(int id:ids) require(count[id]==1,"missing expert");
}
int main(int argc,char** argv) try {
    require(argc==3 || argc==4,"provide IQ1_S shards, optional layer overlay");
    Model m(argv[1],argv[2],argc==4?argv[3]:nullptr);
    bool vk=std::getenv("TEST_VULKAN")!=nullptr;
    // the sizes the overlay's experts have as slots, and a budget of four of the largest
    std::set<size_t> sizes;
    {
        ExpertCache any(m,8u<<20,1);
        for(int key=0;key<40*256;key++) {
            size_t n=0;
            for(int part=0;part<3;part++) n+=any.ref(key/256,part,key%256).padded();
            sizes.insert(n);
        }
    }
    const size_t four=4* *sizes.rbegin();
    for(bool direct:{false,true}) {
        ExpertCache cache(m,8u<<20,2,direct,vk);
        auto n=cache.capacity();
        require(n>=3 && n<32 && cache.reserved()<=8u<<20,"capacity");
        std::vector<int> initial(n);
        std::iota(initial.begin(),initial.end(),0);
        check(cache,m,0,initial);
        require(cache.misses==n && cache.hits==0,"cold cache");
        auto before=cache.bytes;
        std::reverse(initial.begin(),initial.end());
        check(cache,m,0,initial);
        require(cache.hits==n && cache.bytes==before,"hot cache read unnecessarily");
        check(cache,m,0,{0,20,1,21,255,254},4);
        require(cache.hits==n+2 && cache.evictions==4,"pinning");
        check(cache,m,32,{2,7,128,255,10,5,85,11,54,102,3,111,200,12,16,19,213},4);
        check(cache,m,24,{15,18,0,250,255});
        check(cache,m,39,{255,0,1});
        check(cache,m,0,{});
        for(std::vector<int> v: {std::vector<int>{-1}, {256}, {0,0}}) {
            bool refused=false;
            try {check(cache,m,0,v);} catch(const std::runtime_error&) {refused=true;}
            require(refused,"unsafe request accepted");
        }
        if(!direct) require(cache.direct_bytes==0,"buffered reads");
        cache.report(std::cout);
    }
    {
        ExpertCache prediction(m,four,2,false,vk,1);
        require(prediction.capacity()==4,"expected four cache slots");
        check(prediction,m,0,{3});
        check(prediction,m,0,{3});
        // Consume all slots in a single request to force eviction of id 3.
        check(prediction,m,1,{1,2,3,4,5,6,7,8});
        prediction.prefetch(0);
        require(prediction.prefetches==1,"missing prefetch");
        check(prediction,m,0,{3,13,23});
        require(prediction.useful==1,"lost predicted expert");
        check(prediction,m,1,{11,12,13,14,15,16,17,18});
        prediction.prefetch(0);
        check(prediction,m,0,{11,12,13,14,15});
        require(prediction.prefetches==2 && prediction.useful==1,"wrong wasted read count");
        prediction.report(std::cout);
    }
    {
        ExpertCache c(m,four,2,false,vk);
        require(c.capacity()==4,"expected four cache slots");
        check(c,m,0,{0,1,2,3});
        std::array<int,4> ids{4,0,1,2};
        auto a=c.acquire_start(0,ids);
        require(a.resident==std::vector<bool>{false,true,true,true},"hit evicted during GPU acquisition");
        c.acquire_finish(a);
        c.release_all(a.slots);
        check(c,m,0,{4,0,1,2});
        require(c.misses==5 && c.hits==7,"wrong acquisition counters");
    }
    {   // experts of two sizes: a pool of slots for each, from a budget that holds a whole layer
        ExpertCache c(m,256u<<20,4);
        std::vector<int> all(256),back(256);
        std::iota(all.begin(),all.end(),0);
        std::iota(back.rbegin(),back.rend(),0);
        if(sizes.size()==2) {
            require(c.holds_a_layer() && c.reserved()<=256u<<20 && c.capacity()>(256u<<20)/ *sizes.rbegin(),"two slot sizes gain nothing");
            for(int layer:{0,1,39,0,17}) {check(c,m,layer,all,4); check(c,m,layer,back);}
            const auto before=c.misses;
            check(c,m,17,all);
            require(c.misses==before,"a layer that was just read is not cached");
            // the GPU path's acquisition with predictions pending, and what a failed step leaves
            require(c.prefetch_ids(5,all,256)>0,"nothing predicted");
            auto a=c.acquire_start(5,back);
            c.acquire_finish(a);
            for(size_t i=0;i<back.size();i++) {
                const auto at=c.addresses(a.slots[i]);
                for(size_t part=0;part<3;part++) {
                    const auto& r=c.ref(5,int(part),back[i]);
                    require(!std::memcmp(at[part],r.tensor->file->bytes.data()+r.offset,r.bytes),"acquired expert");
                }
            }
            c.release_all(a.slots);
            c.broken();
            c.recover();
            check(c,m,5,all,4);
            c.report(std::cout);
        } else std::cout<<sizes.size()<<" slot size(s): two pools not tested\n";
    }
    bool refused=false;
    try { ExpertCache small(m,1,2); } catch(const std::runtime_error&) {refused=true;}
    require(refused,"too small budget accepted");
    // Early exit while reads are pending must still join the reader threads.
    try {
        ExpertCache interrupted(m,8u<<20,3);
        std::array<int,4> ids{1,2,3,4};
        interrupted.visit(0,ids,[]{throw 5;},[](int,ExpertBank){});
        require(false,"callback exception dropped");
    } catch(int code) {require(code==5,"unexpected exit code");}
    std::cout<<"Expert cache byte equality, ordering, eviction and shutdown passed\n";
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
