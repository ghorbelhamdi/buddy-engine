// SPDX-License-Identifier: Apache-2.0
// A prompt chunk's per-layer embeddings prepared ahead: the bits a token by token run gives, whatever was prepared.
// Needs the model's two shards (only the embedding table and two matrices are read), no GPU.
#include "../src/forward.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace buddy;

int main(int argc,char** argv) try {
    require(argc>=3,"provide two shards");
    Model m(argv[1],argv[2]);
    Reference ref(m);
    const size_t n=argc>3?size_t(std::atoi(argv[3])):600;
    std::mt19937 rng(3);
    std::vector<uint32_t> text(n+2);
    for(auto& t:text) t=rng()%150000;
    const std::span<const uint32_t> all(text);
    auto same=[&](const Batch& keys,const Batch& values,size_t at,size_t count) {
        for(size_t c=0;c<count;c+=count/40+1) {
            const auto e=ref.ple_embedding(all[at+c],all.first(at+c));
            require(keys[c]==matvec(m.at("blk.1.ple_key.weight"),e) && values[c]==matvec(m.at("blk.1.ple_value.weight"),e),
                    "an embedding prepared ahead differs");
        }
    };
    for(size_t before:{size_t(0),size_t(1),size_t(2)}) {   // (the start of a prompt has none or one before it)
        const auto history=all.first(before);
        auto job=ref.ple_chunk(history,all.subspan(before,40));
        require(job->covers(history,all.subspan(before,40)) && job->covers(history,all.subspan(before,24)),"its own tokens");
        require(!job->covers(history,all.subspan(before,41)),"more tokens than were prepared");
        require(!job->covers(all.first(before+1),all.subspan(before+1,24)),"another place");
        auto [keys,values]=job->result.get();
        require(keys.size()==40 && values.size()==40 && !job->covers(history,all.subspan(before,40)),"taken once");
        same(keys,values,before,40);
    }
    auto start=std::chrono::steady_clock::now();
    auto ms=[&] {auto t=std::chrono::steady_clock::now(); double d=std::chrono::duration<double,std::milli>(t-start).count(); start=t; return d;};
    for(size_t limit:{size_t(4),size_t(1)}) {   // (one lane: a warm phone)
        worker_limit=limit;
        ms();
        auto job=ref.ple_chunk(all.first(2),all.subspan(2));
        auto [keys,values]=job->result.get();
        std::cout<<n<<" tokens, "<<limit<<" lanes: "<<ms()<<" ms\n";
        same(keys,values,2,n);
    }
    ms();
    {auto job=ref.ple_chunk(all.first(2),all.subspan(2));}
    std::cout<<"one no longer wanted ends after "<<ms()<<" ms\n";
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
