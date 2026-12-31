// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "layers.hpp"
#include "../sample.hpp"
#include <fstream>

namespace buddy::mcpm {
// What Linux says programs can take without swapping (0: unknown).
inline size_t memory_available() {
    std::ifstream f("/proc/meminfo");
    std::string line;
    while(std::getline(f,line)) if(line.starts_with("MemAvailable:")) return size_t(std::strtoull(line.c_str()+13,nullptr,10))*1024;
    return 0;
}
// The likeliest token, the first of equal ones.
inline uint32_t best(std::span<const float> scores) {
    constexpr size_t wide=16;
    std::array<float,wide> top;
    top.fill(-INFINITY);
    const size_t whole=scores.size()/wide*wide;
    for(size_t i=0;i<whole;i+=wide) for(size_t j=0;j<wide;j++) top[j]=scores[i+j]>top[j]?scores[i+j]:top[j];
    float most=*std::ranges::max_element(top);
    for(size_t i=whole;i<scores.size();i++) most=std::max(most,scores[i]);
    return uint32_t(std::ranges::find(scores,most)-scores.begin());
}
// The model with a text it has read: the GPU, the experts in memory, the tokens.
class Runner {
    Device gpu;
    std::unique_ptr<Arena> arena;
    std::unique_ptr<Experts> experts;
    std::unique_ptr<Layers> layers;
    std::vector<uint32_t> text;
    size_t written=0;                        // tokens read one by one

    // The keys grow into memory that other programs have left; when that gets short, into the experts' own.
    void make_room(size_t tokens) {
        const size_t more=layers->growth(tokens);
        if(!more) return;
        const size_t free=memory_available();
        if(!free || free>=more+floor) return;
        const size_t before=arena->bytes();
        if(before>arena->least) arena->resize(before-std::min(before-arena->least,more));
    }
public:
    static constexpr size_t floor=size_t(1200)<<20;    // memory that stays free while a text grows
    static constexpr size_t beside=size_t(1200)<<20;   // what this takes beside the experts, with a text of 4,096 tokens
    static constexpr size_t context=32768;
    std::function<void()> poll;              // asked before every token and between a prompt's layers; it may throw: the text stays as it was
    std::function<void(size_t)> on_read;     // tokens of the text read so far

    Runner(const Weights& w,size_t bytes,size_t readers) {
        arena=std::make_unique<Arena>(gpu,w,std::max(bytes,Arena::smallest(w.sizes)),readers);
        experts=std::make_unique<Experts>(gpu,w,*arena);
        layers=std::make_unique<Layers>(gpu,w,*experts,context);
        layers->poll=[this] {if(poll) poll();};
        arena->fill();
    }
    std::span<const uint32_t> history() const {return text;}
    const Arena& memory() const {return *arena;}
    const Experts& routed() const {return *experts;}
    const std::string& device() const {return gpu.name;}
    void cut(size_t tokens) {
        layers->cut(tokens);
        text.resize(layers->length);
    }
    // Reads tokens after the text. With score, returns what the model gives to each possible next token.
    std::span<const float> read(std::span<const uint32_t> ids,bool score=true) {
        thread_local const bool placed=(prefer_fast_cores(),true);   // (short naps would leave it on a slow one)
        (void)placed;
        while(!ids.empty()) {
            const auto part=ids.first(std::min(Layers::together,ids.size()));
            ids=ids.subspan(part.size());
            make_room(text.size()+part.size());
            layers->read(part,score && ids.empty());
            if(part.size()==1 && ++written%16==0) arena->balance();
            text.insert(text.end(),part.begin(),part.end());
            if(on_read) on_read(text.size());
        }
        return layers->scores.as<float>();
    }
};
}
