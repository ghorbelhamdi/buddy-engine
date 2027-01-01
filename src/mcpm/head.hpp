// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "dense.hpp"
#include "model.hpp"
#include "../workers.hpp"
#include "../weights.hpp"

namespace buddy::mcpm {
namespace spv {
#include "spv_m_head1.inc"
#include "spv_m_head4.inc"
#include "spv_m_head_count.inc"
#include "spv_m_head_pick.inc"
#include "spv_m_head_exact.inc"
}
// The scores of the next token without reading the whole output matrix, a sixth of all bytes of a token. The GPU scores
// every word roughly, from the signs of its weights alone, except for the 32 inputs that are by far the largest ones in
// every text with this model: their weights are there with 8 bits. Then it gives the best of them their exact scores.
// The rough scores of the others stay, near enough for how little they count.
// All scores lack the same amount, the share of the words' mean, which changes no probability.
class Head {
    friend struct LayersProbe;               // (tests/gpu_mcpm.cpp)
    static constexpr size_t width=2048,side=128,record=19*16,stored=8*210;
    static constexpr std::array<uint32_t,32> large{129,225,231,246,345,352,623,785,795,797,857,858,926,955,963,985,1056,1148,
        1342,1401,1442,1462,1533,1559,1605,1635,1841,1915,1959,1994,2009,2025};
    Device& gpu;
    const size_t words;
    size_t split=0;                          // the words before it are in the first half of `whole`
    Matrix whole;
    Device::Buffer rough,where,mean,top,list,count,sizes,levels;
    Device::Kernel one,four,level,pick,exact;
    VkDescriptorSet to{},to_level{},to_pick{},to_exact{};
    struct Push {uint32_t words,tokens;};
    struct ExactPush {uint32_t words,token,split;};
    struct PickPush {uint32_t words,tokens; float behind;};

public:
    static constexpr size_t longest=8192;    // words with exact scores, at most: fewer the surer the model is
    static constexpr float behind=13;        // those less than this behind the best, and at least a few hundred
    static constexpr size_t most=8;          // states at once
    Device::Buffer scores;                   // [state][word]

    Head(Device& g,const Tensor& t,const Device::Buffer& x,const Device::Buffer& xs,const Device::Buffer& xl,const Device::Buffer& h)
        :gpu(g),words(t.dim[1]),whole(g,t) {
        require(t.type==14 && t.dim[0]==width && words%side==0 && t.bytes==words*stored,"the output matrix is not the expected one");
        rough=gpu.buffer(words*record);
        where=gpu.buffer(sizeof large);
        std::ranges::copy(large,where.as<uint32_t>().begin());
        scores=gpu.buffer(most*words*4);
        mean=gpu.buffer(width*4);
        top=gpu.buffer(most*4);
        count=gpu.buffer(most*4);
        list=gpu.buffer(most*longest*4);
        sizes=gpu.buffer(most*12,true);
        levels=gpu.buffer(most*64*4);
        level=gpu.kernel(spv::spv_m_head_count,3,sizeof(Push));
        one=gpu.kernel(spv::spv_m_head1,8,sizeof(Push));
        four=gpu.kernel(spv::spv_m_head4,8,sizeof(Push));
        pick=gpu.kernel(spv::spv_m_head_pick,6,sizeof(PickPush));
        exact=gpu.kernel(spv::spv_m_head_exact,9,sizeof(ExactPush));
        to=gpu.set(one,{&rough,&x,&xs,&xl,&h,&where,&scores,&top});
        to_pick=gpu.set(pick,{&scores,&top,&list,&count,&sizes,&levels});
        to_level=gpu.set(level,{&scores,&top,&levels});
        // (in two halves: with this many words it is more than a GPU must be able to see at once)
        split=(words/side+1)/2*side;
        const size_t first=whole.data.size/words*split;
        to_exact=gpu.set(exact,{{&whole.data,0,first},&x,&xs,&h,&mean,&list,&count,&scores,{&whole.data,first,whole.data.size-first}});
        reset();
        const auto* rows=t.data.data();
        const auto common=mean.as<float>();
        std::ranges::fill(common,0.f);
        std::mutex lock;
        workers().parallel(words,[&](size_t begin,size_t end) {
            Vec v(width),sum(width,0.f);
            for(size_t i=begin;i<end;i++) {
                unpack6(rows+i*stored,v);
                for(size_t k=0;k<width;k++) sum[k]+=v[k];
            }
            std::lock_guard guard(lock);
            for(size_t k=0;k<width;k++) common[k]+=sum[k]/float(words);
        });
        std::array<bool,width> is_large{};
        for(auto k:large) is_large[k]=true;
        workers().parallel(words,[&](size_t begin,size_t end) {
            Vec v(width);
            for(size_t i=begin;i<end;i++) {
                unpack6(rows+i*stored,v);
                std::array<uint32_t,width/32> signs{};
                double squares=0,sizes=0;
                for(size_t k=0;k<width;k++) {
                    v[k]-=common[k];
                    if(v[k]>0) signs[k/32]|=1u<<(8*(k%4)+k%32/4);
                    if(!is_large[k]) {squares+=double(v[k])*v[k]; sizes+=std::abs(v[k]);}
                }
                const float size=sizes>0?float(squares/sizes):0;
                std::array<float,large.size()> rest;
                float top=1e-20f;
                for(size_t k=0;k<large.size();k++) {
                    const float w=v[large[k]];
                    rest[k]=w-(w>0?size:-size);
                    top=std::max(top,std::abs(rest[k]));
                }
                uint8_t* out=rough.data+i/side*side*record+i%side*16;
                for(size_t k=0;k<16;k++) std::memcpy(out+k*side*16,signs.data()+4*k,16);
                const std::array<float,4> sizes_{size,top/127,0,0};
                std::memcpy(out+16*side*16,sizes_.data(),16);
                std::array<int8_t,large.size()> small;
                for(size_t k=0;k<large.size();k++) small[k]=int8_t(std::lround(rest[k]/top*127));
                for(size_t k=0;k<2;k++) std::memcpy(out+(17+k)*side*16,small.data()+16*k,16);
            }
        });
    }
    // The scores of so many states, whose normed inputs are in place. go(x, y): dispatches.
    template<class Go> void score(VkCommandBuffer c,uint32_t tokens,Go&& go) {
        const auto& kernel=tokens==1?one:four;
        gpu.use(c,kernel,to);
        gpu.push(c,kernel,Push{uint32_t(words),tokens});
        go(uint32_t(words/side),tokens==1?1:(tokens+3)/4);
        gpu.barrier(c);
        gpu.use(c,level,to_level);
        gpu.push(c,level,Push{uint32_t(words),tokens});
        go(0,tokens);                        // (an eighth of the words)
        gpu.barrier(c);
        gpu.use(c,pick,to_pick);
        gpu.push(c,pick,PickPush{uint32_t(words),tokens,behind});
        go(uint32_t(words/side),tokens);
        gpu.barrier_sizes(c);
        gpu.use(c,exact,to_exact);
        for(uint32_t t=0;t<tokens;t++) {
            gpu.push(c,exact,ExactPush{uint32_t(words),t,uint32_t(split)});
            gpu.dispatch(c,sizes,t);
        }
    }
    // Before a submission with score(): nothing is listed yet. The GPU must be idle.
    void reset() {
        std::ranges::fill(top.as<uint32_t>(),0u);
        std::ranges::fill(count.as<uint32_t>(),0u);
        std::ranges::fill(levels.as<uint32_t>(),0u);
        for(size_t t=0;t<most;t++) std::ranges::copy(std::array<uint32_t,3>{0,1,1},sizes.as<uint32_t>().begin()+long(3*t));
    }
};
}
