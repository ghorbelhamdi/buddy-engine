// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "device.hpp"
#include "model.hpp"
#include "../workers.hpp"
#include "../weights.hpp"
#if defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif

namespace buddy::mcpm {
namespace spv {
#include "spv_m_head1.inc"
#include "spv_m_head4.inc"
}
// The scores of the next token without reading the whole output matrix, a sixth of all bytes of a token. The GPU scores
// every word roughly, from the signs of its weights alone, except for the 32 inputs that are by far the largest ones in
// every text with this model: their weights are there with 8 bits. Then the CPU gives the best of them their exact scores.
// The rough scores of the others stay, near enough for how little they count.
// All scores lack the same amount, the share of the words' mean, which changes no probability.
class Head {
    static constexpr size_t width=2048,side=128,record=19*16,stored=8*210;
    static constexpr std::array<uint32_t,32> large{129,225,231,246,345,352,623,785,795,797,857,858,926,955,963,985,1056,1148,
        1342,1401,1442,1462,1533,1559,1605,1635,1841,1915,1959,1994,2009,2025};
    Device& gpu;
    const size_t words;
    std::vector<uint8_t> rows;               // the matrix as in the file, Q6_K
    Vec mean;
    Device::Buffer rough,where;
    Device::Kernel one,four;
    VkDescriptorSet to{};
    const Device::Buffer &x,&xs,&h;
    std::vector<float> sample;
    std::vector<uint32_t> found;
    struct Push {uint32_t words,tokens;};

    // A row times the int8 inputs (32 of them share a scale).
    static float exact(const uint8_t* row,const int8_t* in,const float* by) {
        float total=0;
        for(size_t b=0;b<width/256;b++,row+=210,in+=256,by+=8) {
            const auto* scales=reinterpret_cast<const int8_t*>(row+192);
            float sum=0;
#if defined(__ARM_FEATURE_DOTPROD)
            const uint8x16_t low=vdupq_n_u8(15),two=vdupq_n_u8(3);
            const int8x16_t middle=vdupq_n_s8(32);
            for(size_t half=0;half<2;half++) for(size_t k=0;k<4;k++) {
                int32x4_t n[2];
                for(size_t i=0;i<2;i++) {
                    const uint8x16_t a=vld1q_u8(row+64*half+32*(k&1)+16*i),c=vld1q_u8(row+128+32*half+16*i);
                    const uint8x16_t nibble=k<2?vandq_u8(a,low):vshrq_n_u8(a,4);
                    const uint8x16_t top=vandq_u8(vshlq_u8(c,vdupq_n_s8(int8_t(-2*int(k)))),two);
                    const int8x16_t w=vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(nibble,vshlq_n_u8(top,4))),middle);
                    n[i]=vdotq_s32(vdupq_n_s32(0),w,vld1q_s8(in+128*half+32*k+16*i));
                }
                const size_t g=8*half+2*k;
                sum+=by[g/2]*float(int32_t(scales[g])*vaddvq_s32(n[0])+int32_t(scales[g+1])*vaddvq_s32(n[1]));
            }
#else
            for(size_t i=0;i<256;i++) {
                const size_t half=i/128,k=i%128/32,at=i%32;
                const int nibble=(row[64*half+32*(k&1)+at]>>(k<2?0:4))&15,top=(row[128+32*half+at]>>(2*k))&3;
                sum+=by[i/32]*float(scales[i/16]*(nibble+16*top-32)*in[i]);
            }
#endif
            uint16_t d;
            std::memcpy(&d,row+208,2);
            total+=half(d)*sum;
        }
        return total;
    }
public:
    static constexpr size_t fewest=768,best=4096;   // words with exact scores: fewer the surer the model is
    static constexpr size_t most=8;          // states at once
    Device::Buffer scores;                   // [state][word]

    Head(Device& g,const Tensor& t,const Device::Buffer& x_,const Device::Buffer& xs_,const Device::Buffer& xl,const Device::Buffer& h_)
        :gpu(g),words(t.dim[1]),rows(t.data.begin(),t.data.end()),mean(width,0.f),x(x_),xs(xs_),h(h_) {
        require(t.type==14 && t.dim[0]==width && words%side==0 && t.bytes==words*stored,"the output matrix is not the expected one");
        rough=gpu.buffer(words*record);
        where=gpu.buffer(sizeof large);
        std::ranges::copy(large,where.as<uint32_t>().begin());
        scores=gpu.buffer(most*words*4);
        one=gpu.kernel(spv::spv_m_head1,7,sizeof(Push));
        four=gpu.kernel(spv::spv_m_head4,7,sizeof(Push));
        to=gpu.set(one,{&rough,&x,&xs,&xl,&h,&where,&scores});
        std::mutex lock;
        workers().parallel(words,[&](size_t begin,size_t end) {
            Vec v(width),sum(width,0.f);
            for(size_t i=begin;i<end;i++) {
                unpack6(rows.data()+i*stored,v);
                for(size_t k=0;k<width;k++) sum[k]+=v[k];
            }
            std::lock_guard guard(lock);
            for(size_t k=0;k<width;k++) mean[k]+=sum[k]/float(words);
        });
        std::array<bool,width> is_large{};
        for(auto k:large) is_large[k]=true;
        workers().parallel(words,[&](size_t begin,size_t end) {
            Vec v(width);
            for(size_t i=begin;i<end;i++) {
                unpack6(rows.data()+i*stored,v);
                std::array<uint32_t,width/32> signs{};
                double squares=0,sizes=0;
                for(size_t k=0;k<width;k++) {
                    v[k]-=mean[k];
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
    // The rough scores of so many states, whose normed inputs are in place. go(x, y): dispatches.
    template<class Go> void score(VkCommandBuffer c,uint32_t tokens,Go&& go) {
        const auto& kernel=tokens==1?one:four;
        gpu.use(c,kernel,to);
        gpu.push(c,kernel,Push{uint32_t(words),tokens});
        go(uint32_t(words/side),tokens==1?1:(tokens+3)/4);
    }
    // The exact scores of the best words of a state, once the GPU is done. all: of every word (for tests).
    std::span<float> refine(size_t token,bool every=false) {
        const auto all=scores.as<float>().subspan(token*words,words);
        const float shift=std::inner_product(mean.begin(),mean.end(),h.as<float>().begin()+long(token*width),0.f);
        const auto* in=x.as<int8_t>().data()+token*width;
        const auto* by=xs.as<float>().data()+token*(width/32);
        if(every) {
            for(size_t i=0;i<words;i++) all[i]=exact(rows.data()+i*stored,in,by)-shift;
            return all;
        }
        // Those that are not too far behind the best; the limits for how many that are come from every 16th word.
        constexpr size_t step=16;
        constexpr float behind=13;
        sample.clear();
        for(size_t i=0;i<words;i+=step) sample.push_back(all[i]);
        const auto most_of=sample.begin()+long(best/step),least_of=sample.begin()+long(fewest/step);
        std::nth_element(sample.begin(),most_of,sample.end(),std::greater{});
        std::nth_element(sample.begin(),least_of,most_of,std::greater{});
        std::array<float,16> tops;
        tops.fill(-INFINITY);
        for(size_t i=0;i<words;i+=16) for(size_t j=0;j<16;j++) tops[j]=all[i+j]>tops[j]?all[i+j]:tops[j];
        const float limit=std::clamp(*std::ranges::max_element(tops)-behind,*most_of,*least_of);
        found.clear();
        constexpr size_t wide=32;
        for(size_t i=0;i<words;i+=wide) {
            uint32_t any=0;
            for(size_t j=0;j<wide;j++) any|=uint32_t(all[i+j]>=limit);
            if(any) for(size_t j=0;j<wide;j++) if(all[i+j]>=limit) found.push_back(uint32_t(i+j));
        }
        for(size_t i=0;i<found.size();i++) {
            if(i+4<found.size()) for(size_t k=0;k<stored;k+=256) __builtin_prefetch(rows.data()+found[i+4]*stored+k);
            all[found[i]]=exact(rows.data()+found[i]*stored,in,by)-shift;
        }
        return all;
    }
};
}
