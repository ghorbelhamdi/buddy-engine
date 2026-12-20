// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gguf.hpp"
#include <cmath>
#if defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif

namespace buddy::packed {
// Blocks of 64 channels. Each byte packs corresponding positions in 16-lane
// vectors so each shift produces one complete signed NEON dot-product input.
template<int bits> struct Block {
    static_assert(bits==2 || bits==4);
    static constexpr int limit=(1<<bits)-1;
    float scale;
    std::array<uint8_t,8*bits> codes{};
    int lane(int i) const {
        int shift=(i/16)%(8/bits)*bits;
        int offset=(i/16)/(8/bits)*16+i%16;
        return 2*((codes[offset]>>shift)&limit)-limit;
    }
};
static_assert(sizeof(Block<2>)==20 && sizeof(Block<4>)==36);
struct Activation {
    float scale;
    std::array<int8_t,64> q;
};
inline float absmax(std::span<const float,64> x) {
    float peak=0;
    for(float a:x) {
        require(std::isfinite(a),"nonfinite input");
        peak=std::max(peak,std::abs(a));
    }
    return peak;
}
inline Activation quantize(std::span<const float,64> x) {
    Activation a{};
    a.scale=absmax(x)/127;
    if(a.scale>0) for(int i=0;i<64;i++)
        a.q[i]=int8_t(std::clamp(std::round(x[i]/a.scale),-127.f,127.f));
    return a;
}
// Same division and ties away from zero as quantize. Also return the byte sum.
inline float quantize_sum(std::span<const float,64> x,int8_t* out,int32_t& sum) {
    sum=0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    auto peak=vdupq_n_f32(0);
    for(int i=0;i<64;i+=4) peak=vmaxq_f32(peak,vabsq_f32(vld1q_f32(x.data()+i)));
    float m=vmaxvq_f32(peak);
    require(std::isfinite(m),"nonfinite input");
    float scale=m/127;
    if(scale==0) {std::memset(out,0,64); return scale;}
    auto q=[&](int i) {
        return vcvtaq_s32_f32(vdivq_f32(vld1q_f32(x.data()+i),vdupq_n_f32(scale)));
    };
    for(int i=0;i<64;i+=16) {
        auto lo=vcombine_s16(vqmovn_s32(q(i)),vqmovn_s32(q(i+4)));
        auto hi=vcombine_s16(vqmovn_s32(q(i+8)),vqmovn_s32(q(i+12)));
        auto bytes=vmaxq_s8(vcombine_s8(vqmovn_s16(lo),vqmovn_s16(hi)),vdupq_n_s8(-127));
        vst1q_s8(out+i,bytes);
        sum+=vaddlvq_s8(bytes);
    }
    return scale;
#else
    auto a=quantize(x);
    for(int i=0;i<64;i++) {out[i]=a.q[i]; sum+=a.q[i];}
    return a.scale;
#endif
}
template<int bits> Block<bits> pack(std::span<const float,64> x) {
    Block<bits> b{};
    constexpr int m=b.limit;
    float scale=absmax(x)/m;
    if(scale==0) return b;
    auto code=[](float v,float s) {
        return int(std::clamp(std::round((v/s+m)*0.5f),0.f,float(m)));
    };
    // Alternate nearest-level selection and least-squares scale fitting.
    for(int pass=0;pass<8;pass++) {
        double xy=0;
        int yy=0;
        for(float v:x) {
            int y=2*code(v,scale)-m;
            xy+=double(v)*y;
            yy+=y*y;
        }
        float next=float(xy/yy);
        if(next<=0 || next==scale) break;
        scale=next;
    }
    b.scale=scale;
    for(int i=0;i<64;++i) {
        int offset=((i/16)/(8/bits))*16+i%16;
        b.codes[offset]|=code(x[i],scale)<<((i/16)%(8/bits)*bits);
    }
    return b;
}
template<int bits> int scalar(const Block<bits>& b,const Activation& x) {
    int sum=0;
    for(int i=0;i<64;++i) sum+=b.lane(i)*x.q[i];
    return sum;
}
template<int bits> int dot64(const Block<bits>& b,const Activation& x) {
#if defined(__ARM_FEATURE_DOTPROD)
    auto sum=vdupq_n_s32(0);
    const auto mask=vdupq_n_u8(b.limit);
    for(int p=0;p<4;p+=8/bits) {
        auto q=vld1q_u8(b.codes.data()+p*bits*2);
        for(int i=0;i<8/bits;++i) {
            auto w=vsubq_u8(vshlq_n_u8(vandq_u8(q,mask),1),mask);
            sum=vdotq_s32(sum,vreinterpretq_s8_u8(w),vld1q_s8(x.q.data()+(p+i)*16));
            q=vshrq_n_u8(q,bits);
        }
    }
    return vaddvq_s32(sum);
#else
    return scalar(b,x);
#endif
}
template<int bits> float inner(std::span<const Block<bits>> weights,
                                std::span<const Activation> x) {
    require(weights.size()==x.size(),"packed input length mismatch");
    float sum=0;
    for(size_t i=0;i<x.size();i++)
        sum+=dot64(weights[i],x[i])*weights[i].scale*x[i].scale;
    return sum;
}
}
