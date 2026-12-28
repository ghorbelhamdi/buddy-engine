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
// Scale byte of plane2: a small float with 3 exponent and 5 mantissa bits, (32 + k%32) * 2^(k/32 - 14); 0 is zero.
inline float small_scale(uint8_t k) {
    return k ? std::bit_cast<float>((uint32_t(k)<<18)+(118u<<23)) : 0.f;
}
// The nearest scale byte. A scale outside the range is refused, not clamped.
inline uint8_t small_code(float scale) {
    if(scale==0) return 0;
    require(std::isfinite(scale) && scale>0x1p-9f && scale<0.5f,"scale outside the one-byte range");
    const uint32_t k=(std::bit_cast<uint32_t>(scale)+(1u<<17)-(118u<<23))>>18;
    require(k>=1 && k<=255,"scale outside the one-byte range");
    return uint8_t(k);
}
// Scale byte of trit: 2^((k - 328) / 32), 0 is zero.
inline float log_scale(uint8_t k) {
    static const auto table=[] {
        std::array<float,256> t{};
        for(int i=1;i<256;i++) t[size_t(i)]=float(std::exp2((i-328)/32.));
        return t;
    }();
    return table[k];
}

// 64 weights of any expert encoding, value = scale * (a * code - b).
struct Codes {
    float scale=0;
    int a=1,b=0;
    alignas(16) std::array<uint8_t,64> code{};
};
inline int scalar(const Codes& w,const Activation& x) {
    int sum=0;
    for(size_t i=0;i<64;i++) sum+=(w.a*w.code[i]-w.b)*x.q[i];
    return sum;
}
inline int dot64(const Codes& w,const Activation& x) {
#if defined(__ARM_FEATURE_DOTPROD)
    auto sum=vdupq_n_s32(0);
    int total=0;
    for(size_t i=0;i<64;i+=16) {
        auto q=vld1q_s8(x.q.data()+i);
        sum=vdotq_s32(sum,vreinterpretq_s8_u8(vld1q_u8(w.code.data()+i)),q);
        total+=vaddlvq_s8(q);
    }
    return w.a*vaddvq_s32(sum)-w.b*total;
#else
    return scalar(w,x);
#endif
}

// The input rotation some experts are stored for: each value times its sign, then every 512 values through an
// orthonormal Walsh-Hadamard transform in natural order. The transform is its own inverse, so unrotate() is the
// transform first and the signs after it. A weight row in the plain basis is unrotate(stored row).
inline constexpr size_t turn=512;
inline constexpr float turn_scale=0.044194173824159216f;   // 1 / sqrt(512)
inline void transform_plain(std::span<float> x) {
    require(x.size()%turn==0,"rotation width");
    for(size_t at=0;at<x.size();at+=turn) {
        float* v=x.data()+at;
        for(size_t h=1;h<turn;h*=2)
            for(size_t i=0;i<turn;i++) if(!(i&h)) {
                const float a=v[i],b=v[i+h];
                v[i]=a+b; v[i+h]=a-b;
            }
        for(size_t i=0;i<turn;i++) v[i]*=turn_scale;
    }
}
// Same additions in the same order as transform_plain, so the same bits.
inline void transform(std::span<float> x) {
#if defined(__ARM_FEATURE_DOTPROD)
    require(x.size()%turn==0,"rotation width");
    // two strides at once: (h, 2h)
    auto pass=[](float32x4x4_t v) {
        const auto a=vaddq_f32(v.val[0],v.val[1]),b=vsubq_f32(v.val[0],v.val[1]);
        const auto c=vaddq_f32(v.val[2],v.val[3]),d=vsubq_f32(v.val[2],v.val[3]);
        return float32x4x4_t{{vaddq_f32(a,c),vaddq_f32(b,d),vsubq_f32(a,c),vsubq_f32(b,d)}};
    };
    for(size_t at=0;at<x.size();at+=turn) {
        float* v=x.data()+at;
        for(size_t i=0;i<turn;i+=16) vst4q_f32(v+i,pass(vld4q_f32(v+i)));
        for(size_t h=4;h<256;h*=4)
            for(size_t base=0;base<turn;base+=4*h)
                for(size_t i=base;i<base+h;i+=4) {
                    const auto y=pass({{vld1q_f32(v+i),vld1q_f32(v+i+h),vld1q_f32(v+i+2*h),vld1q_f32(v+i+3*h)}});
                    for(size_t k=0;k<4;k++) vst1q_f32(v+i+k*h,y.val[k]);
                }
        const auto s=vdupq_n_f32(turn_scale);
        for(size_t i=0;i<256;i+=4) {
            const auto a=vld1q_f32(v+i),b=vld1q_f32(v+i+256);
            vst1q_f32(v+i,vmulq_f32(vaddq_f32(a,b),s));
            vst1q_f32(v+i+256,vmulq_f32(vsubq_f32(a,b),s));
        }
    }
#else
    transform_plain(x);
#endif
}
inline void apply_signs(std::span<float> x,std::span<const int8_t> signs) {
    require(x.size()==signs.size(),"rotation width");
    for(size_t i=0;i<x.size();i++) x[i]*=signs[i];
}
inline void rotate(std::span<float> x,std::span<const int8_t> signs) { apply_signs(x,signs); transform(x); }
inline void unrotate(std::span<float> x,std::span<const int8_t> signs) { transform(x); apply_signs(x,signs); }

template<int bits> float inner(std::span<const Block<bits>> weights,
                                std::span<const Activation> x) {
    require(weights.size()==x.size(),"packed input length mismatch");
    float sum=0;
    for(size_t i=0;i<x.size();i++)
        sum+=dot64(weights[i],x[i])*weights[i].scale*x[i].scale;
    return sum;
}
}
