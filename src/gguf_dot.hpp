// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "weights.hpp"
#include "workers.hpp"
#include <type_traits>

namespace buddy::gguf_dot {
// Per caller so a separate session can still use the float reference.
inline thread_local bool enabled=false;
#if defined(__ARM_FEATURE_DOTPROD)
inline constexpr bool available=true;
struct Group {
    int8x16_t a,b;
    float scale;
    int sum;
};
inline Group quantize(const float* x) {
    float32x4_t f[8];
    auto peak=vdupq_n_f32(0);
    for(int i=0;i<8;i++) {
        f[i]=vld1q_f32(x+i*4);
        peak=vmaxq_f32(peak,vabsq_f32(f[i]));
    }
    float d=vmaxvq_f32(peak)/127;
    require(std::isfinite(d),"invalid GGUF dot activation");
    auto pack=[&](int i) {
        auto four=[&](int j) {
            return vmovn_s32(vcvtaq_s32_f32(vdivq_f32(f[j],vdupq_n_f32(d))));
        };
        return vmovn_s16(vcombine_s16(four(i),four(i+1)));
    };
    if(d==0) return {vdupq_n_s8(0),vdupq_n_s8(0),0,0};
    auto a=vcombine_s8(pack(0),pack(2)),b=vcombine_s8(pack(4),pack(6));
    return {a,b,d,vaddlvq_s8(a)+vaddlvq_s8(b)};
}
// The Q4_K vocabulary matrix has a pair of affine scales for each 32 values. Keep
// four group corrections in vector registers; sum SDOT lanes in pairs
// before widening to float. This also decodes each scale byte only once.
struct Quartet {
    int8x16_t a[4],b[4];
    float32x4_t scale,sum;
    void prepare(const float* x) {
        float d[4],s[4];
        for(int i=0;i<4;i++) {
            auto g=quantize(x+32*i);
            a[i]=g.a; b[i]=g.b;
            d[i]=g.scale; s[i]=float(g.sum);
        }
        scale=vld1q_f32(d);sum=vld1q_f32(s);
    }
};
template<int columns>
inline std::array<float,columns> vocab_product(const uint8_t* p,const Quartet* x,size_t n) {
    float32x4_t acc[columns]{};
    for(size_t k=0;k<n;k+=256,p+=144,x+=2) {
        auto factors=vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(p)));
        auto codes=vld1_u8(p+4);
        auto low=vand_u8(codes,vdup_n_u8(63));
        uint32_t tail=load<uint32_t>(p+12);
        auto hi=vreinterpret_u8_u32(vdup_n_u32(tail));
        auto upper=vext_u8(hi,vshr_n_u8(hi,4),4);
        upper=vorr_u8(vand_u8(upper,vdup_n_u8(15)),
                      vshr_n_u8(vand_u8(codes,vdup_n_u8(192)),2));
        for(int h=0;h<2;h++) {
            auto code=vmovl_u8(h==0?low:upper);
            auto s=vcvtq_f32_u32(vmovl_u16(vget_low_u16(code)));
            auto m=vcvtq_f32_u32(vmovl_high_u16(code));
            int8x16_t a[4],b[4];
            for(int j=0;j<4;j+=2) {
                auto src=p+16+64*h+16*j;
                auto bytes=vld1q_u8_x2(src);
                a[j]=vreinterpretq_s8_u8(vandq_u8(bytes.val[0],vdupq_n_u8(15)));
                b[j]=vreinterpretq_s8_u8(vandq_u8(bytes.val[1],vdupq_n_u8(15)));
                a[j+1]=vreinterpretq_s8_u8(vshrq_n_u8(bytes.val[0],4));
                b[j+1]=vreinterpretq_s8_u8(vshrq_n_u8(bytes.val[1],4));
            }
            auto scale=vmulq_laneq_f32(s,factors,0);
            auto min=vmulq_laneq_f32(m,factors,1);
            for(int c=0;c<columns;c++) {
                const auto& g=x[c*(n/128)+h];
                auto dots=[&](int j) {
                    auto v=vdotq_s32(vdupq_n_s32(0),a[j],g.a[j]);
                    return vdotq_s32(v,b[j],g.b[j]);
                };
                auto lo=vpaddq_s32(dots(0),dots(1)),hi=vpaddq_s32(dots(2),dots(3));
                auto q=vcvtq_f32_s32(vpaddq_s32(lo,hi));
                auto corrected=vfmsq_f32(vmulq_f32(q,scale),min,g.sum);
                acc[c]=vfmaq_f32(acc[c],corrected,g.scale);
            }
        }
    }
    std::array<float,columns> result;
    for(int c=0;c<columns;c++) result[c]=vaddvq_f32(acc[c]);
    return result;
}
inline int dot32(const Group& x,int8x16_t a,int8x16_t b) {
    return vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0),a,x.a),b,x.b));
}
inline int8x8_t signed_grid(uint64_t grid,unsigned signs) {
    signs|=(std::popcount(signs)&1)<<7;
    auto neg=vtst_u8(vdup_n_u8(signs),vcreate_u8(0x8040201008040201ULL));
    auto q=vreinterpret_s8_u64(vcreate_u64(grid));
    return vbsl_s8(neg,vneg_s8(q),q);
}
// Keep only the activation vector expanded. Each group consumes exactly
// 32 weights, including sub-block scales and affine zero-point corrections.
template<int type,int columns>
std::array<float,columns> product(const uint8_t* p,const Group* x,size_t n) {
    std::array<float,columns> sum{};
    // Each column has an independent accumulator. Share the GGUF weight
    // unpack across adjacent positions without regrouping channel sums.
    auto add=[&](auto value) {
        for(int c=0;c<columns;c++) {
            const Group& input=x[c*(n/32)];
            sum[c]+=value(input);
        }
    };
    constexpr int step=type==8?34:type==12?144:type==13?176:type==16?66:
                       type==17?74:type==19?50:56;
    for(size_t k=0;k<n;k+=type==8?32:256,p+=step) {
        if constexpr(type==8) {
            auto a=vreinterpretq_s8_u8(vld1q_u8(p+2));
            auto b=vreinterpretq_s8_u8(vld1q_u8(p+18));
            float scale=half(load<uint16_t>(p));
            add([&](const Group& input){return input.scale*scale*dot32(input,a,b);});
            ++x;
        } else {
            uint16_t bits=0;
            if constexpr(type==29) {
                for(int i=0;i<4;i++) bits|=(p[49+2*i]>>4)<<(4*i);
            } else bits=load<uint16_t>(p);
            float d=half(bits);
            for(int g=0;g<8;g++,x++) {
                if constexpr(type==12 || type==13) {
                    auto c=p+4;
                    int s=g<4?c[g]&63:(c[g+4]&15)|((c[g-4]>>6)<<4);
                    int m=g<4?c[g+4]&63:(c[g+4]>>4)|((c[g]>>6)<<4);
                    auto lanes=[&](int j) {
                        auto v=vld1q_u8(p+(type==12?16:48)+32*(g/2)+j);
                        auto q=g%2?vshrq_n_u8(v,4):vandq_u8(v,vdupq_n_u8(15));
                        if constexpr(type==13) {
                            auto h=vtstq_u8(vld1q_u8(p+16+j),vdupq_n_u8(1<<g));
                            q=vorrq_u8(q,vandq_u8(h,vdupq_n_u8(16)));
                        }
                        return vreinterpretq_s8_u8(q);
                    };
                    auto a=lanes(0),b=lanes(16);
                    float minimum=half(load<uint16_t>(p+2))*m;
                    add([&](const Group& input) {
                        return input.scale*(d*s*dot32(input,a,b)-minimum*input.sum);
                    });
                } else if constexpr(type==16 || type==17) {
                    auto code=load<uint32_t>(p+6+8*g);
                    auto grid=[&](int j) {
                        if constexpr(type==16)
                            return signed_grid(iq2xxs_grid[p[2+8*g+j]],(code>>(7*j))&127);
                        auto v=load<uint16_t>(p+2+8*g+2*j);
                        return signed_grid(iq2xs_grid[v&511],v>>9);
                    };
                    auto a=vcombine_s8(grid(0),grid(1)),b=vcombine_s8(grid(2),grid(3));
                    add([&](const Group& input) {
                        int v;
                        if constexpr(type==16) v=(2*int(code>>28)+1)*dot32(input,a,b);
                        else v=(2*(p[66+g]&15)+1)*vaddvq_s32(vdotq_s32(vdupq_n_s32(0),a,input.a))
                              +(2*(p[66+g]>>4)+1)*vaddvq_s32(vdotq_s32(vdupq_n_s32(0),b,input.b));
                        return input.scale*(d/8)*v;
                    });
                } else {
                    auto ctrl=load<uint16_t>(p+(type==19?34+2*g:48+2*(g/2)));
                    auto grid=[&](int j) {
                        unsigned meta=type==19?((ctrl>>(3*j))&7)|((ctrl>>12)&8):
                                       p[32+2*g+j/2]>>(4*(j%2));
                        int index=p[(type==19?2:0)+4*g+j]+256*(meta&7);
                        auto q=vreinterpret_s8_u64(vcreate_u64(iq1s_grid[index]));
                        return vadd_s8(vshl_n_s8(q,3),vdup_n_s8(meta&8?-1:1));
                    };
                    auto a=vcombine_s8(grid(0),grid(1)),b=vcombine_s8(grid(2),grid(3));
                    add([&](const Group& input) {
                        int v;
                        if constexpr(type==19) v=(2*((ctrl>>12)&7)+1)*dot32(input,a,b);
                        else {
                            int levels=ctrl>>(6*(g%2));
                            v=(2*(levels&7)+1)*vaddvq_s32(vdotq_s32(vdupq_n_s32(0),a,input.a))
                             +(2*((levels>>3)&7)+1)*vaddvq_s32(vdotq_s32(vdupq_n_s32(0),b,input.b));
                        }
                        return input.scale*(d/8)*v;
                    });
                }
            }
        }
    }
    return sum;
}
template<int columns=1>
inline auto kernel(int type) -> decltype(&product<8,columns>) {
    switch(type) {
        case 8:return product<8,columns>;
        case 12:return product<12,columns>;
        case 13:return product<13,columns>;
        case 16:return product<16,columns>;
        case 17:return product<17,columns>;
        case 19:return product<19,columns>;
        case 29:return product<29,columns>;
        default:return nullptr;
    }
}
template<class Block,class Inputs,class Outputs>
void apply(const Tensor& t,const Inputs& inputs,Outputs& outputs,size_t expert,
           std::array<float,1> (*single)(const uint8_t*,const Block*,size_t),
           std::array<float,2> (*pair)(const uint8_t*,const Block*,size_t)) {
    constexpr size_t step=std::is_same_v<Block,Quartet>?128:32;
    size_t width=t.dim[0],rows=t.dim[1],blocks=width/step;
    std::vector<Block> act(mul(inputs.size(),blocks));
    for(size_t c=0;c<inputs.size();c++) {
        for(size_t g=0;g<blocks;g++) {
            auto ptr=inputs[c].data()+step*g;
            if constexpr(step==128) act[c*blocks+g].prepare(ptr);
            else act[c*blocks+g]=quantize(ptr);
        }
    }
    auto compute=[&](size_t begin,size_t end) {
        for(size_t r=begin;r<end;r++) {
            auto p=t.row(expert*rows+r).data();
            size_t c=0;
            for(;c+1<inputs.size();c+=2) {
                auto y=pair(p,act.data()+c*blocks,width);
                outputs[c][r]=y[0];
                outputs[c+1][r]=y[1];
            }
            if(c<inputs.size()) outputs[c][r]=single(p,act.data()+c*blocks,width)[0];
        }
    };
    if(!serial_rows && rows*width*inputs.size()>=2000000) workers().parallel(rows,compute);
    else compute(0,rows);
}
template<class Inputs,class Outputs>
bool project(const Tensor& t,const Inputs& inputs,Outputs& outputs,size_t expert) {
    // Keep reduction order unchanged on the path into the router. The
    // vocabulary matrix feeds scores only, with no recurrent state update.
    if(t.type==12 && t.name=="output.weight")
        apply(t,inputs,outputs,expert,vocab_product<1>,vocab_product<2>);
    else if(auto fn=kernel(t.type)) apply(t,inputs,outputs,expert,fn,kernel<2>(t.type));
    else return false;
    return true;
}
#else
inline constexpr bool available=false;
template<class Inputs,class Outputs>
bool project(const Tensor&,const Inputs&,Outputs&,size_t) {return false;}
#endif
}
