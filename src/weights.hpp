// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gguf.hpp"
#include "packed.hpp"

namespace buddy {
#include "grids.inc"
template<typename T> inline T load(const uint8_t* src) {
    T value;
    std::memcpy(&value,src,sizeof(T));
    return value;
}
inline float half(uint16_t h) {
    uint32_t sign=uint32_t(h&0x8000)<<16;
    uint32_t exponent=(h>>10)&31, frac=h&1023;
    if(!exponent) return (sign ? -0x1p-24f : 0x1p-24f)*frac;
    return std::bit_cast<float>(sign | ((exponent==31?255:exponent+112)<<23) | frac<<13);
}

template<int bits> inline void unpack(const uint8_t* src,std::span<float> out) {
    using B=packed::Block<bits>;
    for(size_t i=0;i<out.size();i+=64,src+=sizeof(B)) {
        auto b=load<B>(src);
        for(int j=0;j<64;j++) out[i+j]=b.scale*b.lane(j);
    }
}

// Scalar reference path. A row is contiguous, including when addressing
// the third (expert) dimension as expert * rows_per_expert + output.
inline void decode(const Tensor& tensor,size_t row,std::span<float> out) {
    require(out.size()==tensor.dim[0],"row width mismatch");
    auto src=tensor.row(row).data();
    const auto type=tensor.type;
    const auto n=out.size();
    if(type==block2) return unpack<2>(src,out);
    if(type==block4) return unpack<4>(src,out);
    if(type==0) {std::memcpy(out.data(),src,n*4);return;}
    if(type==1 || type==30) {
        for(size_t i=0;i<n;++i) {
            uint16_t bits=load<uint16_t>(src+i*2);
            out[i]=type==1 ? half(bits) : std::bit_cast<float>(uint32_t(bits)<<16);
        }
        return;
    }
    const size_t width=type==8 || type==20 ? 32 : 256;
    require(n%width==0,"bad row size");
    const auto step=tensor.stride/(n/width);
    for(size_t start=0;start<n;start+=width,src+=step) {
        auto y=out.data()+start;
        float scale=half(load<uint16_t>(src));
        if(type==8) {
            for(int i=0;i<32;++i) y[i]=scale*int8_t(src[2+i]);
        } else if(type==20) {
            for(int i=0;i<16;++i) {
                y[i]=scale*kvalues_iq4nl[src[2+i]&15];
                y[i+16]=scale*kvalues_iq4nl[src[2+i]>>4];
            }
        } else if(type==12 || type==13) {
            float base=half(load<uint16_t>(src+2));
            const uint8_t* codes=src+4;
            const uint8_t* low=src+(type==12 ? 16 : 48);
            for(unsigned g=0;g<8;++g) {
                int s=g<4 ? codes[g]&63 : (codes[g+4]&15) | ((codes[g-4]>>6)<<4);
                int m=g<4 ? codes[g+4]&63 : (codes[g+4]>>4) | ((codes[g]>>6)<<4);
                for(unsigned j=0;j<32;++j) {
                    int q=(low[32*(g/2)+j]>>(4*(g%2)))&15;
                    if(type==13) q+=((src[16+j]>>g)&1)*16;
                    y[g*32+j]=(scale*s)*q-base*m;
                }
            }
        } else if(type==16 || type==17) {
            for(unsigned g=0;g<32;++g) {
                unsigned signs, level;
                uint64_t pattern;
                if(type==16) {
                    auto group=src+2+8*(g/4);
                    auto packed=load<uint32_t>(group+4);
                    pattern=iq2xxs_grid[group[g%4]];
                    level=packed>>28;
                    signs=(packed>>(7*(g%4)))&127;
                } else {
                    auto code=load<uint16_t>(src+2+2*g);
                    pattern=iq2xs_grid[code&511];
                    level=(src[66+g/4]>>(4*((g/2)%2)))&15;
                    signs=code>>9;
                }
                signs|=(std::popcount(signs)%2)<<7;
                float gain=scale*(2*level+1)/8;
                for(int j=0;j<8;++j) {
                    float v=gain*uint8_t(pattern>>(8*j));
                    y[g*8+j]=(signs>>j)&1 ? -v : v;
                }
            }
        } else if(type==19 || type==29) {
            if(type==29) {
                uint16_t bits=0;
                for(int k=0;k<4;++k) bits|=(src[49+2*k]>>4)<<(4*k);
                scale=half(bits);
            }
            for(unsigned g=0;g<32;++g) {
                unsigned high,low,level;
                bool neg;
                if(type==19) {
                    auto ctrl=load<uint16_t>(src+34+2*(g/4));
                    high=(ctrl>>(3*(g%4)))&7;
                    low=src[2+g];
                    level=(ctrl>>12)&7;
                    neg=ctrl&32768;
                } else {
                    unsigned bits=src[32+g/2]>>(4*(g%2));
                    high=bits&7;
                    low=src[g];
                    level=(load<uint16_t>(src+48+2*(g/8))>>(3*((g/2)%4)))&7;
                    neg=bits&8;
                }
                uint64_t pattern=iq1s_grid[low+256*high];
                float gain=scale*(2*level+1);
                for(int j=0;j<8;++j)
                    y[g*8+j]=gain*(int8_t(pattern>>(8*j))+(neg?-0.125f:0.125f));
            }
        } else throw std::runtime_error("row format unsupported");
    }
}
}
