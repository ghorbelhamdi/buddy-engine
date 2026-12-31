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

// Digits of a byte that is a fraction of 256, most significant first.
template<unsigned base> inline uint8_t digit(unsigned& fraction) {
    fraction*=base;
    const auto d=uint8_t(fraction>>8);
    fraction&=255;
    return d;
}
// Weights 64b .. 64b+63 of an expert's row. The kernels in shaders/moe_layout*.glsl read the same bytes.
inline packed::Codes expert_block(uint32_t encoding,const uint8_t* row,size_t blocks,size_t b) {
    packed::Codes w;
    auto two_bits=[&](const uint8_t* p) {
        w.a=2; w.b=3;
        for(size_t i=0;i<64;i++) w.code[i]=(p[i%16]>>(2*(i/16)))&3;
    };
    if(encoding==block2) {
        w.scale=load<float>(row+20*b);
        two_bits(row+20*b+4);
    } else if(encoding==plane2) {
        w.scale=packed::small_scale(row[b]);
        two_bits(row+blocks+16*b);
    } else if(encoding==trit) {
        const uint8_t* p=row+b/8*108;
        const size_t part=b%8/2,half=b%2;   // of 128 weights, and which half of it
        const uint8_t* fives=p+12+24*part;
        w.b=1;
        w.scale=packed::log_scale(p[part]);
        unsigned last=p[4+2*part+half];     // four digits: the last two weights of each 32
        for(size_t c=0;c<2;c++) {
            uint8_t* out=w.code.data()+32*c;
            const size_t chunk=2*half+c;
            for(size_t k=0;k<4;k++) {
                unsigned f=fives[4*chunk+k];
                for(size_t j=0;j<5;j++) out[4*j+k]=digit<3>(f);
            }
            for(size_t k=0;k<2;k++) {
                unsigned f=fives[16+2*chunk+k];
                for(size_t j=0;j<4;j++) out[20+4*k+j]=digit<3>(f);
                out[28+k]=digit<3>(f);
            }
            out[30]=digit<3>(last);
            out[31]=digit<3>(last);
        }
    } else {
        require(encoding==five,"not an expert encoding");
        const uint8_t* p=row+b/2*40;
        uint64_t rest=0;
        std::memcpy(&rest,p+32,6);
        w.b=2;
        w.scale=half(load<uint16_t>(p+38));
        for(size_t c=0;c<2;c++) {
            uint8_t* out=w.code.data()+32*c;
            const size_t chunk=2*(b%2)+c;
            for(size_t j=0;j<4;j++) {
                const unsigned x=p[8*chunk+j],y=p[8*chunk+4+j];
                const auto high=unsigned(rest>>(12*chunk+3*j))&7;
                unsigned f=x&254,g=y&254,h=((x&1)|(y&1)<<1|high<<2)<<3;
                for(size_t i=0;i<3;i++) {out[4*i+j]=digit<5>(f); out[12+4*i+j]=digit<5>(g);}
                for(size_t i=0;i<2;i++) out[24+4*i+j]=digit<5>(h);
            }
        }
    }
    return w;
}

// Three bits: 256 weights in 110 bytes. 32 bytes with a high bit each, 64 with two low bits each, 12 with sixteen 6-bit
// scales (the low four bits of all, then the high two), and the scale of the block.
inline void unpack3(const uint8_t* src,std::span<float> out) {
    require(out.size()%256==0,"bad row size");
    for(size_t start=0;start<out.size();start+=256,src+=110) {
        const float scale=half(load<uint16_t>(src+108));
        const uint8_t* s=src+96;
        for(unsigned g=0;g<16;g++) {
            const int low=(s[g%8]>>(g<8?0:4))&15, high=(s[8+g%4]>>(2*(g/4)))&3;
            const float step=scale*((low | high<<4)-32);
            for(unsigned i=16*g;i<16*g+16;i++) {
                const unsigned byte=i%32;
                const int two=(src[32+i/128*32+byte]>>(2*(i/32%4)))&3, top=(src[byte]>>(i/32))&1;
                out[start+i]=step*(two+4*top-4);
            }
        }
    }
}
// Six bits: 256 weights in 210 bytes. 128 bytes with four low bits each, 64 with two high bits each, 16 signed scales,
// and the scale of the block.
inline void unpack6(const uint8_t* src,std::span<float> out) {
    require(out.size()%256==0,"bad row size");
    for(size_t start=0;start<out.size();start+=256,src+=210) {
        const float scale=half(load<uint16_t>(src+208));
        for(unsigned i=0;i<256;i++) {
            const unsigned half_block=i/128, part=i/32%4, byte=i%32;
            const int low=(src[64*half_block+32*(part%2)+byte]>>(4*(part/2)))&15;
            const int high=(src[128+32*half_block+byte]>>(2*part))&3;
            out[start+i]=scale*int8_t(src[192+i/16])*((low | high<<4)-32);
        }
    }
}

// Scalar reference path. Rows of a tensor with rotated() weights come out as stored, for rotated inputs. A row is contiguous, including when addressing
// the third (expert) dimension as expert * rows_per_expert + output.
inline void decode(const Tensor& tensor,size_t row,std::span<float> out) {
    require(out.size()==tensor.dim[0],"row width mismatch");
    if(tensor.type==bank) return decode(tensor.expert(row/tensor.dim[1]),row%tensor.dim[1],out);
    auto src=tensor.row(row).data();
    const auto type=tensor.type;
    const auto n=out.size();
    if(type==block2) return unpack<2>(src,out);
    if(type==block4) return unpack<4>(src,out);
    if(tensor.packed()) {
        for(size_t b=0;b<n/64;b++) {
            const auto w=expert_block(tensor.encoding(),src,n/64,b);
            for(size_t j=0;j<64;j++) out[64*b+j]=w.scale*float(w.a*w.code[j]-w.b);
        }
        return;
    }
    if(type==0) {std::memcpy(out.data(),src,n*4);return;}
    if(type==1 || type==30) {
        for(size_t i=0;i<n;++i) {
            uint16_t bits=load<uint16_t>(src+i*2);
            out[i]=type==1 ? half(bits) : std::bit_cast<float>(uint32_t(bits)<<16);
        }
        return;
    }
    if(type==11) return unpack3(src,out);
    if(type==14) return unpack6(src,out);
    const size_t width=type==2 || type==3 || type==6 || type==8 || type==20 ? 32 : 256;
    require(n%width==0,"bad row size");
    const auto step=tensor.stride/(n/width);
    for(size_t start=0;start<n;start+=width,src+=step) {
        auto y=out.data()+start;
        float scale=half(load<uint16_t>(src));
        if(type==8) {
            for(int i=0;i<32;++i) y[i]=scale*int8_t(src[2+i]);
        } else if(type==2) {
            for(int i=0;i<16;++i) {
                y[i]=scale*((src[2+i]&15)-8);
                y[i+16]=scale*((src[2+i]>>4)-8);
            }
        } else if(type==3) {
            const float base=half(load<uint16_t>(src+2));
            for(int i=0;i<16;++i) {
                y[i]=scale*(src[4+i]&15)+base;
                y[i+16]=scale*(src[4+i]>>4)+base;
            }
        } else if(type==6) {
            const auto high=load<uint32_t>(src+2);
            for(int i=0;i<16;++i) {
                y[i]=scale*(int((src[6+i]&15) | ((high>>i)&1)<<4)-16);
                y[i+16]=scale*(int((src[6+i]>>4) | ((high>>(i+16))&1)<<4)-16);
            }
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
