// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "device.hpp"
#include "../workers.hpp"

namespace buddy::mcpm {
// Six-bit rows with every 16 weights in reach of one mask or two shifts. A block of 256 weights, 210 bytes in the file, is
// 13 times 16 bytes here: four times a, b, c (64 weights: 16 in the upper six bits of a's bytes, 16 in b's, 16 in c's, 16
// in the two bits left over in each), then the 16 scales. Behind every 8 blocks (or fewer, at the end of a row) come 16
// bytes with their half floats. A weight's upper bit is turned over, so that the bits are a signed number, weight - 32.
struct SixBits {
    static size_t row(size_t blocks) {return blocks*13+(blocks+7)/8;}         // in 16 bytes
    static void fill(const uint8_t* from,size_t blocks,uint8_t* to) {
        uint8_t* halves=to+blocks*13*16;
        std::memset(halves,0,(blocks+7)/8*16);
        for(size_t b=0;b<blocks;b++,from+=210,to+=13*16) {
            uint8_t w[256];
            for(size_t half=0;half<2;half++) {
                const uint8_t *low=from+64*half,*high=from+128+32*half;
                for(size_t i=0;i<32;i++) for(size_t k=0;k<4;k++) {
                    const uint8_t nibble=uint8_t(low[i+32*(k&1)]>>(4*(k>>1)))&15;
                    w[128*half+32*k+i]=uint8_t((nibble|(high[i]>>(2*k)&3)<<4)^32);
                }
            }
            for(size_t g=0;g<4;g++) for(size_t i=0;i<16;i++) {
                const uint8_t* v=w+64*g+i;
                const uint8_t rest=v[48];
                to[48*g+i]=uint8_t(v[0]<<2|rest>>4);
                to[48*g+16+i]=uint8_t(v[16]<<2|(rest>>2&3));
                to[48*g+32+i]=uint8_t(v[32]<<2|(rest&3));
            }
            std::memcpy(to+12*16,from+192,16);
            std::memcpy(halves+2*b,from+208,2);
        }
    }
};

// A matrix of the file for shaders/m_dense.comp: 128 rows side by side, the first 16 bytes of each, then the next.
struct Matrix {
    static constexpr size_t side=128;
    Device::Buffer data;
    uint32_t rows=0,blocks=0;                // of 256 weights a row
    bool six=false;

    static size_t row_bytes(const Tensor& t) {
        require((t.type==12 || t.type==14) && t.dim[0]%256==0 && t.dim[1]%side==0,"the GPU kernels are for dense matrices in Q4_K and Q6_K");
        return 16*(t.type==12?t.dim[0]/256*9:SixBits::row(t.dim[0]/256));
    }
    Matrix()=default;
    Matrix(Device& gpu,const Tensor& t):data(gpu.buffer(row_bytes(t)*t.dim[1])),rows(uint32_t(t.dim[1])),blocks(uint32_t(t.dim[0]/256)),six(t.type==14) {
        const size_t bytes=row_bytes(t),stored=t.bytes/rows,steps=bytes/16;
        workers().parallel(rows/side,[&](size_t begin,size_t end) {
            std::vector<uint8_t> made(six?bytes:0);
            for(size_t g=begin;g<end;g++) for(size_t r=0;r<side;r++) {
                const uint8_t* from=t.data.data()+(g*side+r)*stored;
                if(six) {SixBits::fill(from,blocks,made.data()); from=made.data();}
                uint8_t* to=data.data+(g*side*steps+r)*16;
                for(size_t k=0;k<steps;k++) std::memcpy(to+k*side*16,from+k*16,16);
            }
        });
    }
};
}
