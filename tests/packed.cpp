// SPDX-License-Identifier: Apache-2.0
#include "../src/packed.hpp"
#include <iostream>
#include <random>
using namespace buddy::packed;

template<int bits> void check() {
    std::mt19937 rng(1024);
    std::normal_distribution<float> d;
    double error=0, signal=0;
    for(int test=0;test<10000;++test) {
        std::array<float,64> w{},x{};
        if(test>0) for(int j=0;j<64;j++) {
            w[j]=test==1 ? (j%2 ? 1.f:-1.f) : d(rng);
            x[j]=d(rng);
        }
        auto b=pack<bits>(w);
        auto a=quantize(x);
        buddy::require(dot64(b,a)==scalar(b,a),"integer dot mismatch");
        for(int j=0;j<64;j++) {
            int code=b.lane(j);
            float recon=code*b.scale;
            buddy::require(std::abs(code)<=b.limit && (code&1),"bad code");
            if(test<2) buddy::require(std::abs(w[j]-recon)<1e-6f,"simple vector mismatch");
            double diff=w[j]-recon;
            signal+=w[j]*w[j];
            error+=diff*diff;
        }
    }
    std::cout << bits << " bits: 10000 blocks, relative RMS " << std::sqrt(error/signal) << '\n';
}
int main() {
    check<2>(); check<4>();
}
