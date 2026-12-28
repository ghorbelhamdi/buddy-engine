// SPDX-License-Identifier: Apache-2.0
#include "../src/weights.hpp"
#include <chrono>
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

using buddy::require;
using Row=std::vector<uint8_t>;
static Row bytes(const char* hex) {
    Row out;
    for(;hex[0] && hex[1];hex+=2) out.push_back(uint8_t(std::stoi(std::string(hex,2),nullptr,16)));
    return out;
}
// Base-3 and base-5 rows written from their description: a number of n digits as the byte ceil(256 q / base^n).
static uint8_t fraction(const uint8_t* code,std::initializer_list<int> at,int base,int of) {
    int q=0,p=1;
    for(int i:at) {q=q*base+code[i]; p*=base;}
    return uint8_t((q*of+p-1)/p);
}
static Row write_trit(const uint8_t* c,const std::array<uint8_t,4>& k) {
    Row p(108);
    for(int s=0;s<4;s++) {
        p[size_t(s)]=k[size_t(s)];
        for(int u=0;u<4;u++) {
            const uint8_t* w=c+128*s+32*u;
            for(int j=0;j<4;j++) p[size_t(12+24*s+4*u+j)]=fraction(w,{j,4+j,8+j,12+j,16+j},3,256);
            p[size_t(12+24*s+16+2*u)]=fraction(w,{20,21,22,23,28},3,256);
            p[size_t(12+24*s+17+2*u)]=fraction(w,{24,25,26,27,29},3,256);
        }
        for(int h=0;h<2;h++) p[size_t(4+2*s+h)]=fraction(c+128*s+64*h,{30,31,62,63},3,256);
    }
    return p;
}
static Row write_five(const uint8_t* c,uint16_t scale) {
    Row p(40);
    uint64_t rest=0;
    for(int u=0;u<4;u++) for(int j=0;j<4;j++) {
        const uint8_t* w=c+32*u;
        const int tail=fraction(w,{24+j,28+j},5,32);
        p[size_t(8*u+j)]=uint8_t(fraction(w,{j,4+j,8+j},5,128)<<1|(tail&1));
        p[size_t(8*u+4+j)]=uint8_t(fraction(w,{12+j,16+j,20+j},5,128)<<1|(tail>>1&1));
        rest|=uint64_t(tail>>2)<<(12*u+3*j);
    }
    std::memcpy(p.data()+32,&rest,6);
    std::memcpy(p.data()+38,&scale,2);
    return p;
}
static void expert_rows() {
    using namespace buddy;
    std::mt19937 rng(7);
    std::normal_distribution<float> d;
    // the first block of a published row of each kind, and its first 64 weights
    const auto t=bytes("bab0baaffd7f885c9f859be79d80f289b7676d0e26d6d52f2b99cba65f80aa80b97ca69aa3a97f8322df58905ac6346493ac64292e5938298093498d83d29d0564e08889d22c93806035bc83df7f27cdd5465c0cd8e821c219806de0a5cce8dadf8ebc9c0bd8c916cc658ff2");
    const auto f=bytes("806e65290c4e80a6e4417ce7794552555175444cb3b2be80896dc87f7878c146a4d6793959b66825");
    const int t0[64]={0,0,1,0,1,0,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,-1,0,-1,0,0,0,0,-1,0,1,1,1,0,0,-1,-1,-1,-1,-1,0,0,1,0,-1,1,0,0,1,0,0,0,0,1,1,1,0,0,0,0,1,0,1,1};
    const int f0[64]={0,0,-1,-2,0,-2,2,1,0,1,1,2,-2,-1,0,1,-1,0,0,-1,-2,1,0,-1,0,0,-1,0,0,0,0,-2,2,-1,0,2,0,-1,0,0,-1,-1,-2,0,0,-1,-1,-1,-1,-1,1,1,1,1,-2,-1,1,0,1,0,0,-1,1,-1};
    const float ts[4]={0.0461508184671402f,0.037162721157073975f,0.0461508184671402f,0.036366403102874756f};
    const int sums[4]={10,-3,2,16};
    require(t.size()==108 && f.size()==40,"vector length");
    for(size_t s=0;s<4;s++) {
        int sum=0;
        for(size_t h=0;h<2;h++) {
            auto w=expert_block(trit,t.data(),8,2*s+h);
            require(w.scale==ts[s],"ternary scale");
            for(size_t i=0;i<64;i++) {
                sum+=w.code[i]-1;
                if(!s && !h) require(w.code[i]-1==t0[i],"ternary weight");
            }
        }
        require(sum==sums[s],"ternary sum");
    }
    int sum=0;
    for(size_t b=0;b<2;b++) {
        auto w=expert_block(five,f.data(),2,b);
        require(w.scale==0.0211181640625f,"five-level scale");
        for(size_t i=0;i<64;i++) {
            sum+=w.code[i]-2;
            if(!b) require(w.code[i]-2==f0[i],"five-level weight");
        }
    }
    require(sum==-9,"five-level sum");
    // random rows of every encoding against codes known beforehand; the last block of a row too
    for(int test=0;test<2000;test++) {
        std::array<uint8_t,1024> c;
        std::array<uint8_t,4> k;
        for(auto& v:k) v=uint8_t(rng()%256);
        auto fill=[&](unsigned levels) {for(auto& v:c) v=uint8_t(rng()%levels);};
        std::array<float,64> x;
        for(auto& v:x) v=d(rng);
        const auto a=quantize(x);
        auto same=[&](uint32_t type,const Row& row,size_t blocks,size_t at,float scale) {
            const auto w=expert_block(type,row.data(),blocks,at);
            require(w.scale==scale && std::memcmp(w.code.data(),c.data()+64*at,64)==0,"weights of a row");
            require(dot64(w,a)==scalar(w,a),"integer dot mismatch");
        };
        fill(3);
        auto row=write_trit(c.data(),k),more=write_trit(c.data()+512,k);
        row.insert(row.end(),more.begin(),more.end());
        for(size_t b=0;b<16;b++) same(trit,row,16,b,log_scale(k[b%8/2]));
        fill(5);
        row.clear();
        for(size_t p=0;p<4;p++) {
            more=write_five(c.data()+128*p,uint16_t(0x2000+p));
            row.insert(row.end(),more.begin(),more.end());
        }
        for(size_t b=0;b<8;b++) same(five,row,8,b,half(uint16_t(0x2000+b/2)));
        // the same codes under both kinds of scale
        fill(4);
        row.assign(8*17,0);
        Row old(8*20);
        for(size_t b=0;b<8;b++) {
            row[b]=uint8_t(rng()%256);
            const float s=small_scale(row[b]);
            std::memcpy(old.data()+20*b,&s,4);
            for(size_t i=0;i<64;i++) {
                const auto bits=uint8_t(c[64*b+i]<<(2*(i/16)));
                row[8+16*b+i%16]|=bits;
                old[20*b+4+i%16]|=bits;
            }
        }
        for(size_t b=0;b<8;b++) {
            same(plane2,row,8,b,small_scale(row[b]));
            same(block2,old,8,b,small_scale(row[b]));
            const auto w=load<Block<2>>(old.data()+20*b);
            require(dot64(w,a)==dot64(expert_block(plane2,row.data(),8,b),a),"two readers of 2-bit codes");
        }
    }
    std::cout<<"expert rows: published vectors and 2000 random rows of each encoding\n";
}
static void scales() {
    using namespace buddy;
    require(small_scale(0)==0 && small_code(0)==0 && log_scale(0)==0,"zero scale");
    double worst=0;
    for(int k=1;k<256;k++) {
        const float s=small_scale(uint8_t(k));
        require(s==std::ldexp(float(32+k%32),k/32-14),"one-byte scale");
        require(small_code(s)==k && small_code(std::nextafter(s,0.f))==k && small_code(std::nextafter(s,1.f))==k,"nearest scale");
        require(log_scale(uint8_t(k))==float(std::exp2((k-328)/32.)),"log scale");
        if(k==255) continue;
        const float next=small_scale(uint8_t(k+1)),middle=(s+next)/2;
        require(small_code(std::nextafter(middle,0.f))==k && small_code(std::nextafter(middle,1.f))==k+1,"rounding of a scale");
        worst=std::max(worst,double(middle)/s-1);
    }
    require(worst<0.016,"scale error");
    for(float s:{-0.01f,0.0019f,0.499f,1.f,INFINITY,NAN}) {
        bool refused=false;
        try {small_code(s);} catch(const std::runtime_error&) {refused=true;}
        require(refused,"scale outside the range accepted");
    }
    std::cout<<"one-byte scales: 255 values, at most "<<100*worst<<"% off\n";
}
static void rotation() {
    std::mt19937 rng(3);
    std::normal_distribution<float> d;
    double direct=0,back=0,twice=0;
    for(size_t n:{size_t(512),size_t(2048)}) for(int test=0;test<20;test++) {
        std::vector<float> x(n);
        std::vector<int8_t> signs(n);
        for(auto& v:x) v=d(rng);
        for(auto& s:signs) s=rng()%2?1:-1;
        auto fast=x,plain=x;
        rotate(fast,signs);
        apply_signs(plain,signs);
        transform_plain(plain);
        require(std::memcmp(fast.data(),plain.data(),4*n)==0,"fast rotation differs from the plain one");
        if(test<2) for(size_t i=0;i<n;i++) {   // the definition, summed directly
            double sum=0;
            const size_t at=i/512*512;
            for(size_t j=0;j<512;j++) sum+=(std::popcount((i%512)&j)%2?-1.:1.)*signs[at+j]*x[at+j];
            direct=std::max(direct,std::abs(sum/std::sqrt(512.)-fast[i]));
        }
        auto again=fast;
        unrotate(fast,signs);
        rotate(again,signs);
        for(size_t i=0;i<n;i++) {
            back=std::max(back,double(std::abs(fast[i]-x[i])));
            twice=std::max(twice,double(std::abs(again[i]-x[i])));
        }
    }
    require(direct<2e-6 && back<3e-6 && twice>1,"rotation");
    std::vector<float> x(2048,1.f);
    std::vector<int8_t> signs(2048,-1);
    auto time=[&](auto f) {
        double best=1e9;
        for(int k=0;k<2000;k++) {
            auto t0=std::chrono::steady_clock::now();
            f();
            best=std::min(best,std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count());
        }
        return best;
    };
    const double quick=time([&]{rotate(x,signs);}),slow=time([&]{apply_signs(x,signs);transform_plain(x);});
    std::cout<<"rotation: "<<direct<<" from the definition, "<<back<<" after undoing it; 2048 values in "<<quick
             <<" us (plain "<<slow<<")\n";
}
int main() {
    check<2>(); check<4>();
    scales();
    expert_rows();
    rotation();
}
