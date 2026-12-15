// SPDX-License-Identifier: Apache-2.0
#include "../src/forward.hpp"
#include "../src/vulkan_output.hpp"
#include <random>
#include <chrono>
using namespace buddy;
int main(int argc,char** argv) try {
    require(argc==3,"provide the IQ1_S shards");
    Model m(argv[1],argv[2]);
    auto t=m.at("output.weight");
    std::mt19937 rng(123);
    std::normal_distribution<float> d;
    using Clock=std::chrono::steady_clock;
    auto elapsed=[](auto start){return std::chrono::duration<double>(Clock::now()-start).count();};
    for(size_t n:{size_t(9),size_t(1)}) {
        auto w=t;
        if(n==9) {
            w.rows=w.dim[1]=279;
            w.data=w.data.first(w.rows*w.stride);
        }
        Batch x(n,Vec(2048));
        for(auto& col:x) for(auto& v:col) v=d(rng);
        if(n>1) std::fill(x[1].begin(),x[1].end(),0);
        VulkanOutput gpu;
        auto start=Clock::now();
        gpu.prepare(w);
        std::cout<<"rows="<<w.rows<<" columns="<<n<<" setup_s="<<elapsed(start)<<std::flush;
        start=Clock::now();
        auto a=gpu.run(x);
        std::cout<<" first_s="<<elapsed(start)<<std::flush;
        start=Clock::now();
        auto b=gpu.run(x);
        std::cout<<" repeat_s="<<elapsed(start)<<std::flush;
        require(a==b,"GPU replay mismatch");
        start=Clock::now();
        auto expected=project(w,x);
        std::cout<<" cpu_float_s="<<elapsed(start)<<std::flush;
        if(gguf_dot::available) {
            gguf_dot::enabled=true;
            start=Clock::now();
            auto quantized=project(w,x);
            std::cout<<" cpu_dot_s="<<elapsed(start)<<std::flush;
            require(std::isfinite(quantized[0][0]),"invalid SDOT result");
            gguf_dot::enabled=false;
        }
        float peak=0;
        for(size_t c=0;c<n;c++) for(size_t r=0;r<w.rows;r++) {
            float delta=std::abs(a[c][r]-expected[c][r]);
            require(delta<1e-4f*(1+std::abs(expected[c][r])),"Vulkan projection mismatch");
            peak=std::max(peak,delta);
        }
        std::cout<<" peak="<<peak<<std::endl;
    }
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
