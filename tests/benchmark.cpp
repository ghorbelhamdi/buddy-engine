// SPDX-License-Identifier: Apache-2.0
#include "../src/forward.hpp"
#include <chrono>
#include <random>
using namespace buddy;

// Measure single-column computation on warm pages. These are matrix timings,
// not end-to-end decoding throughput. Keep inputs identical across paths.
int main(int argc,char** argv) try {
    require(argc==4,"usage: benchmark SHARD1 SHARD2 OVERLAY");
    Model m(argv[1],argv[2],argv[3]);
    std::mt19937 rng(123);
    std::normal_distribution<float> d;
    for(auto& compressed:m.overrides->tensors) {
        const auto& original=*std::find_if(m.main.tensors.begin(),m.main.tensors.end(),
            [&](const Tensor& t){return t.name==compressed.name;});
        Vec x(compressed.dim[0]);
        for(auto& f:x) f=d(rng);
        const auto expert=original.dim[2]/2;
        auto initial=matvec(original,x,expert);
        auto quantized=matvec(compressed,x,expert);
        Vec diff(initial);
        for(size_t i=0;i<diff.size();i++) diff[i]-=quantized[i];
        std::cout << original.name << " expert=" << expert
                  << " relative_l2=" << std::sqrt(dot(diff,diff)/dot(initial,initial));
        std::array<std::vector<double>,2> times;
        float checksum=0;
        for(int i=0;i<18;i++) {
            int path=(i+i/2)%2;
            auto& t=path?compressed:original;
            auto start=std::chrono::steady_clock::now();
            auto y=matvec(t,x,expert);
            auto elapsed=std::chrono::steady_clock::now()-start;
            checksum+=y[i%y.size()];
            times[path].push_back(std::chrono::duration<double,std::micro>(elapsed).count());
        }
        for(auto& v:times) std::sort(v.begin(),v.end());
        std::cout << " reference_us=" << times[0][4] << " packed_us=" << times[1][4]
                  << " checksum=" << checksum << '\n';
    }
} catch(const std::exception& e) {std::cerr << e.what() << '\n';return 1;}
