// SPDX-License-Identifier: Apache-2.0
#include "../src/forward.hpp"
#include <chrono>
#include <random>
#include <set>

using namespace buddy;
using namespace buddy::gguf_dot;

// Measure the inner products only. Identical activation quantization and
// row order, one CPU lane, no thread pool, warm pages, two query columns.
template<class Block,class Single,class Pair>
void measure(const Tensor& t,std::mt19937& rng,Single single,Pair pair) {
    size_t n=t.dim[0],rows=std::min(t.dim[1],size_t(2048));
    constexpr size_t step=std::is_same_v<Block,Quartet>?128:32;
    size_t blocks=n/step;
    std::vector<Block> act(2*blocks);
    std::normal_distribution<float> d;
    Vec x(step);
    for(auto& a:act) {
        for(auto& v:x) v=d(rng);
        if constexpr(step==32) a=quantize(x.data());
        else a.prepare(x.data());
    }
    std::vector<std::array<float,2>> out(rows),expected(rows);
    auto run=[&](bool fused) {
        for(size_t i=0;i<rows;i++) {
            const auto* p=t.row(i).data();
            if(fused) out[i]=pair(p,act.data(),n);
            else for(size_t c=0;c<2;c++) out[i][c]=single(p,act.data()+c*blocks,n)[0];
        }
    };
    run(false);
    expected=out;
    run(true);
    require(out==expected,"two-column score mismatch");
    std::vector<double> elapsed[2];
    for(int i=0;i<20;i++) {
        int which=(i+i/2)%2;
        auto start=std::chrono::steady_clock::now();
        run(which);
        auto elapsed_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start);
        elapsed[which].push_back(elapsed_us.count());
        require(out==expected,"two-column score changed");
    }
    for(auto& r:elapsed) std::sort(r.begin(),r.end());
    std::cout<<t.name<<" type="<<t.type<<" rows="<<rows<<" separate_us="<<elapsed[0][5]
             <<" pair_us="<<elapsed[1][5]<<" speedup="<<elapsed[0][5]/elapsed[1][5]<<std::endl;
}
int main(int argc,char** argv) try {
    require(argc==3,"provide the model shards");
    Model m(argv[1],argv[2]);
    std::mt19937 rng(123);
    std::set<int> seen;
    for(auto [name,t]:m.index) {
        if(t->type==12 && name=="output.weight")
            measure<Quartet>(*t,rng,vocab_product<1>,vocab_product<2>);
        else if(kernel(t->type) && seen.insert(t->type).second)
            measure<Group>(*t,rng,kernel(t->type),kernel<2>(t->type));
    }
    require(seen.size()==7,"missing format");
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
