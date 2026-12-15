// SPDX-License-Identifier: Apache-2.0
#include "../src/mtp.hpp"
#include <fstream>
using namespace buddy;
static void check_equal(const Reference& a,const Reference& b) {
    require(a.history==b.history && a.ple_history==b.ple_history,"PLE or token rollback mismatch");
    for(size_t i=0;i<a.states.size();i++) {
        auto& x=a.states[i];
        auto& y=b.states[i];
        require(x.memory==y.memory && x.conv==y.conv,"recurrent rollback mismatch");
        require(x.keys==y.keys && x.values==y.values && x.index.pooled==y.index.pooled &&
                x.index.pending==y.index.pending,"attention rollback mismatch");
    }
}
static void verify(const Model& m) {
    Reference a(m),b(m);
    a.parallel_experts=b.parallel_experts=true;
    Reference::Verification shadow;
    // Accept two tokens, reject at a pooling boundary, then accept the
    // replacement and a subsequent position. Compare every persistent float.
    for(auto [first,second,accept]:{std::tuple{760u,6511u,true},
                                   std::tuple{314u,11751u,false},
                                   std::tuple{9338u,369u,true}}) {
        std::array<uint32_t,2> pair={first,second};
        Batch hidden;
        auto y=a.forward(pair,Reference::Scores::all,&hidden,&shadow);
        shadow.finish(a,accept);
        for(int i=0;i<(accept?2:1);i++) {
            Batch residual;
            auto z=b.forward({pair.data()+i,1},Reference::Scores::all,&residual);
            require(z[0]==y[i] && residual[0]==hidden[i],"verifier differs from greedy execution");
        }
        check_equal(a,b);
    }
    std::cerr<<"Accepted and rejected states, residuals and logits match sequential inference\n";
}
static void oracle(const Model& m,const char* path) {
    std::ifstream in(path,std::ios::binary);
    require(bool(in),"cannot open hidden fixture");
    Vec previous(8192);
    DraftHead full(m),skip(m);
    full.layer.parallel_experts=skip.layer.parallel_experts=true;
    for(uint32_t token:{760u,6511u,314u,9338u,369u,11751u,13u,561u,6511u,314u,9564u,369u}) {
        auto scores=full.predict(token,previous);
        skip.observe(token,previous);
        auto& x=full.state;
        auto& y=skip.state;
        require(x.keys==y.keys && x.values==y.values && x.index.pooled==y.index.pooled &&
                x.index.pending==y.index.pending,"draft catch-up mismatch");
        std::cerr<<full.position-1<<" token="<<token<<" next="<<greedy(scores)<<'\n';
        std::cout.write(reinterpret_cast<const char*>(scores.data()),scores.size()*sizeof(float));
        require(bool(in.read(reinterpret_cast<char*>(previous.data()),previous.size()*sizeof(float))),
                "missing hidden row");
    }
    require(in.peek()==EOF,"unexpected hidden rows");
}
int main(int argc,char** argv) try {
    require(argc==3 || argc==4,"provide the model shards and optional h_nextn.f32");
    Model m(argv[1],argv[2]);
    gguf_dot::enabled=gguf_dot::available;
    if(argc==3) verify(m);
    else oracle(m,argv[3]);
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
