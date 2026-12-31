// SPDX-License-Identifier: Apache-2.0
// MiniCPM5's experts on the GPU, against exact arithmetic on the CPU and against themselves with less memory.
//   gpu_mcpm FILE check          a made-up file (tests/mcpm.py) or a real one; needs memory for every expert
//   gpu_mcpm FILE time           GPU times of a token's experts
//   gpu_mcpm FILE loss MIB...    < token ids, a text a line: mean loss with the experts on the GPU, in so much memory
#include "../src/mcpm/experts.hpp"
#include <random>
#include <sstream>
using namespace buddy;
using namespace buddy::mcpm;

namespace buddy::mcpm {
struct ExpertsProbe {
    static std::span<const uint32_t> chosen(Experts& e,size_t l) {return e.chosen(l);}
    // int8 values of x and of every expert's h that the last token has and these floats do not round to
    static size_t other_codes(Experts& e,const Vec& x,const Batch& h) {
        auto count=[](std::span<const int8_t> codes,std::span<const float> steps,const Vec& v) {
            size_t n=0;
            for(size_t i=0;i<v.size();i++) {
                const float value=steps[i/32]*float(codes[i]);
                require(std::abs(value-v[i])<=1.001f*steps[i/32],"an input is off by more than one step");
                n+=std::abs(value-v[i])>0.5f*steps[i/32];
            }
            return n;
        };
        size_t n=count(e.x.as<int8_t>(),e.xs.as<float>(),x);
        for(size_t k=0;k<h.size();k++) n+=count(e.q.as<int8_t>().subspan(512*k),e.qs.as<float>().subspan(16*k),h[k]);
        return n;
    }
    static void nothing(Experts& e) {std::ranges::fill(e.counts_now.as<uint32_t>(),0u);}
    static void restore(Experts& e) {e.restore();}
    // the layers with experts of a token: what = 0 all, 1 router part, 2 gate and up, 3 down, 4 both
    static void record(Experts& e,VkCommandBuffer c,int what,bool fixed) {
        for(size_t l=e.first;l<e.size.layers;l++) {
            if(what<2) {e.choose(c,l,false,fixed); e.gpu.barrier(c);}
            auto& at=e.layers[l-e.first];
            if(what==0 || what==4) {e.apply(c,l,true,fixed); e.gpu.barrier(c);}
            if(what==2) {e.gpu.use(c,e.gate_up,at.to_gate_up); e.dispatch(c,Experts::gate_up_step,fixed); e.gpu.barrier(c);}
            if(what==3) {e.gpu.use(c,e.down,at.to_down_alone); e.gpu.push(c,e.down,uint32_t(0)); e.dispatch(c,Experts::down_step,fixed); e.gpu.barrier(c);}
        }
    }
    static void group(Experts& e,size_t l,size_t n) {e.group(l,n);}
};
}
static double seconds() {return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static double available() {
    std::ifstream f("/proc/meminfo");
    std::string line;
    while(std::getline(f,line)) if(line.starts_with("MemAvailable:")) return double(std::strtoull(line.c_str()+13,nullptr,10))/1000;
    return 0;
}
static double difference(const Vec& a,const Vec& b) {
    double d=0,n=0;
    for(size_t i=0;i<a.size();i++) {d+=(double(a[i])-b[i])*(double(a[i])-b[i]); n+=double(b[i])*b[i];}
    return std::sqrt(d/n);
}
// The experts of one token as they are written down, with the inputs of the matrices in eight bits.
static Vec exact(const Weights& w,size_t layer,const Vec& input,std::vector<uint32_t>& ids,Vec& x,Batch& middles) {
    auto& s=w.sizes;
    const auto bias=centred(row(w.at(layer,"exp_probs_b.bias")));
    auto p=project(w.at(layer,"ffn_gate_inp.weight"),{input})[0];
    for(auto& v:p) v=1/(1+std::exp(-v));
    ids.resize(s.experts);
    std::iota(ids.begin(),ids.end(),0u);
    std::ranges::stable_sort(ids,[&](auto a,auto b) {return p[a]+bias[a]>p[b]+bias[b];});
    ids.resize(s.used);
    double total=0;
    for(auto e:ids) total+=double(p[e]);
    x=input;
    round_inputs(x);
    Vec y(s.width);
    for(auto e:ids) {
        auto h=project(w.expert(layer,e,Part::gate),{x})[0];
        const auto up=project(w.expert(layer,e,Part::up),{x})[0];
        for(size_t i=0;i<h.size();i++) h[i]*=up[i]/(1+std::exp(-h[i]));
        round_inputs(h);
        middles.push_back(h);
        const auto out=project(w.expert(layer,e,Part::down),{h})[0];
        const auto by=float(double(s.scale)*double(p[e])/total);
        for(size_t i=0;i<y.size();i++) y[i]+=by*out[i];
    }
    return y;
}
static void bytes(const Weights& w,Arena& arena,std::mt19937& rng) {
    auto& s=w.sizes;
    for(int n=0;n<50;n++) {
        const auto layer=s.first_expert_layer+rng()%(s.layers-s.first_expert_layer);
        const auto id=uint32_t(rng()%s.experts);
        arena.need(layer,{&id,1});
        for(auto part:{Part::gate,Part::up,Part::down}) {
            const auto file=w.expert(layer,id,part).data;
            const uint8_t* slot=arena.bytes_of(layer,id,part);
            for(size_t b=0;b<Slot::blocks;b++) {
                uint8_t back[110];
                const uint8_t* side=slot+Slot::codes+b/2*28;
                std::memcpy(back,slot+96*b+64,32);
                std::memcpy(back+32,slot+96*b,64);
                std::memcpy(back+96,side+12*(b%2),12);
                std::memcpy(back+108,side+24+2*(b%2),2);
                require(!std::memcmp(back,file.data()+110*b,110),"an expert's bytes are not the file's");
            }
        }
    }
    printf("50 experts have the file's bytes\n");
}
static void check(const Weights& w) {
    auto& s=w.sizes;
    std::mt19937 rng(7);
    const double before=available();
    Device gpu;
    const double made=available();
    auto arena=std::make_unique<Arena>(gpu,w,SIZE_MAX,8,16);
    const double taken=available();
    bytes(w,*arena,rng);
    Experts experts(gpu,w,*arena);
    const double ready=available();
    const double t0=seconds();
    arena->fill();
    printf("%s, %zu MB of experts read in %.2f s. Free memory: device %.0f MB, experts %.0f, kernels and buffers %.0f, reading %.0f\n",
           gpu.name.c_str(),arena->bytes()/1000000,seconds()-t0,before-made,made-taken,taken-ready,ready-available());
    // inputs as the model has them
    std::map<size_t,Batch> inputs,together;
    mcpm::Reference reference(w);
    reference.routed=[&](size_t l,const Batch& h) {inputs[l]=h; return together[l]=experts(l,h);};
    std::vector<uint32_t> ids;
    for(int i=0;i<37;i++) ids.push_back(uint32_t(12+rng()%250));
    reference.forward(ids);
    size_t tokens=0,far=0,other=0;
    std::vector<double> errors,groups;
    std::map<size_t,Batch> alone;
    for(auto& [l,h]:inputs) for(size_t t=0;t<h.size();t++) {
        const auto y=experts(l,{h[t]})[0];
        alone[l].push_back(y);
        groups.push_back(difference(together[l][t],y));
        if(t%(s.layers>4?12:2)) continue;
        std::vector<uint32_t> want;
        Vec x;
        Batch middles;
        const auto gives=exact(w,l,h[t],want,x,middles);
        const auto got=ExpertsProbe::chosen(experts,l);
        ++tokens;
        if(!std::ranges::equal(got,want)) {++other; continue;}
        errors.push_back(difference(y,gives));
        if(errors.back()<1e-5) continue;
        ++far;
        require(ExpertsProbe::other_codes(experts,x,middles)>0,"a token is wrong, and not by a value rounded the other way");
    }
    std::ranges::sort(errors);
    std::ranges::sort(groups);
    printf("%zu tokens against the CPU: median error %.2g, worst %.2g, %zu above 1e-5 (each has inputs rounded the other way), %zu with other experts or another order\n",
           tokens,errors.at(errors.size()/2),errors.back(),far,other);
    printf("%zu tokens read together against one by one: median %.2g, worst %.2g\n",groups.size(),groups[groups.size()/2],groups.back());
    require(errors[errors.size()/2]<1e-5 && errors.back()<1e-2 && other*20<=tokens && groups.back()<1e-2,"the GPU's experts are wrong");
    require(!experts.halts,"halted with every expert in memory");

    // With less memory: the same bits, whatever has to be read in between.
    auto chain=[&](size_t token) {
        std::ranges::copy(inputs[s.first_expert_layer][token],experts.state.as<float>().begin());
        experts.through(s.first_expert_layer,s.layers);
        const auto x=experts.state.as<float>().first(s.width);
        return Vec(x.begin(),x.end());
    };
    Batch want;
    for(size_t t=0;t<ids.size();t++) want.push_back(chain(t));
    for(size_t share:{70,40,0,100}) {
        const auto halts=experts.halts,misses=arena->misses;
        const double free=available();
        arena->resize(arena->all/100*share);
        const double gave=available()-free;
        for(size_t t=0;t<ids.size();t++) require(chain(t)==want[t],"a halted token is not the same");
        const auto stopped=experts.halts-halts,read=arena->misses-misses;
        for(auto& [l,h]:inputs) require(experts(l,h)==together[l],"tokens in parts are not the same");
        printf("%zu places a layer (%.0f MB came back): %zu tokens through all layers in one submission, %llu halts, %llu experts read, then together, %llu read: the same bits\n",
               arena->room(s.first_expert_layer),gave,ids.size(),(unsigned long long)stopped,(unsigned long long)read,(unsigned long long)(arena->misses-misses-read));
        require(share==100 || stopped>0,"nothing halted: this tested nothing");
    }
    printf("MiniCPM5 experts on the GPU passed.\n");
}
static void time(const Weights& w) {
    Device gpu;
    Arena arena(gpu,w,SIZE_MAX,8);
    arena.fill();
    Experts experts(gpu,w,arena);
    auto& s=w.sizes;
    std::mt19937 rng(3);
    std::normal_distribution<float> normal;
    auto fresh=[&] {for(auto& v:experts.state.as<float>().first(2048)) v=normal(rng);};
    auto run=[&](const char* name,int what,bool fixed,bool nothing=false) {
        const auto c=gpu.record();
        gpu.stamp(c,0);
        ExpertsProbe::record(experts,c,what,fixed);
        gpu.stamp(c,1);
        gpu.finish(c);
        std::vector<double> t,wall;
        for(int i=0;i<24;i++) {
            fresh();
            ExpertsProbe::restore(experts);
            if(nothing) ExpertsProbe::nothing(experts);
            const double begin=seconds();
            gpu.submit({&c,1});
            gpu.wait();
            wall.push_back(1000*(seconds()-begin));
            t.push_back(gpu.milliseconds(0,1));
        }
        std::ranges::sort(t);
        std::ranges::sort(wall);
        printf("%-42s %6.2f ms (best %.2f, waited %.2f)\n",name,t[12],t[0],wall[12]);
    };
    for(int k=0;k<2;k++) {
        run("all: norm, router, experts",0,false);
        run("  sizes in the commands",0,true);
        run("  every size zero",0,false,true);
        run("norm and router",1,false);
        run("experts",4,false);
        run("  gate and up",2,false);
        run("  down",3,false);
    }
    // with experts to read: what a halt costs
    double without=0;
    for(size_t share:{100,90,70,40}) {
        arena.resize(arena.all/100*share);
        const auto halts=experts.halts,misses=arena.misses;
        const double read=arena.seconds;
        double spent=0;
        for(int i=0;i<40;i++) {
            fresh();
            const double begin=seconds();
            experts.through(s.first_expert_layer,s.layers);
            spent+=1000*(seconds()-begin)/40;
        }
        if(share==100) without=spent;
        const double h=double(experts.halts-halts)/40,n=double(arena.misses-misses)/40;
        printf("%zu places a layer: %.2f ms a token, %.1f halts, %.1f experts read in %.2f ms",arena.room(s.first_expert_layer),spent,h,n,(arena.seconds-read)*1000/40);
        if(h>0) printf(": %.2f ms more a halt, %.2f of them reading %.1f experts",(spent-without)/h,(arena.seconds-read)*1000/40/h,n/h);
        printf("\n");
    }
    arena.resize(SIZE_MAX);
    arena.fill();
    Batch many(512,Vec(2048));
    for(auto& v:many) for(auto& x:v) x=normal(rng);
    experts(s.first_expert_layer,many);
    std::vector<double> group;
    for(int i=0;i<12;i++) {
        const double begin=seconds();
        ExpertsProbe::group(experts,s.first_expert_layer+size_t(i)%(s.layers-s.first_expert_layer),512);
        group.push_back(1000*(seconds()-begin));
    }
    std::ranges::sort(group);
    printf("512 tokens together, one layer: %.1f ms, %.2f ms a token for all\n",group[6],group[6]*double(s.layers-s.first_expert_layer)/512);
}
static void loss(const Weights& w,std::span<char*> budgets) {
    Device gpu;
    std::vector<std::vector<uint32_t>> texts;
    for(std::string line;std::getline(std::cin,line);) {
        std::istringstream in(line);
        auto& ids=texts.emplace_back();
        for(uint32_t i;in>>i;) ids.push_back(i);
    }
    Arena arena(gpu,w,std::strtoull(budgets[0],nullptr,10)<<20,8);
    Experts experts(gpu,w,arena);
    for(auto budget:budgets) {
        arena.resize(std::strtoull(budget,nullptr,10)<<20);
        for(auto& ids:texts) for(bool one:{false,true}) {
            if(one && &ids!=&texts[0]) continue;
            mcpm::Reference r(w);
            r.round=[](const Tensor&,Output x) {round_inputs(x);};
            r.routed=[&](size_t l,const Batch& h) {return experts(l,h);};
            const auto misses=arena.misses,halts=experts.halts;
            const double begin=seconds(),read=arena.seconds;
            double low=1e9;
            // one by one, which is slow: the first 200 tokens of the first text
            const size_t n=one?std::min<size_t>(200,ids.size()):ids.size();
            Batch x;
            if(one) for(size_t t=0;t<n;t++) {x.push_back(r.forward({&ids[t],1})[0]); low=std::min(low,available());}
            else x=r.forward(ids);
            low=std::min(low,available());
            const double spent=seconds()-begin;
            double sum=0,early=0;
            for(size_t i=0;i+1<n;i+=32) {
                const size_t e=std::min(n-1,i+32);
                const auto z=r.scores(Batch(x.begin()+long(i),x.begin()+long(e)));
                for(size_t t=i;t<e;t++) {
                    auto& q=z[t-i];
                    const double top=*std::ranges::max_element(q);
                    double total=0;
                    for(auto a:q) total+=std::exp(a-top);
                    const double l=std::log(total)+top-q[ids[t+1]];
                    sum+=l;
                    if(t<199) early+=l;
                }
            }
            printf("%zu places a layer, %zu MB, %zu tokens %s: loss %.4f (first 200: %.4f), %.1f s, %.1f halts and %.1f experts read a token (%.2f s), least free memory %.0f MB\n",
                   arena.room(w.sizes.first_expert_layer),arena.bytes()/1000000,n,one?"one by one":"together",sum/double(n-1),early/double(std::min<size_t>(199,n-1)),spent,
                   double(experts.halts-halts)/double(n),double(arena.misses-misses)/double(n),arena.seconds-read,low);
            fflush(stdout);
        }
    }
}
int main(int argc,char** argv) try {
    setvbuf(stdout,nullptr,_IOLBF,0);
    require(argc>=3,"usage: gpu_mcpm FILE check|time|loss MIB...");
    const Model m(std::vector<const char*>{argv[1]});
    const Weights w(m);
    const View what=argv[2];
    if(what=="check") check(w);
    else if(what=="time") time(w);
    else if(what=="loss" && argc>3) loss(w,{argv+3,size_t(argc-3)});
    else throw std::runtime_error("unknown test");
} catch(const std::exception& e) {
    fprintf(stderr,"gpu_mcpm: %s\n",e.what());
    return 1;
}
