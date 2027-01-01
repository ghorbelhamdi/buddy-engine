// SPDX-License-Identifier: Apache-2.0
// MiniCPM5's experts on the GPU, against exact arithmetic on the CPU and against themselves with less memory.
//   gpu_mcpm FILE check          a made-up file (tests/mcpm.py) or a real one; needs memory for every expert
//   gpu_mcpm FILE time           GPU times of a token's experts
//   gpu_mcpm FILE loss MIB...    < token ids, a text a line: mean loss, in so much memory for experts
//   gpu_mcpm FILE favour MIB F...  < token ids: loss and speed when experts in memory come first (Experts::favour)
//   gpu_mcpm FILE steps          GPU time of the parts of a token's step
//   gpu_mcpm FILE layers         < token ids: every half layer against the CPU, from the same states
//   gpu_mcpm FILE whole          the model against itself: tokens one by one, a few and many together, with experts to
//                                read, and with its keys and values taken out and put back
#include "../src/mcpm/layers.hpp"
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
            if(what==2) {e.gpu.use(c,e.gate_up,at.to_gate_up); e.gpu.push(c,e.gate_up,uint32_t(0)); e.dispatch(c,Experts::gate_up_step,fixed); e.gpu.barrier(c);}
            if(what==3) {e.gpu.use(c,e.down,at.to_down_alone); e.gpu.push(c,e.down,uint32_t(0)); e.dispatch(c,Experts::down_step,fixed); e.gpu.barrier(c);}
        }
    }
    static void group(Experts& e,size_t l,size_t n) {e.group(l,n);}
};
struct LayersProbe {
    static std::span<float> scores(Layers& L) {return L.experts.scores.as<float>();}
    static std::span<float> biases(Layers& L) {return L.experts.biases.as<float>();}
    static std::span<float> states(Layers& L) {return L.experts.state.as<float>();}
    // attention, or the rest of the layer, for the tokens in `states` behind L.length
    static void half(Layers& L,size_t l,bool rest,uint32_t tokens) {
        auto& e=L.experts;
        const bool routed=l>=L.size.first_expert_layer;
        L.prepare(tokens);
        if(tokens==1) {
            e.counts[Layers::Step::split_step]={2,uint32_t(L.length/128+1),1};
            std::vector<VkCommandBuffer> all;
            auto record=[&](auto&& steps) {all.push_back(L.gpu.record()); steps(all.back()); L.gpu.finish(all.back());};
            if(!rest) record([&](auto c) {L.attention(c,l,Layers::Way::one,1);});
            else record([&](auto c) {L.choose(c,l,Layers::Way::one,1);});
            if(rest && routed) record([&](auto c) {L.apply(c,l);});
            const auto none=[&](size_t) {return all[0];};
            e.run(all,l,l+(rest && routed),none,[](size_t,auto&) {throw std::runtime_error("halted with every expert in memory");});
            return;
        }
        L.gpu.restart(e.scratch);
        if(!rest) L.attention(e.scratch,l,Layers::Way::prompt,tokens);
        else {
            L.choose(e.scratch,l,Layers::Way::prompt,tokens);
            if(routed) {e.finish(); e.apply_many(l,tokens,true);}
        }
        e.finish();
    }
    // GPU time of each part of a token's step (a part ends at a barrier), of all layers but the first together
    static void parts(Layers& L,size_t length) {
        L.length=length;
        L.prepare(1);
        L.experts.counts[Layers::Step::split_step]={2,uint32_t(length/128+1),1};
        const char* names[]={"norm","q, gate, k, v","turn","scores and values","merge","out","norm","router, shared gate/up","choice, shared silu","gate/up, shared down","down"};
        constexpr size_t n=std::size(names);
        const auto c=L.gpu.record();
        L.gpu.stamp(c,0);
        L.gpu.marks=1;
        std::vector<size_t> starts;
        for(size_t l=0;l<L.size.layers;l++) {
            starts.push_back(L.gpu.marks-1);
            L.attention(c,l,Layers::Way::one,1);
            L.choose(c,l,Layers::Way::one,1);
            if(l>=L.size.first_expert_layer) {L.apply(c,l); L.gpu.barrier(c);}
        }
        const auto before=L.gpu.marks-1;
        L.scored(c,Layers::Way::one,1);
        L.gpu.barrier(c);
        const auto count=std::exchange(L.gpu.marks,0);
        L.gpu.finish(c);
        std::vector<double> part(n+3);
        const int runs=20;
        for(int r=-4;r<runs;r++) {
            L.experts.restore();
            L.head->reset();
            L.gpu.submit({&c,1});
            L.gpu.wait();
            const auto t=L.gpu.milliseconds(count);
            if(r<0) continue;
            for(size_t l=1;l<L.size.layers;l++) for(size_t i=0;i<n;i++) part[i]+=t[starts[l]+i+1]-t[starts[l]+i];
            part[n]+=t[starts[1]];
            part[n+1]+=t[count-1]-t[before];
            part[n+2]+=t[count-1];
        }
        printf("GPU time of a token at %zu, ms:",length);
        for(size_t i=0;i<n;i++) printf(" %s %.2f;",names[i],part[i]/runs);
        printf(" layer 0 %.2f; output %.2f; all %.2f\n",part[n]/runs,part[n+1]/runs,part[n+2]/runs);
    }
    // The scores of every word from the matrix as it is in the file, with the inputs of the last output, less their mean.
    static std::span<const uint32_t> listed(Layers& L) {   // (for the first state)
        return L.head->list.as<uint32_t>().first(std::min<size_t>(L.head->count.as<uint32_t>()[0],Head::longest));
    }
    static Vec all_scores(Layers& L,const Tensor& t) {
        const auto x=L.experts.x.as<int8_t>();
        const auto xs=L.experts.xs.as<float>(),h=L.experts.h.as<float>(),mean=L.head->mean.as<float>();
        Vec in(2048),out(t.dim[1]);
        for(size_t i=0;i<2048;i++) in[i]=float(x[i])*xs[i/32];
        float common=0;
        for(size_t i=0;i<2048;i++) common+=h[i]*mean[i];
        workers().parallel(out.size(),[&](size_t from,size_t to) {
            Vec row(2048);
            for(size_t w=from;w<to;w++) {
                unpack6(t.data.data()+w*1680,row);
                float s=0;
                for(size_t i=0;i<2048;i++) s+=row[i]*in[i];
                out[w]=s-common;
            }
        });
        return out;
    }
    static void output(Layers& L) {L.head->reset();
        L.experts.restore();
        L.gpu.submit({&L.finish,1});
        L.gpu.wait();
    }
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
// A row of the file's three-bit weights from its slot: codes, scales and half floats as the file has them.
static void row_back(const uint8_t* slot,size_t across,size_t row,uint8_t* to) {
    const auto at=[&](size_t step) {return slot+row/128*128*across*110+step*2048+row%128*16;};
    const auto word=[](const uint8_t* p) {uint32_t v; std::memcpy(&v,p,4); return v;};
    for(size_t b=0;b<across;b++,to+=110) {
        std::memset(to,0,110);
        for(size_t half=0;half<2;half++) for(size_t i=0;i<16;i++) {
            const uint8_t x=at(b*6+3*half)[i],y=at(b*6+3*half+1)[i],z=at(b*6+3*half+2)[i];
            const int v[]={x>>5,x>>2&7,y>>5,y>>2&7,z>>5,z>>2&7,(x&3)<<1|(y&1),(z&3)<<1|(y>>1&1)};
            for(size_t j=0;j<8;j++) {
                const size_t n=16*j+i;
                const int c=v[j]^4;
                to[32+32*half+n%32]|=uint8_t((c&3)<<(2*(n/32)));
                to[n%32]|=uint8_t((c>>2)<<(4*half+n/32));
            }
        }
        const uint8_t* side=slot+(row/128*128*across*110)+across*6*2048;
        const size_t lane=row%128;
        uint32_t s[3];
        if(across==2) {
            s[0]=word(side+16*lane+4*b); s[1]=word(side+16*lane+8+4*b); s[2]=word(side+2048+8*lane+4*b);
            std::memcpy(to+108,side+3072+4*lane+2*b,2);
        } else {
            for(size_t k=0;k<3;k++) s[k]=word(side+(b/4*3+k)*2048+16*lane+4*(b%4));
            std::memcpy(to+108,side+6*2048+16*lane+2*b,2);
        }
        for(size_t g=0;g<16;g++) {
            const uint32_t v=(g<15?s[g/5]>>(6*(g%5))&63:s[0]>>30|(s[1]>>30)<<2|(s[2]>>30)<<4)^32;
            to[96+g%8]|=uint8_t((v&15)<<(g<8?0:4));
            to[104+g%4]|=uint8_t((v>>4)<<(2*(g/4)));
        }
    }
}
static void same_numbers(const Weights& w,const Arena& arena,size_t layer,uint32_t id) {
    for(auto part:{Part::gate,Part::up,Part::down}) {
        const auto file=w.expert(layer,id,part).data;
        const size_t across=part==Part::down?2:8;
        uint8_t back[880];
        for(size_t r=0;r<Slot::blocks/across;r++) {
            row_back(arena.bytes_of(layer,id,part),across,r,back);
            require(!std::memcmp(back,file.data()+110*across*r,110*across),"an expert's numbers are not the file's");
        }
    }
}
static void bytes(const Weights& w,Device& gpu,Arena& arena,std::mt19937& rng) {
    auto& s=w.sizes;
    for(int n=0;n<50;n++) {
        const auto layer=s.first_expert_layer+rng()%(s.layers-s.first_expert_layer);
        const auto id=uint32_t(rng()%s.experts);
        if(const auto moved=arena.need(layer,{&id,1})) {gpu.submit({&moved,1}); gpu.wait();}
        same_numbers(w,arena,layer,id);
    }
    printf("50 experts have the file's numbers\n");
}
static void check(const Weights& w) {
    auto& s=w.sizes;
    std::mt19937 rng(7);
    const double before=available();
    Device gpu;
    const double made=available();
    auto arena=std::make_unique<Arena>(gpu,w,SIZE_MAX,8,16);
    const double taken=available();
    bytes(w,gpu,*arena,rng);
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
static std::vector<std::vector<uint32_t>> texts() {
    std::vector<std::vector<uint32_t>> all;
    for(std::string line;std::getline(std::cin,line);) {
        std::istringstream in(line);
        auto& ids=all.emplace_back();
        for(uint32_t i;in>>i;) ids.push_back(i);
    }
    return all;
}
static size_t memory(const char* mib) {return size_t(std::strtoull(mib,nullptr,10))<<20;}
// Every half layer alone, from the states the CPU's pass has before it, all tokens together and some one by one.
static void layers(const Weights& w) {
    auto& s=w.sizes;
    Device gpu;
    Arena arena(gpu,w,SIZE_MAX,8,16);
    Experts experts(gpu,w,arena);
    Layers L(gpu,w,experts,4096);
    for(auto& ids:texts()) {
        mcpm::Reference r(w);
        r.round=[](const Tensor&,Output x) {round_inputs(x);};
        r.store=[](Output x) {                    // half floats, rounded towards zero as this GPU packs them
            for(auto& v:x) {
                auto h=__fp16(v);
                if(std::abs(float(h))>std::abs(v)) {uint16_t b; std::memcpy(&b,&h,2); --b; std::memcpy(&h,&b,2);}
                v=float(h);
            }
        };
        Batch before;
        std::vector<double> error[2][2],late;
        require(ids.size()>1 && ids.size()<L.context,"2 to 4095 tokens");
        r.on_state=[&](size_t l,bool rest,Batch& x) {
            const size_t base=r.sequence.length,n=x.size();   // (it reads 512 at a time)
            if(!l && !rest) {
                before.clear();
                for(size_t t=0;t<n;t++) before.push_back(row(w.at("token_embd.weight"),ids[base+t]));
            }
            auto states=LayersProbe::states(L);
            auto put=[&](size_t t,size_t to) {std::ranges::copy(before[t],states.begin()+long(to*s.width));};
            auto compare=[&](size_t t,size_t at,bool one) {
                // (of what the half layer adds: the state itself is much larger)
                Vec gives(s.width),want(s.width);
                for(size_t i=0;i<s.width;i++) {gives[i]=states[at*s.width+i]-before[t][i]; want[i]=x[t][i]-before[t][i];}
                error[rest][one].push_back(difference(gives,want));
                if(!rest && base+t>=1024) late.push_back(error[rest][one].back());
            };
            L.length=base;
            for(size_t t=0;t<n;t++) put(t,t);
            LayersProbe::half(L,l,rest,uint32_t(n));
            for(size_t t=0;t<n;t++) compare(t,t,false);
            for(size_t t=0;t<n;t+=std::max<size_t>(1,n/8)) {
                L.length=base+t;
                put(t,0);
                LayersProbe::half(L,l,rest,1);
                compare(t,0,true);
            }
            before=x;
        };
        r.forward(ids);
        for(int rest:{0,1}) for(int one:{0,1}) {
            auto& e=error[rest][one];
            std::ranges::sort(e);
            if(!rest && !one && !late.empty()) {
                std::ranges::sort(late);
                printf("attention from token 1024 on: median error %.2g, worst %.2g\n",late[late.size()/2],late.back());
            }
            printf("%zu tokens, %s, %s: %zu states, median error %.2g, 99%% below %.2g, worst %.2g\n",ids.size(),rest?"feed-forward":"attention   ",one?"one by one":"together  ",
                   e.size(),e[e.size()/2],e[e.size()*99/100],e.back());
            require(e[e.size()/2]<2e-3 && e[e.size()*9/10]<2e-2,"a half layer on the GPU is wrong");
        }
    }
}
static void whole(const Weights& w) {
    auto& s=w.sizes;
    Device gpu;
    Arena arena(gpu,w,SIZE_MAX,8,16);
    arena.fill();
    Experts experts(gpu,w,arena);
    Layers L(gpu,w,experts,4096);
    std::mt19937 rng(11);
    std::vector<uint32_t> ids;
    for(int i=0;i<1100;i++) ids.push_back(uint32_t(12+rng()%250));
    const std::span<const uint32_t> all(ids);
    constexpr size_t before=1015;            // (the next tokens cross into another block of 128, and another piece of the keys' memory)
    const auto scores=[&](size_t i) {
        const auto x=L.scores(i);
        return Vec(x.begin(),x.end());
    };
    const auto one_by_one=[&] {
        Batch out;
        for(size_t i=0;i<16;i++) {L.read(all.subspan(before+i,1)); out.push_back(scores(0));}
        return out;
    };
    L.read(all.first(before),false);
    const auto want=one_by_one();
    require(!experts.halts,"halted with every expert in memory");
    double worst=0;
    for(uint32_t n=2;n<=8;n++) {
        L.cut(before+3);
        L.read_few(all.subspan(before+3,n));
        for(size_t i=0;i<n;i++) worst=std::max(worst,difference(scores(i),want[3+i]));
    }
    L.cut(before);
    L.read(all.subspan(before,16));
    const double together=difference(scores(0),want.back());
    printf("2 to 8 tokens in one step: scores within %.2g of one by one; 16 together: %.2g\n",worst,together);
    require(worst<.2 && together<.2,"the scores depend on how many tokens are read at once");

    // keys and values out and in again
    L.cut(before);
    std::vector<uint8_t> kept;
    L.each_part(before,[&](std::span<uint8_t> part) {kept.insert(kept.end(),part.begin(),part.end());});
    L.cut(0);
    L.hold(0);
    L.hold(before);
    size_t at=0;
    L.each_part(before,[&](std::span<uint8_t> part) {std::copy_n(kept.begin()+long(at),part.size(),part.begin()); at+=part.size();});
    L.length=before;
    require(one_by_one()==want,"the keys and values are not the same after they were put back");

    // less memory: the same bits
    for(size_t places:{64,16}) {
        if(places>=s.experts) continue;
        arena.resize(places*(s.layers-s.first_expert_layer)*Arena::group_bytes/Arena::group);
        L.cut(before);
        const auto halts=experts.halts,misses=arena.misses;
        require(one_by_one()==want,"a halted token is not the same");
        printf("%zu places a layer: 16 tokens, %llu halts, %llu experts read: the same bits\n",arena.room(s.first_expert_layer),
               (unsigned long long)(experts.halts-halts),(unsigned long long)(arena.misses-misses));
        require(experts.halts>halts,"nothing halted: this tested nothing");
        const auto few=uint32_t(std::min<size_t>(8,arena.room()/16));
        if(few<2) continue;
        Batch full;
        for(bool less:{false,true}) {
            if(!less) {arena.resize(SIZE_MAX); arena.fill();}
            else arena.resize(places*(s.layers-s.first_expert_layer)*Arena::group_bytes/Arena::group);
            L.cut(before);
            const auto stops=experts.halts;
            L.read_few(all.subspan(before,few));
            if(!less) for(uint32_t i=0;i<few;i++) full.push_back(scores(i));
            else for(uint32_t i=0;i<few;i++) require(scores(i)==full[i],"a halted step of a few tokens is not the same");
            if(less) printf("%u tokens in one step, %llu halts: the same bits\n",few,(unsigned long long)(experts.halts-stops));
        }
    }
    // experts in memory first, the missing ones read beside the GPU's work: what is in memory is what the file has
    arena.resize((s.experts>=64?48:16)*(s.layers-s.first_expert_layer)*Arena::group_bytes/Arena::group);
    experts.favour(1);
    for(int round=0;round<2;round++) {
        const auto halts=experts.halts,landed=arena.landed;
        one_by_one();
        if(arena.room()>=32) for(size_t i=0;i+before+2<=all.size() && i<40;i+=2) {L.cut(before+i); L.read_few(all.subspan(before+i,2));}
        size_t n=0;
        for(size_t l=s.first_expert_layer;l<s.layers;l++) for(uint32_t e=0;e<s.experts;e++)
            if(arena.holds(l,e) && (s.experts<=32 || (l+e)%16==0)) {same_numbers(w,arena,l,e); ++n;}
        printf("experts in memory first: %llu halts, %llu experts read beside, %zu compared with the file\n",(unsigned long long)(experts.halts-halts),(unsigned long long)(arena.landed-landed),n);
        // (a small file made for tests may not lie in storage the way these reads need)
        require(arena.landed>landed || s.experts<=32,"no expert was read beside the GPU's work");
    }
    experts.favour(0);
    arena.resize(SIZE_MAX);
    printf("MiniCPM5 on the GPU passed.\n");
}
static void steps(const Weights& w) {
    Device gpu;
    Arena arena(gpu,w,SIZE_MAX,8);
    arena.fill();
    Experts experts(gpu,w,arena);
    Layers L(gpu,w,experts,32768);
    for(size_t n:{50,1000,4000,8000}) LayersProbe::parts(L,n);
}
static void loss(const Weights& w,std::span<char*> budgets) {
    const auto all=texts();
    Device gpu;
    Arena arena(gpu,w,memory(budgets[0]),8);
    Experts experts(gpu,w,arena);
    Layers L(gpu,w,experts,32768);
    for(auto budget:budgets) {
        arena.resize(memory(budget));
        arena.fill();
        for(auto& ids:all) for(bool one:{false,true}) {
            const auto misses=arena.misses,halts=experts.halts;
            const double begin=seconds(),read=arena.seconds;
            const size_t n=ids.size();
            double low=1e9,sum=0,working=0;
            L.cut(0);
            for(size_t at=0;at<n;) {
                const auto part=std::span(ids).subspan(at,one?1:std::min(Layers::together,n-at));
                const double t0=seconds();
                L.read(part,one);
                working+=seconds()-t0;
                low=std::min(low,available());
                Vec states;
                if(!one) {
                    const auto x=LayersProbe::states(L).first(part.size()*2048);
                    states.assign(x.begin(),x.end());
                }
                for(size_t t=0;t<part.size();t++) {
                    if(at+t+1==n) break;
                    if(!one) {
                        std::copy_n(states.begin()+long(t*2048),2048,LayersProbe::states(L).begin());
                        LayersProbe::output(L);
                    }
                    const auto q=L.scores();
                    const double top=*std::ranges::max_element(q);
                    double total=0;
                    for(auto a:q) total+=std::exp(a-top);
                    sum+=std::log(total)+top-q[ids[at+t+1]];
                }
                at+=part.size();
            }
            printf("%zu places a layer, %zu MB, %zu tokens %s: loss %.4f, %.1f tokens/s, %.1f halts and %.1f experts read a token (%.2f s of %.2f), least free memory %.0f MB\n",
                   arena.room(w.sizes.first_expert_layer),arena.bytes()/1000000,n,one?"one by one":"together  ",sum/double(n-1),double(n)/working,
                   double(experts.halts-halts)/double(n),double(arena.misses-misses)/double(n),arena.seconds-read,seconds()-begin,low);
            fflush(stdout);
        }
    }
}
// The first half of every text as a prompt, up to 300 tokens after it one by one, with several values of favour() (the
// first one should be 0: the others are compared with it).
static void favour(const Weights& w,char* budget,std::span<char*> values) {
    const auto all=texts();
    Device gpu;
    Arena arena(gpu,w,memory(budget),8);
    Experts experts(gpu,w,arena);
    Layers L(gpu,w,experts,32768);
    prefer_fast_cores();
    constexpr size_t kept=128;
    struct Top {std::array<uint32_t,kept> id; std::array<float,kept> p;};
    std::vector<Top> exact;
    for(auto value:values) {
        experts.favour(std::strtof(value,nullptr));
        size_t place=0;
        double sums[6]={};
        for(size_t i=0;i<=all.size();i++) {
            if(i==all.size()) {
                printf("favour %s, all: loss %.4f, moved %.4f, other best token %.1f%%, %.1f tokens/s\n",value,sums[0]/sums[4],sums[1]/sums[4],100*sums[2]/sums[4],sums[4]/sums[3]);
                break;
            }
            const auto& ids=all[i];
            const size_t half=ids.size()/2,n=std::min(ids.size()-1,half+300);
            arena.resize(0); arena.resize(memory(budget)); arena.fill();
            L.cut(0);
            L.read(std::span(ids).first(half));
            const auto misses=arena.misses,halts=experts.halts,landed=arena.landed;
            const double read=arena.seconds,waited=arena.waited;
            double working=0,loss=0,moved=0,low=1e9; size_t other=0;
            for(size_t t=half;t<n;t++) {
                const double t0=seconds();
                L.read(std::span(ids).subspan(t,1));
                working+=seconds()-t0;
                if((t-half)%16==15) arena.balance();
                low=std::min(low,available());
                const auto q=L.scores();
                const double top=*std::ranges::max_element(q);
                double total=0;
                for(auto a:q) total+=std::exp(a-top);
                const double base=std::log(total)+top;
                loss+=base-q[ids[t+1]];
                if(value==values[0]) {
                    std::vector<uint32_t> order(q.size());
                    std::iota(order.begin(),order.end(),0u);
                    std::ranges::partial_sort(order,order.begin()+kept,std::greater{},[&](uint32_t k) {return q[k];});
                    auto& e=exact.emplace_back();
                    for(size_t k=0;k<kept;k++) {e.id[k]=order[k]; e.p[k]=float(q[order[k]]-base);}
                } else {
                    const auto& e=exact.at(place++);
                    for(size_t k=0;k<kept;k++) moved+=std::exp(double(e.p[k]))*(double(e.p[k])-(q[e.id[k]]-base));
                    other+=double(q[e.id[0]])<top;
                }
            }
            const double m=double(n-half);
            printf("favour %s, text %zu, %zu places: %.0f tokens, loss %.4f, moved %.4f, other best token %.1f%%, %.1f tokens/s, %.1f halts, %.1f read %.1f landed a token, %.1f + %.1f ms, free %.0f MB\n",
                   value,i,arena.room(w.sizes.first_expert_layer),m,loss/m,moved/m,100*double(other)/m,m/working,double(experts.halts-halts)/m,double(arena.misses-misses)/m,
                   double(arena.landed-landed)/m,1000*(arena.seconds-read)/m,1000*(arena.waited-waited)/m,low);
            sums[0]+=loss; sums[1]+=moved; sums[2]+=double(other); sums[3]+=working; sums[4]+=m;
        }
    }
}
// Every router's scores (after the sigmoid) and keys, a layer after the other, for all texts read together.
static void routers(const Weights& w,char* budget,const char* out) {
    Device gpu;
    Arena arena(gpu,w,memory(budget),8);
    Experts experts(gpu,w,arena);
    Layers L(gpu,w,experts,32768);
    FILE* f=fopen(out,"wb");
    for(auto& ids:texts()) {
        const uint32_t n=uint32_t(ids.size());
        fwrite(&n,4,1,f);
        L.cut(0);
        size_t part=0;
        L.poll=[&](size_t l) {
            const auto s=LayersProbe::scores(L).first(part*160),b=LayersProbe::biases(L).subspan(l*160,160);
            std::vector<float> v;
            for(size_t i=0;i<s.size();i++) {const float x=1/(1+std::exp(-s[i])); v.push_back(x); v.push_back(x+b[i%160]);}
            fwrite(v.data(),4,v.size(),f);
        };
        for(size_t at=0;at<n;at+=part) {
            part=std::min<size_t>(512,n-at);
            L.read(std::span(ids).subspan(at,part),false);
        }
    }
    fclose(f);
}
// Where a token's time goes while writing: the GPU with what is beside it, and the exact scores.
static void split(const Weights& w,std::span<char*> budgets) {
    Device gpu;
    Arena arena(gpu,w,memory(budgets[0]),8);
    Experts experts(gpu,w,arena);
    Layers L(gpu,w,experts,32768);
    prefer_fast_cores();
    experts.favour(0.4f);
    const auto ids=texts()[0];
    for(auto budget:budgets) {
        arena.resize(memory(budget));
        arena.fill();
        L.cut(0);
        L.read(std::span(ids).first(400));
        std::vector<double> a,b;
        for(size_t t=400;t<600;t++) {
            const double t0=seconds();
            L.read(std::span(ids).subspan(t,1));
            const double t1=seconds();
            L.scores();
            a.push_back(1000*(t1-t0)); b.push_back(1000*(seconds()-t1));
        }
        const auto at=[](std::vector<double> v,double q) {std::ranges::sort(v); return v[size_t(q*double(v.size()-1))];};
        printf("%zu MB: step median %.1f, 90%% %.1f ms; exact scores median %.2f, 90%% %.2f ms; free %.0f MB\n",arena.bytes()/1000000,at(a,.5),at(a,.9),at(b,.5),at(b,.9),available());
    }
}
// A long answer under the heat limit: N tokens one by one, a pause at 53 C.
static double skin() {
    static const std::string path=[] {
        for(int i=0;i<250;i++) {
            const auto base="/sys/class/thermal/thermal_zone"+std::to_string(i)+"/";
            std::ifstream f(base+"type");
            std::string name;
            if(f>>name && name=="skin-msm-therm") return base+"temp";
        }
        throw std::runtime_error("no skin sensor");
    }();
    std::ifstream f(path);
    double t=0;
    f>>t;
    return t/1000;
}
static void heat(const Weights& w,char* budget,size_t n,float favour,double resume) {
    Device gpu;
    Arena arena(gpu,w,memory(budget),8);
    Experts experts(gpu,w,arena);
    Layers L(gpu,w,experts,32768);
    prefer_fast_cores();
    experts.favour(favour);
    arena.fill();
    const auto ids=texts()[0];
    L.read(std::span(ids).first(300));
    const double begin=seconds(),c0=double(clock())/CLOCKS_PER_SEC,t0=skin();
    double paused=0,hot=0;
    size_t pauses=0;
    for(size_t i=0;i<n;i++) {
        const double now=skin();
        hot=std::max(hot,now);
        if(now>=53) {
            ++pauses;
            const double p=seconds();
            while(skin()>resume) usleep(250000);
            paused+=seconds()-p;
        }
        if(300+i%1700==300) L.cut(300);
        L.read(std::span(ids).subspan(300+i%1700,1));
        L.scores();
        if(i%16==15) arena.balance();
        if((i+1)%300==0) printf("%zu tokens, %.0f s, %zu pauses, %.1f C\n",i+1,seconds()-begin,pauses,now);
    }
    const double all=seconds()-begin;
    printf("favour %.1f, goes on at %.1f: %zu tokens in %.1f s = %.1f tokens/s; without the %zu pauses (%.0f s) %.1f; started at %.1f C, hottest %.1f; CPU %.1f ms a token\n",double(favour),resume,n,all,double(n)/all,pauses,paused,double(n)/(all-paused),t0,hot,1000*(double(clock())/CLOCKS_PER_SEC-c0)/double(n));
}
// How fast prompts are read, and whether the last states are the same with less memory for experts.
static void read(const Weights& w,std::span<char*> budgets) {
    Device gpu;
    Arena arena(gpu,w,memory(budgets[0]),8);
    Experts experts(gpu,w,arena);
    Layers L(gpu,w,experts,32768);
    prefer_fast_cores();
    const auto all=texts();
    std::vector<Vec> first;
    for(auto budget:budgets) {
        arena.resize(memory(budget));
        arena.fill();
        for(size_t i=0;i<all.size();i++) {
            L.cut(0);
            const auto misses=arena.misses,landed=arena.landed;
            const double t0=seconds(),read=arena.seconds;
            L.read(all[i]);
            const double took=seconds()-t0;
            const auto q=L.scores();
            if(first.size()==i) first.emplace_back(q.begin(),q.end());
            const double n=double(all[i].size());
            printf("%zu MB, %.0f tokens: %.1f tokens/s, %.2f experts a token, %.2f of them read ahead, waited %.2f s; %s\n",arena.bytes()/1000000,n,n/took,double(arena.misses-misses)/n,
                   double(arena.landed-landed)/n,arena.seconds-read,std::ranges::equal(first[i],q)?"the same bits":"OTHER SCORES");
        }
    }
}
// What a step of 1 to 8 tokens takes on real text, the second half of each, with experts to read.
static void few(const Weights& w,char* budget,float favour) {
    Device gpu;
    Arena arena(gpu,w,memory(budget),8);
    Experts experts(gpu,w,arena);
    Layers L(gpu,w,experts,32768);
    prefer_fast_cores();
    experts.favour(favour);
    arena.fill();
    const auto all=texts();
    for(int round=0;round<2;round++) for(size_t n:{1,2,3,4,5,6,8}) {
        double took=0;
        size_t steps=0;
        const auto halts=experts.halts;
        for(auto& ids:all) {
            const size_t half=ids.size()/2;
            L.cut(0);
            L.read(std::span(ids).first(half));
            for(size_t at=half;at+n<=std::min(ids.size(),half+96);at+=n,steps++) {
                const auto part=std::span(ids).subspan(at,n);
                const double t0=seconds();
                if(n==1) L.read(part); else L.read_few(part);
                for(size_t i=0;i<n;i++) L.scores(i);
                took+=seconds()-t0;
            }
        }
        printf("%zu together: %.1f ms a step, %.1f halts\n",n,1000*took/double(steps),double(experts.halts-halts)/double(steps));
    }
}
// The output head against the whole matrix, for every N-th token of all texts.
static void head(const Weights& w,char* budget,size_t every) {
    Device gpu;
    Arena arena(gpu,w,memory(budget),8);
    Experts experts(gpu,w,arena);
    Layers L(gpu,w,experts,32768);
    prefer_fast_cores();
    for(auto& ids:texts()) {
        L.cut(0);
        size_t n=0,same=0;
        double moved=0,worst=0,fine=0,rough=0,twenty=0;
        std::array<double,2> apart{};
        std::array<size_t,2> near{};
        for(size_t at=0;at<ids.size();) {
            const auto part=std::span(ids).subspan(at,std::min<size_t>(512,ids.size()-at));
            L.read(part,false);
            const auto x=LayersProbe::states(L);
            const Vec states(x.begin(),x.begin()+long(part.size()*2048));
            for(size_t t=0;t<part.size();t+=every,n++) {
                std::copy_n(states.begin()+long(t*2048),2048,x.begin());
                const double t0=seconds();
                LayersProbe::output(L);
                const double t1=seconds();
                const auto q=L.scores();
                const double t2=seconds();
                const Vec got(q.begin(),q.end());
                const auto p=LayersProbe::all_scores(L,w.at("output.weight"));
                const auto top=[](auto v) {return size_t(std::ranges::max_element(v)-v.begin());};
                const auto base=[&](auto v) {double a=0,m=v[top(v)]; for(float i:v) a+=std::exp(double(i)-m); return m+std::log(a);};
                const double a=base(p),b=base(std::span(got));
                double kl=0;
                size_t in=0;
                Vec order(p.begin(),p.end()),other=got;
                std::nth_element(order.begin(),order.begin()+19,order.end(),std::greater{});
                std::nth_element(other.begin(),other.begin()+19,other.end(),std::greater{});
                for(size_t i=0;i<p.size();i++) {kl+=std::exp(p[i]-a)*((p[i]-a)-(got[i]-b)); in+=p[i]>=order[19] && got[i]>=other[19];}
                // (the words with an exact score, whichever half of the matrix they are in)
                for(auto i:LayersProbe::listed(L)) {
                    const size_t half=i>=p.size()/2;
                    apart[half]=std::max(apart[half],std::abs(double(got[i])-double(p[i])));
                    ++near[half];
                }
                moved+=kl; worst=std::max(worst,kl); same+=top(p)==top(std::span(got)); twenty+=double(in)/20;
                rough+=t1-t0; fine+=t2-t1;
            }
            at+=part.size();
        }
        printf("%zu states: best word the same %.2f%%, best 20 %.2f%%, moved %.5f, at most %.4f; %.2f ms GPU, %.2f ms CPU\n",n,100*double(same)/double(n),100*twenty/double(n),moved/double(n),worst,1000*rough/double(n),1000*fine/double(n));
        printf("  words with exact scores, first and second half: %zu and %zu, at most %.5f and %.5f off\n",near[0],near[1],apart[0],apart[1]);
        require(apart[0]<0.02 && apart[1]<0.02,"exact scores are off");
    }
}
// The states behind the last layer, for all texts read together.
static void last_states(const Weights& w,char* budget,const char* out) {
    Device gpu;
    Arena arena(gpu,w,memory(budget),8);
    Experts experts(gpu,w,arena);
    Layers L(gpu,w,experts,32768);
    FILE* f=fopen(out,"wb");
    for(auto& ids:texts()) {
        L.cut(0);
        for(size_t at=0;at<ids.size();) {
            const auto part=std::span(ids).subspan(at,std::min<size_t>(512,ids.size()-at));
            L.read(part,false);
            const auto x=LayersProbe::states(L).first(part.size()*2048);
            fwrite(x.data(),4,x.size(),f);
            at+=part.size();
        }
    }
    fclose(f);
}
// Goes on with every text, greedily, for up to N tokens; prints all tokens; writes the states behind layers 1, 7, 13, 19
// and 25 of all tokens, layer after layer, to a file: for each text the number of tokens, of those given, then floats.
static void answers(const Weights& w,char* budget,size_t most,const char* out) {
    Device gpu;
    Arena arena(gpu,w,memory(budget),8);
    Experts experts(gpu,w,arena);
    Layers L(gpu,w,experts,32768);
    FILE* f=fopen(out,"wb");
    for(auto ids:texts()) {
        const uint32_t given=uint32_t(ids.size());
        arena.fill();
        L.cut(0);
        L.read(ids);
        for(size_t i=0;i<most;i++) {
            const auto q=L.scores();
            ids.push_back(uint32_t(std::ranges::max_element(q)-q.begin()));
            if(ids.back()==130073 || ids.back()==1) break;
            L.read(std::span(ids).last(1));
        }
        for(auto i:ids) printf("%u ",i);
        printf("\n");
        const uint32_t n=uint32_t(ids.size());
        fwrite(&n,4,1,f); fwrite(&given,4,1,f);
        std::array<Vec,5> kept;
        L.cut(0);
        size_t part=0;
        L.after=[&](size_t l) {
            if(l%6!=1) return;
            const auto x=LayersProbe::states(L).first(part*2048);
            auto& k=kept.at(l/6);
            k.insert(k.end(),x.begin(),x.end());
        };
        for(size_t at=0;at<n;at+=part) {
            part=std::min<size_t>(512,n-at);
            if(part==1) ids.push_back(0),part=2;        // (the way for one token has no such stops)
            L.read(std::span(ids).subspan(at,part),false);
        }
        L.after={};
        for(auto& k:kept) fwrite(k.data(),4,size_t(n)*2048,f);
    }
    fclose(f);
}
int main(int argc,char** argv) try {
    setvbuf(stdout,nullptr,_IOLBF,0);
    require(argc>=3,"usage: gpu_mcpm FILE check|time|steps|layers|whole|loss MIB...");
    const Model m(std::vector<const char*>{argv[1]});
    const Weights w(m);
    const View what=argv[2];
    if(what=="check") check(w);
    else if(what=="time") time(w);
    else if(what=="layers") layers(w);
    else if(what=="steps") steps(w);
    else if(what=="whole") whole(w);
    else if(what=="loss" && argc>3) loss(w,{argv+3,size_t(argc-3)});
    else if(what=="routers" && argc==5) routers(w,argv[3],argv[4]);
    else if(what=="answers" && argc==6) answers(w,argv[3],std::strtoul(argv[4],nullptr,10),argv[5]);
    else if(what=="head" && argc==5) head(w,argv[3],std::strtoul(argv[4],nullptr,10));
    else if(what=="few" && argc==5) few(w,argv[3],std::strtof(argv[4],nullptr));
    else if(what=="read" && argc>3) read(w,{argv+3,size_t(argc-3)});
    else if(what=="heat" && argc==7) heat(w,argv[3],std::strtoul(argv[4],nullptr,10),std::strtof(argv[5],nullptr),std::atof(argv[6]));
    else if(what=="split" && argc>3) split(w,{argv+3,size_t(argc-3)});
    else if(what=="states" && argc==5) last_states(w,argv[3],argv[4]);
    else if(what=="favour" && argc>4) favour(w,argv[3],{argv+4,size_t(argc-4)});
    else throw std::runtime_error("unknown test");
} catch(const std::exception& e) {
    fprintf(stderr,"gpu_mcpm: %s\n",e.what());
    return 1;
}
