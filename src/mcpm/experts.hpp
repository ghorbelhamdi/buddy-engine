// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "arena.hpp"
#include "reference.hpp"

namespace buddy::mcpm {
namespace spv {
#include "spv_m_norm.inc"
#include "spv_m_score.inc"
#include "spv_m_score_many.inc"
#include "spv_m_router.inc"
#include "spv_m_gate_up.inc"
#include "spv_m_down.inc"
#include "spv_m_gate_up_group.inc"
#include "spv_m_down_group.inc"
#include "spv_m_sum_group.inc"
#include "spv_m_jobs.inc"
#include "spv_m_gate_up_few.inc"
#include "spv_m_down_few.inc"
}
// The routed experts of every layer on the GPU, the choice of the experts included.
//
// One token: a layer is two recorded command buffers, `choose` (input, router) and `apply` (the 16 experts). Those of
// many layers go out in one submission. The router looks up where its experts are. If one is not in memory, it halts
// the submission: every size after it is zero. The CPU reads what is missing while the GPU goes on with the experts that
// are there, writes the places the router could not find, and submits the rest.
// Many tokens: the CPU sorts the routes by expert after the router, so that an expert is read once for all its tokens.
// With less room than experts it goes through them in parts.
inline std::array<double,4> profile{};
inline double tick_now() {return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
class Experts {
public:
    static constexpr size_t together=512,few=8;   // most tokens at once; in one submission
private:
    friend struct ExpertsProbe;              // (tests/gpu_mcpm.cpp)
    friend class Layers;
    friend struct LayersProbe;
    static constexpr uint32_t width=2048,used=16,hidden=512,record=3*used,late_mark=1u<<31;   // record: places, weights, experts of a token
    // Every dispatch size of a step of one token, the whole model's (layers.hpp): a halt clears them all.
    enum Step : uint32_t {once,scores_step,gate_up_step,down_step,rows256,rows512,rows2048,rows4096,rows8192,heads,split_step,vocabulary,steps,most_sizes=48};
    using Counts=std::array<uint32_t,3>;
    struct NormPush {float epsilon; uint32_t plain;};
    struct RoutePush {uint32_t layer,experts; float scale; uint32_t sizes;};
    struct Layer {
        Device::Buffer norm,router,routes;
        VkDescriptorSet to_norm{},to_plain{},to_score{},to_route{},to_gate_up{},to_down{},to_down_alone{};
        VkDescriptorSet to_score_many{},to_route_many{},to_gate_up_group{},to_down_group{},to_sort{},to_sum_few{};
        VkCommandBuffer choose{},apply{},choose_plain{},apply_alone{},early{},late{},late_alone{};
    };
    Device& gpu;
    const Sizes& size;
    const size_t first;
    std::array<Counts,steps> counts;
    Device::Kernel norm,score,score_many,route,gate_up,down,gate_up_group,down_group,sum,sort,gate_up_few,down_few;
    Device::Buffer counts_now,halt,biases,given,h,x,xs,xl,scores,q,qs,parts,jobs,routes;
    std::vector<Layer> layers;
    VkDescriptorSet to_sum{},to_sum_state{};
    VkCommandBuffer scratch{};
    std::vector<VkCommandBuffer> before;     // what has to run ahead of scratch

    void dispatch(VkCommandBuffer c,Step s,bool fixed) {
        if(fixed) gpu.dispatch(c,counts[s][0],counts[s][1]);
        else gpu.dispatch(c,counts_now,s);
    }
    // fixed: the sizes are in the commands, and nothing can stop them (to measure what the other way costs)
    void choose(VkCommandBuffer c,size_t l,bool plain,bool fixed=false) {
        auto& at=layers[l-first];
        gpu.use(c,norm,plain?at.to_plain:at.to_norm);
        gpu.push(c,norm,NormPush{size.epsilon,plain});
        dispatch(c,once,fixed);
        gpu.barrier(c);
        gpu.use(c,score,at.to_score);
        gpu.push(c,score,Counts{uint32_t(size.experts),width,1});
        dispatch(c,scores_step,fixed);
        gpu.barrier(c);
        gpu.use(c,route,at.to_route);
        gpu.push(c,route,RoutePush{uint32_t(l),uint32_t(size.experts),size.scale,fixed?0u:uint32_t(steps)});
        dispatch(c,once,fixed);
        if(fixed) gpu.barrier(c);
        else gpu.barrier_sizes(c);
    }
    // late: only the experts that were missing, and the sum of all
    void apply(VkCommandBuffer c,size_t l,bool add,bool fixed=false,bool late=false) {
        auto& at=layers[l-first];
        gpu.use(c,gate_up,at.to_gate_up);
        gpu.push(c,gate_up,uint32_t(late));
        dispatch(c,gate_up_step,fixed);
        gpu.barrier(c);
        gpu.use(c,down,add?at.to_down:at.to_down_alone);
        gpu.push(c,down,uint32_t(add));
        dispatch(c,down_step,fixed);
    }
    void restore() {restore(counts);}
    void restore(std::span<const Counts> all) {
        std::ranges::copy(std::as_bytes(all),std::as_writable_bytes(counts_now.as<uint32_t>()).begin());
        halt.as<uint32_t>()[0]=0;
    }
    std::span<const uint32_t> chosen(size_t l,size_t token=0) const {return layers[l-first].routes.as<uint32_t>().subspan(token*record+2*used,used);}
    // One token's experts of a layer were these, and these it wanted.
    void note(size_t l,size_t token) {
        std::array<uint32_t,256> counts{};
        for(auto e:chosen(l,token)) counts.at(e)=1;
        if(!token && favour()>0) for(auto e:halt.as<uint32_t>().subspan(3+l*used,used)) if(e<size.experts) counts[e]=1;
        arena.note(l,std::span(counts).first(size.experts),1);
    }
    // The missing experts the routers wanted most, by rank: read while the next token is computed.
    void wish() {
        static const bool off=std::getenv("NOWISH");
        if(!(favour()>0) || off) return;
        const auto wanted=halt.as<uint32_t>().subspan(3);
        list.clear();
        for(size_t k=0;k<used;k++) for(size_t l=first;l<size.layers;l++)
            if(const auto e=wanted[l*used+k];e<size.experts && !arena.holds(l,e)) list.emplace_back(l,e);
    }
    std::vector<std::pair<size_t,uint32_t>> list;
    // One token, one submission: `all`, recorded commands with the routers of the layers from..to-1. If the one of layer l
    // halts, what is behind it does nothing. Then `early(l)` runs, all that needs no missing expert, while the CPU reads
    // those, and then `rest(l)`, everything else.
    template<class Early,class Rest> void run(std::span<const VkCommandBuffer> all,size_t from,size_t to,Early&& early,Rest&& rest) {
        restore();
        std::vector<VkCommandBuffer> now;
        const double t0=tick_now();
        arena.land(now);
        now.insert(now.end(),all.begin(),all.end());
        const double t1=tick_now();
        gpu.submit(now);
        arena.wish(list);
        const double t2=tick_now();
        gpu.wait();
        const double t3=tick_now();
        profile[0]+=t1-t0; profile[1]+=t2-t1; profile[2]+=t3-t2;
        while(const auto stopped=halt.as<uint32_t>()[0]) {
            const size_t l=stopped-1;
            require(l>=from && l<to,"gpu: halted at a layer that was not asked for");
            ++halts;
            restore();
            const VkCommandBuffer first_part=early(l);
            gpu.submit({&first_part,1});
            const auto moved=arena.need(l,chosen(l),true);
            gpu.wait();
            auto r=layers[l-first].routes.as<uint32_t>();
            for(size_t k=0;k<used;k++) if(r[k]==Arena::absent) r[k]=arena.place(l,r[2*used+k])|late_mark;
            std::vector<VkCommandBuffer> next{moved};
            rest(l,next);
            gpu.submit(next);
            gpu.wait();
        }
        const double t4=tick_now();
        for(size_t l=from;l<to;l++) {arena.touch(l,chosen(l)); note(l,0);}
        wish();
        profile[3]+=tick_now()-t4;
    }
    // The same for a few tokens. rest(l): everything from the experts of layer l on.
    template<class Rest> void run_few(VkCommandBuffer whole,std::span<const Counts> sizes,uint32_t tokens,Rest&& rest) {
        restore(sizes);
        std::vector<VkCommandBuffer> now;
        arena.land(now);
        now.push_back(whole);
        gpu.submit(now);
        arena.wish(list);
        gpu.wait();
        while(const auto stopped=halt.as<uint32_t>()[0]) {
            const size_t l=stopped-1;
            ++halts;
            restore(sizes);
            const auto r=layers[l-first].routes.as<uint32_t>();
            std::vector<uint32_t> ids;
            for(uint32_t t=0;t<tokens;t++) for(auto e:chosen(l,t)) ids.push_back(e);
            std::ranges::sort(ids);
            ids.erase(std::unique(ids.begin(),ids.end()),ids.end());
            std::vector<VkCommandBuffer> next;
            if(const auto moved=arena.need(l,ids)) next.push_back(moved);
            for(uint32_t t=0;t<tokens;t++) for(size_t k=0;k<used;k++) r[t*record+k]=arena.place(l,r[t*record+2*used+k]);
            rest(l,next);
            gpu.submit(next);
            gpu.wait();
        }
        for(size_t l=first;l<size.layers;l++) for(uint32_t t=0;t<tokens;t++) {arena.touch(l,chosen(l,t)); note(l,t);}
        wish();
    }
    void step(size_t from,size_t to,bool add) {
        std::vector<VkCommandBuffer> all;
        for(size_t l=from;l<to;l++) {
            auto& at=layers[l-first];
            all.push_back(add?at.choose:at.choose_plain);
            all.push_back(add?at.apply:at.apply_alone);
        }
        run(all,from,to,[&](size_t l) {return layers[l-first].early;},[&](size_t l,auto& next) {
            next.push_back(add?layers[l-first].late:layers[l-first].late_alone);
            next.insert(next.end(),all.begin()+long(2*(l-from)+2),all.end());
        });
    }
    // The router's part for many tokens, behind their norm.
    void choose_many(VkCommandBuffer c,size_t l,uint32_t tokens) {
        auto& at=layers[l-first];
        gpu.use(c,score_many,at.to_score_many);
        gpu.push(c,score_many,Counts{uint32_t(size.experts),width,tokens});
        gpu.dispatch(c,uint32_t(size.experts+31)/32,(tokens+3)/4);
        gpu.barrier(c);
        gpu.use(c,route,at.to_route_many);
        gpu.push(c,route,RoutePush{uint32_t(l),uint32_t(size.experts),size.scale,0});
        gpu.dispatch(c,tokens);
    }
    // After that has run: the experts of these tokens, recorded behind what `scratch` holds then, submitted in parts if
    // there is not room for all of them; the last part is left open, with the sums in y or added to the states.
    void apply_many(size_t l,uint32_t tokens,bool add) {
        auto& at=layers[l-first];
        const auto r=routes.as<uint32_t>();
        std::vector<uint32_t> count(size.experts),begin(size.experts),list(tokens*used);
        for(size_t t=0;t<tokens;t++) for(size_t k=0;k<used;k++) ++count.at(r[t*record+2*used+k]);
        arena.note(l,count,tokens);
        std::exclusive_scan(count.begin(),count.end(),begin.begin(),0u);
        auto end=begin;
        for(uint32_t t=0;t<tokens;t++) for(uint32_t k=0;k<used;k++) list[end[r[t*record+2*used+k]]++]=t*used+k;
        // those in memory first: nothing is read that is there
        std::vector<uint32_t> order;
        for(uint32_t e=0;e<size.experts;e++) if(count[e]) order.push_back(e);
        std::ranges::sort(order,{},[&](uint32_t e) {return std::pair(!arena.holds(l,e),count[e]);});   // (and of these the most used last)
        for(size_t from=0;from<order.size();) {
            const auto part=std::span(order).subspan(from,std::min(arena.room(l),order.size()-from));
            if(const auto moved=arena.need(l,part)) before.push_back(moved);
            from+=part.size();
            // a job: an expert's place and up to three of its routes
            auto job=jobs.as<std::array<uint32_t,4>>();
            uint32_t n=0;
            for(auto e:part) for(uint32_t i=0;i<count[e];i+=3) {
                auto& j=job[n++]={arena.place(l,e),UINT32_MAX,UINT32_MAX,UINT32_MAX};
                for(uint32_t k=0;k<3 && i+k<count[e];k++) j[1+k]=list[begin[e]+i+k];
            }
            gpu.restart(scratch);
            for(bool second:{false,true}) {
                gpu.use(scratch,second?down_group:gate_up_group,second?at.to_down_group:at.to_gate_up_group);
                gpu.dispatch(scratch,second?width/256:hidden/256,n);
                gpu.barrier(scratch);
            }
            if(from<order.size()) finish();
        }
        gpu.use(scratch,sum,add?to_sum_state:to_sum);
        gpu.push(scratch,sum,uint32_t(add));
        gpu.dispatch(scratch,width/256,tokens);
        gpu.barrier(scratch);
    }
    // Inputs in `given` as they are, sums to y.
    void group(size_t l,size_t tokens) {
        before.clear();
        gpu.restart(scratch);
        gpu.use(scratch,norm,layers[l-first].to_plain);
        gpu.push(scratch,norm,NormPush{size.epsilon,1});
        gpu.dispatch(scratch,uint32_t(tokens));
        gpu.barrier(scratch);
        choose_many(scratch,l,uint32_t(tokens));
        finish();
        apply_many(l,uint32_t(tokens),false);
        finish();
    }
    void finish() {
        gpu.finish(scratch);
        before.push_back(scratch);
        gpu.submit(before);
        before.clear();
        gpu.wait();
    }
public:
    Arena& arena;
    Device::Buffer state,y;                  // [token][2048]: a token's state through the layers; sums alone
    uint64_t halts=0;
    // How far an expert may be behind a missing one and still be taken in its place, in tokens read one by one or a few
    // together: 0 to 1, 0: never, the model's own choice.
    void favour(float f,float weighty=2) {halt.as<float>()[1]=f; halt.as<float>()[2]=weighty;}
    float favour() const {return halt.as<float>()[1];}

    Experts(Device& g,const Weights& w,Arena& a):gpu(g),size(w.sizes),first(size.first_expert_layer),
        counts{{{1,1,1},{uint32_t(size.experts+3)/4,1,1},{hidden/128,used,1},{width/128,1,1},{2,1,1},{4,1,1},{16,1,1},{32,1,1},{64,1,1},
                {uint32_t(size.heads),1,1},{2,1,1},{uint32_t(size.vocabulary)/128,1,1}}},arena(a) {
        norm=gpu.kernel(spv::spv_m_norm,6,8);
        score=gpu.kernel(spv::spv_m_score,3,12);
        score_many=gpu.kernel(spv::spv_m_score_many,3,12);
        route=gpu.kernel(spv::spv_m_router,6,16);
        gate_up=gpu.kernel(spv::spv_m_gate_up,7,4);
        down=gpu.kernel(spv::spv_m_down,5,4);
        gate_up_group=gpu.kernel(spv::spv_m_gate_up_group,7,0);
        down_group=gpu.kernel(spv::spv_m_down_group,5,0);
        sum=gpu.kernel(spv::spv_m_sum_group,3,4);
        sort=gpu.kernel(spv::spv_m_jobs,2,4);
        gate_up_few=gpu.kernel(spv::spv_m_gate_up_few,7,0);
        down_few=gpu.kernel(spv::spv_m_down_few,5,0);

        constexpr size_t T=together,R=T*used;
        counts_now=gpu.buffer(most_sizes*sizeof(Counts),true);
        halt=gpu.buffer((3+size.layers*used)*4);
        std::ranges::fill(halt.as<uint32_t>().subspan(3),UINT32_MAX);
        favour(0);
        biases=gpu.buffer(size.layers*size.experts*4);
        given=gpu.buffer(T*width*4);
        state=gpu.buffer(T*width*4);
        y=gpu.buffer(T*width*4);
        h=gpu.buffer(T*width*4);
        x=gpu.buffer(T*width);
        xs=gpu.buffer(T*width/32*4);
        xl=gpu.buffer(T*width/32*4);
        scores=gpu.buffer(T*size.experts*4);
        routes=gpu.buffer(T*record*4);
        q=gpu.buffer(R*hidden);
        qs=gpu.buffer(R*hidden/32*4);
        parts=gpu.buffer(R*width*4);
        jobs=gpu.buffer((R/3+size.experts)*16);
        to_sum=gpu.set(sum,{&routes,&parts,&y});
        to_sum_state=gpu.set(sum,{&routes,&parts,&state});
        scratch=gpu.record();
        gpu.finish(scratch);

        const auto floats=[&](const Tensor& t) {
            auto b=gpu.buffer(t.data.size());
            std::ranges::copy(t.data,b.data);
            return b;
        };
        for(size_t l=first;l<size.layers;l++) {
            const auto bias=centred(row(w.at(l,"exp_probs_b.bias")));
            std::ranges::copy(bias,biases.as<float>().begin()+long(l*size.experts));
            auto& at=layers.emplace_back();
            at.norm=floats(w.at(l,"ffn_norm.weight"));
            at.router=floats(w.at(l,"ffn_gate_inp.weight"));
            at.routes=gpu.buffer(few*record*4);
            const auto &gates=arena.stack(l,Part::gate),&ups=arena.stack(l,Part::up),&downs=arena.stack(l,Part::down);
            at.to_norm=gpu.set(norm,{&state,&at.norm,&h,&x,&xs,&xl});
            at.to_plain=gpu.set(norm,{&given,&at.norm,&h,&x,&xs,&xl});
            at.to_score=gpu.set(score,{&at.router,&h,&scores});
            at.to_score_many=gpu.set(score_many,{&at.router,&h,&scores});
            at.to_route=gpu.set(route,{&scores,&biases,&arena.places,&at.routes,&halt,&counts_now});
            at.to_route_many=gpu.set(route,{&scores,&biases,&arena.places,&routes,&halt,&counts_now});
            at.to_gate_up=gpu.set(gate_up,{&at.routes,&x,&xs,&gates,&ups,&q,&qs});
            at.to_down=gpu.set(down,{&at.routes,&q,&qs,&downs,&state});
            at.to_down_alone=gpu.set(down,{&at.routes,&q,&qs,&downs,&y});
            at.to_gate_up_group=gpu.set(gate_up_group,{&jobs,&x,&xs,&gates,&ups,&q,&qs});
            at.to_sort=gpu.set(sort,{&at.routes,&jobs});
            at.to_sum_few=gpu.set(sum,{&at.routes,&parts,&state});
            at.to_down_group=gpu.set(down_group,{&jobs,&q,&qs,&downs,&parts});
            const auto recorded=[&](auto&& steps) {
                const auto c=gpu.record();
                steps(c);
                gpu.finish(c);
                return c;
            };
            at.choose=recorded([&](auto c) {choose(c,l,false);});
            at.choose_plain=recorded([&](auto c) {choose(c,l,true);});
            at.apply=recorded([&](auto c) {apply(c,l,true);});
            at.apply_alone=recorded([&](auto c) {apply(c,l,false);});
            at.early=recorded([&](auto c) {
                gpu.use(c,gate_up,at.to_gate_up);
                gpu.push(c,gate_up,uint32_t(0));
                dispatch(c,gate_up_step,false);
            });
            at.late=recorded([&](auto c) {apply(c,l,true,false,true);});
            at.late_alone=recorded([&](auto c) {apply(c,l,false,false,true);});
        }
    }
    Experts(const Experts&)=delete;

    // Of every token, the weighted sum of its experts of this layer. The inputs are normed already.
    Batch operator()(size_t layer,const Batch& inputs) {
        require(layer>=first && layer<size.layers && !inputs.empty(),"no such experts");
        Batch out;
        for(size_t at=0;at<inputs.size();at+=together) {
            const size_t n=std::min(together,inputs.size()-at);
            for(size_t t=0;t<n;t++) std::ranges::copy(inputs[at+t],given.as<float>().begin()+long(t*width));
            if(n==1) step(layer,layer+1,false);
            else group(layer,n);
            const auto sums=y.as<float>();
            for(size_t t=0;t<n;t++) out.emplace_back(sums.begin()+long(t*width),sums.begin()+long((t+1)*width));
        }
        return out;
    }
    // One token's state, in `state`, through the experts of these layers and nothing else: x += experts(norm(x)).
    void through(size_t from,size_t to) {
        require(from>=first && from<to && to<=size.layers,"no such experts");
        step(from,to,true);
    }
};
}
