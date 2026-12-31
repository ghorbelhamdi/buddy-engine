// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "dense.hpp"
#include "experts.hpp"

namespace buddy::mcpm {
namespace spv {
#include "spv_m_prep.inc"
#include "spv_m_split.inc"
#include "spv_m_merge.inc"
#include "spv_m_silu.inc"
#include "spv_m_dense4.inc"
#include "spv_m_dense6.inc"
#include "spv_m_dense4_few.inc"
#include "spv_m_dense6_few.inc"
#include "spv_m_dense4_many.inc"
#include "spv_m_dense6_many.inc"
}
// The whole model on the GPU. The CPU looks up the tokens' embeddings, reads experts that are missing and draws the next
// token from the scores.
//
// One token is one submission of commands recorded at the start: for each layer its attention, then its router (with the
// shared expert), then its experts, and the output at the end.
// Many tokens, up to 512 together, stop after each layer's router, where the CPU sorts the routes by expert.
//
// Keys and values are ranges of addresses for the longest text; memory comes behind them as the text grows, so nothing is
// copied or recorded again.
class Layers {
public:
    static constexpr size_t together=Experts::together,grown=1024;   // tokens read at once; tokens a piece of the keys' memory holds
private:
    friend struct LayersProbe;               // (tests/gpu_mcpm.cpp)
    using Step=Experts::Step;
    using Counts=Experts::Counts;
    static constexpr uint32_t width=2048,inner=4096,keys=256,key_bytes=keys*2;
    struct DensePush {uint32_t rows,blocks,add,first,stride,tokens;};
    struct SplitPush {uint32_t first,blocks;};
    struct SiluPush {uint32_t hidden,up;};
    struct Dense {Matrix matrix; VkDescriptorSet to{}; Step size{};};
    struct Layer {
        Device::Buffer norm,k,v;
        Dense query,gate,key,value,out,ffn_gate,ffn_up,ffn_down;
        VkDescriptorSet to_norm{},to_ffn_norm{},to_prep{},to_split{};
        // for one token whose router halted here: the experts that are there; the others, and on to
        // the next layer's router; and all that for a layer that does not halt
        VkCommandBuffer early{},late{},onward{};
    };
    Device& gpu;
    const Weights& weights;
    const Sizes& size;
    Experts& experts;
    Device::Kernel dense[2][3],prep,split,merge,silu;     // [six bits][one token; one and few rows; many]
    Device::Buffer at,turn,queries,gates,new_keys,new_values,halves,o,os,ol,s,ss,sl,output_norm;
    std::vector<Layer> layers;
    Dense output;
    VkDescriptorSet to_merge{},to_silu{},to_output_norm{};
    VkCommandBuffer whole{},whole_scored{},finish{};   // one token: all layers; those and the output; the output
    std::vector<Device::Piece> pieces;
    std::vector<double> frequencies;

    // tokens 0: one, as recorded commands take it
    void times(VkCommandBuffer c,const Dense& d,uint32_t tokens,bool add=false,uint32_t first=0,uint32_t stride=0) {
        const auto& kernel=dense[d.matrix.six][tokens?2:d.matrix.rows==512 || (d.matrix.six && d.matrix.rows==256)];
        gpu.use(c,kernel,d.to);
        gpu.push(c,kernel,DensePush{d.matrix.rows,d.matrix.blocks,add,first,stride,std::max(1u,tokens)});
        const uint32_t columns=d.matrix.six?4:8;             // (NC of the kernels for many; their NR is 2)
        if(tokens) gpu.dispatch(c,d.matrix.rows/256,(tokens+columns-1)/columns);
        else experts.dispatch(c,d.size,false);
    }
    void normed(VkCommandBuffer c,VkDescriptorSet set,uint32_t tokens) {
        gpu.use(c,experts.norm,set);
        gpu.push(c,experts.norm,Experts::NormPush{size.epsilon,0});
        if(tokens) gpu.dispatch(c,tokens);
        else experts.dispatch(c,Step::once,false);
        gpu.barrier(c);
    }
    void attention(VkCommandBuffer c,size_t l,uint32_t tokens) {
        auto& a=layers[l];
        normed(c,a.to_norm,tokens);
        // (In this order: the GPU overlaps dispatches of one kernel, but finishes them before those of another.)
        times(c,a.value,tokens,false,0,keys);
        times(c,a.key,tokens,false,0,keys);
        times(c,a.query,tokens,false,0,inner);
        times(c,a.gate,tokens,false,0,inner);
        gpu.barrier(c);
        gpu.use(c,prep,a.to_prep);
        if(tokens) gpu.dispatch(c,tokens);
        else experts.dispatch(c,Step::once,false);
        gpu.barrier(c);
        // As many tokens at once as the room for the blocks' sums is enough for.
        const auto blocks=uint32_t((length+std::max(1u,tokens)-1)/128+1);
        const auto most=uint32_t(experts.parts.size/(size.heads*blocks*132*4));
        for(uint32_t first=0;first<std::max(1u,tokens);first+=most) {
            const auto n=std::min(tokens-first,most);
            const SplitPush push{first,tokens?blocks:0};
            gpu.use(c,split,a.to_split);
            gpu.push(c,split,push);
            if(tokens) gpu.dispatch(c,2,blocks,n);
            else experts.dispatch(c,Step::split_step,false);
            gpu.barrier(c);
            gpu.use(c,merge,to_merge);
            gpu.push(c,merge,push);
            if(tokens) gpu.dispatch(c,uint32_t(size.heads),n);
            else experts.dispatch(c,Step::heads,false);
            gpu.barrier(c);
            if(!tokens) break;
        }
        times(c,a.out,tokens,true,0,width);
        gpu.barrier(c);
    }
    // The feed-forward block up to where the experts are known; layer 0, which has none, up to its down matrix.
    void choose(VkCommandBuffer c,size_t l,uint32_t tokens) {
        auto& a=layers[l];
        const bool routed=l>=size.first_expert_layer;
        const uint32_t hidden=a.ffn_gate.matrix.rows,up=uint32_t(together)*hidden;
        normed(c,a.to_ffn_norm,tokens);
        times(c,a.ffn_gate,tokens,false,0,hidden);
        times(c,a.ffn_up,tokens,false,up,hidden);
        const auto shared=[&] {
            gpu.use(c,silu,to_silu);
            gpu.push(c,silu,SiluPush{hidden,up});
            if(tokens) gpu.dispatch(c,hidden/128,tokens);
            else experts.dispatch(c,hidden==512?Step::rows512:Step::rows8192,false);
        };
        if(!routed) gpu.barrier(c);
        else {
            auto& e=experts.layers[l-size.first_expert_layer];
            if(tokens) {
                gpu.use(c,experts.score_many,e.to_score_many);
                gpu.push(c,experts.score_many,Counts{uint32_t(size.experts),width,8});
                gpu.dispatch(c,experts.counts[Step::scores_step][0],(tokens+7)/8);
            } else {
                gpu.use(c,experts.score,e.to_score);
                gpu.push(c,experts.score,Counts{uint32_t(size.experts),width,1});
                experts.dispatch(c,Step::scores_step,false);
            }
            gpu.barrier(c);
        }
        shared();
        if(routed) {
            auto& e=experts.layers[l-size.first_expert_layer];
            const auto sizes=uint32_t(tokens?0:Step::steps);
            gpu.before_sizes_change(c);
            gpu.use(c,experts.route,tokens?e.to_route_many:e.to_route);
            gpu.push(c,experts.route,Experts::RoutePush{uint32_t(l),uint32_t(size.experts),size.scale,sizes});
            if(tokens) gpu.dispatch(c,tokens);
            else experts.dispatch(c,Step::once,false);
        }
        gpu.barrier_sizes(c);
        if(!routed || tokens) {
            times(c,a.ffn_down,tokens,true,0,width);
            gpu.barrier(c);
        }
    }
    // The experts of one token; the shared one's down matrix beside the first half of the others.
    void apply(VkCommandBuffer c,size_t l,bool late=false) {
        auto& e=experts.layers[l-size.first_expert_layer];
        if(!late) times(c,layers[l].ffn_down,0,true,0,width);
        gpu.use(c,experts.gate_up,e.to_gate_up);
        gpu.push(c,experts.gate_up,uint32_t(late));
        experts.dispatch(c,Step::gate_up_step,false);
        gpu.barrier(c);
        gpu.use(c,experts.down,e.to_down);
        gpu.push(c,experts.down,uint32_t(1));
        experts.dispatch(c,Step::down_step,false);
    }
    void prepare(size_t tokens) {
        at.as<uint32_t>()[0]=uint32_t(length);
        auto out=turn.as<float>();
        for(size_t t=0,i=0;t<tokens;t++) for(double f:frequencies) {
            const double angle=double(length+t)*f;
            out[i++]=float(std::cos(angle));
            out[i++]=float(std::sin(angle));
        }
        hold(length+tokens);
    }
    // One token, whose state is in place, through all layers, and through the output if that is asked for.
    void one(bool score) {
        prepare(1);
        experts.counts[Step::split_step]={2,uint32_t(length/128+1),1};
        experts.run({score?&whole_scored:&whole,1},size.first_expert_layer,size.layers,[&](size_t l) {return layers[l].early;},
                    [&](size_t l,auto& next) {
            next.push_back(layers[l].late);
            for(++l;l<size.layers;l++) next.push_back(layers[l].onward);
            if(score) next.push_back(finish);
        });
    }
    void many(uint32_t tokens) {
        prepare(tokens);
        const auto c=experts.scratch;
        experts.before.clear();
        gpu.restart(c);
        for(size_t l=0;l<size.layers;l++) {
            attention(c,l,tokens);
            choose(c,l,tokens);
            if(l<size.first_expert_layer) continue;
            experts.finish();
            if(poll) poll(l);
            experts.apply_many(l,tokens,true);
        }
        experts.finish();
    }
public:
    std::function<void(size_t)> poll;        // between the layers of many tokens, with the layer's number; it may throw, and nothing was read
    size_t length=0;                         // tokens whose keys and values are there
    const size_t context;                    // most of them

    Layers(Device& g,const Weights& w,Experts& e,size_t longest):gpu(g),weights(w),size(w.sizes),experts(e),context(longest/grown*grown) {
        require(size.width==width && size.heads==32 && size.key_heads==2 && size.head==128 && size.vocabulary%128==0
                && size.first_expert_layer==1 && size.shared_hidden==512 && size.dense==8192,"the GPU kernels are for MiniCPM5-15B's sizes");
        require(context>=grown,"too small a context");
        require(Experts::together*size.dense*2*4<=experts.parts.size,"too little room for the dense layer");
        dense[0][0]=gpu.kernel(spv::spv_m_dense4,5,24);
        dense[1][0]=gpu.kernel(spv::spv_m_dense6,5,24);
        dense[0][1]=gpu.kernel(spv::spv_m_dense4_few,5,24);
        dense[1][1]=gpu.kernel(spv::spv_m_dense6_few,5,24);
        dense[0][2]=gpu.kernel(spv::spv_m_dense4_many,5,24);
        dense[1][2]=gpu.kernel(spv::spv_m_dense6_many,5,24);
        prep=gpu.kernel(spv::spv_m_prep,8,0);
        split=gpu.kernel(spv::spv_m_split,5,8);
        merge=gpu.kernel(spv::spv_m_merge,6,8);
        silu=gpu.kernel(spv::spv_m_silu,4,8);
        constexpr size_t T=together;
        at=gpu.buffer(4);
        turn=gpu.buffer(T*size.head*4);
        queries=gpu.buffer(T*inner*4);
        gates=gpu.buffer(T*inner*4);
        new_keys=gpu.buffer(T*keys*4);
        new_values=gpu.buffer(T*keys*4);
        halves=gpu.buffer(T*inner*2);
        o=gpu.buffer(T*inner);
        os=gpu.buffer(T*inner/32*4);
        ol=gpu.buffer(T*inner/32*4);
        s=gpu.buffer(T*size.dense);
        ss=gpu.buffer(T*size.dense/32*4);
        sl=gpu.buffer(T*size.dense/32*4);
        scores=gpu.buffer(size.vocabulary*4);
        to_merge=gpu.set(merge,{&experts.parts,&gates,&at,&o,&os,&ol});
        to_silu=gpu.set(silu,{&experts.parts,&s,&ss,&sl});
        const auto floats=[&](const Tensor& t) {
            auto b=gpu.buffer(t.data.size());
            std::ranges::copy(t.data,b.data);
            return b;
        };
        const auto matrix=[&](const Tensor& t,Step step,std::array<const Device::Buffer*,3> x,const Device::Buffer& y) {
            Dense d{Matrix(gpu,t),{},step};
            require(experts.counts[step][0]*128==d.matrix.rows,"a matrix has an unexpected size");
            d.to=gpu.set(dense[d.matrix.six][0],{&d.matrix.data,x[0],x[1],x[2],&y});
            weight_bytes+=d.matrix.data.size;
            return d;
        };
        using Inputs=std::array<const Device::Buffer*,3>;
        const Inputs x{&experts.x,&experts.xs,&experts.xl},of_attention{&o,&os,&ol},of_silu{&s,&ss,&sl};
        const auto recorded=[&](auto&& steps) {
            const auto c=gpu.record();
            steps(c);
            gpu.finish(c);
            return c;
        };
        for(size_t l=0;l<size.layers;l++) {
            const bool routed=l>=size.first_expert_layer;
            const std::string end=routed?"_shexp.weight":".weight";
            auto& a=layers.emplace_back();
            a.norm=floats(w.at(l,"attn_norm.weight"));
            a.k=gpu.addresses(context*key_bytes,grown*key_bytes);
            a.v=gpu.addresses(context*key_bytes,grown*key_bytes);
            a.query=matrix(w.at(l,"attn_q.weight"),Step::rows4096,x,queries);
            a.gate=matrix(w.at(l,"attn_gate.weight"),Step::rows4096,x,gates);
            a.key=matrix(w.at(l,"attn_k.weight"),Step::rows256,x,new_keys);
            a.value=matrix(w.at(l,"attn_v.weight"),Step::rows256,x,new_values);
            a.out=matrix(w.at(l,"attn_output.weight"),Step::rows2048,of_attention,experts.state);
            a.ffn_gate=matrix(w.at(l,"ffn_gate"+end),routed?Step::rows512:Step::rows8192,x,experts.parts);
            a.ffn_up=matrix(w.at(l,"ffn_up"+end),routed?Step::rows512:Step::rows8192,x,experts.parts);
            a.ffn_down=matrix(w.at(l,"ffn_down"+end),Step::rows2048,of_silu,experts.state);
            a.to_norm=gpu.set(experts.norm,{&experts.state,&a.norm,&experts.h,&experts.x,&experts.xs,&experts.xl});
            if(routed) a.to_ffn_norm=experts.layers[l-size.first_expert_layer].to_norm;
            else {
                const auto n=floats(w.at(l,"ffn_norm.weight"));
                a.to_ffn_norm=gpu.set(experts.norm,{&experts.state,&n,&experts.h,&experts.x,&experts.xs,&experts.xl});
            }
            a.to_prep=gpu.set(prep,{&queries,&new_keys,&new_values,&turn,&at,&halves,&a.k,&a.v});
            a.to_split=gpu.set(split,{&halves,&a.k,&a.v,&at,&experts.parts});
        }
        const auto next_router=[&](auto c,size_t l) {        // from the experts of layer l
            if(l+1==size.layers) return;
            gpu.barrier(c);
            attention(c,l+1,0);
            choose(c,l+1,0);
        };
        for(size_t l=size.first_expert_layer;l<size.layers;l++) {
            auto& a=layers[l];
            a.early=recorded([&](auto c) {
                times(c,a.ffn_down,0,true,0,width);
                gpu.use(c,experts.gate_up,experts.layers[l-size.first_expert_layer].to_gate_up);
                gpu.push(c,experts.gate_up,uint32_t(0));
                experts.dispatch(c,Step::gate_up_step,false);
            });
            a.late=recorded([&](auto c) {apply(c,l,true); next_router(c,l);});
            a.onward=recorded([&](auto c) {apply(c,l); next_router(c,l);});
        }
        output_norm=floats(w.at("output_norm.weight"));
        to_output_norm=gpu.set(experts.norm,{&experts.state,&output_norm,&experts.h,&experts.x,&experts.xs,&experts.xl});
        output=matrix(w.at("output.weight"),Step::vocabulary,x,scores);
        const auto scored=[&](auto c) {
            normed(c,to_output_norm,0);
            times(c,output,0);
        };
        finish=recorded(scored);
        // (one large command buffer: each one adds to the time a submission takes)
        for(bool score:{false,true}) (score?whole_scored:whole)=recorded([&](auto c) {
            for(size_t l=0;l<=size.first_expert_layer;l++) {
                attention(c,l,0);
                choose(c,l,0);
            }
            for(size_t l=size.first_expert_layer;l<size.layers;l++) {
                apply(c,l);
                next_router(c,l);
            }
            if(score) {
                gpu.barrier(c);
                scored(c);
            }
        });
        for(size_t i=0;i<size.head/2;i++) frequencies.push_back(std::pow(double(size.theta),-double(i)/double(size.head/2)));
    }
    Layers(const Layers&)=delete;

    Device::Buffer scores;                   // of the next token
    size_t weight_bytes=0;

    static size_t piece_bytes(const Sizes& s) {return 2*s.layers*grown*key_bytes;}
    // What hold() would take now for so many.
    size_t growth(size_t tokens) const {
        const size_t want=(tokens+grown-1)/grown;
        return want>pieces.size()?(want-pieces.size())*piece_bytes(size):0;
    }
    // Memory for the keys and values of so many tokens, no less and hardly more.
    void hold(size_t tokens) {
        require(tokens<=context,"the text is longer than the context");
        const size_t part=grown*key_bytes,want=(tokens+grown-1)/grown;
        while(pieces.size()!=want) {
            const bool more=pieces.size()<want;
            const size_t n=more?pieces.size():pieces.size()-1;
            if(more) pieces.push_back(gpu.piece(layers[0].k,piece_bytes(size)));
            std::vector<Device::Bind> binds;
            for(size_t l=0;l<layers.size();l++) for(size_t i=0;i<2;i++)
                binds.push_back({i?&layers[l].v:&layers[l].k,n*part,part,more?pieces[n].memory:VK_NULL_HANDLE,more?(2*l+i)*part:0});
            gpu.bind(binds);
            if(!more) {gpu.free(pieces.back()); pieces.pop_back();}
        }
    }
    // The keys and values of the first n tokens, as pieces of memory: to write them somewhere, or to fill them in (after
    // hold(n)) and then call these tokens read.
    template<class Use> void each_part(size_t n,Use&& use) const {
        const size_t part=grown*key_bytes;
        for(size_t l=0;l<layers.size();l++) for(size_t i=0;i<2;i++) for(size_t at=0;at<n;at+=grown) {
            size_t tokens=std::min(grown,n-at);
            if(!i) tokens=(tokens+127)/128*128;             // (keys lie in blocks of 128 tokens)
            use(std::span(pieces.at(at/grown).data+(2*l+i)*part,tokens*key_bytes));
        }
    }
    // Forgets the tokens behind the first n.
    void cut(size_t n) {length=std::min(length,n);}
    // Reads tokens after those that are there. With score, `scores` then holds the next token's.
    void read(std::span<const uint32_t> ids,bool score=true) {
        require(!ids.empty() && ids.size()<=context-length,"no tokens, or more than the context holds");
        for(auto id:ids) require(id<size.vocabulary,"token outside the vocabulary");
        const auto& table=weights.at("token_embd.weight");
        while(!ids.empty()) {
            const auto part=ids.first(std::min(together,ids.size()));
            ids=ids.subspan(part.size());
            for(size_t t=0;t<part.size();t++) decode(table,part[t],experts.state.as<float>().subspan(t*width,width));
            const bool last=score && ids.empty();
            if(part.size()==1) one(last);
            else {
                many(uint32_t(part.size()));
                if(last) {
                    std::memmove(experts.state.data,experts.state.data+(part.size()-1)*width*4,width*4);
                    experts.restore();
                    gpu.submit({&finish,1});
                    gpu.wait();
                }
            }
            length+=part.size();
        }
    }
};
}
