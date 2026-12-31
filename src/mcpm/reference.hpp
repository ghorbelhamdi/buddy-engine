// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "model.hpp"
#include "../forward.hpp"

namespace buddy::mcpm {
// All the biases of a layer are near 200 and differ by less than 1, which costs the scores beside them most of their
// bits. Without the mean the order of the sums is the same.
inline Vec centred(Vec v) {
    const double mean=std::accumulate(v.begin(),v.end(),0.0)/double(v.size());
    for(auto& x:v) x=float(double(x)-mean);
    return v;
}
// What a text leaves behind: a rotated key and a value for every key head, layer and token.
struct Sequence {
    std::vector<std::array<Vec,2>> layers;
    size_t length=0;                         // tokens that are in every layer; what lies behind them is not looked at
    void cut(size_t tokens) {length=std::min(length,tokens);}
};
struct Route {uint32_t expert; float weight;};
using Routes=std::vector<Route>;             // of a token, by expert

// Eight-bit inputs of the matrices, as the GPU has them: groups of 32 with one scale, halves away from zero.
inline void round_inputs(Output x) {
    require(x.size()%32==0,"bad input width");
    for(size_t g=0;g<x.size();g+=32) {
        float peak=0;
        for(size_t i=0;i<32;i++) peak=std::max(peak,std::abs(x[g+i]));
        const float d=peak/127;
        for(size_t i=0;i<32;i++) x[g+i]=d>0?d*std::clamp(std::round(x[g+i]/d),-127.f,127.f):0;
    }
}

// The model computed as it is written down, in floats, on the CPU: slow, and what every faster path is checked against.
// The result of a token does not depend, not in one bit, on how many tokens were read together.
class Reference {
    const Weights& weights;
    const Sizes& size;
    std::vector<Vec> biases;                 // of the expert choice, by layer
    std::vector<double> frequencies;

    Batch times(const Tensor& matrix,const Batch& x) const {
        if(!round || matrix.type==0) return project(matrix,x);
        auto rounded=x;
        for(auto& column:rounded) round(matrix,column);
        return project(matrix,rounded);
    }
    Batch normed(Batch x,const Tensor& scales) const {
        const auto w=row(scales);
        for(auto& v:x) {
            double sum=0;
            for(auto a:v) sum+=double(a)*a;
            const auto by=float(1/std::sqrt(sum/double(v.size())+double(size.epsilon)));
            for(size_t i=0;i<v.size();i++) v[i]*=by*w[i];
        }
        return x;
    }
    // Value i of a head turns together with value i + half.
    void rotate(Output v,size_t position) const {
        const size_t half=size.head/2;
        for(size_t i=0;i<half;i++) {
            const double angle=double(position)*frequencies[i];
            const auto c=float(std::cos(angle)),s=float(std::sin(angle));
            for(size_t h=0;h<v.size();h+=size.head) {
                const float a=v[h+i],b=v[h+half+i];
                v[h+i]=a*c-b*s;
                v[h+half+i]=b*c+a*s;
            }
        }
    }
    static void add(Batch& x,const Batch& y) {
        for(size_t t=0;t<x.size();t++) for(size_t i=0;i<x[t].size();i++) x[t][i]+=y[t][i];
    }
    Batch attention(size_t layer,const Batch& h) {
        const size_t before=sequence.length,keys=size.key_heads*size.head,sharing=size.heads/size.key_heads;
        auto q=times(weights.at(layer,"attn_q.weight"),h),k=times(weights.at(layer,"attn_k.weight"),h);
        auto v=times(weights.at(layer,"attn_v.weight"),h);
        const auto gate=times(weights.at(layer,"attn_gate.weight"),h);
        auto& [all_k,all_v]=sequence.layers[layer];
        all_k.resize(before*keys);
        all_v.resize(before*keys);
        for(size_t t=0;t<h.size();t++) {
            rotate(q[t],before+t);
            rotate(k[t],before+t);
            if(store) for(auto x:{&q[t],&k[t],&v[t]}) store(*x);
            all_k.insert(all_k.end(),k[t].begin(),k[t].end());
            all_v.insert(all_v.end(),v[t].begin(),v[t].end());
        }
        const float scale=1/std::sqrt(float(size.head));
        Batch out(h.size(),Vec(size.heads*size.head));
        workers().parallel(h.size(),[&](size_t begin,size_t end) {
            for(size_t t=begin;t<end;t++) for(size_t a=0;a<size.heads;a++) {
                const size_t shared=a/sharing*size.head,visible=before+t+1;
                const auto query=Input(q[t]).subspan(a*size.head,size.head);
                Vec share(visible);
                for(size_t s=0;s<visible;s++) share[s]=scale*dot(query,Input(all_k).subspan(s*keys+shared,size.head));
                const float top=*std::max_element(share.begin(),share.end());
                double total=0;
                for(auto& s:share) total+=s=std::exp(s-top);
                float* o=out[t].data()+a*size.head;
                for(size_t s=0;s<visible;s++) {
                    const auto w=float(share[s]/total);
                    const float* from=all_v.data()+s*keys+shared;
                    for(size_t i=0;i<size.head;i++) o[i]+=w*from[i];
                }
                for(size_t i=0;i<size.head;i++) o[i]*=sigmoid(gate[t][a*size.head+i]);
            }
        });
        return times(weights.at(layer,"attn_output.weight"),out);
    }
    Batch block(const Tensor& gate,const Tensor& up,const Tensor& down,const Batch& h) const {
        auto a=times(gate,h);
        const auto b=times(up,h);
        for(size_t t=0;t<a.size();t++) for(size_t i=0;i<a[t].size();i++) a[t][i]=silu(a[t][i])*b[t][i];
        return times(down,a);
    }
    std::vector<Routes> choose(size_t layer,const Batch& h) const {
        const auto all=times(weights.at(layer,"ffn_gate_inp.weight"),h);
        std::vector<Routes> routes;
        for(auto score:all) {
            for(auto& s:score) s=sigmoid(s);
            auto rank=[&](uint32_t e) {return score[e]+biases[layer][e];};
            std::vector<uint32_t> ids(size.experts);
            std::iota(ids.begin(),ids.end(),0u);
            std::partial_sort(ids.begin(),ids.begin()+long(size.used),ids.end(),[&](auto a,auto b) {
                return rank(a)!=rank(b)?rank(a)>rank(b):a<b;
            });
            ids.resize(size.used);
            std::sort(ids.begin(),ids.end());
            double total=1e-20;              // (the weights are of the scores alone, without the biases)
            for(auto e:ids) total+=double(score[e]);
            auto& r=routes.emplace_back();
            for(auto e:ids) r.push_back({e,float(double(size.scale)*double(score[e])/total)});
        }
        return routes;
    }
    Batch experts(size_t layer,const Batch& h) {
        const auto shared=[&] {
            return block(weights.at(layer,"ffn_gate_shexp.weight"),weights.at(layer,"ffn_up_shexp.weight"),
                         weights.at(layer,"ffn_down_shexp.weight"),h);
        };
        if(routed) {
            auto y=routed(layer,h);
            add(y,shared());
            return y;
        }
        const auto routes=choose(layer,h);
        if(on_routes) on_routes(layer,routes);
        struct Work {std::vector<size_t> tokens; Batch out;};
        std::vector<Work> work(size.experts);
        for(size_t t=0;t<h.size();t++) for(auto& r:routes[t]) work[r.expert].tokens.push_back(t);
        std::vector<uint32_t> used;
        for(uint32_t e=0;e<size.experts;e++) if(!work[e].tokens.empty()) used.push_back(e);
        workers().parallel(used.size(),[&](size_t begin,size_t end) {
            const bool before=std::exchange(serial_rows,true);
            try {
                for(size_t i=begin;i<end;i++) {
                    auto& w=work[used[i]];
                    Batch mine;
                    for(auto t:w.tokens) mine.push_back(h[t]);
                    auto part=[&](Part p) {return weights.expert(layer,used[i],p);};
                    w.out=block(part(Part::gate),part(Part::up),part(Part::down),mine);
                }
            } catch(...) {serial_rows=before;throw;}
            serial_rows=before;
        });
        // always in the order of the experts, so that the sums are the same however many tokens there are
        Batch y(h.size(),Vec(size.width));
        for(auto e:used) for(size_t n=0;n<work[e].tokens.size();n++) {
            const auto t=work[e].tokens[n];
            const float by=std::find_if(routes[t].begin(),routes[t].end(),[&](auto& r) {return r.expert==e;})->weight;
            for(size_t i=0;i<size.width;i++) y[t][i]+=by*work[e].out[n][i];
        }
        add(y,shared());
        return y;
    }
    Batch read(std::span<const uint32_t> ids) {
        Batch x;
        for(auto id:ids) x.push_back(row(weights.at("token_embd.weight"),id));
        for(size_t l=0;l<size.layers;l++) {
            add(x,attention(l,normed(x,weights.at(l,"attn_norm.weight"))));
            if(on_state) on_state(l,false,x);
            const auto h=normed(x,weights.at(l,"ffn_norm.weight"));
            add(x,l<size.first_expert_layer?block(weights.at(l,"ffn_gate.weight"),weights.at(l,"ffn_up.weight"),
                                                  weights.at(l,"ffn_down.weight"),h):experts(l,h));
            if(on_state) on_state(l,true,x);
        }
        sequence.length+=ids.size();
        return x;
    }
public:
    static constexpr size_t together=512;    // tokens read at once: each expert's output for each of its tokens is kept
    Sequence sequence;
    // For tests: the inputs of a stored matrix before they are used (empty: as they are); the states of the tokens after a
    // layer's attention and after the layer, which it may change; the experts of the tokens.
    std::function<void(const Tensor&,Output)> round;
    std::function<void(Output)> store;       // a token's queries, keys and values before attention uses them
    std::function<void(size_t layer,bool whole,Batch&)> on_state;
    std::function<void(size_t layer,const std::vector<Routes>&)> on_routes;
    // Another path for the routed experts: the weighted sum of its experts for every token, from the normed inputs.
    std::function<Batch(size_t layer,const Batch&)> routed;

    explicit Reference(const Weights& w):weights(w),size(w.sizes),biases(size.layers) {
        for(size_t l=size.first_expert_layer;l<size.layers;l++) biases[l]=centred(row(w.at(l,"exp_probs_b.bias")));
        for(size_t i=0;i<size.head/2;i++) frequencies.push_back(std::pow(double(size.theta),-double(i)/double(size.head/2)));
        sequence.layers.resize(size.layers);
    }
    // Reads tokens after those of the sequence. Returns their states after the last layer.
    Batch forward(std::span<const uint32_t> ids) {
        require(!ids.empty() && ids.size()<=size.context-sequence.length,"no tokens, or more than the context holds");
        for(auto id:ids) require(id<size.vocabulary,"token outside the vocabulary");
        Batch out;
        for(size_t i=0;i<ids.size();i+=together)
            for(auto& state:read(ids.subspan(i,std::min(together,ids.size()-i)))) out.push_back(std::move(state));
        return out;
    }
    // The scores of the next token, for each state.
    Batch scores(const Batch& states) const {
        return times(weights.at("output.weight"),normed(states,weights.at("output_norm.weight")));
    }
    Vec next(std::span<const uint32_t> ids) {
        auto states=forward(ids);
        return std::move(scores({std::move(states.back())})[0]);
    }
};
}
