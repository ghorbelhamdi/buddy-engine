// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "forward.hpp"
#include "sample.hpp"
#include <functional>
#include <chrono>

namespace buddy {
inline uint32_t greedy(Input scores) {
    require(!scores.empty(),"empty scores");
    return uint32_t(std::max_element(scores.begin(),scores.end())-scores.begin());
}

// The final block of the same model predicts one additional token. Its
// attention history is separate from the target and contains committed
// tokens only. Each token at position k sees the target residual for k-1.
struct DraftHead {
    Reference layer;
    LayerState state;
    size_t position=0;
    // optional: the whole draft block on the GPU (embedding after enorm, previous hidden state, position)
    std::function<Vec(const Vec&,const Vec&,size_t)> gpu_predict;
    std::function<void(const Vec&,const Vec&,size_t)> gpu_observe;
    Vec embedding(uint32_t token) const {
        auto e=row(layer.model.at("token_embd.weight"),token);
        norm(e,row(layer.weight("nextn.enorm")));
        return e;
    }
    explicit DraftHead(const Model& m):layer(m) {
        require(m.main.meta.at("qwen4exp.nextn_predict_layers").number()==1 &&
                m.main.meta.at("qwen4exp.attention.compress_ratios").number(40)==4,
                "unsupported draft block");
        layer.prefix="blk.40.";
    }
    Vec streams(uint32_t token,const Vec& previous) const {
        auto e=row(layer.model.at("token_embd.weight"),token);
        norm(e,row(layer.weight("nextn.enorm")));
        auto h=layer.grouped(previous,"nextn.hnorm");
        Batch pairs(4,e);
        for(size_t j=0;j<4;j++)
            pairs[j].insert(pairs[j].end(),h.begin()+2048*j,h.begin()+2048*(j+1));
        auto projected=project(layer.weight("nextn.eh_proj"),pairs);
        Vec result;
        result.reserve(8192);
        for(auto& col:projected) result.insert(result.end(),col.begin(),col.end());
        return result;
    }
    // A previous position only contributes keys and values. Skip its query,
    // expert computations and the full-vocabulary projection.
    void observe(uint32_t token,const Vec& previous,PromptTimes* times=nullptr) {
        if(gpu_observe) {
            if(times) times->enter(PromptTimes::draft_embedding);
            auto e=embedding(token);
            if(times) times->enter(PromptTimes::draft_observe);
            gpu_observe(e,previous,position); ++position; return;
        }
        auto att=layer.mix(streams(token,previous),"hc_attn");
        auto key=layer.linear("attn_k",att.x);
        auto value=layer.linear("attn_v",att.x);
        auto raw=layer.linear("indexer.k_proj",att.x);
        layer.append_kv(key,value,state,position,raw,row(layer.weight("indexer.k_norm")));
        ++position;
    }
    Vec predict(uint32_t token,const Vec& previous) {
        if(gpu_predict) {auto logits=gpu_predict(embedding(token),previous,position); ++position; return logits;}
        auto h=streams(token,previous);
        auto att=layer.mix(h,"hc_attn");
        auto y=layer.process_attention({att.x},state,position,true);
        ++position;
        Reference::combine(h,att,y[0]);
        auto ff=layer.mix(h,"hc_ffn");
        Profile disabled(false);
        auto z=layer.feedforward({ff.x},40,disabled);
        Reference::combine(h,ff,z[0]);
        auto head=layer.mix(h,"nextn.hc_head",true);
        return matvec(layer.model.at("output.weight"),head.x);
    }
};

struct Speculator {
    Reference& target;
    DraftHead draft;
    Reference::Verification verify;
    Vec previous=Vec(8192);
    size_t proposed=0,accepted=0;
    double draft_seconds=0,verify_seconds=0;
    explicit Speculator(Reference& ref):target(ref),draft(ref.model) {
        require(target.history.empty(),"draft needs prompt history");
        draft.layer.parallel_experts=target.parallel_experts;

    }
    // With --gpu-layers: move the draft's keys (from the CPU or an installed prefix) to the GPU once, then draft there.
    void gpu_draft() {
#ifdef BUDDY_VULKAN
        if(target.layers && !draft.gpu_predict) {
            target.draft_upload(draft.state,draft.position);
            draft.gpu_predict=[this](const Vec& e,const Vec& p,size_t pos) {return target.draft_predict(e,p,pos);};
            draft.gpu_observe=[this](const Vec& e,const Vec& p,size_t pos) {target.draft_observe(e,p,pos);};
        }
#endif
    }
    // Before reading draft.state (snapshots, saved prefixes): bring it back from the GPU.
    void draft_to_cpu() {
#ifdef BUDDY_VULKAN
        if(target.layers && draft.gpu_predict) target.draft_download(draft.state,draft.position);
#endif
    }
    Vec prefill(std::span<const uint32_t> tokens,bool score_last) {
        require(!tokens.empty() && tokens.size()<=Reference::context-target.history.size() &&
                target.history.size()==draft.position,"invalid speculative prompt");
        gpu_draft();
        while(true) {
            auto part=tokens.first(std::min<size_t>(target.prompt_step(),tokens.size()));
            tokens=tokens.subspan(part.size());
            Batch hidden;
            auto mode=score_last && tokens.empty()?Reference::Scores::last:Reference::Scores::none;
            auto scores=target.forward(part,mode,&hidden);
            target.phase(PromptTimes::draft_observe);
            size_t i=0;
#ifdef BUDDY_VULKAN
            if(draft_group && draft.gpu_observe && part.size()>=gpu_batch) {
                target.phase(PromptTimes::draft_embedding);
                auto w=row(draft.layer.weight("nextn.enorm"));
                const auto& table=draft.layer.model.at("token_embd.weight");
                for(;i+gpu_batch<=part.size();i+=gpu_batch) {
                    for(size_t c=0;c<gpu_batch;c++) {
                        target.phase(PromptTimes::draft_embedding);
                        auto e=row(table,part[i+c]);
                        norm(e,w);
                        target.phase(PromptTimes::draft_observe);
                        target.draft_stage(c,e,i+c?hidden[i+c-1]:previous,draft.position+c);
                    }
                    draft.position+=gpu_batch;
                }
            }
#endif
            for(;i<part.size();i++) {
                // (on the GPU the chunk itself polls between layers: stopping here would leave the draft behind)
                if(!draft.gpu_predict) target.poll_thermal();
                draft.observe(part[i],i?hidden[i-1]:previous,target.prompt_times);
            }
            target.phase(PromptTimes::session);
            previous=std::move(hidden.back());
            if(tokens.empty()) return score_last?std::move(scores[0]):Vec{};
        }
    }
    uint32_t start(std::span<const uint32_t> tokens,Sampler& sampler) {
        auto scores=prefill(tokens,true);
        return sampler.pick(scores);
    }
    // 'last' is already emitted, but not yet part of the target KV. Only
    // target choices are returned. The draft can never supply an unchecked ID: the target draws its own token (sampler)
    // and the draft's guess only says whether the target's scores for the token after it are the ones to draw from.
    std::vector<uint32_t> next(uint32_t last,Sampler& sampler) {
        require(target.history.size()==draft.position,"draft position mismatch");
        target.poll_thermal();
        gpu_draft();
        auto t0=std::chrono::steady_clock::now();
        uint32_t guess=greedy(draft.predict(last,previous));
        auto t1=std::chrono::steady_clock::now();
        std::array<uint32_t,2> pair{last,guess};
        Batch hidden;
        auto scores=target.forward(pair,Reference::Scores::all,&hidden,&verify);
        auto t2=std::chrono::steady_clock::now();
        draft_seconds+=std::chrono::duration<double>(t1-t0).count();
        verify_seconds+=std::chrono::duration<double>(t2-t1).count();
        auto actual=sampler.pick(scores[0]);
        bool match=guess==actual;
        verify.finish(target,match);
        ++proposed;
        if(!match) {
            previous=std::move(hidden[0]);
            return {actual};
        }
        ++accepted;
        auto t3=std::chrono::steady_clock::now();
        draft.observe(actual,hidden[0]);
        draft_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t3).count();
        previous=std::move(hidden[1]);
        return {actual,sampler.pick(scores[1])};
    }
};
}
