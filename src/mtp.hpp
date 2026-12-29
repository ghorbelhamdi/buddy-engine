// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "forward.hpp"
#include "sample.hpp"
#include "lookup.hpp"
#include <functional>
#include <chrono>
#include <cmath>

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
    size_t proposed=0,accepted=0,steps=0;
    double draft_seconds=0,verify_seconds=0;
    // BUDDY_LOOKUP=1: lookup drafts where there are any, else the draft block's. (The counters above include them.)
    const bool looking=[] {const char* v=getenv("BUDDY_LOOKUP"); return v && View(v)=="1";}();
    Lookup lookup;
    bool missed=false;   // the last step's lookup drafts were not all right
    size_t lookup_steps=0,lookup_proposed=0,lookup_accepted=0;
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
            if(!tokens.empty()) target.expect(part.size(),tokens);   // (else a caller that reads step by step has said it)
            Batch hidden;
            auto mode=score_last && tokens.empty()?Reference::Scores::last:Reference::Scores::none;
            // (live progress: a chunk's tokens are read once the draft head has read them too, about three layers' time)
            struct Share {Reference& ref; ~Share() {ref.draft_parts=ref.unread=0;}} share{target};
            target.draft_parts=draft.gpu_predict?3:0;
            target.unread=0;
            auto scores=target.forward(part,mode,&hidden);
            const size_t behind=target.unread;
            auto read=[&](size_t done) {
                if(!behind) return;
                target.unread=behind-behind*done/part.size();
                if(target.on_partial) target.on_partial(target.shown());
            };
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
                    if((i+gpu_batch)%256==0) read(i+gpu_batch);
                }
            }
#endif
            for(;i<part.size();i++) {
                // (on the GPU the chunk itself polls between layers: stopping here would leave the draft behind)
                if(!draft.gpu_predict) target.poll_thermal();
                draft.observe(part[i],i?hidden[i-1]:previous,target.prompt_times);
            }
            read(part.size());
            target.phase(PromptTimes::session);
            previous=std::move(hidden.back());
            if(tokens.empty()) return score_last?std::move(scores[0]):Vec{};
        }
    }
    uint32_t start(std::span<const uint32_t> tokens,Sampler& sampler) {
        missed=false;
        auto scores=prefill(tokens,true);
        return sampler.pick(scores);
    }
    // How sure the draft is of its likeliest token: that token's probability.
    static double confidence(const Vec& scores,uint32_t id) {
        const float top=scores[id];
        float sum=0;
        for(float v:scores) sum+=std::exp(v-top);
        return 1/double(sum);
    }
    // Another draft is worth its cost while all of them together are likelier right than this (measured: the product of
    // the drafts' probabilities is close to how often they all are, and at 0.6 a further column pays for itself). BUDDY_DRAFT_MIN overrides it.
    static double worth() {
        static const double p=[] {const char* v=getenv("BUDDY_DRAFT_MIN"); return v?std::atof(v):0.6;}();
        return p;
    }
    // The draft head's guesses after 'last': the first from the target's hidden state, each further one from the draft's
    // own. Leaves the draft at the position after 'last'.
    std::vector<uint32_t> guesses(uint32_t last,[[maybe_unused]] size_t most) {
        std::vector<uint32_t> out;
        auto scores=draft.predict(last,previous);
        out.push_back(greedy(scores));
#ifdef BUDDY_VULKAN
        std::vector<uint32_t> before(target.history.end()-ptrdiff_t(std::min<size_t>(target.history.size(),2)),target.history.end());
        before.push_back(last);
        if(target.layers) target.ple_ahead(out[0],before);
        if(most<2 || !draft.gpu_predict) return out;
        double sure=confidence(scores,out[0]);
        const size_t at=draft.position;
        Vec pending;
        while(out.size()<most && sure>=worth()) {
            if(pending.empty()) pending=target.layers->draft_pending();
            auto streams=target.layers->draft_streams();
            scores=draft.predict(out.back(),streams);
            const uint32_t id=greedy(scores);
            sure*=confidence(scores,id);
            if(sure<worth()) break;
            before.push_back(out.back());
            target.ple_ahead(id,before);
            out.push_back(id);
        }
        // (the keys written past 'at' are written again when their tokens are observed)
        if(!pending.empty()) {target.layers->draft_pending(pending); draft.position=at;}
#endif
        return out;
    }
    // The lookup's drafts after 'last', the embeddings of all of them begun. None without a match or right after a miss.
    std::vector<uint32_t> copies(uint32_t last,size_t most,uint32_t stop) {
        if(!looking || missed) return {};
        lookup.follow(target.history,last);
        auto out=lookup.propose(most,stop);
        std::vector<uint32_t> before(target.history.end()-ptrdiff_t(std::min<size_t>(target.history.size(),2)),target.history.end());
        before.push_back(last);
        target.ple_ahead(last,target.history);
        for(auto id:out) {target.ple_ahead(id,before); before.push_back(id);}
        return out;
    }
    // 'last' is already emitted, but not yet part of the target KV. Only
    // target choices are returned. The draft can never supply an unchecked ID: the target draws its own token (sampler)
    // and the draft's guess only says whether the target's scores for the token after it are the ones to draw from.
    // At most 'most' tokens, and none after 'stop'.
    std::vector<uint32_t> next(uint32_t last,Sampler& sampler,size_t most=2,uint32_t stop=UINT32_MAX) {
        require(target.history.size()==draft.position && most>=2,"draft position mismatch");
        target.poll_thermal();
        gpu_draft();
        auto t0=std::chrono::steady_clock::now();
        size_t room=1;
#ifdef BUDDY_VULKAN
        if(target.layers && target.history.size()+verify_columns<=Reference::gpu_positions) room=std::min(drafts_max(),most-1);
#endif
        target.ple_ahead(last,target.history);
        auto drafts=copies(last,room,stop);
        const bool copied=!drafts.empty();
        // The draft block keeps keys of every token: of 'last' too when it isn't asked what follows it.
        if(copied) draft.observe(last,previous);
        else drafts=guesses(last,room);
        auto t1=std::chrono::steady_clock::now();
        std::vector<uint32_t> step{last};
        step.insert(step.end(),drafts.begin(),drafts.end());
        Batch hidden;
        auto scores=target.forward(step,Reference::Scores::all,&hidden,&verify);
        auto t2=std::chrono::steady_clock::now();
        draft_seconds+=std::chrono::duration<double>(t1-t0).count();
        verify_seconds+=std::chrono::duration<double>(t2-t1).count();
        std::vector<uint32_t> out;
        const size_t kept=choose(sampler,scores,drafts,stop,out);
        verify.finish(target,kept,drafts.size());
        proposed+=drafts.size(); accepted+=kept; ++steps;
        missed=copied && kept<drafts.size();
        if(copied) {lookup_proposed+=drafts.size(); lookup_accepted+=kept; ++lookup_steps;}
        if(looking && out.back()!=stop) copies(out.back(),room,stop);   // (the next step's embeddings begin while the draft block catches up)
        auto t3=std::chrono::steady_clock::now();
        for(size_t i=0;i<kept;i++) draft.observe(drafts[i],hidden[i]);
        draft_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t3).count();
        previous=std::move(hidden[kept]);
        return out;
    }
};
}
