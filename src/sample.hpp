// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <unordered_set>
#include <vector>

namespace buddy {
// How the next token is chosen. temperature 0: always the most likely one. Otherwise the model's own way: the top_k
// most likely tokens, of those the smallest set reaching top_p of the probability, drawn at random by temperature.
// presence: taken off the score of every token already written in this answer (as the OpenAI API's
// presence_penalty), which Qwen recommends against endless repetition.
struct Sampling {
    float temperature=0,top_p=1,presence=0;
    size_t top_k=0;
    uint64_t seed=0;   // 0: a new one each answer
};

class Sampler {
public:
    explicit Sampler(const Sampling& s={}):s(s),rng(s.seed?s.seed:std::random_device{}()) {}

    uint32_t pick(std::span<const float> scores) {
        const size_t n=scores.size();
        if(!n) throw std::runtime_error("empty scores");
        auto score=[&](size_t i) {return scores[i]-(s.presence!=0 && seen.count(uint32_t(i))?s.presence:0.0f);};
        if(s.temperature<=0) {
            size_t best=0;
            float top=score(0);
            for(size_t i=1;i<n;i++) if(float v=score(i);v>top) {top=v;best=i;}
            return note(uint32_t(best));
        }
        // the top_k best (all of them when 0), best first
        const size_t k=s.top_k?std::min(s.top_k,n):n;
        cand.clear();
        if(k<n) {
            for(size_t i=0;i<n;i++) {
                float v=score(i);
                if(cand.size()<k) {cand.push_back({v,uint32_t(i)}); std::push_heap(cand.begin(),cand.end(),worse);}
                else if(v>cand.front().first) {
                    std::pop_heap(cand.begin(),cand.end(),worse);
                    cand.back()={v,uint32_t(i)};
                    std::push_heap(cand.begin(),cand.end(),worse);
                }
            }
        } else for(size_t i=0;i<n;i++) cand.push_back({score(i),uint32_t(i)});
        std::sort(cand.begin(),cand.end(),[](auto& a,auto& b){return a.first>b.first;});
        // probabilities at this temperature, then cut at top_p
        const double top=cand[0].first;
        probs.resize(cand.size());
        double sum=0;
        for(size_t i=0;i<cand.size();i++) sum+=probs[i]=std::exp((cand[i].first-top)/s.temperature);
        size_t keep=cand.size();
        if(s.top_p<1) {
            double run=0;
            for(size_t i=0;i<cand.size();i++) {
                run+=probs[i]/sum;
                if(run>=s.top_p) {keep=i+1; break;}
            }
        }
        double total=0;
        for(size_t i=0;i<keep;i++) total+=probs[i];
        double r=std::uniform_real_distribution<double>(0,total)(rng);
        for(size_t i=0;i<keep;i++) {
            r-=probs[i];
            if(r<=0) return note(cand[i].second);
        }
        return note(cand[keep-1].second);
    }

private:
    uint32_t note(uint32_t token) {seen.insert(token); return token;}
    static bool worse(const std::pair<float,uint32_t>& a,const std::pair<float,uint32_t>& b) {return a.first>b.first;}
    Sampling s;
    std::mt19937_64 rng;
    std::unordered_set<uint32_t> seen;
    std::vector<std::pair<float,uint32_t>> cand;
    std::vector<double> probs;
};
// The model's own choices beside a step's drafts. scores[i]: the model's after the last token and the first i drafts.
// Each token is drawn from its scores as if there were no drafts; a draft is kept when it is the very token drawn, and
// only then are the next scores the right ones to draw from. So a draft of probability p is kept with probability p, a
// miss gives one of the other tokens in proportion, and the text has the model's distribution (and, with the same random
// numbers, is the same text) wherever the drafts come from. They must not depend on draws still to come.
// Adds the drawn tokens to 'out', none after 'stop'. Returns the drafts kept, one less than the tokens added.
template<class Scores>
size_t choose(Sampler& sampler,const Scores& scores,std::span<const uint32_t> drafts,uint32_t stop,std::vector<uint32_t>& out) {
    size_t kept=0;
    for(;;) {
        out.push_back(sampler.pick(scores[kept]));
        if(kept==drafts.size() || out.back()!=drafts[kept] || out.back()==stop) return kept;
        ++kept;
    }
}
}
