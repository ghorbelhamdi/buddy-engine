// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <bit>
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
        if(s.temperature<1e-4f) {            // (so near to zero the best one is certain, and 1/temperature may be infinite)
            size_t best=0;
            float top=score(0);
            for(size_t i=1;i<n;i++) if(float v=score(i);v>top) {top=v;best=i;}
            return note(uint32_t(best));
        }
        // the top_k best (all of them when 0), best first
        const size_t k=s.top_k?std::min(s.top_k,n):n;
        double total_known=0;   // of the weights of all tokens, when only some are candidates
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
        } else {
            // Without a top_k, sorting every token's score takes longer than anything else here. Those that together
            // cannot make up what top_p leaves out are not among the kept ones, and need not be sorted.
            float floor=-INFINITY;
            if(s.top_p<1) {
                const float top=*std::max_element(scores.begin(),scores.end());
                const double all=weights(scores,top,1/s.temperature);
                // (a penalty lowers the sum by an unknown part: then with room to spare)
                floor=top+float(s.temperature*std::log((1-double(s.top_p))*all/double(n)*(s.presence!=0?0:1)));
                total_known=s.presence!=0?0:all;
            }
            for(size_t i=0;i<n;i++) if(scores[i]>=floor) cand.push_back({score(i),uint32_t(i)});
        }
        std::sort(cand.begin(),cand.end(),[](auto& a,auto& b){return a.first>b.first;});
        // probabilities at this temperature, then cut at top_p
        const double top=cand[0].first;
        probs.resize(cand.size());
        double sum=0;
        for(size_t i=0;i<cand.size();i++) sum+=probs[i]=std::exp((cand[i].first-top)/s.temperature);
        if(total_known>0) sum=total_known;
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
    // The sum of exp((score - top) * by), in loops that the compiler turns into vector instructions.
    static double weights(std::span<const float> scores,float top,float by) {
        constexpr size_t wide=16;
        double all=0;
        for(size_t at=0;at<scores.size();at+=512) {
            const auto part=scores.subspan(at,std::min<size_t>(512,scores.size()-at));
            float sums[wide]={};
            for(size_t i=0;i<part.size();i+=wide) {
                float x[wide];
                for(size_t j=0;j<wide;j++) x[j]=i+j<part.size()?(part[i+j]-top)*by:-100;
                for(size_t j=0;j<wide;j++) {
                    const float v=x[j]<-87?-87:x[j];
                    const int32_t n=int32_t(v*1.44269504f-0.5f);              // v = n ln 2 + r, r within half of ln 2
                    const float r=(v-float(n)*0.693359375f)+float(n)*2.12194440e-4f;
                    const float e=1+r*(1+r*(0.5f+r*(1.66666667e-1f+r*(4.16666667e-2f+r*(8.33333333e-3f+r*1.38888889e-3f)))));
                    sums[j]+=e*std::bit_cast<float>((n+127)<<23);
                }
            }
            for(float a:sums) all+=double(a);
        }
        return all;
    }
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
