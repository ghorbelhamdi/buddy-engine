// SPDX-License-Identifier: Apache-2.0
// Lookup drafts: the index against a plain search, and the drafts' effect on what is written (none).
#include "../src/lookup.hpp"
#include "../src/sample.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
using namespace buddy;
using Ids=std::vector<uint32_t>;
static void check(bool ok,const char* what) {if(!ok) {std::fprintf(stderr,"FAIL: %s\n",what); std::exit(1);}}

// What propose() should say, by looking at every place.
static Ids slow(const Ids& ids,size_t shortest,size_t most,uint32_t stop=UINT32_MAX) {
    const size_t n=ids.size();
    size_t best=shortest-1,from=0;
    for(size_t at=n?n-1:0;at>0;at--) {
        size_t same=0;
        while(same<at && same<Lookup::longest && ids[at-1-same]==ids[n-1-same]) ++same;
        if(same>best) {best=same; from=at;}
    }
    Ids all=ids,out;
    while(from && out.size()<most && all[from]!=stop) {out.push_back(all[from]); all.push_back(all[from++]);}
    return out;
}
static void index() {
    Lookup x(3);
    check(x.propose(3).empty(),"nothing without tokens");
    x.follow(Ids{1,2,3,4,5,6,1,2},3);
    check(x.propose(3)==Ids({4,5,6}),"what followed before");
    check(x.propose(5,6)==Ids({4,5}),"nothing from the stop token on");
    check(x.propose(5,4).empty(),"no draft when the stop token comes first");
    x.follow(Ids{1,2,3,4,5,6,1,2,3,9,1,2},3);
    check(x.propose(2)==Ids({9,1}),"the newest of equal places");
    x.follow(Ids{1,2,3,4,5,6,1,2,3,9,6,1,2},3);
    check(x.propose(2)==Ids({9,6}),"the longest match");
    x.follow(Ids{1,2,3,4,5,6,1,2,3,9,5,6,1,2},3);
    check(x.propose(2)==Ids({9,5}),"the longest match, further back");
    x.follow(Ids{1,2,4,1,2},7);
    check(x.propose(3).empty(),"nothing without a match");
    // adding, cutting and following other contexts: always as a fresh index and as the plain search
    std::mt19937 rng(1);
    for(size_t shortest:{size_t(1),size_t(2),size_t(4),size_t(8)}) {
        Lookup kept(shortest);
        Ids ids;
        for(int turn=0;turn<4000;turn++) {
            const auto what=rng()%10;
            if(what==0) ids.resize(ids.size()-rng()%(ids.size()+1)/3);        // drafts taken back, a shorter context
            else if(what==1 && ids.size()>40) {                              // a copied piece
                size_t at=rng()%(ids.size()-30),n=rng()%30;
                for(size_t i=0;i<n;i++) ids.push_back(ids[at+i]);
            } else if(what==2 && !ids.empty()) ids[rng()%ids.size()]=rng()%4;   // another conversation from there on
            else for(int i=0;i<3;i++) ids.push_back(rng()%4);
            if(ids.size()>400) ids.resize(100);
            if(ids.empty()) continue;
            if(what%2) kept.follow(std::span(ids).first(ids.size()-1),ids.back());
            else {   // by hand: back to the common start, then on
                Lookup again(shortest);
                for(auto id:ids) again.add(id);
                for(int i=0;i<5;i++) again.add(rng()%4);
                again.cut(ids.size());
                kept=again;
            }
            check(kept.size()==ids.size(),"size");
            // (few symbols: more places than are looked at, so only a short text must agree with the plain search)
            Lookup fresh(shortest);
            for(auto id:ids) fresh.add(id);
            const auto got=kept.propose(5,3);
            check(got==fresh.propose(5,3),"the same after taking back and reuse as from the start");
            if(ids.size()<Lookup::tries) check(got==slow(ids,shortest,5,3),"the same as looking everywhere");
        }
    }
}
// Requests one after the other on one index, as the server keeps it: the second goes on from the first, a third is new.
static void requests() {
    std::mt19937 rng(2);
    Ids text;
    for(int i=0;i<3000;i++) text.push_back(rng()%200000);
    Lookup x;
    auto next=text;
    next.insert(next.end(),text.begin()+500,text.begin()+520);
    x.follow(std::span(next).first(next.size()-1),next.back());
    check(x.propose(3)==Ids(text.begin()+520,text.begin()+523),"copied from the prompt");
    // the last token written was never read: the next request has another one there
    Ids second(next.begin(),next.end()-1);
    second.push_back(7);
    second.insert(second.end(),text.begin()+1000,text.begin()+1010);
    x.follow(std::span(second).first(second.size()-1),second.back());
    check(x.propose(3)==Ids(text.begin()+1010,text.begin()+1013),"the next request of a conversation");
    second.resize(next.size()-1);
    second.push_back(next.back());
    x.follow(std::span(second).first(second.size()-1),second.back());
    check(x.propose(3)==Ids(text.begin()+520,text.begin()+523),"back again");
    Ids other(text.rbegin(),text.rend());
    x.follow(other,text[600]);
    check(x.propose(3).empty() && x.size()==other.size()+1,"nothing left of another conversation");
}
static double seconds(std::chrono::steady_clock::time_point t) {return std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();}
static void sizes() {
    std::mt19937 rng(3);
    Ids text;
    for(int i=0;i<32768;i++) text.push_back(rng()%200000);
    std::copy(text.begin()+77,text.begin()+97,text.end()-20);
    Lookup x;
    auto t=std::chrono::steady_clock::now();
    x.follow(std::span(text).first(text.size()-1),text.back());
    const double first=seconds(t);
    check(x.propose(5)==Ids(text.begin()+97,text.begin()+102),"a match 32,000 tokens back");
    t=std::chrono::steady_clock::now();
    for(int i=0;i<100;i++) x.follow(std::span(text).first(text.size()-1),text.back());
    const double again=seconds(t)/100;
    Ids same(32767,5);
    x.follow(same,5);
    t=std::chrono::steady_clock::now();
    for(int i=0;i<100;i++) check(x.propose(5)==Ids(5,5),"one token over and over");
    const double repeated=seconds(t)/100;
    x.cut(3);
    check(x.propose(5).empty() && x.size()==3,"cut to less than a match");
    x.follow(Ids{8,9,8,9,8,9,8,9,8,9},8);
    check(x.propose(5)==Ids({9,8,9,8,9}),"a repeated pair goes on past the end");
    std::printf("lookup: 32768 tokens filed in %.2f ms, a step %.3f ms, a repeated token %.4f ms\n",first*1e3,again*1e3,repeated*1e3);
}

// A small model: scores for the next of six tokens from the two before it. An answer with drafts from the lookup, checked
// by choose(), against the exact probability of every answer.
static std::vector<float> scores(uint32_t a,uint32_t b) {
    std::vector<float> s(6);
    for(uint32_t i=0;i<6;i++) s[i]=float((a*7+b*13+i*i*5+a*i*3)%11)*0.35f;
    return s;
}
enum Rule {drafts_off,right,again};
static Ids answer(Sampler& sampler,const Ids& prompt,size_t length,Rule rule,size_t room,uint32_t stop,size_t& kept_all) {
    Ids ids=prompt;
    ids.push_back(sampler.pick(scores(ids[ids.size()-2],ids.back())));
    static Lookup x(1);   // (kept from answer to answer, as the server does)
    while(ids.size()<prompt.size()+length && ids.back()!=stop) {
        const size_t most=std::min(room,prompt.size()+length-ids.size()-1);
        Ids drafts;
        if(rule!=drafts_off && most) {x.follow(std::span(ids).first(ids.size()-1),ids.back()); drafts=x.propose(most,stop);}
        std::vector<std::vector<float>> all;
        Ids with=ids;
        for(size_t i=0;i<=drafts.size();i++) {
            all.push_back(scores(with[with.size()-2],with.back()));
            if(i<drafts.size()) with.push_back(drafts[i]);
        }
        Ids out;
        if(rule==again) {   // a wrong rule, to see that the test would notice: after a miss a new draw that may give the draft too
            size_t k=0;
            for(;k<drafts.size() && sampler.pick(all[k])==drafts[k];k++) out.push_back(drafts[k]);
            out.push_back(sampler.pick(all[k]));
        } else kept_all+=choose(sampler,all,drafts,stop,out);
        ids.insert(ids.end(),out.begin(),out.end());
    }
    return Ids(ids.begin()+ptrdiff_t(prompt.size()),ids.end());
}
// Pearson's chi-square over all answers of five tokens, as standard deviations from its mean.
static double distance(Rule rule,size_t room,uint64_t seed,double& kept) {
    const Ids prompt{0,1,2,3,4,5,2,1,0,3,5,4,1,2,3};
    const float temperature=0.8f;
    const size_t length=5;
    const int runs=400000;
    Sampler sampler({temperature,1,0,0,seed});
    std::map<Ids,int> seen;
    size_t all=0;
    for(int i=0;i<runs;i++) seen[answer(sampler,prompt,length,rule,room,UINT32_MAX,all)]++;
    kept=double(all)/runs;
    double chi=0,rest_p=0,rest_n=0;
    int cells=0;
    for(uint32_t code=0;code<7776;code++) {
        Ids ids=prompt,tail;
        double p=1;
        for(uint32_t i=0,c=code;i<length;i++,c/=6) {
            auto s=scores(ids[ids.size()-2],ids.back());
            double sum=0;
            for(float v:s) sum+=std::exp(double(v)/temperature);
            p*=std::exp(double(s[c%6])/temperature)/sum;
            ids.push_back(c%6); tail.push_back(c%6);
        }
        auto it=seen.find(tail);
        const double n=it==seen.end()?0:it->second;
        if(p*runs<8) {rest_p+=p; rest_n+=n; continue;}   // (rare answers together)
        chi+=(n-p*runs)*(n-p*runs)/(p*runs); ++cells;
    }
    if(rest_p*runs>=8) {chi+=(rest_n-rest_p*runs)*(rest_n-rest_p*runs)/(rest_p*runs); ++cells;}
    return (chi-(cells-1))/std::sqrt(2.0*(cells-1));
}
static void acceptance() {
    // a draft of probability p is kept with probability p; after a miss the others come in proportion
    const std::vector<std::vector<float>> two{{0,1,2},{2,0,1}};
    Sampler sampler({1,1,0,0,5});
    std::map<uint32_t,int> n;
    int kept=0;
    const Ids draft{1};
    for(int i=0;i<200000;i++) {Ids out; kept+=int(choose(sampler,two,draft,UINT32_MAX,out)); n[out[0]]++;}
    const double sum=1+std::exp(1.0)+std::exp(2.0);
    check(kept==n[1] && std::abs(kept/200000.0-std::exp(1.0)/sum)<0.005,"kept as often as it is likely");
    check(std::abs(double(n[2])/n[0]-std::exp(2.0))<0.25,"after a miss the others in proportion");
    // the stop token ends the step, whatever was proposed after it
    Sampler best;
    Ids out;
    check(choose(best,std::vector<std::vector<float>>{{0,1},{0,1}},Ids{1},1,out)==0 && out==Ids{1},"nothing after the stop token");
    for(size_t room:{size_t(1),size_t(3),size_t(5)}) {
        double k;
        const double d=distance(right,room,room+10,k);
        std::printf("lookup: %zu drafts, %.2f kept an answer, chi-square %.2f standard deviations off\n",room,k,d);
        check(k>0.3 && std::abs(d)<4,"the model's distribution");
    }
    double k;
    const double plain=distance(drafts_off,0,20,k),wrong=distance(again,3,21,k);
    std::printf("lookup: no drafts %.2f, a wrong rule %.2f\n",plain,wrong);
    check(std::abs(plain)<4 && wrong>20,"the test tells a wrong rule from the right one");
    // the same random numbers: the same text with and without drafts, for every way of sampling
    size_t all=0;
    for(uint64_t seed=1;seed<3000;seed++) {
        Sampling s{seed%4*0.4f,seed%3?1.0f:0.8f,seed%5?0.0f:1.5f,seed%2?size_t(0):size_t(4),seed};
        Sampler a(s),b(s),c(s);
        const Ids prompt{0,1,2,3,4,5,2,1,uint32_t(seed%6),3,5,uint32_t(seed%5)};
        size_t none=0;
        const uint32_t stop=seed%7?UINT32_MAX:4;
        const auto text=answer(a,prompt,40,drafts_off,0,stop,none);
        check(text==answer(b,prompt,40,right,3,stop,all) && text==answer(c,prompt,40,right,5,stop,all),"the same text with drafts");
    }
    check(all>10000,"drafts were kept");
}
int main() {
    index();
    requests();
    sizes();
    acceptance();
    std::puts("lookup: ok");
}
