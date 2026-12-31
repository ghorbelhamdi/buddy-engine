// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gguf.hpp"
#include <queue>
#include <unordered_map>
#include <tuple>

namespace buddy {
class Tokenizer {
    using Id=uint32_t;
    static constexpr Id missing=UINT32_MAX;
    std::unordered_map<std::string,Id> ids;
    std::vector<std::string> pieces;
    std::unordered_map<uint64_t,std::pair<Id,Id>> merges;
    std::vector<Id> special;
    std::array<Id,256> bytes{};
    std::array<int,512> reverse{};
    Family kind_of;
    std::vector<Id> ends;                  // tokens that end an answer, the one that closes a turn first
    std::array<bool,256> marker_start{};   // the first bytes of control tokens

    static unsigned rune(View s,size_t& pos) {
        unsigned a=uint8_t(s[pos++]);
        if(a<128) return a;
        require(a>=194 && a<=244,"bad UTF-8 lead");
        int n=(a<224?1:a<240?2:3);
        unsigned v=a & (63>>n);
        for(int i=0;i<n;++i) {
            require(pos<s.size() && (s[pos]&192)==128,"bad UTF-8 tail");
            v=v*64+(s[pos++]&63);
        }
        require(v<=0x10ffff && !(v>=0xd800 && v<0xe000) &&
                (n<2 || v>=2048) && (n<3 || v>=65536),"invalid codepoint");
        return v;
    }
    static int kind(unsigned code) {
        struct Range {unsigned start; int cls;};
        static constexpr Range ranges[]={
#include "unicode.inc"
        };
        return (std::upper_bound(std::begin(ranges),std::end(ranges),code,
            [](unsigned x,Range r){return x<r.start;})-1)->cls;
    }
    std::string raw(View s) const {
        std::string out;
        for(size_t p=0;p<s.size();) {
            unsigned c=rune(s,p);
            require(c<reverse.size() && reverse[c]>=0,"unknown byte alphabet");
            out+=char(reverse[c]);
        }
        return out;
    }
    static uint64_t pairkey(Id a,Id b) {return (uint64_t(a)<<32)|b;}

    void segment(View s,std::vector<Id>& out) const {
        auto exact=ids.find(std::string(s));
        if(exact!=ids.end()) { out.push_back(exact->second); return; }
        // A live node keeps the first byte index of its merged span.
        struct Node { Id id; size_t prev,next; };
        using Event=std::tuple<Id,size_t,size_t,Id>;
        std::priority_queue<Event,std::vector<Event>,std::greater<Event>> q;
        std::vector<Node> nodes;
        size_t n=s.size();
        nodes.reserve(n);
        for(size_t i=0;i<n;++i) nodes.push_back({bytes[uint8_t(s[i])],i?i-1:n,i+1});
        auto offer=[&](size_t i) {
            if(i==n || nodes[i].next==n) return;
            size_t j=nodes[i].next;
            auto hit=merges.find(pairkey(nodes[i].id,nodes[j].id));
            if(hit!=merges.end()) q.emplace(hit->second.first,i,j,hit->second.second);
        };
        for(size_t i=0;i<n;++i) offer(i);
        while(!q.empty()) {
            auto [rank,i,j,id]=q.top(); q.pop();
            if(nodes[i].next!=j || nodes[i].id==missing || nodes[j].id==missing) continue;
            auto it=merges.find(pairkey(nodes[i].id,nodes[j].id));
            if(it==merges.end() || it->second.first!=rank) continue;
            nodes[i].id=id;
            nodes[j].id=missing;
            nodes[i].next=nodes[j].next;
            if(nodes[i].next<n) nodes[nodes[i].next].prev=i;
            offer(nodes[i].prev); offer(i);
        }
        for(auto& node:nodes) if(node.id!=missing) out.push_back(node.id);
    }

    // MiniCPM5 cuts the digits of a text into threes from the left, before anything else, and each part between them is
    // split as a text of its own.
    void regular(View s,std::vector<Id>& out) const {
        if(kind_of==Family::qwen4) return words(s,out);
        size_t start=0,run=0;   // of the part being read, and the digits it begins with
        for(size_t p=0;p<s.size();) {
            const size_t at=p;
            const bool digit=kind(rune(s,p))==3;
            if(run==3 || (run && !digit) || (!run && digit)) {
                if(at>start) words(s.substr(start,at-start),out);
                start=at;
                run=0;
            }
            if(digit) ++run;
        }
        if(start<s.size()) words(s.substr(start),out);
    }
    void words(View s,std::vector<Id>& out) const {
        const bool marks=kind_of==Family::qwen4;   // combining marks belong to words, else they are like punctuation
        std::vector<size_t> offsets;
        std::vector<int> k;
        for(size_t p=0;p<s.size();) {
            offsets.push_back(p);
            const int c=kind(rune(s,p));
            k.push_back(c==2 && !marks?0:c);
        }
        offsets.push_back(s.size());
        size_t n=k.size();
        k.insert(k.end(),3,-1);
        auto word=[&](size_t i){return k[i]==1 || k[i]==2;};
        for(size_t i=0;i<n;) {
            size_t j=i;
            if(s[offsets[i]]=='\'') {
                for(View suffix:{"s","t","re","ve","m","ll","d"}) {
                    size_t p=offsets[i]+1;
                    bool match=p+suffix.size()<=s.size();
                    for(char c:suffix) if(!match || (s[p++]|32)!=c) {match=false;break;}
                    if(match) {j=i+1+suffix.size();break;}
                }
                // (the long s is an s to a rule that ignores case)
                if(!marks && j==i && s.substr(offsets[i]+1).starts_with("\u017f")) j=i+2;
            }
            if(j==i) {
                if(word(i) || ((k[i]==0 || k[i]==4) && word(i+1))) {
                    j=i+1;
                    while(word(j)) ++j;
                } else if(k[i]==3) {
                    ++j;
                    while(!marks && k[j]==3) ++j;
                }
                else if(k[i]==0 || (s[offsets[i]]==' ' && k[i+1]==0)) {
                    j=i+1;
                    while(k[j]==0) ++j;
                    while(k[j]==5) ++j;
                } else {
                    size_t last_nl=i;
                    while(k[j]>=4) {if(k[j]==5) last_nl=j+1; ++j;}
                    if(last_nl!=i) j=last_nl;
                    else if(j<n && j>i+1) --j;
                }
            }
            segment(s.substr(offsets[i],offsets[j]-offsets[i]),out);
            i=j;
        }
    }
public:
    explicit Tokenizer(const Shard& shard):kind_of(family(shard)) {
        auto& m=shard.meta;
        require(m.at("tokenizer.ggml.pre").text()==(kind_of==Family::qwen4?"qwen4":"minicpm5"),"wrong pretokenizer");
        reverse.fill(-1); bytes.fill(missing);
        int next=256;
        for(int b=0;b<256;++b) {
            bool direct=(b>=33 && b<=126)||(b>=161 && b<=172)||b>=174;
            reverse[direct?b:next++]=b;
        }
        auto& vocab=m.at("tokenizer.ggml.tokens").strings;
        auto& types=m.at("tokenizer.ggml.token_type");
        require(types.count==vocab.size(),"wrong number of token types");
        ids.reserve(vocab.size());
        for(Id i=0;i<vocab.size();i++) {
            if(types.number(i)==1) {
                auto p=raw(vocab[i]);
                if(p.size()==1) bytes[uint8_t(p[0])]=i;
                ids.emplace(p,i);
                pieces.push_back(std::move(p));
            } else {
                pieces.emplace_back(vocab[i]);
                if(!vocab[i].empty() && (types.number(i)==3 || types.number(i)==4)) special.push_back(i);
            }
        }
        for(Id i:bytes) require(i!=missing,"incomplete byte vocabulary");
        if(auto eos=m.find("tokenizer.ggml.eos_token_id");eos!=m.end()) ends.push_back(Id(eos->second.number()));
        if(kind_of==Family::minicpm5) {
            // The file names only the end of a text; a turn ends with a marker of its own.
            auto turn=std::find_if(special.begin(),special.end(),[&](Id i){return pieces[i]=="<|im_end|>";});
            require(turn!=special.end(),"missing end of turn");
            if(std::ranges::find(ends,*turn)==ends.end()) ends.insert(ends.begin(),*turn);
            for(Id i:special) marker_start[uint8_t(pieces[i][0])]=true;
        } else marker_start['<']=true;
        std::sort(special.begin(),special.end(),[&](Id a,Id b){return pieces[a].size()>pieces[b].size();});
        auto& rules=m.at("tokenizer.ggml.merges").strings;
        merges.reserve(rules.size());
        for(Id rank=0;rank<rules.size();++rank) {
            auto s=rules[rank];
            auto p=s.find(' ');
            require(p!=View::npos,"invalid BPE pair");
            auto a=raw(s.substr(0,p)), b=raw(s.substr(p+1));
            auto ia=ids.find(a), ib=ids.find(b), both=ids.find(a+b);
            if(ia!=ids.end() && ib!=ids.end() && both!=ids.end())
                merges.emplace(pairkey(ia->second,ib->second),std::pair{rank,both->second});
        }
    }
    View piece(Id id) const {return pieces.at(id);}
    bool ends_answer(Id id) const {return std::ranges::find(ends,id)!=ends.end();}
    Id turn_end() const {
        require(!ends.empty(),"missing end token");
        return ends.front();
    }
    // specials: markers in the text become control tokens, except in the ranges of ordinary (in order, as begin and
    // end offsets). A text without markers there gives the same tokens with and without those ranges.
    std::vector<Id> encode(View text,bool specials,std::span<const std::pair<size_t,size_t>> ordinary={}) const {
        std::vector<Id> out;
        size_t start=0;
        if(specials) {
            for(size_t i=0;i<text.size();) {
                while(!ordinary.empty() && ordinary.front().second<=i) ordinary=ordinary.subspan(1);
                if(!ordinary.empty() && ordinary.front().first<=i) {i=ordinary.front().second;continue;}
                auto rest=text.substr(i,(ordinary.empty()?text.size():ordinary.front().first)-i);
                Id hit=missing;
                if(marker_start[uint8_t(text[i])]) for(auto id:special) {
                    if(rest.starts_with(pieces[id])) { hit=id; break; }
                }
                if(hit==missing) {++i;continue;}
                regular(text.substr(start,i-start),out);
                out.push_back(hit);
                start=i+=pieces[hit].size();
            }
        }
        regular(text.substr(start),out);
        return out;
    }
};
}
