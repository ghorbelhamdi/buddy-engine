// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace buddy {
// Lookup drafts: when the last tokens already stand earlier in the context (the prompt or the answer), the tokens that
// followed them there are proposed as the next ones. For copied and edited code, tool calls and quotes.
// Every token is filed under its last 'shortest' tokens; places filed alike are chained, the newest first.
class Lookup {
public:
    static constexpr size_t longest=32,tries=64;   // compared tokens back, places looked at
    // shortest: 8, from a simulation on 137,000 written tokens. Shorter matches are wrong too often in prose and thinking.
    explicit Lookup(size_t shortest=8):shortest(shortest),heads(size_t(1)<<16) {}

    size_t size() const {return ids.size();}
    void add(uint32_t id) {
        ids.push_back(id);
        older.push_back(0);
        if(ids.size()<shortest) return;
        auto& head=heads[key(ids.size())];
        older.back()=head;
        head=uint32_t(ids.size());
    }
    // Keeps the first n tokens: the newest place leads its chain, so taking places off in reverse restores every chain.
    void cut(size_t n) {
        while(ids.size()>n) {
            if(ids.size()>=shortest) heads[key(ids.size())]=older.back();
            ids.pop_back(); older.pop_back();
        }
    }
    // The context is now these tokens and 'last'. Only what differs from before is filed again.
    void follow(std::span<const uint32_t> history,uint32_t last) {
        const size_t n=std::min(ids.size(),history.size());
        cut(size_t(std::mismatch(ids.begin(),ids.begin()+ptrdiff_t(n),history.begin()).first-ids.begin()));
        for(auto id:history.subspan(ids.size())) add(id);
        add(last);
    }
    // Up to 'most' tokens after the last one, none from 'stop' on; empty without a match. The place with the longest
    // match counts, of equal ones the newest.
    std::vector<uint32_t> propose(size_t most,uint32_t stop=UINT32_MAX) const {
        std::vector<uint32_t> out;
        const size_t n=ids.size();
        if(n<=shortest) return out;
        size_t from=0,best=shortest-1;
        uint32_t at=older.back();
        for(size_t t=0;at && t<tries && best<longest;t++,at=older[at-1]) {
            size_t same=0;
            while(same<at && same<longest && ids[at-1-same]==ids[n-1-same]) ++same;
            if(same>best) {best=same; from=at;}
        }
        if(!from) return out;
        // (a place near the end runs into the proposed tokens themselves: a repeated piece goes on repeating)
        for(size_t i=from;out.size()<most;i++) {
            const uint32_t id=i<n?ids[i]:out[i-n];
            if(id==stop) break;
            out.push_back(id);
        }
        return out;
    }

private:
    size_t key(size_t end) const {   // of the 'shortest' tokens before 'end'
        uint64_t h=0;
        for(size_t i=end-shortest;i<end;i++) h=(h^ids[i])*0x9E3779B97F4A7C15ull;
        return size_t(h>>48);
    }
    size_t shortest;
    std::vector<uint32_t> ids,older,heads;   // places count from 1 (the tokens up to and with it), 0: none
};
}
