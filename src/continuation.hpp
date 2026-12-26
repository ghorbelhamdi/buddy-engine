// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "chat.hpp"
#include "tokenizer.hpp"

namespace buddy::service {
// One completed tool turn. Compare the structured answer sent to the client.
// Re-encoding its text can merge tokens the model emitted separately.
struct ToolTurn {
    Chat request;
    Message answer;

    const char* compare(const Chat& next) const {
        const size_t n=request.messages.size();
        if(next.effort!=request.effort || next.schemas!=request.schemas) return "template";
        if(next.messages.size()<n+2 || !std::equal(request.messages.begin(),request.messages.end(),next.messages.begin()))
            return "prior_messages";
        auto& m=next.messages[n];
        auto& tool=next.messages[n+1];
        if(m.role!="assistant" || tool.role!="tool" || m.calls.empty() || m.calls.size()!=answer.calls.size()) return "roles";
        if(Chat::trim(m.reasoning)!=Chat::trim(answer.reasoning)) return "reasoning";
        if(Chat::trim(m.content)!=Chat::trim(answer.content)) return "content";
        bool linked=false;
        for(size_t i=0;i<m.calls.size();i++) {
            auto& a=answer.calls[i];
            auto& b=m.calls[i];
            if(a.name!=b.name || a.id!=b.id) return "call";
            if(!b.id.empty() && tool.reply_to==b.id) linked=true;
            if(!std::is_permutation(a.args.begin(),a.args.end(),b.args.begin(),b.args.end())) return "arguments";
        }
        return linked?nullptr:"tool_id";
    }

    // The target may already contain the end token if the draft guessed it.
    // Always retain its exact prefix. Only the new suffix goes through the tokenizer.
    bool extend(const Chat& next,const Tokenizer& tokenizer,std::span<const uint32_t> history,uint32_t eos,
                const Prompt& suffix,size_t room,std::vector<uint32_t>& ids) const {
        if(history.empty() || !suffix.text.starts_with("<|im_end|>") || compare(next)) return false;
        if(history.size()<=ids.size() && std::equal(history.begin(),history.end(),ids.begin())) return false;
        auto tail=tokenizer.encode(suffix.text,true,suffix.content);
        if(tail.empty() || tail.front()!=eos) return false;
        size_t skip=history.back()==eos;
        if(tail.size()<=skip || history.size()+tail.size()-skip>room) return false;
        ids.assign(history.begin(),history.end());
        ids.insert(ids.end(),tail.begin()+skip,tail.end());
        return true;
    }
};

// Counts and categories only. No message text or token IDs in the log.
struct ReuseCheck {
    size_t history=0,common=0,canonical=0;
    bool warm=false,synced=false,same_bytes=false,extended=false;
    const char* turn="none";
    void inspect(const Tokenizer& tokenizer,std::span<const uint32_t> kept,
                 std::span<const uint32_t> ids,View text) {
        history=kept.size(); canonical=ids.size();
        common=size_t(std::ranges::mismatch(kept,ids).in1-kept.begin());
        for(auto id:kept) {
            auto piece=tokenizer.piece(id);
            if(!text.starts_with(piece)) return;
            text.remove_prefix(piece.size());
        }
        same_bytes=true;
    }
};
}
