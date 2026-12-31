// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gguf.hpp"
#include "sample.hpp"

namespace buddy {
// Text chat interface. Tools and non-string argument values arrive serialized
// in insertion order, with the same JSON spacing as the model template.
struct Call {
    bool operator==(const Call&) const = default;
    std::string id, name;
    std::vector<std::pair<std::string,std::string>> args;
};
struct Message {
    bool operator==(const Message&) const = default;
    std::string role, content, reasoning, reply_to;
    std::vector<Call> calls;
};
// A rendered prompt. Only the template's own text may hold markers: the ranges listed in content (in order, as
// begin and end offsets) are what messages, tool results and tool definitions say, and stay ordinary text.
struct Prompt {
    std::string text;
    std::vector<std::pair<size_t,size_t>> content{};
    Prompt& operator+=(View s) {text+=s; return *this;}
    void add(View s) {
        if(!s.empty()) content.emplace_back(text.size(),text.size()+s.size());
        text+=s;
    }
    Prompt from(size_t offset) const {
        Prompt out{text.substr(offset)};
        for(auto [begin,end]:content) if(end>offset) out.content.emplace_back(std::max(begin,offset)-offset,end-offset);
        return out;
    }
};
struct Chat {
    std::vector<std::string> schemas;
    std::vector<std::string> names;   // the tools' names, one a schema (for the prompt log; "" when not known)
    std::vector<Message> messages;
    std::string effort="high";
    Sampling sampling;   // how the answer's tokens are chosen (see api::Request)

    static std::string trim(View s) {
        auto i=s.find_first_not_of(" \t\r\n");
        if(i==View::npos) return {};
        return std::string(s.substr(i,s.find_last_not_of(" \t\r\n")-i+1));
    }
    // Copy the template's own text from prefix to the closing quote, as it reads in the loaded model.
    static void literal(Prompt& out,View j,View prefix,char quote='\'') {
        size_t start=j.find(prefix);
        require(start!=View::npos,"unsupported tool template");
        auto end=j.find(quote,start);
        require(end!=View::npos,"unterminated tool template");
        for(size_t i=start;i<end;++i) {
            if(j[i]=='\\' && j[i+1]=='n') {out+="\n";++i;}
            else out+=j.substr(i,1);
        }
    }
    // Byte offset just before a particular assistant message's end token.
    struct AssistantEnd {size_t index,offset=0;};
    Prompt render(const Shard& shard,bool prefix_only=false,AssistantEnd* end=nullptr) const {
        require(effort=="off" || effort=="low" || effort=="high" || effort=="xhigh","bad effort");
        if(family(shard)==Family::minicpm5) return minicpm5(shard,prefix_only,end);
        Prompt out{"<|im_start|>system\nReasoning effort is set to "+effort+"."};
        if(!schemas.empty()) {
            // Recover the literal tool instructions from the loaded model.
            auto j=shard.meta.at("tokenizer.chat_template").text();
            out+="\n\n";
            literal(out,j,"# Tools\\n");
            for(auto& schema:schemas) {out.add(schema); out+="\n";}
            literal(out,j,"</tools>\\n");
            literal(out,j,"<tool_call>\\n<function={function-name}>");
        }
        out+="<|im_end|>\n";
        std::map<std::string,size_t> order;
        for(size_t i=0;i<messages.size();) {
            auto& m=messages[i++];
            auto role=m.role=="developer" ? "system" : m.role;
            // Stop at the first conversation message. Never find the boundary
            // by searching user-provided strings for template delimiters.
            if(prefix_only && role!="system") return out;
            if(role=="tool") {
                std::vector<const Message*> replies{&m};
                while(i<messages.size() && messages[i].role=="tool") replies.push_back(&messages[i++]);
                if(std::all_of(replies.begin(),replies.end(),[&](auto r){return order.contains(r->reply_to);}))
                    std::stable_sort(replies.begin(),replies.end(),[&](auto a,auto b){
                        return order.at(a->reply_to)<order.at(b->reply_to);
                    });
                for(auto r:replies) {out+="<|im_start|>tool\n"; out.add(r->content); out+="\n<|im_end|>\n";}
                continue;
            }
            require(role=="system" || role=="user" || role=="assistant","invalid message role");
            out+="<|im_start|>"+role+"\n";
            if(role=="assistant") {
                order.clear();
                out+="<think>"; out.add(trim(m.reasoning)); out+="</think>"; out.add(trim(m.content));
                for(auto& call:m.calls) {
                    if(!call.id.empty()) order.emplace(call.id,order.size());
                    out+="<tool_call>\n<function="; out.add(call.name); out+=">\n";
                    for(auto& [key,value]:call.args) {
                        out+="<parameter="; out.add(key); out+=">\n"; out.add(value); out+="\n</parameter>\n";
                    }
                    out+="</function>\n</tool_call>";
                }
                if(end && i==end->index+1) end->offset=out.text.size();
            } else out.add(m.content);
            out+="<|im_end|>\n";
        }
        if(prefix_only) return out;
        out+="<|im_start|>assistant\n<think>";
        if(effort=="off") out+="</think>";
        return out;
    }
    Prompt minicpm5(const Shard& shard,bool prefix_only,AssistantEnd* end) const;   // mcpm/chat.hpp
};
}
#include "mcpm/chat.hpp"
