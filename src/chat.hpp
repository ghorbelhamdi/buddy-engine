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
    // Byte offset just before a particular assistant message's end token.
    struct AssistantEnd {size_t index,offset=0;};
    std::string render(const Shard& shard,bool prefix_only=false,AssistantEnd* end=nullptr) const {
        require(effort=="off" || effort=="low" || effort=="high" || effort=="xhigh","bad effort");
        std::string out="<|im_start|>system\nReasoning effort is set to "+effort+".";
        if(!schemas.empty()) {
            // Recover the literal tool instructions from the loaded model.
            auto j=shard.meta.at("tokenizer.chat_template").text();
            auto literal=[&](View prefix) {
                size_t start=j.find(prefix);
                require(start!=View::npos,"unsupported tool template");
                auto end=j.find('\'',start);
                require(end!=View::npos,"unterminated tool template");
                for(size_t i=start;i<end;++i) {
                    if(j[i]=='\\' && j[i+1]=='n') {out+='\n';++i;}
                    else out+=j[i];
                }
            };
            out+="\n\n";
            literal("# Tools\\n");
            for(auto& schema:schemas) out+=schema+"\n";
            literal("</tools>\\n");
            literal("<tool_call>\\n<function={function-name}>");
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
                for(auto r:replies) out+="<|im_start|>tool\n"+r->content+"\n<|im_end|>\n";
                continue;
            }
            require(role=="system" || role=="user" || role=="assistant","invalid message role");
            out+="<|im_start|>"+role+"\n";
            if(role=="assistant") {
                order.clear();
                out+="<think>"+trim(m.reasoning)+"</think>"+trim(m.content);
                for(auto& call:m.calls) {
                    if(!call.id.empty()) order.emplace(call.id,order.size());
                    out+="<tool_call>\n<function="+call.name+">\n";
                    for(auto& [key,value]:call.args)
                        out+="<parameter="+key+">\n"+value+"\n</parameter>\n";
                    out+="</function>\n</tool_call>";
                }
                if(end && i==end->index+1) end->offset=out.size();
            } else out+=m.content;
            out+="<|im_end|>\n";
        }
        if(prefix_only) return out;
        out+="<|im_start|>assistant\n<think>";
        if(effort=="off") out+="</think>";
        return out;
    }
};
}
