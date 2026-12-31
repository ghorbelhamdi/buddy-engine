// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../chat.hpp"
#include <cstdlib>

namespace buddy {
// Where the line begins that holds the first of BUDDY_SYSTEM_CACHE_CUT's texts (one a line; as service::marker_cut finds it).
inline size_t own_details(View text) {
    const char* markers=std::getenv("BUDDY_SYSTEM_CACHE_CUT");
    auto at=View::npos;
    for(View rest=markers?markers:"";!rest.empty();) {
        const auto end=rest.find('\n');
        const View marker=rest.substr(0,end);
        rest=end==View::npos?View{}:rest.substr(end+1);
        if(!marker.empty()) at=std::min(at,text.find(marker));
    }
    if(at==View::npos || at==0) return View::npos;
    const auto line=text.rfind('\n',at-1);
    return line==View::npos?View::npos:line+1;
}
// MiniCPM5's chat format, the text its own template gives. Two things the template leaves to its caller are done here:
// "developer" is a system message, and tool results are put in the order of the calls when all their ids are known,
// because the text holds neither ids nor names. Arguments arrive as text (see Call): a string as it is, the rest as JSON.
inline Prompt Chat::minicpm5(const Shard& shard,bool prefix_only,AssistantEnd* end) const {
    auto lead=[](View s) {return s.substr(std::min(s.size(),s.find_first_not_of('\n')));};
    auto tail=[](View s) {return s.substr(0,s.find_last_not_of('\n')+1);};
    auto role=[](const Message& m) {return m.role=="developer"?std::string("system"):m.role;};
    Prompt out{"<s>"};
    const bool titled=!messages.empty() && role(messages[0])=="system";
    if(titled || !schemas.empty()) out+="<|im_start|>system\n";
    if(!schemas.empty()) {
        auto j=shard.meta.at("tokenizer.chat_template").text();
        auto tools=[&] {
            literal(out,j,"# Tools\\n\\nYou are provided",'"');
            for(auto& schema:schemas) {out+="\n"; out.add(schema);}
            literal(out,j,"\\n</tools>\\n\\nTool usage guidelines:");
        };
        constexpr View place="<tool_def_sep>";   // where a system message wants them
        View text=titled?View(messages[0].content):View{};
        // Without it they come last, and then no other chat could go on from a saved state of them when a chat's own details
        // stand before them: so they go in front of the line where those begin (BUDDY_SYSTEM_CACHE_CUT), as a system
        // message with the mark there would have it.
        const auto own=text.find(place)==View::npos?own_details(text):View::npos;
        if(own!=View::npos) {
            out.add(text.substr(0,own));
            out+="\n";
            tools();
            out+="\n\n";
            out.add(text.substr(own));
        } else if(text.find(place)==View::npos) {
            out.add(text);
            if(titled) out+="\n\n";
            tools();
        } else for(;;) {
            const auto at=text.find(place);
            out.add(text.substr(0,at));
            if(at==View::npos) break;
            tools();
            text.remove_prefix(at+place.size());
        }
    } else if(titled) out.add(messages[0].content);
    if(titled || !schemas.empty()) out+="<|im_end|>\n";

    std::map<std::string,size_t> order;
    for(size_t i=titled;i<messages.size();) {
        auto& m=messages[i++];
        const auto who=role(m);
        if(prefix_only && who!="system") return out;
        if(who=="tool") {
            std::vector<const Message*> replies{&m};
            while(i<messages.size() && messages[i].role=="tool") replies.push_back(&messages[i++]);
            if(std::ranges::all_of(replies,[&](auto r){return order.contains(r->reply_to);}))
                std::ranges::stable_sort(replies,{},[&](auto r){return order.at(r->reply_to);});
            out+="<|im_start|>user";
            for(auto r:replies) {out+="\n<tool_response>\n"; out.add(r->content); out+="\n</tool_response>";}
            out+="<|im_end|>\n";
            continue;
        }
        require(who=="system" || who=="user" || who=="assistant","invalid message role");
        out+="<|im_start|>"+who+"\n";
        if(who!="assistant") {
            out.add(m.content);
            out+="<|im_end|>\n";
            continue;
        }
        View reasoning=m.reasoning,content=m.content;
        constexpr View open="<think>",close="</think>";
        if(reasoning.empty()) if(const auto first=content.find(close);first!=View::npos) {
            // Thinking that came inside the text.
            reasoning=tail(content.substr(0,first));
            if(auto at=reasoning.rfind(open);at!=View::npos) reasoning.remove_prefix(at+open.size());
            content=lead(content.substr(content.rfind(close)+close.size()));
        }
        if(!reasoning.empty() || content.find(open)==View::npos) {
            out+="<think>\n"; out.add(tail(lead(reasoning))); out+="\n</think>\n\n"; out.add(lead(content));
        } else out.add(content);
        order.clear();
        bool line=!content.empty();
        for(auto& call:m.calls) {
            if(!call.id.empty()) order.emplace(call.id,order.size());
            if(line) out+="\n";
            line=true;
            out+="<function name=\""; out.add(call.name); out+="\">";
            for(auto& [key,value]:call.args) {
                const bool wrapped=value.find_first_of("<&\n")!=std::string::npos;
                out+="<param name=\""; out.add(key); out+="\">";
                if(wrapped) out+="<![CDATA[";
                out.add(value);
                if(wrapped) out+="]]>";
                out+="</param>";
            }
            out+="</function>";
        }
        if(end && i==end->index+1) end->offset=out.text.size();
        out+="<|im_end|>\n";
    }
    if(prefix_only) return out;
    out+=effort=="off"?"<|im_start|>assistant\n<think>\n\n</think>\n\n":"<|im_start|>assistant\n<think>\n";
    return out;
}
}
