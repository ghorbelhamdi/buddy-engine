// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "chat.hpp"
#include "tokenizer.hpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>

namespace buddy::service {
// The start of the line holding BUDDY_SYSTEM_CACHE_CUT's text in the system prompt (0: not found). Several texts,
// one a line: the one found first in the prompt counts (Buddy: OpenCode's date line, then the chat's folder).
inline size_t marker_cut(const Tokenizer& tokenizer,std::span<const uint32_t> ids) {
    const char* markers=std::getenv("BUDDY_SYSTEM_CACHE_CUT");
    if(!markers || !*markers) return 0;
    std::string text;
    std::vector<size_t> starts;
    for(auto id:ids) {starts.push_back(text.size()); text+=tokenizer.piece(id);}
    auto at=std::string::npos;
    for(View rest=markers;!rest.empty();) {
        auto end=rest.find('\n');
        View marker=rest.substr(0,end);
        rest=end==View::npos?View{}:rest.substr(end+1);
        if(marker.empty()) continue;
        at=std::min(at,text.find(marker));
    }
    if(at==std::string::npos) return 0;
    size_t t=size_t(std::upper_bound(starts.begin(),starts.end(),at)-starts.begin());   // tokens before the marker...
    size_t cut=t ? t-1 : 0;                                                                // ...its first token
    while(cut>0 && tokenizer.piece(ids[cut-1]).find('\n')==std::string::npos) --cut;
    return cut;
}
// BUDDY_PROMPT_LOG: one line per request with the prompt's shape (token counts, tool names, message sizes; never
// their text), to see what makes a prompt long. The file keeps the last 200 lines.
inline void log_prompt(const Chat& chat,const Shard& main,const Tokenizer& tokenizer,size_t total,size_t system) {
    const char* path=std::getenv("BUDDY_PROMPT_LOG");
    if(!path || !*path) return;
    auto encode=[&](const Prompt& prompt) {return tokenizer.encode(prompt.text,true,prompt.content);};
    std::string line=std::to_string(std::time(nullptr))+" total="+std::to_string(total)+" system="+std::to_string(system);
    Chat tools_only;
    tools_only.schemas=chat.schemas;
    tools_only.effort=chat.effort;
    line+=" cut="+std::to_string(marker_cut(tokenizer,encode(chat.render(main,true))));
    line+=" tools_block="+std::to_string(encode(tools_only.render(main,true)).size());
    line+=" tools="+std::to_string(chat.schemas.size())+":";
    for(size_t i=0;i<chat.schemas.size();i++) {
        auto& schema=chat.schemas[i];
        // (the name the request's parser read, never one searched for in the schema's text)
        auto name=i<chat.names.size() && !chat.names[i].empty()?chat.names[i].substr(0,64):std::string("?");
        for(auto& ch:name) if(static_cast<unsigned char>(ch)<0x20 || ch=='\\') ch='?';   // (one line, whatever a name holds)
        line+=name+"("+std::to_string(schema.size())+"),";
    }
    line+=" messages=";
    for(auto& m:chat.messages) line+=m.role+"("+std::to_string(m.content.size())+"),";
    std::vector<std::string> keep;
    {
        std::ifstream in(path);
        for(std::string l;std::getline(in,l);) keep.push_back(std::move(l));
    }
    if(keep.size()>199) keep.erase(keep.begin(),keep.end()-199);
    if(FILE* f=std::fopen(path,"w")) {
        for(auto& k:keep) std::fprintf(f,"%s\n",k.c_str());
        std::fprintf(f,"%s\n",line.c_str());
        std::fclose(f);
    }
}
}
