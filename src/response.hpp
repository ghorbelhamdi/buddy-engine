// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api.hpp"
#include "mcpm/calls.hpp"
#include <ctime>

namespace buddy::service {
using Send=std::function<void(const std::string&)>;
inline std::string dump(const Json& value) {
    return value.dump(-1,' ',false,Json::error_handler_t::replace);
}

class Reply {
    const Request& req;
    const Plan& plan;
    Send send;
    // A tool call leaves only whole (decode_calls). What the model writes of it
    // goes here meanwhile, piece by piece, for a client that wants to show it.
    std::function<void(View)> draft;
    std::string id;
    Json base;
    const bool lines;        // the model's format puts line breaks around the parts of an answer (MiniCPM5)
    bool thinking,tool=false,stopped=false,opening=false;
    std::string pending,plain,reasoning;
    std::string dropped;     // a line break before the first call: part of the format if the calls are good
    size_t produced=0,shown=0;

    void chunk(Json delta,const Json& finish=nullptr) {
        if(!send) return;
        auto event=base;
        event["choices"]=Json::array({{{"index",0},{"delta",std::move(delta)},{"finish_reason",finish}}});
        if(req.include_usage) event["usage"]=nullptr;
        send(dump(event));
    }
    void append(View piece) {
        if(piece.empty()) return;
        (thinking?reasoning:plain)+=piece;
        if(send) chunk({{thinking?"reasoning_content":"content",std::string(piece)}});
    }
    // Hold characters which could form a marker across BPE pieces.
    static size_t partial(View s,View marker) {
        for(size_t n=std::min(s.size(),marker.size()-1);n>0;n--)
            if(s.ends_with(marker.substr(0,n))) return n;
        return 0;
    }
    static size_t boundary(View s,size_t end) {
        if(!end) return 0;
        size_t pos=end-1;
        while(pos && end-pos<4 && (uint8_t(s[pos])&0xc0)==0x80) --pos;
        auto lead=uint8_t(s[pos]);
        size_t width=lead>=240?4:lead>=224?3:lead>=192?2:1;
        return pos+width>end?pos:end;
    }
    bool feed(View piece) {
        ++produced;
        size_t previous=pending.size();
        pending+=piece;
        size_t stop_at=View::npos,held=0;
        for(auto& stop:req.stops) {
            auto pos=pending.find(stop,previous>stop.size()?previous-stop.size():0);
            stop_at=std::min(stop_at,pos);
            held=std::max(held,partial(pending,stop));
        }
        if(stop_at!=View::npos) {
            pending.resize(stop_at);
            stopped=true;
            held=0;
        }
        while(!tool) {
            auto visible=View(pending).substr(0,pending.size()-held);
            if(opening) {
                // The empty line after the thinking belongs to neither part.
                const auto n=std::min(visible.size(),visible.find_first_not_of('\n'));
                pending.erase(0,n);
                visible=View(pending).substr(0,pending.size()-held);
                if(!visible.empty()) opening=false;
            }
            View marker=thinking?"</think>":lines?minicpm5::call_marker:"<tool_call>";
            bool detect=thinking || !req.functions.empty();
            auto pos=detect?visible.find(marker):View::npos;
            if(pos!=View::npos) {
                auto text=visible.substr(0,pos);
                while(lines && text.ends_with('\n') && (thinking || dropped.empty())) {
                    text.remove_suffix(1);
                    if(!thinking) dropped="\n";
                }
                append(text);
                if(!thinking) {
                    pending.erase(0,pos);
                    tool=true;
                    break;
                }
                pending.erase(0,pos+marker.size());
                thinking=false;
                opening=lines;
                continue;
            }
            size_t n=visible.size()-(detect?partial(visible,marker):0);
            while(lines && detect && n && visible[n-1]=='\n') --n;   // (not known yet whose line break it is)
            n=boundary(visible,n);
            append(visible.substr(0,n));
            pending.erase(0,n);
            break;
        }
        if(tool && draft) {
            size_t n=boundary(pending,pending.size()-held);
            if(n>shown) {draft(View(pending).substr(shown,n-shown)); shown=n;}
        }
        return !stopped;
    }
public:
    Reply(const Request& request,const Plan& job,std::string name,std::string identifier,Send sender,
          std::function<void(View)> drafts={})
        :req(request),plan(job),send(std::move(sender)),draft(std::move(drafts)),id(std::move(identifier)),
         lines(req.family==Family::minicpm5),thinking(req.chat.effort!="off") {
        base={{"id","chatcmpl-"+id},{"object",send?"chat.completion.chunk":"chat.completion"},
              {"created",std::time(nullptr)},{"model",std::move(name)}};
    }
    Json run(const Check& check,const Check& completed={}) {
        chunk({{"role","assistant"}});
        bool eos=plan.run([&](View piece){return feed(piece);},check);
        if(completed && !plan.remember) completed();
        bool complete=eos || stopped;
        Json calls;
        Message answer;
        if(tool && complete) calls=(lines?minicpm5::decode_calls:decode_calls)(pending,req.functions,id,plan.remember && eos?&answer:nullptr);
        if(plan.remember) {
            if(eos && !calls.empty()) {
                answer.role="assistant"; answer.content=plain; answer.reasoning=reasoning;
                plan.remember(req.chat,std::move(answer));
            }
            if(completed) completed();
        }
        if(calls.empty()) append(dropped+pending);
        else if(send) {
            for(size_t i=0;i<calls.size();i++) calls[i]["index"]=i;
            chunk({{"tool_calls",calls}});
        }
        std::string finish=!calls.empty()?"tool_calls":complete?"stop":"length";
        chunk(Json::object(),finish);
        auto count=produced+size_t(eos);
        base["usage"]={{"prompt_tokens",plan.prompt},{"completion_tokens",count},
                       {"total_tokens",plan.prompt+count}};
        if(send) {
            base["choices"]=Json::array();
            if(req.include_usage) send(dump(base));
            send("[DONE]");
        } else {
            Json message={{"role","assistant"},{"content",plain}};
            if(!reasoning.empty()) message["reasoning_content"]=reasoning;
            if(!calls.empty()) {
                if(plain.empty()) message["content"]=nullptr;
                message["tool_calls"]=std::move(calls);
            }
            base["choices"]=Json::array({{{"index",0},{"message",std::move(message)},{"finish_reason",finish}}});
        }
        return std::move(base);
    }
};
}
