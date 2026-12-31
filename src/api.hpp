// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "service.hpp"
#include "../vendor/json.hpp"
#include <optional>

namespace buddy::service {
using Json=nlohmann::ordered_json;
inline void expect(bool ok) {
    if(!ok) throw BadRequest("Invalid chat request");
}
inline Json parse(View s) {
    return Json::parse(s,[](int depth,Json::parse_event_t,Json&) {
        expect(depth<=64);
        return true;
    });
}
// Keep the template's spaces outside strings, including for nested values.
inline std::string spaced(const Json& value) {
    if(!value.is_structured()) return value.dump();
    std::string out=value.is_array()?"[":"{";
    for(auto i=value.begin();i!=value.end();++i) {
        if(i!=value.begin()) out+=", ";
        if(value.is_object()) out+=Json(i.key()).dump()+": ";
        out+=spaced(*i);
    }
    out+=value.is_array()?"]":"}";
    return out;
}
inline std::string content(const Json& value) {
    if(value.is_null()) return {};
    if(value.is_string()) return value.get<std::string>();
    expect(value.is_array());
    std::string out;
    for(auto& part:value) {
        expect(part.at("type")=="text");
        out+=part.at("text").get<std::string>();
    }
    return out;
}
inline Call read_call(std::string id,std::string name,const Json& args) {
    Call a{std::move(id),std::move(name),{}};
    for(auto i=args.begin();i!=args.end();++i)
        a.args.emplace_back(i.key(),i->is_string()?i->get<std::string>():spaced(*i));
    return a;
}
struct Request {
    Family family;
    Chat chat;
    Json functions=Json::object();
    bool stream=false,include_usage=false;
    size_t limit=512;
    std::vector<std::string> stops;

    explicit Request(const Json& b,Family model=Family::qwen4):family(model) {
        expect(b.is_object());
        stream=b.value("stream",false);
        if(b.contains("stream_options") && !b["stream_options"].is_null())
            include_usage=b.at("stream_options").value("include_usage",false);
        if(b.contains("n")) expect(b.at("n")==1);
        for(auto key:{"max_tokens","max_completion_tokens"}) if(b.contains(key) && !b.at(key).is_null()) {
            auto& v=b.at(key);
            expect(v.is_number_integer() && v>0 && v<=16384);
            limit=v.get<size_t>();
        }
        if(b.contains("stop") && !b["stop"].is_null()) {
            if(b["stop"].is_string()) stops.push_back(b["stop"].get<std::string>());
            else stops=b["stop"].get<std::vector<std::string>>();
            expect(stops.size()<=16);
            for(auto& stop:stops) expect(!stop.empty() && stop.size()<=256);
        }
        auto thinking=std::getenv("BUDDY_THINK");
        chat.effort=b.value("reasoning_effort",thinking && View(thinking)=="1"?"high":"off");
        if(chat.effort=="none") chat.effort="off";
        if(chat.effort=="medium") chat.effort="high";
        if(b.contains("chat_template_kwargs") && b["chat_template_kwargs"].contains("enable_thinking")) {
            bool think=b["chat_template_kwargs"].at("enable_thinking").get<bool>();
            if(!think) chat.effort="off";
            else if(chat.effort=="off") chat.effort="high";
        }
        expect(chat.effort=="off" || chat.effort=="low" || chat.effort=="high" || chat.effort=="xhigh");
        // Qwen4's recommended sampling (its model card): thinking 1.0 / 0.95 / 20, no thinking 0.7 / 0.80 / 20 with a
        // presence penalty of 1.5. A client's own values come first, as in the OpenAI API.
        bool thinks=chat.effort!="off";
        auto& sp=chat.sampling;
        sp.temperature=thinks?1.0f:0.7f;
        sp.top_p=thinks?0.95f:0.80f;
        sp.top_k=20;
        sp.presence=thinks?0.0f:1.5f;
        // MiniCPM5's model card asks for the same, except that its thinking has no top_k.
        if(family==Family::minicpm5 && thinks) sp.top_k=0;
        auto number=[&](const char* key,double lo,double hi,auto& into) {
            if(!b.contains(key) || b.at(key).is_null()) return;
            expect(b.at(key).is_number());
            double v=b.at(key).get<double>();
            expect(v>=lo && v<=hi);
            into=static_cast<std::remove_reference_t<decltype(into)>>(v);
        };
        number("temperature",0,2,sp.temperature);
        number("top_p",0,1,sp.top_p);
        number("top_k",0,1000,sp.top_k);
        number("presence_penalty",-2,2,sp.presence);
        if(b.contains("seed") && !b.at("seed").is_null()) {
            expect(b.at("seed").is_number_integer());
            sp.seed=b.at("seed").get<uint64_t>();
        }
        if(sp.top_p<=0) sp.temperature=0;   // (nothing left to draw from: the most likely token)
        auto choice=b.value("tool_choice","auto");
        expect(choice=="auto" || choice=="none");
        if(choice=="auto" && b.contains("tools") && !b["tools"].is_null()) {
            expect(b["tools"].is_array() && b["tools"].size()<=512);
            for(auto& t:b["tools"]) {
                expect(t.at("type")=="function");
                auto& f=t.at("function");
                auto name=f.at("name").get<std::string>();
                expect(!name.empty() && !functions.contains(name));
                functions[name]=f.value("parameters",Json::object());
                auto& params=functions[name];
                expect(params.is_object());
                if(params.contains("properties")) {
                    auto& props=params.at("properties");
                    expect(props.is_object());
                    for(auto& prop:props) expect(prop.is_object());
                }
                if(params.contains("required")) expect(params.at("required").is_array());
                chat.schemas.push_back(spaced(t));
                chat.names.push_back(name);
            }
        }
        auto& messages=b.at("messages");
        expect(messages.is_array() && !messages.empty() && messages.size()<=4096);
        for(auto& m:messages) {
            Message msg;
            msg.role=m.at("role").get<std::string>();
            expect(msg.role=="system" || msg.role=="developer" || msg.role=="user" ||
                   msg.role=="assistant" || msg.role=="tool");
            if(m.contains("content")) msg.content=content(m.at("content"));
            if(m.contains("reasoning_content")) msg.reasoning=content(m.at("reasoning_content"));
            msg.reply_to=m.value("tool_call_id","");
            if(m.contains("tool_calls") && !m["tool_calls"].is_null()) {
                expect(msg.role=="assistant" && m["tool_calls"].is_array());
                for(auto& call:m["tool_calls"]) {
                    auto& f=call.at("function");
                    auto args=f.at("arguments");
                    if(args.is_string()) args=parse(args.get_ref<const std::string&>());
                    expect(args.is_object());
                    msg.calls.push_back(read_call(call.value("id",""),f.at("name").get<std::string>(),args));
                }
            }
            chat.messages.push_back(std::move(msg));
        }
    }
};

// A value written the way Python shows it, as JSON text: True, False, None and strings in single quotes. Models write
// these in calls although the prompt asks for JSON. What is neither comes out in a form that parse refuses.
inline std::string from_python(View s) {
    auto word=[](char c) {return std::isalnum(static_cast<unsigned char>(c)) || c=='_';};
    std::string out;
    for(size_t i=0;i<s.size();) {
        if(s[i]=='\'' || s[i]=='"') {
            const char quote=s[i++];
            out+='"';
            while(i<s.size() && s[i]!=quote) {
                if(s[i]=='\\' && i+1<s.size()) {
                    const char c=s[i+1];
                    if(c=='\'') out+=c;
                    else if(c=='x') out+="\\u00";
                    else (out+='\\')+=c;
                    i+=2;
                }
                else {
                    if(s[i]=='"') out+='\\';
                    out+=s[i++];
                }
            }
            if(i==s.size()) return {};
            out+='"';
            i++;
        }
        else if(word(s[i])) {
            const size_t from=i;
            while(i<s.size() && word(s[i])) i++;
            const auto w=s.substr(from,i-from);
            out+=w=="True"?"true":w=="False"?"false":w=="None"?"null":w;
        }
        else out+=s[i++];
    }
    return out;
}
inline bool fits(const Json& v,View type) {
    return type=="integer"?v.is_number_integer():type=="number"?v.is_number():type=="boolean"?v.is_boolean():
           type=="array"?v.is_array():type=="object"?v.is_object():type=="null" && v.is_null();
}
// The text of an argument as its property's type, or as one of its types. Nothing when it does not fit.
inline std::optional<Json> argument(const Json& schema,View raw) {
    std::vector<std::string> types{"string"};
    if(schema.contains("type")) {
        auto& t=schema.at("type");
        if(t.is_string()) types={t.get<std::string>()};
        else {
            if(!t.is_array()) return std::nullopt;
            types.clear();
            for(auto& one:t) {
                if(!one.is_string()) return std::nullopt;
                types.push_back(one.get<std::string>());
            }
        }
    }
    auto read=[&](View text)->std::optional<Json> {
        try {
            auto v=parse(text);
            for(auto& type:types) if(fits(v,type)) return v;
        } catch(const std::exception&) {}
        return std::nullopt;
    };
    std::optional<Json> v;
    const bool text=std::ranges::find(types,"string")!=types.end();
    if(!text || types.size()>1) {
        v=read(raw);
        if(!v) v=read(from_python(raw));
    }
    if(!v && text) v=Json(std::string(raw));
    if(!v) return std::nullopt;
    if(schema.contains("enum")) {
        auto& values=schema.at("enum");
        if(std::find(values.begin(),values.end(),*v)==values.end()) return std::nullopt;
    }
    return v;
}
inline void add_call(Json& calls,const std::string& id,const std::string& name,const Json& args,Message* answer) {
    auto call_id="call_"+id+"_"+std::to_string(calls.size());
    if(answer) answer->calls.push_back(read_call(call_id,name,args));
    calls.push_back({{"id",call_id},{"type","function"},
                     {"function",{{"name",name},{"arguments",args.dump()}}}});
}
inline bool complete(const Json& params,const Json& args) {
    if(params.contains("required")) for(auto& k:params.at("required"))
        if(!k.is_string() || !args.contains(k.get<std::string>())) return false;
    return true;
}
// A tool call is returned as structured data only after the entire generated
// tail closes cleanly. The engine never invokes a tool.
inline Json decode_calls(View text,const Json& functions,const std::string& id,Message* answer=nullptr) {
    Json calls=Json::array();
    auto space=[&] {text.remove_prefix(std::min(text.size(),text.find_first_not_of(" \r\n\t")));};
    auto take=[&](View marker) {
        if(!text.starts_with(marker)) return false;
        text.remove_prefix(marker.size());return true;
    };
    auto until=[&](View end)->std::optional<View> {
        size_t pos=text.find(end);
        if(pos==View::npos) return std::nullopt;
        auto found=text.substr(0,pos);
        text.remove_prefix(pos+end.size());
        return found;
    };
    space();
    while(!text.empty()) {
        if(!take("<tool_call>")) return {};
        space();
        if(!take("<function=")) return {};
        auto fn=until(">");
        if(!fn || !functions.contains(std::string(*fn))) return {};
        auto name=std::string(*fn);
        auto& params=functions.at(name);
        auto props=params.value("properties",Json::object());
        Json args=Json::object();
        space();
        while(take("<parameter=")) {
            auto key=until(">");
            auto raw=until("</parameter>");
            if(!key || key->empty() || !raw || raw->find("<tool_call>")!=View::npos) return {};
            std::string k(*key);
            if(args.contains(k) || !props.contains(k)) return {};
            if(raw->starts_with("\n")) raw->remove_prefix(1);
            if(raw->ends_with("\n")) raw->remove_suffix(1);
            auto v=argument(props.at(k),*raw);
            if(!v) return {};
            args[k]=std::move(*v);
            space();
        }
        if(!complete(params,args)) return {};
        if(!take("</function>")) return {};
        space();
        if(!take("</tool_call>")) return {};
        add_call(calls,id,name,args,answer);
        space();
    }
    return calls;
}
}
