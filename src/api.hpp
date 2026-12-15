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
struct Request {
    Chat chat;
    Json functions=Json::object();
    bool stream=false,include_usage=false;
    size_t limit=512;
    std::vector<std::string> stops;

    explicit Request(const Json& b) {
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
                    Call a{call.value("id",""),f.at("name").get<std::string>(),{}};
                    auto args=f.at("arguments");
                    if(args.is_string()) args=parse(args.get_ref<const std::string&>());
                    expect(args.is_object());
                    for(auto i=args.begin();i!=args.end();++i)
                        a.args.emplace_back(i.key(),i->is_string()?i->get<std::string>():spaced(*i));
                    msg.calls.push_back(std::move(a));
                }
            }
            chat.messages.push_back(std::move(msg));
        }
    }
};

// A tool call is returned as structured data only after the entire generated
// tail closes cleanly. The engine never invokes a tool.
inline Json decode_calls(View text,const Json& functions,const std::string& id) {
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
            auto& schema=props.at(k);
            if(schema.contains("type") && !schema.at("type").is_string()) return {};
            auto type=schema.value("type","string");
            if(type=="string") args[k]=std::string(*raw);
            else {
                Json v;
                try {v=parse(*raw);} catch(const std::exception&) {return {};}
                if(!((type=="integer" && v.is_number_integer()) ||
                    (type=="number" && v.is_number()) || (type=="boolean" && v.is_boolean()) ||
                    (type=="array" && v.is_array()) || (type=="object" && v.is_object()))) return {};
                args[k]=std::move(v);
            }
            if(schema.contains("enum")) {
                auto& values=schema.at("enum");
                if(std::find(values.begin(),values.end(),args.at(k))==values.end()) return {};
            }
            space();
        }
        if(params.contains("required")) for(auto& k:params.at("required"))
            if(!k.is_string() || !args.contains(k.get<std::string>())) return {};
        if(!take("</function>")) return {};
        space();
        if(!take("</tool_call>")) return {};
        calls.push_back({{"id","call_"+id+"_"+std::to_string(calls.size())},{"type","function"},
                         {"function",{{"name",name},{"arguments",args.dump()}}}});
        space();
    }
    return calls;
}
}
