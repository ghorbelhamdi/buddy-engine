// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../api.hpp"
#include <charconv>

namespace buddy::service::minicpm5 {
inline constexpr View call_marker="<function name=";

// Outside CDATA a value may use the five named entities and numbers, as in XML. Anything else stays as it is.
inline std::string unescape(View s) {
    std::string out;
    while(!s.empty()) {
        const auto at=s.find('&');
        out+=s.substr(0,at);
        if(at==View::npos) break;
        s.remove_prefix(at);
        const auto end=s.substr(0,12).find(';');
        const View name=end==View::npos?View{}:s.substr(1,end-1);
        unsigned code=0;
        for(auto [n,c]:{std::pair<View,char>{"amp",'&'},{"lt",'<'},{"gt",'>'},{"quot",'"'},{"apos",'\''}}) if(name==n) code=uint8_t(c);
        if(name.size()>1 && name[0]=='#') {
            const bool hex=name[1]=='x';
            const View digits=name.substr(hex?2:1);
            const auto r=std::from_chars(digits.data(),digits.data()+digits.size(),code,hex?16:10);
            if(r.ec!=std::errc{} || r.ptr!=digits.data()+digits.size() || code>0x10ffff || (code>=0xd800 && code<0xe000)) code=0;
        }
        if(!code) {out+='&'; s.remove_prefix(1); continue;}
        if(code<0x80) out+=char(code);
        else {
            const int more=code<0x800?1:code<0x10000?2:3;
            constexpr unsigned lead[]={0,0xc0,0xe0,0xf0};
            out+=char(lead[more] | code>>(6*more));
            for(int i=more-1;i>=0;i--) out+=char(0x80 | (code>>(6*i)&63));
        }
        s.remove_prefix(end+1);
    }
    return out;
}

// <function name="NAME"><param name="KEY">VALUE</param></function>, one or more, with space between the elements.
// The same rules as for the other format (decode_calls in api.hpp): all or nothing.
// A value in CDATA ends at the first ]]> that is followed by the end of the parameter and then by another one or the
// end of the call: the model's format does not escape a ]]> in the value.
inline Json decode_calls(View text,const Json& functions,const std::string& id,Message* answer=nullptr) {
    Json calls=Json::array();
    auto skip=[](View& s) {s.remove_prefix(std::min(s.size(),s.find_first_not_of(" \r\n\t")));};
    auto take=[&](View& s,View marker) {
        skip(s);
        if(!s.starts_with(marker)) return false;
        s.remove_prefix(marker.size());
        return true;
    };
    auto named=[&](View marker)->std::optional<std::string> {
        if(!take(text,marker) || text.empty()) return std::nullopt;
        const char quote=text[0];
        const auto end=quote=='"' || quote=='\''?text.find(quote,1):View::npos;
        if(end==View::npos || end==1) return std::nullopt;
        std::string name(text.substr(1,end-1));
        text.remove_prefix(end+1);
        if(!take(text,">")) return std::nullopt;
        return name;
    };
    constexpr View open="<![CDATA[",close="]]>",split="]]]]><![CDATA[>";
    auto value=[&]()->std::optional<std::string> {
        View s=text;
        if(!take(s,open)) {
            const auto end=text.find("</param>");
            if(end==View::npos) return std::nullopt;
            const auto raw=text.substr(0,end);
            if(raw.find(call_marker)!=View::npos || raw.find("<param name=")!=View::npos) return std::nullopt;
            text.remove_prefix(end+8);
            return unescape(raw);
        }
        for(size_t end=0;(end=s.find(close,end))!=View::npos;++end) {
            View after=s.substr(end+close.size());
            if(!take(after,"</param>")) continue;
            View next=after;
            if(!take(next,"<param name=") && !take(next,"</function>")) continue;
            text=after;
            std::string out(s.substr(0,end));
            // a writer that knows XML splits the end mark over two sections
            for(size_t at=0;(at=out.find(split,at))!=std::string::npos;at+=close.size()) out.replace(at,split.size(),close);
            return out;
        }
        return std::nullopt;
    };
    skip(text);
    while(!text.empty()) {
        auto name=named(call_marker);
        if(!name || !functions.contains(*name)) return {};
        auto& params=functions.at(*name);
        auto props=params.value("properties",Json::object());
        Json args=Json::object();
        while(!take(text,"</function>")) {
            auto key=named("<param name=");
            if(!key || args.contains(*key) || !props.contains(*key)) return {};
            auto raw=value();
            if(!raw) return {};
            auto v=argument(props.at(*key),*raw);
            if(!v) return {};
            args[*key]=std::move(*v);
        }
        if(!complete(params,args)) return {};
        add_call(calls,id,*name,args,answer);
        skip(text);
    }
    return calls;
}
}
