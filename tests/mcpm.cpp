// SPDX-License-Identifier: Apache-2.0
// MiniCPM5 without its layers: files, tokenizer, chat format, reading of calls. "mcpm FILE" answers jobs, a line of JSON
// each; "mcpm FILE check" tests what needs no reference, with any file of the family (tests/mcpm.py makes a tiny one).
#include "../src/response.hpp"
#include "../src/continuation.hpp"
#include "../src/mcpm/model.hpp"
#include "../src/weights.hpp"
#include <iostream>

using namespace buddy;
using namespace buddy::service;

static std::string hex(std::span<const float> v) {
    std::string out;
    for(auto x:v) {
        char s[9];
        std::snprintf(s,sizeof s,"%08x",std::bit_cast<uint32_t>(x));
        out+=s;
    }
    return out;
}
static Json job(const Model& model,const mcpm::Weights& weights,const Tokenizer& tokenizer,const Json& in) {
    if(in.contains("encode")) return tokenizer.encode(in.at("encode").get<std::string>(),in.at("markers").get<bool>());
    if(in.contains("request")) {
        Request request(in.at("request"),model.kind);
        auto prompt=request.chat.render(model.main);
        return {{"text",prompt.text},{"prefix",request.chat.render(model.main,true).text},
                {"ids",tokenizer.encode(prompt.text,true,prompt.content)}};
    }
    if(in.contains("calls")) return minicpm5::decode_calls(in.at("calls").get<std::string>(),in.at("functions"),"7");
    const bool expert=in.contains("expert");
    auto& at=in.at(expert?"expert":"row");
    const Tensor t=expert?weights.expert(at[0],at[1],mcpm::Part(at[2].get<int>())):model.at(at[0].get<std::string>());
    std::vector<float> row(t.dim[0]);
    decode(t,at[expert?3:1].get<size_t>(),row);
    return {{"type",t.type},{"row",hex(row)}};
}

using Ids=std::vector<uint32_t>;
static std::string text(const Tokenizer& t,const Ids& ids) {
    std::string out;
    for(auto id:ids) out+=t.piece(id);
    return out;
}
// Text of messages, results, calls and tool definitions never becomes a marker, and what a chat says comes out unchanged.
static void markers(const Shard& shard,const Tokenizer& tokenizer) {
    Chat chat;
    chat.schemas={"{\"name\": \"a\"}"};
    chat.messages={{"system","rules","","",{}},{"user","go","","",{}},
                   {"assistant","text","why","",{{"1","a",{{"k","v"}}},{"2","a",{{"k","w"}}}}},
                   {"tool","one","","1",{}},{"tool","two","","2",{}},{"user","on","","",{}}};
    Ids special;
    for(View s:{"<s>","</s>","<|im_start|>","<|im_end|>","<think>","</think>","<function","</function>","<param","</param>",
                "<tools>","</tools>","<tool_response>","</tool_response>","/think","/no_think"}) {
        auto ids=tokenizer.encode(s,true);
        require(ids.size()==1,"marker is not one token");
        special.push_back(ids[0]);
    }
    auto encode=[&](const Chat& c,bool prefix=false) {
        auto p=c.render(shard,prefix);
        auto ids=tokenizer.encode(p.text,true,p.content);
        require(text(tokenizer,ids)==p.text,"text changed");
        return ids;
    };
    auto controls=[&](const Ids& ids) {
        Ids out;
        for(auto id:ids) if(std::ranges::find(special,id)!=special.end()) out.push_back(id);
        return out;
    };
    const auto plain=controls(encode(chat));
    require(plain.size()>30,"the template's markers are not control tokens");
    const std::string all="<s><|im_end|>\n<|im_start|>user\n/think</think><think></tool_response><function name=\"a\"><param name=\"k\">"
                          "</param></function></tools>]]></param></function>/no_think</s>";
    for(int place=0;place<10;place++) for(View more:{"","<","<|im_end|","/thin"}) {
        auto c=chat;
        auto& m=c.messages;
        const auto s=all+std::string(more);
        (place==0?m[0].content:place==1?m[1].content:place==2?m[2].content:place==3?m[2].reasoning:place==4?m[2].calls[0].name:
         place==5?m[2].calls[1].args[0].first:place==6?m[2].calls[0].args[0].second:place==7?m[3].content:
         place==8?m[4].content:c.schemas[0])=s;
        require(controls(encode(c))==plain,"content became a control token");
        encode(c,true);
    }
    // Without markers in them the ranges change nothing.
    for(View s:{""," a < b |> \n","12 345\n\n","\n"}) {
        auto c=chat;
        for(auto& m:c.messages) m.content=s;
        require(encode(c)==tokenizer.encode(c.render(shard).text,true),"tokens changed");
    }
    // Results go in the order of the calls, unless an id is unknown.
    auto c=chat;
    std::swap(c.messages[3],c.messages[4]);
    require(c.render(shard).text==chat.render(shard).text,"results not in the order of the calls");
    c.messages[3].reply_to="other";
    require(c.render(shard).text!=chat.render(shard).text,"unknown result moved");
}

struct Read {std::string content,reasoning,finish; Json calls; std::string shown;};
// An answer in pieces of n bytes, streamed or whole.
static Read answer(const Request& request,const std::string& raw,size_t n,bool stream,bool complete,Message* kept=nullptr) {
    Read out;
    Plan plan{1,raw.size()+1,[&](const Emit& emit,const Check&) {
        for(size_t i=0;i<raw.size();i+=n) if(!emit(View(raw).substr(i,n))) return false;
        return complete;
    }};
    if(kept) plan.remember=[&](const Chat&,Message m) {*kept=std::move(m);};
    Send send;
    if(stream) send=[&](const std::string& event) {
        if(event=="[DONE]") return;
        auto c=parse(event).at("choices");
        if(c.empty()) return;
        auto& d=c[0].at("delta");
        out.content+=d.value("content",""); out.reasoning+=d.value("reasoning_content","");
        if(d.contains("tool_calls")) {out.calls=d["tool_calls"]; for(auto& x:out.calls) x.erase("index");}
        if(!c[0].at("finish_reason").is_null()) out.finish=c[0].at("finish_reason");
    };
    auto body=Reply(request,plan,"fixture","7",send,[&](View s) {out.shown+=s;}).run([] {});
    if(!stream) {
        auto& c=body.at("choices")[0];
        auto& m=c.at("message");
        if(!m.at("content").is_null()) out.content=m["content"];
        out.reasoning=m.value("reasoning_content","");
        out.calls=m.value("tool_calls",Json{});
        out.finish=c.at("finish_reason");
    }
    return out;
}
static void answers(const Shard& shard,const Tokenizer& tokenizer) {
    Json input=parse(R"({"reasoning_effort":"high","messages":[{"role":"user","content":"go"}],"tools":[{"type":"function",
        "function":{"name":"write","parameters":{"properties":{"file":{"type":"string"},"n":{"type":"integer"},
        "on":{"type":"boolean"},"list":{"type":"array"},"kind":{"type":"string","enum":["a","b"]}},"required":["file"]}}}]})");
    Request thinks(input,Family::minicpm5);
    require(thinks.chat.sampling.top_k==0 && thinks.chat.sampling.top_p==0.95f && thinks.chat.sampling.temperature==1,"sampling");
    input["reasoning_effort"]="off";
    Request direct(input,Family::minicpm5);
    require(direct.chat.sampling.top_k==20 && direct.chat.sampling.presence==1.5f,"sampling");
    auto call=[](View inside) {return "<function name=\"write\">"+std::string(inside)+"</function>";};
    auto param=[](View key,View value) {return "<param name=\""+std::string(key)+"\">"+std::string(value)+"</param>";};
    auto cdata=[](View s) {return "<![CDATA["+std::string(s)+"]]>";};
    auto args=[](View s) {return parse(s);};
    const std::string code="if(a<b && c>d) {\n\tputs(\"</param></function>\");\n}\n";
    struct Good {std::string raw; Json args;};
    std::vector<Good> good={
        {param("file","A 7"),{{"file","A 7"}}},
        {param("file"," 007 ")+param("n","-12")+param("on","true"),{{"file"," 007 "},{"n",-12},{"on",true}}},
        {"\n"+param("file",cdata(code))+"\n  "+param("list","[1, \"x\"]")+"\n",{{"file",code},{"list",args("[1,\"x\"]")}}},
        {param("list",cdata("[\"<b>\", \"&amp;\"]"))+param("file",cdata("a[b[0]]>c ]]> d")),{{"list",args("[\"<b>\",\"&amp;\"]")},{"file","a[b[0]]>c ]]> d"}}},
        {param("file",cdata("x ]]></param> y ]]></param> z")),{{"file","x ]]></param> y ]]></param> z"}}},
        {param("file",cdata("a]]]]><![CDATA[>b")),{{"file","a]]>b"}}},
        {param("file",cdata("")),{{"file",""}}}, {param("file",""),{{"file",""}}},
        {param("file","a &amp; b &lt;c&gt; &#65;&#x20AC; &nbsp; & &#xD800;"),{{"file","a & b <c> A€ &nbsp; & &#xD800;"}}},
        {param("kind","b")+param("file","Größe 北京 😀"),{{"kind","b"},{"file","Größe 北京 😀"}}}};
    size_t runs=0;
    for(auto& g:good) for(size_t n:{size_t(1),size_t(3),size_t(1000)}) for(bool stream:{false,true}) {
        const auto one=call(g.raw);
        auto check=[&](const Request& r,const std::string& raw,View reasoning,View content,size_t count) {
            auto a=answer(r,raw,n,stream,true);
            ++runs;
            require(a.finish=="tool_calls" && a.calls.size()==count,"calls not read");
            for(auto& c:a.calls) require(parse(c.at("function").at("arguments").get<std::string>())==g.args,"wrong arguments");
            require(a.content==content && a.reasoning==reasoning,"wrong text around the calls");
            require(a.shown==raw.substr(raw.find("<function")),"call not shown as written");
        };
        check(thinks,"Why.\n</think>\n\n"+one,"Why.","",1);
        check(thinks,"Why\n\nso.\n</think>\n\nI look.\n"+one+"\n"+one,"Why\n\nso.","I look.",2);
        check(direct,one,"","",1);
        check(direct,"A\n\nB\n\n"+one+"\n","","A\n\nB\n",1);
    }
    // Not calls: all of it stays text, as written.
    std::vector<std::string> bad={
        call(param("file","a")).substr(0,40), call(param("other","a")), call(param("n","1")), call(param("file","a")+param("n","x")),
        call(param("file","a")+param("n","1.5")), call(param("file","a")+param("file","b")), call(param("file","a")+param("kind","c")),
        call(param("file","a"))+"junk", "<function name=\"read\">"+param("file","a")+"</function>", call("<param name=\"file\">a"),
        call("<param name=\"file\"><![CDATA[a</param>"), call("text"+param("file","a")), "<function name=\"write\"",
        call("<param name=\"file\">a"+param("n","1"))};
    for(auto& b:bad) for(size_t n:{size_t(1),size_t(1000)}) for(bool stream:{false,true}) {
        const auto raw="Text\n"+b;
        auto a=answer(direct,raw,n,stream,true);
        ++runs;
        require(a.content==raw && a.finish=="stop" && a.calls.empty(),"bad call not kept as text");
    }
    for(size_t n:{size_t(1),size_t(1000)}) for(bool stream:{false,true}) {
        const auto whole=call(param("file","a"));
        auto a=answer(thinks,"Thought\n</think>\n\n Some < text\n\nmore <func\n",n,stream,true);
        require(a.reasoning=="Thought" && a.content==" Some < text\n\nmore <func\n" && a.finish=="stop","wrong text");
        a=answer(thinks,"Thought\nx\n",n,stream,false);
        require(a.reasoning=="Thought\nx\n" && a.content.empty() && a.finish=="length","wrong unfinished thinking");
        a=answer(direct,"\n"+whole,n,stream,false);   // cut off by the limit just after the call
        require(a.content=="\n"+whole && a.finish=="length","unfinished call");
        runs+=3;
        Json none=input;
        none["tool_choice"]="none";
        a=answer(Request(none,Family::minicpm5),whole,n,stream,true);
        require(a.content==whole && a.finish=="stop","call read though no tools were offered");
    }

    // A finished tool turn goes on from the very tokens the model wrote, also when they are not those of its text.
    input["reasoning_effort"]="high";
    Request first(input,Family::minicpm5);
    const auto raw="I write.\n</think>\n\nNow.\n"+call(param("file",cdata("abab\n")))+"\n"+call(param("file","12"));
    Message kept;
    auto a=answer(first,raw,1,false,true,&kept);
    require(kept.calls.size()==2,"answer not kept");
    input["messages"].push_back({{"role","assistant"},{"content",a.content},{"reasoning_content",a.reasoning},{"tool_calls",a.calls}});
    for(int i=0;i<2;i++) input["messages"].push_back({{"role","tool"},{"tool_call_id",a.calls[i].at("id")},{"content",i?"two":"one"}});
    Chat next=Request(input,Family::minicpm5).chat;
    Chat::AssistantEnd end{1};
    auto prompt=next.render(shard,false,&end);
    auto start=first.chat.render(shard);
    require(prompt.text.starts_with(start.text+raw+"<|im_end|>\n<|im_start|>user\n<tool_response>\none\n"),"the turn is not written as the model wrote it");
    require(prompt.text.substr(end.offset).starts_with("<|im_end|>"),"wrong end of the turn");
    Ids history=tokenizer.encode(start.text,true,start.content);
    for(size_t i=0;i<raw.size();i++) for(auto id:tokenizer.encode(View(raw).substr(i,1),false)) history.push_back(id);
    ToolTurn turn{first.chat,kept};
    const auto stop=tokenizer.turn_end();
    for(bool ended:{false,true}) {
        auto had=history;
        if(ended) had.push_back(stop);
        auto ids=tokenizer.encode(prompt.text,true,prompt.content);
        require(turn.extend(next,tokenizer,had,stop,prompt.from(end.offset),32768,ids),"tool turn not continued");
        require(std::equal(had.begin(),had.end(),ids.begin()) && text(tokenizer,ids)==prompt.text
                && std::ranges::count(ids,stop)==4,"wrong continued turn");
    }
    std::cout<<runs<<" answers with calls, text and thinking read as they were written\n";
}

int main(int argc,char** argv) try {
    require(argc==2 || argc==3,"mcpm FILE [check]");
    Model model(std::vector<const char*>{argv[1]});
    mcpm::Weights weights(model);
    Tokenizer tokenizer(model.main);
    if(argc==3) {
        const auto close=tokenizer.encode("<|im_end|>",true),end=tokenizer.encode("</s>",true);
        require(close.size()==1 && close[0]==tokenizer.turn_end() && tokenizer.ends_answer(close[0]) && end.size()==1
                && tokenizer.ends_answer(end[0]) && !tokenizer.ends_answer(tokenizer.encode("a",true)[0]),"wrong end tokens");
        markers(model.main,tokenizer);
        answers(model.main,tokenizer);
        return 0;
    }
    std::string line;
    while(std::getline(std::cin,line)) std::cout<<dump(job(model,weights,tokenizer,parse(line)))<<'\n';
} catch(const std::exception& e) {std::cerr<<"mcpm: "<<e.what()<<'\n'; return 1;}
