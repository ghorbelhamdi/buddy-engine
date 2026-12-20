// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../src/response.hpp"
#include "../src/session.hpp"

namespace buddy::service {
inline void check_turn(const char* path) {
    Model model(std::vector<const char*>{path});
    Tokenizer tokenizer(model.main);
    uint32_t eos=tokenizer.encode("<|im_end|>",true).at(0);
    Json input=parse(R"({"reasoning_effort":"high","messages":[{"role":"user","content":"write"}],
        "tools":[{"type":"function","function":{"name":"write","parameters":{"properties":
        {"file":{"type":"string"},"content":{"type":"string"}}}}}]})");
    Request req(input);
    std::string source(5800,'x');
    source+=" ab\n";
    std::string raw="plan</think>Ready<tool_call>\n<function=write>\n<parameter=file>\nA.java\n</parameter>\n"
                    "<parameter=content>\n"+source+"\n</parameter>\n</function>\n</tool_call>";
    auto start=tokenizer.encode(req.chat.render(model.main),true);
    auto history=start;
    Plan plan{start.size(),8192,[&](const Emit& emit,const Check&) {
        history=start;
        for(size_t i=0;i<raw.size();i++) {
            history.push_back(uint8_t(raw[i]));
            emit(View(raw).substr(i,1));
        }
        return true;
    }};
    std::optional<ToolTurn> turn;
    plan.remember=[&](const Chat& request,Message answer) {turn.emplace(request,std::move(answer));};
    auto reply=Reply(req,plan,"fixture","7",{}).run([] {},[&]{require(turn.has_value(),"late tool capture");});
    auto m=reply.at("choices").at(0).at("message");
    turn.reset();
    bool released=false,sent=false;
    Reply(req,plan,"fixture","7",[&](const std::string& event) {
        if(event.find("tool_calls")!=View::npos) {
            require(released && turn.has_value(),"stream released the tool answer too late");
            sent=true;
        }
    }).run([] {},[&]{require(turn.has_value(),"stream released before tool capture"); released=true;});
    require(sent,"missing streamed tool call");
    input["messages"].push_back(m);
    input["messages"].push_back({{"role","tool"},{"tool_call_id","call_7_0"},{"content","done"}});
    Chat next=Request(input).chat;
    auto run=[&](const Chat& chat,bool same_bytes) {
        Chat::AssistantEnd end{1};
        auto text=chat.render(model.main,false,&end);
        auto ids=tokenizer.encode(text,true);
        ReuseCheck check;
        check.inspect(tokenizer,history,ids,text);
        require(check.common<history.size() && check.same_bytes==same_bytes,"fixture must miss old prefix check");
        auto suffix=View(text).substr(end.offset);
        auto expected=history;
        auto tail=tokenizer.encode("<|im_end|>\n<|im_start|>tool\ndone\n<|im_end|>\n<|im_start|>assistant\n<think>",true);
        expected.insert(expected.end(),tail.begin(),tail.end());
        for(bool accepted:{false,true}) {
            auto kept=history,actual=ids;
            if(accepted) kept.push_back(eos);
            require(!turn->extend(chat,tokenizer,kept,eos,suffix,expected.size()-1,actual) && actual==ids,"overflow");
            require(turn->extend(chat,tokenizer,kept,eos,suffix,expected.size(),actual),"tool continuation missed");
            require(actual==expected && std::equal(kept.begin(),kept.end(),actual.begin()),"wrong tool prefix or suffix");
        }
    };
    run(next,true);   // identical bytes, but a and b merge on re-encoding
    auto& answer=next.messages[1];
    answer.reasoning=" plan\n"; answer.content="Ready ";
    std::reverse(answer.calls.front().args.begin(),answer.calls.front().args.end());
    run(next,false);
    for(int i=0;i<6;i++) {
        Chat edited=next;
        auto& a=edited.messages[1];
        if(i==0) a.calls[0].args[0].second+=" ";
        if(i==1) a.content+="changed";
        if(i==2) a.reasoning.clear();
        if(i==3) edited.messages[0].content+="changed";
        if(i==4) edited.schemas.clear();
        if(i==5) edited.messages[2].reply_to="other";
        require(turn->compare(edited)!=nullptr,"edited turn matched");
    }
    std::cout<<"Tool round trip kept "<<history.size()<<" tokens, with and without a committed end token\n";

    Reference ref(model);
    Speculator spec(ref);
    auto now=PromptTimes::Clock::now();
    Timing timing(ref,now);
    require(timing.cpu.has_value(),"missing test log");
    timing.prompt(20,{},now);
    timing.begin_writing(&spec);
    spec.proposed=2; spec.accepted=1;
    timing.writing(&spec,4,1);
    spec.proposed=20; spec.accepted=12;
    timing.writing(&spec,33,3.2);
    spec.proposed+=4; spec.accepted+=3;
    timing.writing(&spec,40,4,true);
}
}
