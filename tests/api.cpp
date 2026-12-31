// SPDX-License-Identifier: Apache-2.0
#include "../src/api.hpp"
#include "turn.hpp"
#include <iostream>
#include <thread>

using namespace buddy;
using namespace buddy::service;

int main(int argc,char** argv) try {
    const auto model=argc==2 && View(argv[1])=="--minicpm5"?Family::minicpm5:Family::qwen4;
    if(argc==2 && model==Family::qwen4) {check_turn(argv[1]); return 0;}
    if(argc==3) {
        Model model(argv[1],argv[2]);
        std::string body;
        while(std::getline(std::cin,body)) {
            Request request(parse(body));
            std::cout<<Json::array({request.chat.render(model.main,true).text,request.chat.render(model.main).text}).dump()<<'\n';
        }
        return 0;
    }
    // Tests exercise the actual HTTP and response code. Generate byte by
    // byte to cover every split inside a tag, a stop string or a UTF-8 rune.
    serve(0,"fixture",[](const Chat& chat,size_t limit)->Plan {
        std::string text=chat.messages.back().content;
        return {12,limit,[text,limit](const Emit& emit,const Check& check) {
            if(text=="error") throw std::runtime_error("private exception");
            if(text=="wait") {
                for(int i=0;i<1000;i++) {
                    check();
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            }
            size_t i=0;
            for(;i<text.size() && i<limit;i++) if(!emit(View(text).substr(i,1))) return false;
            return i<limit;
        }};
    },{},model);
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
