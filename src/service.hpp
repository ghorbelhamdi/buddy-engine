// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "chat.hpp"
#include <functional>

namespace buddy::service {
struct BadRequest : std::runtime_error {using std::runtime_error::runtime_error;};
struct Disconnected {};
using Check=std::function<void()>;
using Emit=std::function<bool(View)>; // false once an explicit stop string matched
struct Plan {
    size_t prompt=0,limit=0;
    // Returns true if the model reached its end token.
    std::function<bool(const Emit&,const Check&)> run;
    // A complete tool answer, before another request can use the session.
    std::function<void(const Chat&,Message)> remember{};
};
using Prepare=std::function<Plan(const Chat&,size_t)>;
using Warm=std::function<bool(const Check&)>;   // warm-up job (true: something was computed); check() throws to give way
void serve(int port,const std::string& alias,Prepare prepare,Warm warm={},Family model=Family::qwen4);
}
