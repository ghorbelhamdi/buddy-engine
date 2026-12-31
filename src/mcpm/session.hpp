// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "runner.hpp"
#include "../continuation.hpp"
#include "../prompt_log.hpp"
#include "../service.hpp"
#include "../status_file.hpp"
#include "../system_cache.hpp"

namespace buddy::mcpm {
// The server's one conversation. Every token leaves only keys and values behind, so a new prompt goes on from wherever
// it leaves the text that is there: a longer chat, an edited one, another chat of the same agent.
class Session {
    using Clock=std::chrono::steady_clock;
    using Tokens=std::span<const uint32_t>;
    const Model& model;
    Runner& runner;
    Tokenizer tokenizer;
    const uint32_t end;                      // the token that closes a turn
    const bool adaptive;
    prefix::SystemCache disk;
    StatusFile status;
    std::unique_ptr<thermal::Scheduler> scheduler;
    std::optional<service::ToolTurn> turn;
    const bool keep_tools=[] {
        const char* v=std::getenv("BUDDY_KEEP_TOOLS");
        return v && View(v)=="1";
    }();
    static double since(Clock::time_point t) {return std::chrono::duration<double>(Clock::now()-t).count();}

    // The hooks of a request, taken away when it ends.
    struct Hooks {
        Session& s;
        Hooks(Session& session,const service::Check& check):s(session) {
            if(s.adaptive) s.scheduler=std::make_unique<thermal::Scheduler>(false,false);
            s.status.begin();
            s.runner.poll=[this,&check] {
                check();
                if(s.scheduler) s.scheduler->poll(check);
            };
        }
        ~Hooks() {
            s.runner.poll={};
            s.runner.on_read={};
            s.scheduler.reset();
            s.status.idle();
            std::fprintf(stderr,"release: local request\n");
        }
    };
    static size_t same(Tokens a,Tokens b) {return size_t(std::ranges::mismatch(a,b).in1-a.begin());}
    bool saved(Tokens start) const {
        for(int i=0;i<prefix::SystemCache::slots;i++) if(disk.exists(i)) {
            const auto m=prefix::shared_prefix(disk.path(i).c_str(),model,false,true,false,start);
            if(m.full() && m.saved==start.size()) return true;
        }
        return false;
    }
    bool save(size_t tokens) {
        const auto start=runner.history().first(tokens);
        return disk.store(start,Runner::saved_bytes,[&](const char* path) {runner.save(path,tokens,model);});
    }
    // boundary: the tokens of the system prompt, which other chats of this agent may share
    bool generate(Tokens ids,size_t boundary,size_t limit,const Sampling& sampling,const service::Emit& emit,const service::Check& check) {
        Sampler sampler(sampling);
        Hooks hooks(*this,check);
        std::fprintf(stderr,"launch_slot_local n_prompt=%zu\n",ids.size());
        turn.reset();
        const auto start=Clock::now();
        // (the last token is always read: its scores are wanted)
        size_t keep=std::min(same(runner.history(),ids),ids.size()-1);
        const char* source=keep?"conversation":"none";
        if(boundary) {
            size_t best=keep+256;                // (less is read again as fast as it is loaded)
            int slot=-1;
            for(int i=0;i<prefix::SystemCache::slots;i++) if(disk.exists(i)) {
                const auto m=prefix::shared_prefix(disk.path(i).c_str(),model,false,true,false,ids.first(boundary));
                if(m.full() && m.saved>=best) {best=m.saved; slot=i;}
            }
            if(slot>=0) try {
                runner.load(disk.path(slot).c_str(),model);
                keep=runner.history().size();
                source="disk";
                disk.used(slot);
            } catch(const std::runtime_error&) {
                std::fprintf(stderr,"prefix seed unavailable or incompatible, recomputing\n");
                keep=0;
                source="none";
            }
        }
        runner.cut(keep);
        std::fprintf(stderr,"reused_tokens=%zu source=%s\n",keep,source);
        status.request(keep,ids.size());
        runner.on_read=[&](size_t tokens) {status.reading(tokens,ids.size());};
        auto read=[&](size_t to) {
            std::span<const float> scores;
            for(size_t n=runner.history().size();n<to;n=runner.history().size()) {
                scores=runner.read(ids.subspan(n,std::min(Layers::together,to-n)),to==ids.size());
                const double t=since(start);
                n=runner.history().size();
                std::fprintf(stderr,"prompt processing, n_tokens = %zu, progress = %.6f, t = %.2f s / %.2f tokens per second\n",
                             n,double(n)/double(ids.size()),t,double(n-keep)/std::max(t,1e-6));
            }
            return scores;
        };
        if(boundary) {
            // What a new chat of this agent can go on from: its system prompt up to the line where the chat's own details
            // begin (BUDDY_SYSTEM_CACHE_CUT), or all of it.
            const size_t cut=service::marker_cut(tokenizer,ids.first(boundary)),shared=cut>=256?cut:boundary;
            if(shared>=256 && !saved(ids.first(shared))) {
                read(shared);
                save(shared);
                check();
            }
        }
        uint32_t last=sampler.pick(read(ids.size()));
        if(const char* path=std::getenv("BUDDY_TIMINGS_LOG");path && *path) {
            const double s=since(start);
            std::ofstream(path,std::ios::app)<<"== prompt "<<ids.size()<<" tokens, "<<keep<<" kept, "<<ids.size()-keep<<" read in "<<s<<" s ("
                                             <<double(ids.size()-keep)/std::max(s,1e-6)<<" tok/s)\n";
        }
        const auto writing=Clock::now();
        const auto halts=runner.routed().halts,misses=runner.memory().misses;
        runner.on_read={};
        status.begin();
        size_t produced=0;
        auto finish=[&](bool complete) {
            if(const char* path=std::getenv("BUDDY_TIMINGS_LOG");path && *path && produced>1) {
                const double s=since(writing);
                std::ofstream(path,std::ios::app)<<"writing tokens="<<produced<<" seconds="<<s<<" halts="<<runner.routed().halts-halts
                    <<" experts_read="<<runner.memory().misses-misses<<" room="<<(runner.memory().bytes()>>20)<<" proposed="<<runner.proposed
                    <<" accepted="<<runner.accepted<<" skin_c="<<(scheduler?scheduler->skin_c():NAN)<<'\n';
            }
            return complete;
        };
        std::vector<uint32_t> next{last};
        for(;;) {
            for(uint32_t token:next) {
                check();
                if(tokenizer.ends_answer(token)) return finish(true);
                ++produced;
                if(!emit(tokenizer.piece(token)) || produced==limit) return finish(false);
                last=token;
            }
            const double t=since(writing);
            if(produced>1) std::fprintf(stderr,"decode, n_tokens = %zu, t = %.2f s / %.2f tokens per second\n",
                                        produced,t,double(produced-1)/std::max(t,1e-6));
            status.writing(produced);
            next=runner.next(last,sampler,limit-produced,end);
        }
    }
    std::vector<uint32_t> encode(const Prompt& prompt) const {return tokenizer.encode(prompt.text,true,prompt.content);}
public:
    Session(const Model& m,Runner& r,bool thermal)
        :model(m),runner(r),tokenizer(m.main),end(tokenizer.turn_end()),adaptive(thermal),disk(std::getenv("BUDDY_SYSTEM_CACHE_DIR")) {}

    // Warm-up: the saved system prompts that another build of the engine left are computed again. check() throws to give
    // way to a chat. True when something was computed and saved.
    bool prepare_system(const service::Check& check) {
        std::vector<std::vector<uint32_t>> stale;
        size_t total=0,done=0;
        for(int i=0;i<prefix::SystemCache::slots;i++) {
            auto tokens=disk.saved_tokens(i);
            if(tokens.size()<2 || saved(tokens)) continue;
            total+=tokens.size();
            stale.push_back(std::move(tokens));
        }
        if(stale.empty()) return false;
        Hooks hooks(*this,check);
        turn.reset();
        for(auto& tokens:stale) {
            std::fprintf(stderr,"system_cache warm_up tokens=%zu\n",tokens.size());
            runner.on_read=[&](size_t read) {status.preparing(done+read,total);};
            runner.cut(same(runner.history(),tokens));
            runner.read(Tokens(tokens).subspan(runner.history().size()),false);
            if(!save(tokens.size())) throw std::runtime_error("warm-up: the state could not be saved");
            done+=tokens.size();
        }
        return true;
    }
    service::Plan prepare(const Chat& chat,size_t limit) {
        Chat::AssistantEnd close{turn?turn->request.messages.size():0};
        const auto prompt=chat.render(model.main,false,turn?&close:nullptr);
        auto ids=encode(prompt);
        constexpr size_t context=Runner::context;
        if(!limit || ids.empty() || limit>context+1) throw service::BadRequest("Prompt and completion exceed model context");
        // (the answer gets what the context has left, and a request is refused only when that is less than a short answer)
        constexpr size_t least=1024;
        const size_t room=context+1-std::min(limit,least);
        // The calls of the last answer in the tokens the model chose for them: its text can be cut into others.
        if(turn && keep_tools && close.offset) turn->extend(chat,tokenizer,runner.history(),end,prompt.from(close.offset),room,ids);
        if(ids.size()>room) throw service::BadRequest("Prompt and completion exceed model context ("+
            std::to_string(ids.size())+" of "+std::to_string(context)+" tokens used)");
        limit=std::min(limit,context+1-ids.size());
        const auto system=encode(chat.render(model.main,true));
        size_t n=system.size();
        if(n>=ids.size() || !std::ranges::equal(system,std::span(ids).first(n))) n=0;
        service::log_prompt(chat,model.main,tokenizer,ids.size(),n);
        if(!disk.enabled()) n=0;
        service::Plan plan{ids.size(),limit,[this,ids=std::move(ids),n,limit,sampling=chat.sampling](const service::Emit& emit,const service::Check& check) {
            return generate(ids,n,limit,sampling,emit,check);
        }};
        if(keep_tools) plan.remember=[this](const Chat& request,Message answer) {turn.emplace(request,std::move(answer));};
        return plan;
    }
};
}
