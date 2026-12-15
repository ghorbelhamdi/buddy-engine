// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <fstream>
#include <ctime>
#include "service.hpp"
#include "system_cache.hpp"
#include "status_file.hpp"
#include "tokenizer.hpp"
#include <chrono>

namespace buddy::service {
// One active conversation and one detached checkpoint before the first
// non-system message. HTTP requests never share a mutable forward pass.
class Session {
    using Clock=std::chrono::steady_clock;
    using Tokens=std::span<const uint32_t>;
    Reference ref;
    Tokenizer tokenizer;
    uint32_t eos;
    bool mtp,adaptive,integer,warm=false;
    size_t resumable=0;   // tokens read by whole steps in a request that did not finish (see generate)
    const char* seed;
    prefix::SystemCache disk;
    StatusFile status;   // BUDDY_STATUS_FILE: live progress for the app
    std::unique_ptr<Speculator> spec;
    std::unique_ptr<prefix::Snapshot> base;
    void reset() {
        warm=false;
        spec.reset();
        static_cast<SequenceState&>(ref)=SequenceState{};
        ref.state_replaced();
        ref.mid_step=false;
        ref.prefix.clear();
        if(mtp) spec=std::make_unique<Speculator>(ref);
    }
    void checkpoint() {
        auto snapshot=std::make_unique<prefix::Snapshot>();
        ref.state_to_cpu();
        if(spec) spec->draft_to_cpu();
        snapshot->target=ref;
        if(spec) {
            snapshot->draft=spec->draft.state;
            snapshot->previous=spec->previous;
        }
        base=std::move(snapshot);
    }
    bool generate(Tokens ids,size_t boundary,size_t limit,bool persist,const Emit& emit,const Check& check) {
        struct Scope {
            Reference& ref;
            bool old=gguf_dot::enabled;
            ~Scope() {
                if(ref.npu) ref.npu->report();
                ref.check_request={};
                ref.on_step=nullptr;
                ref.on_partial=nullptr;
                ref.scheduler.reset();
                gguf_dot::enabled=old;
                std::fprintf(stderr,"release: local request\n");
            }
        } scope{ref};
        struct Idle { StatusFile& s; ~Idle() {s.idle();} } idle{status};
        status.begin();
        ref.on_step=[this,total=ids.size()] {status.reading(ref.history.size(),total);};
        ref.on_partial=[this,total=ids.size()](size_t through) {status.reading(through,total);};
        std::fprintf(stderr,"launch_slot_local n_prompt=%zu\n",ids.size());
        gguf_dot::enabled=integer;
        ref.check_request=check;
        check();
        if(adaptive) ref.enable_thermal();
        auto start=Clock::now();
        auto prefix_ids=ids.first(boundary);
        bool continuing=warm && ref.history.size()>=boundary && ref.history.size()<ids.size()
            && std::ranges::equal(ref.history,ids.first(ref.history.size()));
        warm=false; // Never keep partially modified state after failure or cancellation.
        // A request cut off while its prompt was being read (the client's time limit, a Stop): what was read up to the
        // last whole step is kept, and a prompt that starts with it goes on from there. A 9K-token prompt on a warm
        // phone took longer than the app's 15 minutes, and every retry began at token 0.
        if(base && !std::ranges::equal(base->target.history,prefix_ids)) base.reset();
        const bool resuming=!continuing && resumable && resumable==ref.history.size() && resumable<ids.size()
            && !ref.mid_step && (!spec || spec->draft.position==resumable) && (!base || resumable>=boundary)
            && std::ranges::equal(ref.history,ids.first(resumable));
        // (a retry stopped before its first whole step keeps what it began with)
        resumable=resuming || continuing ? ref.history.size() : 0;
        if(ref.cache) ref.cache->recover();
        bool restored=false;
        // The disk state may cover only the start of the system prompt: agents put per-chat details (Buddy's chat
        // folder in OpenCode's working directory) in it, so a new chat shares a prefix, not the whole block.
        // shared: tokens the saved state has in common with this prompt when it can't be restored as is.
        size_t shared=0;
        if(!continuing && !resuming) {
            reset();
            const bool gpu_experts=ref.cache && ref.cache->gpu(), npu=ref.npu!=nullptr;
            // the source: a seed file given on the command line, else the saved slot that covers the longest start of
            // this prompt (shared: the most any slot has in common with it, when none can be restored)
            std::string source;
            int slot=-1;
            if(seed) source=seed;
            else if(persist) {
                size_t best=0;
                for(int i=0;i<prefix::SystemCache::slots;i++) {
                    if(!disk.exists(i)) continue;
                    auto m=prefix::shared_prefix(disk.path(i).c_str(),ref.model,mtp,gpu_experts,npu,prefix_ids);
                    shared=std::max(shared,m.shared);
                    if(m.full() && m.saved<=boundary && m.saved>best) {best=m.saved; slot=i;}
                }
                if(slot>=0) source=disk.path(slot);
                else if(shared) std::fprintf(stderr,"prefix seed covers another prompt (shared_tokens=%zu), recomputing\n",shared);
            }
            if(!base && !source.empty() && boundary) {
                try {
                    auto loaded=prefix::Snapshot::read_file(source.c_str(),ref.model,mtp,ids,gpu_experts,npu);
                    if(loaded.target.history.size()<=boundary) {   // (read_file checked it is a prefix of this prompt)
                        prefix::Snapshot(std::move(loaded)).install(ref,spec.get());
                        ref.state_replaced();
                        restored=true;
                        if(slot>=0) disk.used(slot);
                    }
                } catch(const std::runtime_error&) {
                    std::fprintf(stderr,"prefix seed unavailable or incompatible, recomputing\n");
                }
            }
            if(base) {prefix::Snapshot(*base).install(ref,spec.get()); ref.state_replaced();}
        }
        const size_t reused=ref.history.size();
        std::fprintf(stderr,"reused_tokens=%zu source=%s\n",reused,continuing?"conversation":resuming?"resumed":restored?"disk":reused?"system":"none");
        status.request(reused,ids.size());
        if(restored) std::fprintf(stderr,"system_cache restored_tokens=%zu of %zu\n",reused,boundary);
        auto progress=[&] {
            auto n=ref.history.size();
            auto t=std::chrono::duration<double>(Clock::now()-start).count();
            std::fprintf(stderr,"prompt processing, n_tokens = %zu, progress = %.6f, t = %.2f s / %.2f tokens per second\n",
                         n,double(n)/ids.size(),t,(n-reused)/std::max(t,1e-6));
        };
        auto prime_to=[&](size_t end) {
            while(ref.history.size()<end) {
                size_t n=ref.history.size();
                prefix::prime(ref,spec.get(),ids.subspan(n,std::min<size_t>(ref.prompt_step(),end-n)));
                resumable=ref.history.size();   // (a whole step: the state is consistent here)
                progress();
                if(resumable<end) check();   // (at the end the caller first saves what is worth keeping)
            }
        };
        if(!continuing && boundary && !base) {
            auto store=[&](size_t n) {
                ref.state_to_cpu();
                if(spec) spec->draft_to_cpu();
                disk.store(ref,spec.get(),ids.first(n));
            };
            // What a new chat of this agent can restore: its system prompt up to the line where per-chat details start
            // (BUDDY_SYSTEM_CACHE_CUT, Buddy's chat folder); else, sharing a long start with a saved prompt, that start
            // (cut back to the start of the line where they diverge: two chats' folders can share a few characters by
            // chance); else the whole system block. It goes to a slot of its own (see SystemCache).
            // (also after restoring a shorter slot: this chat's longer start is saved in a slot of its own)
            size_t cut=persist ? marker_cut(prefix_ids) : 0;
            if(!cut && !restored && shared && shared<boundary) {
                size_t c=shared;
                while(c>0 && shared-c<512 && tokenizer.piece(ids[c-1]).find('\n')==std::string::npos) --c;
                if(c>0 && shared-c<512) shared=c;
                if(shared>=256) cut=shared;
            }
            const bool shared_start=persist && cut>=256 && cut<boundary && cut>=ref.history.size()+(resuming?1:256);
            // (saved before the request is checked: a client that gave up while this was read still leaves the start
            // for the next chat; and a request resumed exactly there saves it now, as nothing was saved the first time)
            const bool at_cut=resuming && persist && cut>=256 && cut<boundary && ref.history.size()==cut;
            if(shared_start) {prime_to(cut); store(cut); check();}
            else if(at_cut) store(cut);
            prime_to(boundary);
            check();
            // (after a shorter slot was restored and with no line to cut at: the whole block, when it is much longer)
            // (nor the whole block of a request resumed past its line: the chat's own details are in it)
            const bool past_cut=resuming && cut>=256 && cut<boundary;
            if(persist && !shared_start && !at_cut && !past_cut && (!restored || (!cut && boundary>=reused+256))) store(boundary);
            checkpoint();
        }
        size_t remaining=ids.size()-ref.history.size();
        if(remaining>1) prime_to(ids.size()-1);   // (whole steps; the last token is scored below)
        auto score=[&](Tokens suffix) {
            return spec?spec->start(suffix):greedy(ref.prefill(suffix));
        };
        check();
        resumable=0;   // (from here the state moves token by token, with the draft's)
        uint32_t last=score(ids.subspan(ref.history.size()));
        progress();
        const auto writing=Clock::now();
        ref.on_step=nullptr; ref.on_partial=nullptr;
        status.begin();
        size_t produced=0;
        std::vector<uint32_t> next{last};
        for(;;) {
            for(uint32_t token:next) {
                check();
                if(token==eos) {warm=true;return true;}
                ++produced;
                if(!emit(tokenizer.piece(token)) || produced==limit) {warm=true;return false;}
                last=token;
            }
            // the writing speed for Buddy's status line: tokens after the first (which ended the prompt read)
            auto t=std::chrono::duration<double>(Clock::now()-writing).count();
            if(produced>1) std::fprintf(stderr,"decode, n_tokens = %zu, t = %.2f s / %.2f tokens per second\n",
                                        produced,t,(produced-1)/std::max(t,1e-6));
            status.writing(produced);
            if(spec && limit-produced>=2) next=spec->next(last);
            else next={score({&last,1})};
        }
    }
    // The start of the line holding BUDDY_SYSTEM_CACHE_CUT's text in the system prompt (0: not found). Several texts,
    // one a line: the one found first in the prompt counts (Buddy: OpenCode's date line, then the chat's folder).
    size_t marker_cut(Tokens ids) const {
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
    void layout(const Chat& chat,size_t total,size_t system) const {
        const char* path=std::getenv("BUDDY_PROMPT_LOG");
        if(!path || !*path) return;
        std::string line=std::to_string(std::time(nullptr))+" total="+std::to_string(total)+" system="+std::to_string(system);
        Chat tools_only;
        tools_only.schemas=chat.schemas;
        tools_only.effort=chat.effort;
        line+=" cut="+std::to_string(marker_cut(tokenizer.encode(chat.render(ref.model.main,true),true)));
        line+=" tools_block="+std::to_string(tokenizer.encode(tools_only.render(ref.model.main,true),true).size());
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
public:
    // Warm-up: recompute the saved system prompt's state when the engine build changed (its tokens are kept apart).
    // check() throws to give way to a chat request. True when a state was computed and saved.
    bool prepare_system(const Check& check) {
        const bool gpu_experts=ref.cache && ref.cache->gpu(), npu=ref.npu!=nullptr;
        std::vector<std::vector<uint32_t>> stale;
        size_t total=0;
        for(int i=0;i<prefix::SystemCache::slots;i++) {
            auto tokens=disk.saved_tokens(i);
            if(tokens.size()<2) continue;
            // a state this build can read is current, whatever the token list beside it says (the two are written one
            // after the other: after a failure in between, the state is the newer)
            if(disk.exists(i) && prefix::shared_prefix(disk.path(i).c_str(),ref.model,mtp,gpu_experts,npu,tokens).saved) continue;
            total+=tokens.size();
            stale.push_back(std::move(tokens));
        }
        if(stale.empty()) return false;   // up to date
        struct Restore {
            Session& s; bool old=gguf_dot::enabled;
            ~Restore() {
                s.ref.on_step=nullptr; s.ref.on_partial=nullptr; s.ref.check_request={}; s.ref.scheduler.reset(); gguf_dot::enabled=old;
                s.status.idle(); s.reset(); s.base.reset();
            }
        } restore{*this};
        gguf_dot::enabled=integer;
        warm=false;
        resumable=0;
        if(ref.cache) ref.cache->recover();
        ref.check_request=check;             // (also asked during a pause for cooling)
        if(adaptive) ref.enable_thermal();   // (as a request does: a warm-up heats the phone as much)
        status.begin();
        size_t done=0;
        for(auto& tokens:stale) {
            reset();
            std::fprintf(stderr,"system_cache warm_up tokens=%zu\n",tokens.size());
            ref.on_step=[&] {check(); status.preparing(done+ref.history.size(),total);};
            ref.on_partial=[&](size_t through) {status.preparing(done+through,total);};
            Tokens all(tokens);
            while(ref.history.size()<all.size()) {
                check();
                size_t n=ref.history.size();
                prefix::prime(ref,spec.get(),all.subspan(n,std::min<size_t>(ref.prompt_step(),all.size()-n)));
                status.preparing(done+ref.history.size(),total);
            }
            ref.state_to_cpu();
            if(spec) spec->draft_to_cpu();
            if(!disk.store(ref,spec.get(),all)) throw std::runtime_error("warm-up: the state could not be saved");
            done+=tokens.size();
        }
        return true;
    }
    Session(const Model& m,ExpertCache* cache,bool draft,bool thermal,bool gpu_output,
            bool parallel,bool profile,const char* saved,hexagon::Mixer* npu=nullptr)
        :ref(m,cache),tokenizer(m.main),eos(m.main.meta.at("tokenizer.ggml.eos_token_id").number()),
         mtp(draft),adaptive(thermal),integer(gguf_dot::enabled),seed(saved),
         disk(saved?nullptr:std::getenv("BUDDY_SYSTEM_CACHE_DIR")) {
        ref.npu=npu;
        ref.parallel_experts=parallel;
        ref.profile=profile;
        if(gpu_output) ref.enable_gpu_output();
    }
#ifdef BUDDY_VULKAN
    void attach_gpu_layers(GpuLayers* layers) {ref.layers=layers;}   // --gpu-layers
#endif
    Plan prepare(const Chat& chat,size_t limit) {
        auto ids=tokenizer.encode(chat.render(ref.model.main),true);
        if(!limit || ids.empty() || ids.size()+limit-1>Reference::context)
            throw BadRequest("Prompt and completion exceed model context");
        auto system=tokenizer.encode(chat.render(ref.model.main,true),true);
        size_t n=system.size();
        if(n>=ids.size() || !std::ranges::equal(system,std::span(ids).first(n))) n=0;
        // The disk path is for a leading system block followed by a
        // user turn. Never persist an arbitrary partial conversation.
        auto first=std::find_if(chat.messages.begin(),chat.messages.end(),
            [](auto& message){return message.role!="system";});
        bool persist=disk.enabled() && n && first!=chat.messages.begin() &&
                     first!=chat.messages.end() && first->role=="user";
        layout(chat,ids.size(),n);
        return {ids.size(),limit,[this,ids=std::move(ids),n,limit,persist](const Emit& emit,const Check& check) {
            return generate(ids,n,limit,persist,emit,check);
        }};
    }
};
}
