// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <fstream>
#include <ctime>
#include "service.hpp"
#include "continuation.hpp"
#include "system_cache.hpp"
#include "status_file.hpp"
#include "tokenizer.hpp"
#include <chrono>

namespace buddy::service {
// One active conversation and one detached checkpoint before the first
// non-system message. HTTP requests never share a mutable forward pass.
// BUDDY_TIMINGS_LOG: after a request's prompt is read, one block appended to that file: the tokens, the time and,
// with the GPU layers, where the GPU's time went (its counters before and after), the expert cache and the NPU.
struct Timing {
    Reference& ref;
    const char* path=std::getenv("BUDDY_TIMINGS_LOG");
#ifdef BUDDY_VULKAN
    struct Gpu {uint64_t submits=0; double wait=0,experts=0,phase[4]={},busy_experts=0,busy_layers=0,record=0,submit=0;};
    Gpu snap() const {
        Gpu g;
        if(auto* l=ref.layers) {
            g.submits=l->submits; g.wait=l->wait_seconds; g.experts=l->chunk_expert_seconds;
            for(int i=0;i<4;i++) g.phase[i]=l->chunk_phase[i];
            g.busy_experts=l->gpu_expert_seconds; g.busy_layers=l->gpu_layer_seconds;
            g.record=l->record_seconds; g.submit=l->submit_seconds;
        }
        return g;
    }
    Gpu before=path && *path?snap():Gpu{};
    std::map<std::string,std::pair<double,size_t>> kernels_before=path && *path && ref.layers?ref.layers->kernels():decltype(kernels_before){};
#endif
    size_t reused=0;   // tokens the request didn't read (kept or restored)
    std::optional<PromptTimes> cpu;
    Timing(Reference& r,PromptTimes::Clock::time_point start):ref(r) {
        if(!path || !*path) return;
        const double* gpu=nullptr;
#ifdef BUDDY_VULKAN
        if(ref.layers) gpu=&ref.layers->wait_seconds;
#endif
        ref.prompt_times=&cpu.emplace(start,gpu,ref.cache?&ref.cache->wait_seconds:nullptr);
    }
    ~Timing() {ref.prompt_times=nullptr;}

    struct Counters {
        size_t proposed=0,accepted=0,lookup_steps=0,lookup_proposed=0,lookup_accepted=0;
        uint64_t hits=0,misses=0;
        double readers=0,gpu_wait=0,draft=0,verify=0;
    };
    Counters counters(const Speculator* spec) const {
        Counters c;
        if(spec) {
            c.proposed=spec->proposed; c.accepted=spec->accepted;
            c.lookup_steps=spec->lookup_steps; c.lookup_proposed=spec->lookup_proposed; c.lookup_accepted=spec->lookup_accepted;
            c.draft=spec->draft_seconds; c.verify=spec->verify_seconds;
        }
        if(ref.cache) {
            c.hits=ref.cache->hits; c.misses=ref.cache->misses;
            c.readers=ref.cache->wait_seconds;
        }
#ifdef BUDDY_VULKAN
        if(ref.layers) c.gpu_wait=ref.layers->wait_seconds;
#endif
        return c;
    }
    Counters previous;
    size_t written=0,lanes=0,changes=0;
    double elapsed=0;
    size_t current_lanes() const {return std::min(worker_limit,worker_config().lanes);}
    void begin_writing(const Speculator* spec) {
        previous=counters(spec);
        lanes=current_lanes();
    }
    // Deltas since the previous line. The first token was scored during prompt reading.
    void writing(const Speculator* spec,size_t produced,double seconds,bool final=false) {
        auto n=current_lanes();
        if(n!=lanes) {lanes=n; ++changes;}
        if(!final && seconds-elapsed<3) return;
        auto c=counters(spec);
        bool gpu=false;
#ifdef BUDDY_VULKAN
        gpu=ref.layers || (ref.gpu && (!ref.scheduler || ref.scheduler->use_gpu()));
#endif
        std::ofstream out(path,std::ios::app);
        out<<"writing tokens="<<produced-written<<" seconds="<<seconds-elapsed
           <<" total_tokens="<<produced<<" total_seconds="<<seconds
           <<" proposed="<<c.proposed-previous.proposed<<" accepted="<<c.accepted-previous.accepted
           <<" lanes="<<lanes<<" lane_changes="<<changes<<" gpu_output="<<int(gpu)
           <<" skin_c="<<(ref.scheduler?ref.scheduler->skin_c():NAN)
           <<" hits="<<c.hits-previous.hits<<" misses="<<c.misses-previous.misses
           <<" reader_wait="<<c.readers-previous.readers<<" gpu_wait="<<c.gpu_wait-previous.gpu_wait
           <<" draft_s="<<c.draft-previous.draft<<" verify_s="<<c.verify-previous.verify<<" final="<<int(final);
        if(spec && spec->looking) out<<" lookup_steps="<<c.lookup_steps-previous.lookup_steps<<" lookup_proposed="<<c.lookup_proposed-previous.lookup_proposed
                                     <<" lookup_accepted="<<c.lookup_accepted-previous.lookup_accepted;
        out<<'\n';
        previous=c; changes=0; written=produced; elapsed=seconds;
    }
    void prompt(size_t total,const ReuseCheck& reuse,std::chrono::steady_clock::time_point start) {
        if(!path || !*path) return;
        ref.prompt_times=nullptr;
        cpu->enter(PromptTimes::session);
        std::ofstream out(path,std::ios::app);
        if(!out) return;
        double s=std::chrono::duration<double>(cpu->last-start).count();
        size_t read=total-reused;
        out<<"== prompt "<<total<<" tokens, "<<reused<<" kept, "<<read<<" read in "<<s<<" s ("<<(read/std::max(s,1e-6))<<" tok/s)\n";
#ifdef BUDDY_VULKAN
        if(ref.layers) {
            Gpu a=snap(),&b=before;
            out<<"gpu: "<<a.submits-b.submits<<" submissions, wait "<<a.wait-b.wait<<" s; chunk experts "<<a.experts-b.experts
               <<" s (gate/up "<<a.phase[0]-b.phase[0]<<" quant "<<a.phase[1]-b.phase[1]<<" down "<<a.phase[2]-b.phase[2]
               <<" sum "<<a.phase[3]-b.phase[3]<<"); GPU busy experts "<<a.busy_experts-b.busy_experts<<" s layers "
               <<a.busy_layers-b.busy_layers<<" s; recording "<<a.record-b.record<<" s; vkQueueSubmit "<<a.submit-b.submit<<" s\n";
            // BUDDY_GPU_STAMPS=2: each kernel's GPU time in this request, the longest first
            std::vector<std::tuple<double,size_t,std::string>> rows;
            for(auto& [name,v]:ref.layers->kernels()) {
                auto was=kernels_before.find(name);
                double t=v.first-(was==kernels_before.end()?0:was->second.first);
                size_t n=v.second-(was==kernels_before.end()?0:was->second.second);
                if(n) rows.push_back({t,n,name});
            }
            std::sort(rows.begin(),rows.end(),[](auto& x,auto& y){return std::get<0>(x)>std::get<0>(y);});
            for(auto& [t,n,name]:rows)
                out<<"kernel "<<name<<" "<<t<<" s, "<<n<<" runs, "<<1e6*t/double(n)<<" us each\n";
        }
#endif
        if(reuse.history)
            out<<"reuse warm="<<int(reuse.warm)<<" synced="<<int(reuse.synced)<<" history="<<reuse.history
               <<" canonical="<<reuse.canonical<<" common="<<reuse.common
               <<" same_bytes="<<int(reuse.same_bytes)<<" turn="<<reuse.turn<<" extended="<<int(reuse.extended)<<'\n';
        cpu->report(out);
        if(ref.cache) ref.cache->report(out);
        out.flush();
    }
};

class Session {
    using Clock=std::chrono::steady_clock;
    using Tokens=std::span<const uint32_t>;
    Reference ref;
    Tokenizer tokenizer;
    uint32_t eos;   // the token that closes a turn (an answer can have others: Tokenizer::ends_answer)
    bool mtp,adaptive,integer,warm=false;
    size_t resumable=0;   // tokens read by whole steps in a request that did not finish (see generate)
    const char* seed;
    prefix::SystemCache disk;
    StatusFile status;   // BUDDY_STATUS_FILE: live progress for the app
    std::unique_ptr<Speculator> spec;
    std::unique_ptr<prefix::Snapshot> base;
    std::optional<ToolTurn> turn;
    const bool keep_tools=[] {
        const char* v=std::getenv("BUDDY_KEEP_TOOLS");
        return v && View(v)=="1";
    }();
    void reset() {
        warm=false;
        turn.reset();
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
    bool generate(Tokens ids,size_t boundary,size_t limit,bool persist,const Sampling& sampling,const ReuseCheck& reuse,const Emit& emit,
                  const Check& check) {
        Sampler sampler(sampling);
        struct Scope {
            Reference& ref;
            bool old=gguf_dot::enabled;
            ~Scope() {
                if(ref.npu) ref.npu->report();
                ref.check_request={};
                ref.on_step=nullptr;
                ref.on_partial=nullptr;
                ref.expect_nothing();
                ref.scheduler.reset();
                gguf_dot::enabled=old;
                std::fprintf(stderr,"release: local request\n");
            }
        } scope{ref};
        struct Idle { StatusFile& s; ~Idle() {s.idle();} } idle{status};
        status.begin();
        ref.on_step=[this,total=ids.size()] {status.reading(ref.shown(),total);};
        ref.on_partial=[this,total=ids.size()](size_t through) {status.reading(through,total);};
        std::fprintf(stderr,"launch_slot_local n_prompt=%zu\n",ids.size());
        gguf_dot::enabled=integer;
        ref.check_request=check;
        check();
        if(adaptive) ref.enable_thermal();
        auto start=Clock::now();
        Timing timing(ref,start);   // BUDDY_TIMINGS_LOG: where this request's prompt reading went
        auto prefix_ids=ids.first(boundary);
        bool continuing=warm && ref.history.size()>=boundary && ref.history.size()<ids.size()
            && std::ranges::equal(ref.history,ids.first(ref.history.size()));
        turn.reset();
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
        timing.reused=reused;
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
                const size_t n=ref.history.size(),step=std::min<size_t>(ref.prompt_step(),end-n);
                const size_t known=n+step<end?end:std::max(end,ids.size()-1);   // (this read's end, or the request's)
                ref.expect(step,std::span<const uint32_t>(ids).subspan(n+step,known-(n+step)));
                prefix::prime(ref,spec.get(),ids.subspan(n,step));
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
            return spec?spec->start(suffix,sampler):sampler.pick(ref.prefill(suffix));
        };
        check();
        resumable=0;   // (from here the state moves token by token, with the draft's)
        uint32_t last=score(ids.subspan(ref.history.size()));
        timing.prompt(ids.size(),reuse,start);
        progress();
        const auto writing=Clock::now();
        ref.on_step=nullptr; ref.on_partial=nullptr;
        status.begin();
        size_t produced=0;
        if(timing.cpu) timing.begin_writing(spec.get());
        auto finish=[&](bool end) {
            if(timing.cpu) timing.writing(spec.get(),produced,std::chrono::duration<double>(Clock::now()-writing).count(),true);
            warm=true;
            return end;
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
            // the writing speed for Buddy's status line: tokens after the first (which ended the prompt read)
            auto t=std::chrono::duration<double>(Clock::now()-writing).count();
            if(produced>1) std::fprintf(stderr,"decode, n_tokens = %zu, t = %.2f s / %.2f tokens per second\n",
                                        produced,t,(produced-1)/std::max(t,1e-6));
            status.writing(produced);
            if(timing.cpu) timing.writing(spec.get(),produced,t);
            if(spec && limit-produced>=2) next=spec->next(last,sampler,limit-produced,eos);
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
    std::vector<uint32_t> encode(const Prompt& prompt) const {return tokenizer.encode(prompt.text,true,prompt.content);}
    // BUDDY_PROMPT_LOG: one line per request with the prompt's shape (token counts, tool names, message sizes; never
    // their text), to see what makes a prompt long. The file keeps the last 200 lines.
    void layout(const Chat& chat,size_t total,size_t system) const {
        const char* path=std::getenv("BUDDY_PROMPT_LOG");
        if(!path || !*path) return;
        std::string line=std::to_string(std::time(nullptr))+" total="+std::to_string(total)+" system="+std::to_string(system);
        Chat tools_only;
        tools_only.schemas=chat.schemas;
        tools_only.effort=chat.effort;
        line+=" cut="+std::to_string(marker_cut(encode(chat.render(ref.model.main,true))));
        line+=" tools_block="+std::to_string(encode(tools_only.render(ref.model.main,true)).size());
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
                s.ref.on_step=nullptr; s.ref.on_partial=nullptr; s.ref.expect_nothing(); s.ref.check_request={}; s.ref.scheduler.reset(); gguf_dot::enabled=old;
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
            ref.on_step=[&] {check(); status.preparing(done+ref.shown(),total);};
            ref.on_partial=[&](size_t through) {status.preparing(done+through,total);};
            Tokens all(tokens);
            while(ref.history.size()<all.size()) {
                check();
                const size_t n=ref.history.size(),step=std::min<size_t>(ref.prompt_step(),all.size()-n);
                ref.expect(step,std::span<const uint32_t>(all).subspan(n+step));
                prefix::prime(ref,spec.get(),all.subspan(n,step));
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
        :ref(m,cache),tokenizer(m.main),eos(tokenizer.turn_end()),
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
        const char* log=std::getenv("BUDDY_TIMINGS_LOG");
        const bool trace=log && *log;
        Chat::AssistantEnd end{turn?turn->request.messages.size():0};
        auto prompt=chat.render(ref.model.main,false,turn?&end:nullptr);
        auto ids=encode(prompt);
        ReuseCheck reuse;
        if(trace || keep_tools) {
            reuse.warm=warm;
            reuse.synced=!ref.mid_step && (!spec || spec->draft.position==ref.history.size());
            if(trace) reuse.inspect(tokenizer,ref.history,ids,prompt.text);
        }
        if(!limit || ids.empty() || limit>Reference::context+1)
            throw BadRequest("Prompt and completion exceed model context");
        // A client asks for more than most answers need. The answer gets what the context has left, and a request is
        // refused only when that is less than a short answer.
        constexpr size_t least=1024;
        const size_t room=Reference::context+1-std::min(limit,least);
        if(warm && turn) {
            if(trace) {
                auto mismatch=turn->compare(chat);
                reuse.turn=mismatch?mismatch:"match";
            }
            if(keep_tools && end.offset && reuse.synced)
                reuse.extended=turn->extend(chat,tokenizer,ref.history,eos,prompt.from(end.offset),room,ids);
        }
        if(ids.size()>room) throw BadRequest("Prompt and completion exceed model context ("+
            std::to_string(ids.size())+" of "+std::to_string(Reference::context)+" tokens used)");
        limit=std::min(limit,Reference::context+1-ids.size());
        auto system=encode(chat.render(ref.model.main,true));
        size_t n=system.size();
        if(n>=ids.size() || !std::ranges::equal(system,std::span(ids).first(n))) n=0;
        // The disk path is for a leading system block followed by a
        // user turn. Never persist an arbitrary partial conversation.
        auto first=std::find_if(chat.messages.begin(),chat.messages.end(),
            [](auto& message){return message.role!="system";});
        bool persist=disk.enabled() && n && first!=chat.messages.begin() &&
                     first!=chat.messages.end() && first->role=="user";
        layout(chat,ids.size(),n);
        Plan plan{ids.size(),limit,[this,ids=std::move(ids),n,limit,persist,reuse,sampling=chat.sampling]
                  (const Emit& emit,const Check& check) {
            return generate(ids,n,limit,persist,sampling,reuse,emit,check);
        }};
        if(keep_tools || trace) plan.remember=[this](const Chat& request,Message answer) {
            if(warm) turn.emplace(request,std::move(answer));
        };
        return plan;
    }
};
}
