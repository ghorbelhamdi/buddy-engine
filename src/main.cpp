// SPDX-License-Identifier: Apache-2.0
#include "tokenizer.hpp"
#include "gguf.hpp"
#include "chat.hpp"
#include "weights.hpp"
#include "forward.hpp"
#include "mtp.hpp"
#ifdef BUDDY_VULKAN
#include "gpu_layers.hpp"
#include "mcpm/runner.hpp"
#endif
#include "prefix.hpp"
#include "mcpm/reference.hpp"
#ifdef BUDDY_SERVER
#include "session.hpp"
#ifdef BUDDY_VULKAN
#include "mcpm/session.hpp"
#endif
#endif
#include <fstream>
#include <chrono>
#include <charconv>
#include <ctime>
#include <iostream>

using namespace buddy;
static uint32_t number(View text) {
    uint32_t value=0;
    auto end=text.data()+text.size();
    auto result=std::from_chars(text.data(),end,value);
    require(result.ec==std::errc{} && result.ptr==end,"expected unsigned integer");
    return value;
}

// What Linux says new programs can take without swapping (0: unknown).
static size_t memory_available() {
    std::ifstream f("/proc/meminfo");
    std::string line;
    while(std::getline(f,line)) if(line.starts_with("MemAvailable:")) return size_t(std::strtoull(line.c_str()+13,nullptr,10))*1024;
    return 0;
}
// MiniCPM5 for checks: its fast path is not there yet. Everything on the CPU, or the routed experts on the GPU, in
// expert_memory bytes, and with the inputs rounded as they are there.
static void run_slowly(const Model& m,const mcpm::Weights& weights,View cmd,std::span<char*> args,bool round,bool timings,
                       size_t expert_memory,size_t readers) {
    mcpm::Reference ref(weights);
#ifdef BUDDY_VULKAN
    std::unique_ptr<mcpm::Device> gpu;
    std::unique_ptr<mcpm::Arena> arena;
    std::unique_ptr<mcpm::Experts> experts;
    if(expert_memory) {
        gpu=std::make_unique<mcpm::Device>();
        arena=std::make_unique<mcpm::Arena>(*gpu,weights,expert_memory,readers);
        experts=std::make_unique<mcpm::Experts>(*gpu,weights,*arena);
        ref.routed=[&](size_t layer,const Batch& h) {return (*experts)(layer,h);};
        std::cerr<<"experts on "<<gpu->name<<": "<<arena->room(weights.sizes.first_expert_layer)<<" of "<<weights.sizes.experts<<" a layer in "<<(arena->bytes()>>20)<<" MiB\n";
        round=true;
    }
#else
    (void)readers;
    require(!expert_memory,"--gpu-experts needs a VULKAN=1 build");
#endif
    if(round) ref.round=[](const Tensor&,Output x) {mcpm::round_inputs(x);};
    auto write=[](const Vec& scores) {
        std::cout.write(reinterpret_cast<const char*>(scores.data()),std::streamsize(scores.size()*sizeof(float))).flush();
    };
    if(cmd!="generate") {
        std::vector<uint32_t> ids;
        for(auto arg:args) ids.push_back(number(arg));
        require(!ids.empty(),"no tokens");
        if(cmd=="forward") for(auto id:ids) write(ref.next({&id,1}));
        else for(auto& state:ref.forward(ids)) write(ref.scores({state})[0]);
        return;
    }
    require(args.size()==2,"generate MAX_TOKENS TEXT");
    Tokenizer tok(m.main);
    auto ids=tok.encode(args[1],true);
    using Clock=std::chrono::steady_clock;
    auto since=[](Clock::time_point t) {return std::chrono::duration<double>(Clock::now()-t).count();};
    for(uint32_t n=0,limit=number(args[0]);n<limit;n++) {
        const auto start=Clock::now();
        const auto id=greedy(ref.next(ids));
        if(timings) std::cerr<<ids.size()<<" tokens in "<<since(start)<<" s\n";
        if(tok.ends_answer(id)) break;
        std::cout<<tok.piece(id)<<std::flush;
        ids={id};
    }
}
#ifdef BUDDY_VULKAN
// MiniCPM5 on the GPU. The experts take the memory between least and most that is free beside the rest of the engine and
// what other apps need; least alone is taken as it is.
static std::unique_ptr<mcpm::Runner> open_runner(const mcpm::Weights& weights,size_t least,size_t most,size_t readers,bool exact) {
    const auto start=std::chrono::steady_clock::now();
    if(most>least) {
        const size_t beside=mcpm::Runner::beside+(size_t(1600)<<20),free=memory_available();
        least=std::clamp(free>beside?free-beside:0,least,most);
        std::cerr<<"expert memory: "<<(least>>20)<<" MiB ("<<(free>>20)<<" MiB of memory available)\n";
    }
    const char* storage=std::getenv("BUDDY_SYSTEM_CACHE_DIR");   // (the folder of the saved system prompts, private to the app)
    auto runner=std::make_unique<mcpm::Runner>(weights,least,readers,storage?storage:"",exact);
    auto& a=runner->memory();
    std::cerr<<"MiniCPM5 on "<<runner->device()<<": "<<a.room(weights.sizes.first_expert_layer)<<" of "<<weights.sizes.experts<<" experts a layer, "
             <<(a.bytes()>>20)<<" MiB, ready in "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<" s\n";
    return runner;
}
static void run_mcpm(const Model& m,mcpm::Runner& runner,View cmd,std::span<char*> args,bool timings,bool adaptive) {
    thermal::Scheduler scheduler(false,false);
    if(adaptive) runner.poll=[&] {scheduler.poll();};
    auto write=[](std::span<const float> scores) {
        std::cout.write(reinterpret_cast<const char*>(scores.data()),std::streamsize(scores.size_bytes())).flush();
    };
    if(cmd!="generate") {   // (batch too reads one by one here: every token's scores are wanted)
        for(auto arg:args) {const uint32_t id=number(arg); write(runner.read({&id,1}));}
        return;
    }
    require(args.size()==2,"generate MAX_TOKENS TEXT");
    Tokenizer tok(m.main);
    const auto ids=tok.encode(args[1],true);
    const uint32_t limit=number(args[0]);
    require(limit && !ids.empty() && ids.size()+limit<=mcpm::Runner::context,"prompt and generation exceed the context");
    using Clock=std::chrono::steady_clock;
    auto since=[](Clock::time_point t) {return std::chrono::duration<double>(Clock::now()-t).count();};
    auto start=Clock::now();
    Sampler greedily;
    uint32_t last=mcpm::best(runner.read(ids));
    if(timings) std::cerr<<"prompt_tokens="<<ids.size()<<" seconds="<<since(start)<<" prompt_tps="<<double(ids.size())/since(start)<<'\n';
    start=Clock::now();
    const auto halts=runner.routed().halts,misses=runner.memory().misses;
    uint32_t n=0;
    for(std::vector<uint32_t> next{last};n<limit;next=runner.next(last,greedily,limit-n,tok.turn_end())) {
        bool done=false;
        for(auto id:next) {
            if((done=tok.ends_answer(id))) break;
            std::cout<<tok.piece(id)<<std::flush;
            last=id;
            ++n;
        }
        if(done) break;
    }
    if(timings) std::cerr<<"decode_steps="<<n<<" seconds="<<since(start)<<" decode_tps="<<n/since(start)<<" halts="<<runner.routed().halts-halts
                         <<" experts_read="<<runner.memory().misses-misses<<" proposed="<<runner.proposed<<" accepted="<<runner.accepted<<" free_mib="<<(memory_available()>>20)<<'\n';
}
#endif
int main(int argc, char** argv) try {
#ifdef __ANDROID__
    if(argc && argv[0][0]=='/') prefix::executable=argv[0];
#endif
    if(argc==2 && View(argv[1])=="npu-probe") {
        hexagon::Mixer probe;
        std::cout<<"Hexagon v75 Q8 self-test passed (640 output values)\n";
        return 0;
    }
    bool use_npu=false;
    size_t budget=0,budget_max=0, readers=4, prefetch=0;
    const char* saved=nullptr;
    bool adaptive=false,direct=true,vulkan=false,gpu_experts=false, exact_experts=false,gpu_layers=false,gpu_output=false,parallel_experts=false,timings=false,profile=false,mtp=false,round=false;
    while(argc>=2) {
        View flag=argv[1];
        if(flag=="--prefix-state") {
            require(!saved && argc>=3,"expected one prefix path");
            saved=argv[2];argc-=2;argv+=2;continue;
        }
        if(flag=="--gguf-dot") {
            require(gguf_dot::available,"--gguf-dot requires a DOTPROD build");
            gguf_dot::enabled=true; --argc; ++argv; continue;
        }
        if(flag=="--round-inputs") {round=true; --argc; ++argv; continue;}
        if(flag=="--npu") {use_npu=true; --argc; ++argv; continue;}
        if(flag=="--thermal") { adaptive=true; --argc; ++argv; continue; }
        if(flag=="--mtp") { mtp=true; --argc; ++argv; continue; }
        if(flag=="--profile") { profile=timings=true; --argc; ++argv; continue; }
        if(flag=="--timings") { timings=true; --argc; ++argv; continue; }
        if(flag=="--parallel-experts") { parallel_experts=true; --argc; ++argv; continue; }
        if(flag=="--gpu-output") { gpu_output=true; --argc; ++argv; continue; }
        if(flag=="--vulkan-cache") { vulkan=true; --argc; ++argv; continue; }
        if(flag=="--gpu-experts") { gpu_experts=true; --argc; ++argv; continue; }
        if(flag=="--gpu-layers") { gpu_experts=gpu_layers=true; --argc; ++argv; continue; }
        if(flag=="--exact-experts") { exact_experts=true; --argc; ++argv; continue; }
        if(flag=="--buffered") { direct=false; --argc; ++argv; continue; }
        if(flag!="--cache-mib" && flag!="--cache-max-mib" && flag!="--readers" && flag!="--prefetch") break;
        require(argc>=3,"expected cache option value");
        if(flag=="--cache-mib") budget=mul(number(argv[2]),1u<<20);
        else if(flag=="--cache-max-mib") budget_max=mul(number(argv[2]),1u<<20);
        else if(flag=="--prefetch") prefetch=number(argv[2]);
        else readers=number(argv[2]);
        argc-=2; argv+=2;
    }
    const char* overlay=nullptr;
    if(argc>2 && View(argv[1])=="--overlay") {
        overlay=argv[2];
        argc-=2; argv+=2;
    }
    require(argc>=4,"usage: buddy-engine [--overlay FILE] SHARD1 SHARD2 inspect|encode|render|render-prefix|row|forward|batch|generate|save-prefix|serve ...");
    unsigned count=2;
    if(View(argv[1])=="--shards") {
        count=number(argv[2]);
        require(count>0 && count<=unsigned(argc-4),"missing shards or command");
        argc-=2; argv+=2;
    }
    Model m(std::vector<const char*>(argv+1,argv+count+1),overlay);
    argc-=int(count)-2; argv+=int(count)-2;
    View cmd=argv[3];
    bool saving=cmd=="save-prefix", serving=cmd=="serve";
    if(m.kind==Family::minicpm5) {
        mcpm::Weights weights(m);
        const bool runs=cmd=="generate" || cmd=="forward" || cmd=="batch";
        if(gpu_layers && (runs || serving)) {
#ifdef BUDDY_VULKAN
            // (--mtp and --gguf-dot, which Buddy gives, change nothing here)
            require(budget && !round && !saved && !use_npu && !gpu_output && !overlay,"MiniCPM5 on the GPU takes --gpu-layers, --cache-mib, --cache-max-mib, --readers, --thermal and --timings");
            gguf_dot::enabled=false;
            if(serving) require(argc==5 || argc==6,"serve PORT [MODEL_ALIAS]");
            const auto runner=open_runner(weights,budget,budget_max,readers,exact_experts || cmd=="forward" || cmd=="batch");
            if(serving) {
#ifdef BUDDY_SERVER
                const auto port=number(argv[4]);
                require(port<=65535,"invalid server port");
                mcpm::Session session(m,*runner,adaptive);
                service::serve(int(port),argc==6?argv[5]:"MiniCPM5-15B-A2.5B",
                    [&](const Chat& chat,size_t limit){return session.prepare(chat,limit);},
                    [&](const service::Check& check){return session.prepare_system(check);},m.kind);
                return 0;
#else
                throw std::runtime_error("serve requires a SERVER=1 build");
#endif
            }
            run_mcpm(m,*runner,cmd,{argv+4,size_t(argc-4)},timings,adaptive);
            return 0;
#else
            throw std::runtime_error("--gpu-layers needs a VULKAN=1 build");
#endif
        }
        if(runs) {
            require(bool(budget)==gpu_experts && !budget_max && !use_npu && !gguf_dot::enabled && !adaptive && !vulkan && !gpu_layers && !gpu_output && !mtp && !saved,
                    "MiniCPM5 needs --gpu-layers and --cache-mib; for checks it runs slowly on the CPU, with --timings, --round-inputs, or --gpu-experts with --cache-mib and --readers");
            run_slowly(m,weights,cmd,{argv+4,size_t(argc-4)},round,timings,budget,readers);
            return 0;
        }
        require(cmd=="inspect" || cmd=="encode" || cmd=="render" || cmd=="render-prefix" || cmd=="row",
                "unknown command for MiniCPM5");
    }
    require(!round,"--round-inputs is for MiniCPM5");
    require(!(mtp || saved) || cmd=="generate" || saving || serving,"prefix and draft options require generate, save-prefix or serve");
    require(!adaptive || saving || serving || cmd=="generate" || cmd=="batch" || cmd=="forward",
            "--thermal needs an inference command");
    std::unique_ptr<hexagon::Mixer> npu;
    if(use_npu) {
        require(gguf_dot::enabled && (saving || serving || cmd=="generate" || cmd=="batch"),
                "--npu needs --gguf-dot with generate, save-prefix, serve or batch");
        npu=std::make_unique<hexagon::Mixer>();
        std::cerr<<"Hexagon Q8 self-test passed, mixer offload ready for prompt batches of 4 to 64\n";
    }
    std::unique_ptr<ExpertCache> cache;
    if(budget && budget_max>budget) {
        // A bigger cache reads less from storage (4 GB against 3: 40% fewer reads on code), but only from memory that
        // is free now: beside the cache the engine takes up to 3.5 GB (measured while it reads a long prompt), and 1.6 GB
        // stay for the other apps, which Android closes otherwise.
        const size_t beside=size_t(5120)<<20,free=memory_available();
        const size_t room=free>beside?free-beside:0;
        budget=std::clamp(room,budget,budget_max);
        std::cerr<<"expert cache: "<<(budget>>20)<<" MiB ("<<(free>>20)<<" MiB of memory available)\n";
    }
    require(!(vulkan || prefetch || gpu_experts) || budget,"cache options need --cache-mib");
    if(budget) cache=std::make_unique<ExpertCache>(m,budget,readers,direct,vulkan,prefetch,gpu_experts);
#ifdef BUDDY_VULKAN
    if(gpu_experts) std::cerr<<"gpu experts on "<<cache->gpu()->device_name<<"\n";
    std::unique_ptr<GpuLayers> gpu_layer_path;
    if(gpu_layers) {
        auto t0=std::chrono::steady_clock::now();
        // (a prompt chunk holds up to all 256 experts of a layer)
        require(cache->holds_a_layer(),"--gpu-layers needs a cache of at least 256 experts (--cache-mib 256)");
        gpu_layer_path=std::make_unique<GpuLayers>(*cache->gpu(),m);
        std::cerr<<"gpu layers: "<<gpu_layer_path->weight_bytes/1048576<<" MiB of weights uploaded in "
                 <<std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()<<" s\n";
    }
    auto attach=[&](Reference& ref) {ref.layers=gpu_layer_path.get();};
#else
    require(!gpu_layers,"--gpu-layers needs a VULKAN=1 build");
    auto attach=[](Reference&) {};
#endif
    if(serving) {
#ifdef BUDDY_SERVER
        require(argc==5 || argc==6,"serve PORT [MODEL_ALIAS]");
        auto port=number(argv[4]);
        require(port<=65535,"invalid server port");
        service::Session session(m,cache.get(),mtp,adaptive,gpu_output,parallel_experts,profile,saved,npu.get());
#ifdef BUDDY_VULKAN
        session.attach_gpu_layers(gpu_layer_path.get());
#endif
        service::serve(int(port),argc==6?argv[5]:"Qwen4-35B-A3B",
            [&](const Chat& chat,size_t limit){return session.prepare(chat,limit);},
            [&](const service::Check& check){return session.prepare_system(check);},m.kind);
#else
        throw std::runtime_error("serve requires a SERVER=1 build");
#endif
    } else if(cmd=="inspect") {
        for(auto& [name,t]:m.index) {
            std::cout << name << ' ' << t->type << ' ' << t->data.size();
            for(size_t i=0;i<t->rank;i++) std::cout << ' ' << t->dim[i];
            std::cout << '\n';
        }
    } else if(cmd=="encode") {
        Tokenizer tok(m.main);
        for(int i=4;i<argc;++i) {
            View text=argv[i];
            require(!text.empty(),"need special flag");
            auto ids=tok.encode(text.substr(1),text.front()=='1');
            std::string decoded;
            for(auto id:ids) {std::cout << id << ' '; decoded+=tok.piece(id);}
            require(decoded==text.substr(1),"decode mismatch");
            std::cout << '\n';
        }
    } else if(cmd=="render" || cmd=="render-prefix") {
        Chat chat;
        int pos=4;
        auto next=[&](){require(pos<argc,"missing argument");return std::string(argv[pos++]);};
        chat.effort=next();
        while(pos<argc) {
            auto action=next();
            if(action=="schema") chat.schemas.push_back(next());
            else if(action=="message") chat.messages.push_back({next(),next(),next(),next(),{}});
            else if(action=="call" && !chat.messages.empty())
                chat.messages.back().calls.push_back({next(),next(),{}});
            else if(action=="arg" && !chat.messages.empty() && !chat.messages.back().calls.empty())
                chat.messages.back().calls.back().args.push_back({next(),next()});
            else throw std::runtime_error("invalid chat argument");
        }
        std::cout << chat.render(m.main,cmd=="render-prefix").text;
    } else if(cmd=="row") {
        require(argc==6,"row TENSOR INDEX");
        auto& t=m.at(argv[4]);
        std::vector<float> output(t.dim[0]);
        decode(t,number(argv[5]),output);
        std::cout.write(reinterpret_cast<const char*>(output.data()),output.size()*sizeof(float));
    } else if(cmd=="generate" || saving) {
        require(argc==6,"generate MAX_TOKENS TEXT or save-prefix FILE TEXT");
        uint32_t limit=saving?1:number(argv[4]);
        if(saving) {
            struct stat st{};
            require(lstat(argv[4],&st)<0 && errno==ENOENT,"prefix path exists or is inaccessible");
        }
        Tokenizer tok(m.main);
        auto ids=tok.encode(argv[5],true);
        require(limit && !ids.empty() && ids.size()+limit-1<=Reference::context,"prompt and generation exceed reference context");
        Reference ref(m,cache.get());
        ref.npu=npu.get();
        ref.parallel_experts=parallel_experts;
        attach(ref);
        ref.profile=profile;
        if(gpu_output && !saving) ref.enable_gpu_output();
        if(adaptive) ref.enable_thermal();
        const auto eos=tok.turn_end();
        std::unique_ptr<Speculator> spec;
        if(mtp && (saving || saved || limit>=3)) spec=std::make_unique<Speculator>(ref);
        size_t reused=0;
        double restore_seconds=0;
        if(saved) {
            auto begin=std::chrono::steady_clock::now();
            reused=prefix::Snapshot::read_file(saved,m,bool(spec),ids,gpu_experts,use_npu).install(ref,spec.get());
            restore_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
            if(timings) std::cerr<<"reused_tokens="<<reused<<" restore_seconds="<<restore_seconds<<'\n';
        }
        auto suffix=std::span<const uint32_t>(ids).subspan(reused);
        if(saving) {
            auto begin=std::chrono::steady_clock::now();
            prefix::prime(ref,spec.get(),suffix);
            auto ready=std::chrono::steady_clock::now();
            ref.state_to_cpu();
            if(spec) spec->draft_to_cpu();
            prefix::save(argv[4],ref,spec.get());
            if(timings) std::cerr<<"saved_tokens="<<ids.size()<<" new_tokens="<<suffix.size()
                <<" prime_seconds="<<std::chrono::duration<double>(ready-begin).count()
                <<" save_seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-ready).count()<<'\n';
            if(timings && npu) npu->report();
            if(cache) cache->report(std::cerr);
            return 0;
        }
        Sampler picker;   // (the command line's generate stays greedy: always the same answer for a test)
        double decode_seconds=0;
        uint32_t produced=0;
        uint32_t last=0;
        bool done=false;
        while(produced<limit && !done) {
            auto start=std::chrono::steady_clock::now();
            std::vector<uint32_t> chosen;
            if(!produced) chosen={spec?spec->start(suffix,picker):greedy(ref.prefill(suffix))};
            else if(spec && limit-produced>=2) chosen=spec->next(last,picker,limit-produced,eos);
            else chosen={greedy(ref.prefill({&last,1}))};
            if(timings) {
                double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
                if(!produced) std::cerr<<"prompt_tokens="<<suffix.size()<<" seconds="<<elapsed
                                        <<" prompt_tps="<<suffix.size()/elapsed
                                        <<" first_choice_seconds="<<elapsed+restore_seconds<<'\n';
                else decode_seconds+=elapsed;
            }
            for(uint32_t id:chosen) {
                ++produced;
                if(tok.ends_answer(id)) {done=true;break;}
                std::cout << tok.piece(id) << std::flush;
                last=id;
            }
        }
        if(timings && produced>1) std::cerr<<"decode_steps="<<produced-1<<" seconds="<<decode_seconds
                                          <<" decode_tps="<<(produced-1)/decode_seconds<<'\n';
        if(timings && spec) std::cerr<<"mtp_steps="<<spec->steps<<" mtp_proposed="<<spec->proposed<<" accepted="<<spec->accepted
                                     <<" draft_seconds="<<spec->draft_seconds<<" verify_seconds="<<spec->verify_seconds<<'\n';
        if(timings && spec && spec->looking) std::cerr<<"lookup_steps="<<spec->lookup_steps<<" lookup_proposed="<<spec->lookup_proposed
                                                      <<" lookup_accepted="<<spec->lookup_accepted<<'\n';
    } else if(cmd=="batch") {
        Reference ref(m,cache.get());
        ref.npu=npu.get();
        ref.parallel_experts=parallel_experts;
        attach(ref);
        ref.profile=profile;
        if(gpu_output) ref.enable_gpu_output();
        if(adaptive) ref.enable_thermal();
        std::vector<uint32_t> ids;
        for(int i=4;i<argc;++i) ids.push_back(number(argv[i]));
        auto batch=ref.forward(ids);
        for(auto& scores:batch)
            std::cout.write(reinterpret_cast<const char*>(scores.data()),scores.size()*sizeof(float));
    } else if(cmd=="forward") {
        Reference ref(m,cache.get());
        ref.npu=npu.get();
        ref.parallel_experts=parallel_experts;
        attach(ref);
        ref.profile=profile;
        if(gpu_output) ref.enable_gpu_output();
        if(adaptive) ref.enable_thermal();
        for(int i=4;i<argc;++i) {
            auto start=std::chrono::steady_clock::now();
            uint32_t id=number(argv[i]);
            auto scores=ref.forward({&id,1}).front();
            auto top=std::max_element(scores.begin(),scores.end());
            std::cerr << "position " << i-4 << " best " << top-scores.begin() << " logit " << *top
                      << " seconds " << std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count() << '\n';
            std::cout.write(reinterpret_cast<const char*>(scores.data()),scores.size()*sizeof(float)).flush();
        }
    } else throw std::runtime_error("unknown command");
    if(timings && npu) npu->report();
    if(cache) cache->report(std::cerr);
#ifdef BUDDY_VULKAN
    if(gpu_layer_path) std::cerr<<"gpu layers: "<<gpu_layer_path->submits<<" submissions, wait "<<gpu_layer_path->wait_seconds<<" s (chunk experts "<<gpu_layer_path->chunk_expert_seconds<<": gate/up "<<gpu_layer_path->chunk_phase[0]<<" quant "<<gpu_layer_path->chunk_phase[1]<<" down "<<gpu_layer_path->chunk_phase[2]<<" sum "<<gpu_layer_path->chunk_phase[3]<<")"
                                <<" s, GPU busy experts "<<gpu_layer_path->gpu_expert_seconds<<" s layers "<<gpu_layer_path->gpu_layer_seconds
                                <<" s, recording "<<gpu_layer_path->record_seconds<<" s, vkQueueSubmit "<<gpu_layer_path->submit_seconds<<" s\n";
    if(gpu_layer_path) gpu_layer_path->kernel_report();
#endif
    return 0;
} catch(const std::exception& e) {
    std::cerr << "buddy-engine: " << e.what() << '\n';
    // also kept in BUDDY_ERROR_LOG: the app's log of a start is replaced by its next target's (a GPU the GPU paths
    // can't use, then the hybrid target starts), this file next to the models keeps why
    if(const char* path=std::getenv("BUDDY_ERROR_LOG"))
        if(FILE* f=std::fopen(path,"a")) {
            std::time_t now=std::time(nullptr);
            char when[32]; std::strftime(when,sizeof when,"%Y-%m-%dT%H:%M:%SZ",std::gmtime(&now));
            std::fprintf(f,"%s engine stopped: %s\n",when,e.what());
            std::fclose(f);
        }
    return 1;
}
