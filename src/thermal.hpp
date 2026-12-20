// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <functional>
#include <cstdlib>
#include <thread>
#include <atomic>
#include "workers.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <dirent.h>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace buddy::thermal {
inline std::atomic<bool> cooling{false};   // a cooling pause is under way (shown in the app's live line)
struct Reading {
    int status=-1;
    float forecast=NAN,skin=NAN,cpu=NAN,gpu=NAN,hvx=NAN;
};

struct Placement {
    size_t lanes=4;
    bool gpu=false,stop=false;
    bool operator==(const Placement&) const = default;
};

// The skin temperature the engine pauses at (BUDDY_SKIN_LIMIT, 45..55 C; default 53). Fewer workers from 6 C and
// 3 C below it; after a pause it resumes 3 C below. Android's own thermal status still pauses it at severe.
inline std::atomic<float> live_skin_limit{NAN};   // set while running (the app's slider: BUDDY_SKIN_LIMIT_FILE)
// BUDDY_SKIN_LIMIT_FILE: a file holding the limit, read where the limit is used, once a second at most.
inline void refresh_skin_limit() {
    static std::atomic<long long> last{0};
    static const char* path=std::getenv("BUDDY_SKIN_LIMIT_FILE");
    if(!path || !*path) return;
    long long now=std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    long long before=last.load(std::memory_order_relaxed);
    if(now-before<1000 || !last.compare_exchange_strong(before,now)) return;
    if(FILE* f=std::fopen(path,"r")) {
        float x=NAN;
        if(std::fscanf(f,"%f",&x)==1 && std::isfinite(x)) live_skin_limit=x;
        std::fclose(f);
    }
}
// A limit of 0 (the app's "off", or BUDDY_SKIN_LIMIT=0): the skin temperature and Android's forecast change nothing.
// Android's own severe status still pauses the engine.
inline bool heat_unlimited() {
    static const bool start=[] {
        const char* v=std::getenv("BUDDY_SKIN_LIMIT");
        return v && *v && std::strtof(v,nullptr)==0;
    }();
    float live=live_skin_limit.load(std::memory_order_relaxed);
    return std::isfinite(live) ? live==0 : start;
}
inline float skin_limit() {
    if(heat_unlimited()) return 1e9f;
    static const float start=[] {
        const char* v=std::getenv("BUDDY_SKIN_LIMIT");
        float x=v && *v ? std::strtof(v,nullptr) : 53.f;
        return std::isfinite(x) ? std::clamp(x,45.f,55.f) : 53.f;
    }();
    float live=live_skin_limit.load(std::memory_order_relaxed);
    return std::isfinite(live) ? std::clamp(live,45.f,55.f) : start;
}
// Tuned on a Snapdragon 8 Gen 3 phone. Never modify OS temperature limits,
// clocks, cpusets or Android's own thermal service. Sample at layer boundaries.
struct Policy {
    Placement current{};
    int cool=0;
    Placement update(const Reading& r,bool hardware_gpu) {
        if(current.stop) return current;
        const bool forecast=std::isfinite(r.forecast) && r.forecast>=0;
        const bool skin=std::isfinite(r.skin);
        const bool known=forecast || skin || r.status>=0;
        // A missing forecast can be temporary. Do not treat NaN as cool.
        const float limit=skin_limit();
        if(r.status>=3 || (skin && r.skin>=limit)) {
            current={1,false,true};
            return current;
        }
        size_t requested=4;
        if(heat_unlimited()) {current={4,false,false};cool=0;return current;}
        if(!known || r.status>=2 || (forecast && r.forecast>=0.80f) || r.skin>=limit-6)
            requested=2;
        if((forecast && r.forecast>=0.95f) || r.skin>=limit-3) requested=1;
        if(requested<current.lanes) {
            current.lanes=requested;cool=0;
        } else if(requested>current.lanes) {
            bool recovering=known && r.status<2 &&
                (forecast || skin || r.status==0) &&
                (!forecast || r.forecast<(current.lanes==1?0.86f:0.72f)) &&
                (!skin || r.skin<(current.lanes==1?limit-5:limit-8));
            cool=recovering?cool+1:0;
            if(cool>=3) {current.lanes*=2;cool=0;}
        } else cool=0;
        bool cooler=std::isfinite(r.cpu) && std::isfinite(r.gpu) &&
                    r.cpu-r.gpu>=(current.gpu?4.f:8.f);
        current.gpu=hardware_gpu && current.lanes==2 && cooler && r.gpu<70;
        return current;
    }
};

// Do not send new prompt work to a hot HVX unit. Unknown temperature
// is acceptable only when there is no indication of thermal pressure.
struct HvxPolicy {
    bool hot=false,allowed=false;
    void update(const Reading& r,Placement placement) {
        if(std::isfinite(r.hvx)) {
            if(r.hvx>=75) hot=true;
            else if(r.hvx<65) hot=false;
        }
        allowed=!hot && !placement.stop && placement.lanes>=2 &&
                (std::isfinite(r.hvx) || placement.lanes==4);
    }
};

class Sensors {
    std::vector<std::string> cpu,gpu,skin,hvx;
#ifdef __ANDROID__
    // Resolve the platform API at runtime so older Termux and NDK builds
    // need no link-time thermal dependency. The status enum has an int ABI.
    struct Manager;
    void* lib=nullptr;
    Manager* manager=nullptr;
    void (*release)(Manager*)=nullptr;
    int (*status)(Manager*)=nullptr;
    float (*forecast)(Manager*,int)=nullptr;
    template<class P> P symbol(const char* name) {return reinterpret_cast<P>(dlsym(lib,name));}
#endif
    static float hottest(const std::vector<std::string>& paths) {
        float value=NAN;
        for(auto& path:paths) {
            auto f=std::fopen(path.c_str(),"r");
            if(!f) continue;
            int m;
            if(std::fscanf(f,"%d",&m)==1 && m>=-20000 && m<=150000)
                value=std::fmax(value,m*0.001f);
            std::fclose(f);
        }
        return value;
    }
public:
    Sensors() {
        auto dir=opendir("/sys/class/thermal");
        if(dir) {
            while(auto e=readdir(dir)) {
                std::string name=e->d_name;
                if(!name.starts_with("thermal_zone")) continue;
                auto base="/sys/class/thermal/"+name+"/";
                auto f=std::fopen((base+"type").c_str(),"r");
                if(!f) continue;
                char type[64]{};
                int ok=std::fscanf(f,"%63s",type);
                std::fclose(f);
                if(ok!=1) continue;
                std::string tag=type;
                if(tag=="skin-msm-therm") skin.push_back(base+"temp");
                if(tag.starts_with("cpuss-")) cpu.push_back(base+"temp");
                if(tag.starts_with("nsphvx-")) hvx.push_back(base+"temp");
                if(tag.starts_with("gpuss-")) gpu.push_back(base+"temp");
            }
            closedir(dir);
        }
#ifdef __ANDROID__
        lib=dlopen("libandroid.so",RTLD_NOW|RTLD_LOCAL);
        if(lib) {
            auto acquire=symbol<Manager*(*)()>("AThermal_acquireManager");
            release=symbol<decltype(release)>("AThermal_releaseManager");
            status=symbol<decltype(status)>("AThermal_getCurrentThermalStatus");
            forecast=symbol<decltype(forecast)>("AThermal_getThermalHeadroom");
            if(acquire && release && status) manager=acquire();
        }
#endif
    }
    Sensors(const Sensors&)=delete;
    ~Sensors() {
#ifdef __ANDROID__
        if(manager) release(manager);
        if(lib) dlclose(lib);
#endif
    }
    Reading read() const {
        Reading r;
#ifdef __ANDROID__
        if(manager) {
            r.status=status(manager);
            if(forecast) r.forecast=forecast(manager,10);
        }
#endif
        r.skin=hottest(skin);
        r.cpu=hottest(cpu);
        r.gpu=hottest(gpu);
        r.hvx=hottest(hvx);
        return r;
    }
};

class Scheduler {
    using Clock=std::chrono::steady_clock;
    Sensors source;
    Policy policy;
    HvxPolicy hvx;
    Clock::time_point next{};
    size_t previous_limit=worker_limit;
    bool gpu_ready=false,trace=false;
    float skin=NAN;
public:
    Scheduler(bool hardware_gpu,bool verbose):gpu_ready(hardware_gpu),trace(verbose) {}
    ~Scheduler() {worker_limit=previous_limit;}
    // Too hot (skin at skin_limit() or Android's status severe): pause until it cools rather than fail the request
    // (a 4K-token agent prompt crossed the limit on the GPU path and was lost two minutes in). Resume 3 C below and
    // with a status under severe; fail only if it stays hot for two minutes.
    void cool_down(const std::function<void()>& check) {
        std::fprintf(stderr,"thermal pause: cooling before continuing\n");
        cooling=true;
        struct Done { ~Done() {cooling=false;} } done;
        auto start=Clock::now(), since=start;
        float coolest=INFINITY;
        for(;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            if(check) check();   // (the request's own check: its client left, or a chat asks a warm-up for the model)
            refresh_skin_limit();
            auto r=source.read();
            skin=r.skin;
            // (still cooling: the two minutes count from the last drop, e.g. after the limit was set lower)
            if(std::isfinite(r.skin) && r.skin<coolest-0.3f) {coolest=r.skin; start=Clock::now();}
            bool status_ok=r.status<3, skin_ok=!std::isfinite(r.skin) || r.skin<skin_limit()-3;
            if(status_ok && skin_ok) {
                policy.current={1,false,false};
                policy.cool=0;
                worker_limit=std::min(previous_limit,size_t(1));
                next=Clock::now()+std::chrono::seconds(1);
                std::fprintf(stderr,"thermal resume skin_c=%.1f status=%d after %.0f s\n",r.skin,r.status,
                             std::chrono::duration<double>(Clock::now()-since).count());
                return;
            }
            if(Clock::now()-start>std::chrono::minutes(2)) throw std::runtime_error("thermal stop: the phone stayed too hot for two minutes");
        }
    }
    void poll(const std::function<void()>& check={}) {
        refresh_skin_limit();
        if(policy.current.stop) cool_down(check);
        auto now=Clock::now();
        if(now<next) return;
        bool first=next==Clock::time_point{};
        next=now+std::chrono::seconds(1);
        auto before=policy.current;
        auto r=source.read();
        skin=r.skin;
        auto p=policy.update(r,gpu_ready);
        bool was_allowed=hvx.allowed;
        hvx.update(r,p);
        worker_limit=std::min({previous_limit,worker_config().lanes,p.lanes});
        if(first || trace || p!=before || was_allowed!=hvx.allowed)
            std::fprintf(stderr,"thermal status=%d forecast=%.3f skin_c=%.1f cpu_c=%.1f gpu_c=%.1f hvx_c=%.1f hvx_allowed=%d lanes=%zu output=%s\n",
                         r.status,r.forecast,r.skin,r.cpu,r.gpu,r.hvx,int(hvx.allowed),worker_limit,p.stop?"stop":p.gpu?"gpu":"cpu");
        if(p.stop) cool_down(check);
    }
    bool allow_hvx() const {return hvx.allowed;}
    float skin_c() const {return skin;}
    bool use_gpu() const {return policy.current.gpu;}
};
}
