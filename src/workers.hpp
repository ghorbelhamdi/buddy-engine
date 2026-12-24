// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <fstream>
#include <climits>
#include <algorithm>
#include <atomic>
#include <charconv>
#include <memory>
#include <string_view>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif

namespace buddy {
inline thread_local bool serial_rows=false;
inline thread_local size_t worker_limit=16;

// Lanes, CPU placement and spinning, from the environment (read once):
//   BUDDY_THREADS  lanes including the submitting thread (default 4, 1..16)
//   BUDDY_CPUS     CPUs to pin lanes to, e.g. "7,2,3,4,5,6" or "2-7"; lane i takes the i-th
//                  listed CPU (the submitting thread is lane 0). Unset: no pinning.
//   BUDDY_SPIN_US  how long an idle worker / the waiting submitter polls before sleeping
//                  (default 200). A token issues hundreds of passes; a sleeping worker
//                  costs a scheduler wake-up on each.
// Each row is still computed by exactly one lane, in the same order, so results do not
// depend on these settings.
struct WorkerConfig {
    size_t lanes=4;
    std::vector<int> cpus;
    long spin_us=200;
    static WorkerConfig from_env() {
        WorkerConfig c;
        if(const char* v=std::getenv("BUDDY_THREADS")) {
            long n=std::strtol(v,nullptr,10);
            if(n>=1 && n<=16) c.lanes=size_t(n);
        }
        if(const char* v=std::getenv("BUDDY_SPIN_US")) c.spin_us=std::clamp(std::strtol(v,nullptr,10),0L,1000000L);
        if(const char* v=std::getenv("BUDDY_CPUS")) {
            std::string s=v;
            size_t i=0;
            while(i<s.size()) {
                size_t j=s.find(',',i);
                if(j==std::string::npos) j=s.size();
                std::string part=s.substr(i,j-i);
                size_t dash=part.find('-');
                if(!part.empty()) {
                    auto cpu=[](std::string_view text) {
                        int n=-1;
                        auto end=text.data()+text.size();
                        auto [ptr,ec]=std::from_chars(text.data(),end,n);
                        return ec==std::errc{} && ptr==end && n>=0 && n<64?n:-1;
                    };
                    int a=cpu(std::string_view(part).substr(0,dash));
                    int b=dash==std::string::npos?a:cpu(std::string_view(part).substr(dash+1));
                    if(a>=0) for(int k=a;k<=b && c.cpus.size()<16;k++) c.cpus.push_back(k);
                }
                i=j+1;
            }
        }
        return c;
    }
};
inline const WorkerConfig& worker_config() {
    static const WorkerConfig c=WorkerConfig::from_env();
    return c;
}
inline void pin_to(int cpu) {
#if defined(__linux__)
    if(cpu<0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu,&set);
    sched_setaffinity(0,sizeof(set),&set); // best effort: a refused pin leaves the thread where it was
#else
    (void)cpu;
#endif
}

// Keep the calling thread off the slowest cores (a new thread often starts there). Best effort, once per thread.
inline void prefer_fast_cores() {
#ifdef __linux__
    static const auto fast=[] {
        std::vector<std::pair<int,long>> cores;
        long slowest=LONG_MAX;
        for(int cpu=0;cpu<64;cpu++) {
            std::ifstream f("/sys/devices/system/cpu/cpu"+std::to_string(cpu)+"/cpufreq/cpuinfo_max_freq");
            long khz=0;
            if(!(f>>khz)) break;
            cores.push_back({cpu,khz}); slowest=std::min(slowest,khz);
        }
        cpu_set_t set;
        CPU_ZERO(&set);
        for(auto [cpu,khz]:cores) if(khz>slowest) CPU_SET(cpu,&set);
        return set;
    }();
    if(CPU_COUNT(&fast)>=2) sched_setaffinity(0,sizeof(fast),&fast);
#endif
}

// One submitting thread plus lanes-1 background workers. Each pass completes
// before the caller can release the input/output spans.
class RowWorkers {
    std::mutex lock;
    std::condition_variable work, finished;
    std::vector<std::thread> pool;
    std::vector<std::exception_ptr> errors;
    std::function<void(size_t,size_t)> job;
    size_t lanes=4, rows=0;
    std::atomic<size_t> epoch{0}, busy{0};
    std::atomic<bool> stop{false};
    long spin_us=200;

    void run(size_t lane) noexcept {
        try {
            job(rows*lane/lanes,rows*(lane+1)/lanes);
        } catch(...) {errors[lane]=std::current_exception();}
    }
    template<class Ready> bool spin(Ready ready) const {
        if(spin_us<=0) return ready();
        const auto until=std::chrono::steady_clock::now()+std::chrono::microseconds(spin_us);
        unsigned n=0;
        while(!ready()) {
            if((++n&63)==0 && std::chrono::steady_clock::now()>until) return false;
        }
        return true;
    }
    void worker(size_t lane,int cpu) {
        pin_to(cpu);
        size_t seen=0;
        for(;;) {
            if(!spin([&]{return stop.load(std::memory_order_acquire) || epoch.load(std::memory_order_acquire)!=seen;})) {
                std::unique_lock guard(lock);
                work.wait(guard,[&]{return stop.load() || epoch.load()!=seen;});
            }
            if(stop.load(std::memory_order_acquire)) return;
            seen=epoch.load(std::memory_order_acquire);
            run(lane);
            if(busy.fetch_sub(1,std::memory_order_acq_rel)==1) {
                std::lock_guard guard(lock);
                finished.notify_one();
            }
        }
    }
    void shutdown() {
        {std::lock_guard guard(lock); stop=true;}
        work.notify_all();
        for(auto& t:pool) if(t.joinable()) t.join();
    }
public:
    RowWorkers() {
        const auto& c=worker_config();
        lanes=std::clamp(worker_limit,size_t(1),c.lanes);
        spin_us=c.spin_us;
        errors.resize(lanes);
        if(!c.cpus.empty()) pin_to(c.cpus[0]);
        try {
            for(size_t i=1;i<lanes;i++)
                pool.emplace_back(&RowWorkers::worker,this,i,c.cpus.empty()?-1:c.cpus[i%c.cpus.size()]);
        } catch(...) {shutdown();throw;}
    }
    ~RowWorkers() {shutdown();}
    size_t size() const {return lanes;}
    void parallel(size_t count,std::function<void(size_t,size_t)> fn) {
        if(lanes==1) {fn(0,count); return;}
        {
            std::lock_guard guard(lock);
            job=std::move(fn);
            rows=count;
            for(auto& e:errors) e=nullptr;
            busy.store(lanes-1,std::memory_order_release);
            epoch.fetch_add(1,std::memory_order_acq_rel);
        }
        work.notify_all();
        run(0);
        if(!spin([&]{return busy.load(std::memory_order_acquire)==0;})) {
            std::unique_lock guard(lock);
            finished.wait(guard,[&]{return busy.load()==0;});
        }
        job={};
        for(auto& err:errors) if(err) std::rethrow_exception(err);
    }
};
inline RowWorkers& workers() {
    // A thermal transition happens between synchronous passes. Retire
    // idle workers so they neither spin nor wake up on subsequent passes.
    thread_local std::unique_ptr<RowWorkers> executor;
    auto lanes=std::clamp(worker_limit,size_t(1),worker_config().lanes);
    if(!executor || executor->size()!=lanes) {
        executor.reset();
        executor=std::make_unique<RowWorkers>();
    }
    return *executor;
}
}
