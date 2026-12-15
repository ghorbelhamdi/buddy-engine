// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <sys/resource.h>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace buddy {
// Per forward call, on the submitting thread. Wall times include waits.
// Process CPU time and fault counts include all worker and reader threads.
struct Profile {
    using Clock=std::chrono::steady_clock;
    Clock::time_point start{},last{};
    rusage before{};
    long long io_start=-1;
    double embed=0,mix=0,attention=0,shared=0,routed=0,head=0;
    bool enabled;
    static long long io_bytes() {
        auto file=std::fopen("/proc/self/io","r");
        if(!file) return -1;
        char line[128];
        long long value=-1;
        while(std::fgets(line,sizeof(line),file))
            if(std::sscanf(line,"read_bytes: %lld",&value)==1) break;
        std::fclose(file);
        return value;
    }
    explicit Profile(bool active):enabled(active) {
        if(enabled) {
            io_start=io_bytes();
            getrusage(RUSAGE_SELF,&before);
            start=last=Clock::now();
        }
    }
    static double ms(Clock::duration dt) {
        return std::chrono::duration<double,std::milli>(dt).count();
    }
    void mark(double& phase) {
        if(!enabled) return;
        auto now=Clock::now();
        phase+=ms(now-last);last=now;
    }
    void report(size_t base,size_t count) {
        if(!enabled) return;
        rusage after{};
        getrusage(RUSAGE_SELF,&after);
        auto cpu=[](const rusage& r) {
            return 1000.*(r.ru_utime.tv_sec+r.ru_stime.tv_sec)+
                   .001*(r.ru_utime.tv_usec+r.ru_stime.tv_usec);
        };
        auto bytes=io_bytes();
        std::fprintf(stderr,
            "profile base=%zu count=%zu wall_ms=%.3f embed_ms=%.3f mix_ms=%.3f attn_ms=%.3f shared_ms=%.3f routed_ms=%.3f head_ms=%.3f cpu_ms=%.3f major=%ld minor=%ld read_bytes=%lld voluntary=%ld involuntary=%ld\n",
            base,count,ms(last-start),embed,mix,attention,shared,routed,head,cpu(after)-cpu(before),
            after.ru_majflt-before.ru_majflt,after.ru_minflt-before.ru_minflt,
            io_start<0 || bytes<0?-1:bytes-io_start,
            after.ru_nvcsw-before.ru_nvcsw,after.ru_nivcsw-before.ru_nivcsw);
    }
};
}
