// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gguf_dot.hpp"
#include "../dsp/protocol.h"
#include <cmath>
#include <condition_variable>
#include <dlfcn.h>
#include <mutex>
#include <thread>

namespace buddy::hexagon {
using Batch=std::vector<std::vector<float>>;
constexpr size_t groups=BUDDY_Q8_GROUPS, rows=BUDDY_Q8_ROWS;
constexpr size_t weight_bytes=sizeof(BuddyQ8Tile)*groups*(rows/32);
constexpr size_t input_bytes=sizeof(BuddyQ8Input)*groups;
constexpr size_t output_bytes=rows*sizeof(float);
static_assert(sizeof(BuddyQ8Tile)==1152 && sizeof(BuddyQ8Input)==40);
static_assert(weight_bytes*80==90u*1024*1024);

class Channel {
public:
    virtual ~Channel()=default;
    virtual void* allocate(size_t bytes)=0;
    virtual void release(void* ptr) noexcept=0;
    virtual int invoke(BuddyRpcArg* args) noexcept=0;
};

// Standard application FastRPC interface. No device file access, power
// votes or driver reconfiguration. See licenses/hexagon-qwen4-MIT.txt.
class FastRpc final : public Channel {
    void* lib=nullptr;
    uint64_t handle=0;
    bool opened=false,initialized=false;
    int (*call)(uint64_t,uint32_t,BuddyRpcArg*)=nullptr;
    int (*close_handle)(uint64_t)=nullptr;
    void (*deinit)()=nullptr;
    void* (*alloc)(int,uint32_t,int)=nullptr;
    void (*free_buffer)(void*)=nullptr;
    template<class P> P symbol(const char* name) {
        auto fn=reinterpret_cast<P>(dlsym(lib,name));
        if(!fn) throw std::runtime_error(std::string("missing FastRPC function ")+name);
        return fn;
    }
    void cleanup() noexcept {
        if(opened) close_handle(handle);
        if(initialized) deinit();
        if(lib) dlclose(lib);
    }
    static void check(int rc,const char* stage) {
        if(rc) throw std::runtime_error(std::string(stage)+" failed, FastRPC status "+std::to_string(rc));
    }
public:
    FastRpc() {
#ifdef __ANDROID__
        try {
            lib=dlopen("libcdsprpc.so",RTLD_NOW|RTLD_LOCAL);
            require(lib,"Android FastRPC library unavailable to this process");
            auto control=symbol<int(*)(uint32_t,void*,uint32_t)>("remote_session_control");
            auto open_handle=symbol<int(*)(const char*,uint64_t*)>("remote_handle64_open");
            call=symbol<decltype(call)>("remote_handle64_invoke");
            close_handle=symbol<decltype(close_handle)>("remote_handle64_close");
            auto init=symbol<void(*)()>("rpcmem_init");
            deinit=symbol<decltype(deinit)>("rpcmem_deinit");
            alloc=symbol<decltype(alloc)>("rpcmem_alloc");
            free_buffer=symbol<decltype(free_buffer)>("rpcmem_free");
            // Request the normal unprivileged application domain. Any denial
            // fails startup. Never attempt a different domain or loader.
            struct {int domain,enable;} request{3,1};
            check(control(2,&request,sizeof(request)),"CDSP application session");
            check(open_handle("file:///libbuddy_q8_skel.so?buddy_q8_skel_handle_invoke&_modver=1.0&_dom=cdsp",
                              &handle),"open Buddy Q8 module");
            opened=true;
            init();
            initialized=true;
        } catch(...) {cleanup();throw;}
#else
        throw std::runtime_error("Hexagon requires the Android build");
#endif
    }
    FastRpc(const FastRpc&)=delete;
    ~FastRpc() override {cleanup();}
    void* allocate(size_t bytes) override {
        require(bytes<=INT32_MAX,"RPC allocation too large");
        return alloc(25,1,int(bytes));
    }
    void release(void* ptr) noexcept override {free_buffer(ptr);}
    int invoke(BuddyRpcArg* args) noexcept override {return call(handle,BUDDY_Q8_METHOD,args);}
};

struct Buffer {
    Channel& channel;
    void* ptr;
    Buffer(Channel& c,size_t n):channel(c),ptr(c.allocate(n)) {
        require(ptr,"Hexagon buffer allocation failed");
        if(uintptr_t(ptr)%128) {
            channel.release(ptr);
            throw std::runtime_error("unaligned Hexagon buffer");
        }
    }
    Buffer(const Buffer&)=delete;
    ~Buffer() {channel.release(ptr);}
};

inline void pack(const Tensor& tensor,BuddyQ8Tile* dst) {
    require(tensor.rank==2 && tensor.type==8 && tensor.dim[0]==8192 &&
            tensor.dim[1]==260 && tensor.stride==34*groups,"unexpected mixer layout");
    for(size_t r=0;r<rows;r++) {
        const auto* p=tensor.row(r).data();
        for(size_t k=0;k<groups;k++,p+=34) {
            auto& tile=dst[(r/32)*groups+k];
            tile.scale[r%32]=half(load<uint16_t>(p));
            for(size_t j=0;j<8;j++) {
                auto word=load<uint32_t>(p+2+4*j)^0x80808080u;
                std::memcpy(tile.bytes[j][r%32],&word,4);
            }
        }
    }
}

// One worker issues synchronous DSP calls while the caller runs ARM rows.
// Inputs and outputs are private to the single inference slot.
class Mixer {
    std::unique_ptr<Channel> rpc;
    Buffer x,y;
    std::map<const Tensor*,std::unique_ptr<Buffer>> weights;
    std::mutex mutex;
    std::condition_variable signal;
    BuddyRpcArg args[3]{};
    bool busy=false,stop=false,failed=false;
    int rc=0;
    std::thread worker;

    void loop() {
        std::unique_lock lock(mutex);
        for(;;) {
            signal.wait(lock,[&]{return stop || busy;});
            if(stop) break;
            lock.unlock();
            auto result=rpc->invoke(args);
            lock.lock();
            rc=result;
            busy=false;
            signal.notify_one();
        }
    }
    void start(void* w,size_t n) {
        std::lock_guard lock(mutex);
        require(!busy,"concurrent Hexagon operation");
        args[0].buffer={w,weight_bytes};
        args[1].buffer={x.ptr,input_bytes*n};
        args[2].buffer={y.ptr,output_bytes*n};
        std::fill_n(static_cast<float*>(y.ptr),rows*n,std::numeric_limits<float>::quiet_NaN());
        busy=true;
        signal.notify_one();
    }
    int finish() {
        std::unique_lock lock(mutex);
        signal.wait(lock,[&]{return !busy;});
        return rc;
    }
    bool disable(const char* why,int status=0) {
        std::fprintf(stderr,"Hexagon disabled (%s, status=%d), recomputing on CPU\n",why,status);
        failed=true;
        weights.clear();
        return false;
    }
    void probe() {
        Buffer w(*rpc,weight_bytes);
        auto* tiles=static_cast<BuddyQ8Tile*>(w.ptr);
        constexpr size_t n=5;
        auto* inputs=static_cast<BuddyQ8Input*>(x.ptr);
        for(size_t r=0;r<rows;r++) for(size_t k=0;k<groups;k++) {
            auto& tile=tiles[(r/32)*groups+k];
            tile.scale[r%32]=0.125f;
            for(int j=0;j<32;j++)
                tile.bytes[j/4][r%32][j%4]=uint8_t(128+int((r+3*k+5*j)%127)-63);
        }
        for(size_t c=0;c<n;c++) for(size_t k=0;k<groups;k++) {
            auto& a=inputs[c*groups+k];
            a.scale=0.25f;
            a.correction=0;
            for(int j=0;j<32;j++) {
                a.bytes[j]=int((k+7*c+j)%31)-15;
                a.correction-=128*int(a.bytes[j]);
            }
        }
        start(w.ptr,n);
        auto status=finish();
        if(status) throw std::runtime_error("Hexagon Q8 test returned "+std::to_string(status));
        for(size_t c=0;c<n;c++) for(size_t r=0;r<rows;r++) {
            int sum=0;
            for(size_t k=0;k<groups;k++) for(int j=0;j<32;j++)
                sum+=(int((r+3*k+5*j)%127)-63)*int(inputs[c*groups+k].bytes[j]);
            require(static_cast<float*>(y.ptr)[c*rows+r]==float(sum)/32,"Hexagon Q8 self-test mismatch");
        }
    }
public:
    size_t calls=0,tokens=0;
    bool available() const {return !failed;}
    void report() const {
        std::fprintf(stderr,"hvx_calls=%zu hvx_columns=%zu hvx_weight_bytes=%zu hvx_available=%d\n",
                     calls,tokens,allocated(),int(available()));
    }
    size_t allocated() const {return weights.size()*weight_bytes;}
    explicit Mixer(std::unique_ptr<Channel> channel=std::make_unique<FastRpc>())
        :rpc(std::move(channel)),x(*rpc,input_bytes*BUDDY_Q8_MAX_BATCH),
         y(*rpc,output_bytes*BUDDY_Q8_MAX_BATCH),worker(&Mixer::loop,this) {
        try {probe();} catch(...) {shutdown();throw;}
    }
private:
    void shutdown() {
        {std::lock_guard lock(mutex);stop=true;}
        signal.notify_one();
        worker.join();
    }
public:
    ~Mixer() {shutdown();}
    bool run(const Tensor& t,const Batch& input,Batch& result) {
#if defined(__ARM_FEATURE_DOTPROD)
        size_t n=input.size();
        if(failed || !gguf_dot::enabled || n<4 || n>BUDDY_Q8_MAX_BATCH ||
           t.rank!=2 || t.type!=8 || t.dim[0]!=8192 || t.dim[1]!=260 ||
           t.stride!=groups*34 || !t.name.ends_with("_down_inject.weight")) return false;
        for(auto& col:input) require(col.size()==8192,"mixer input width");
        auto& current=weights[&t];
        if(!current) {
            if(weights.size()>80) {weights.erase(&t);return false;}
            try {
                auto w=std::make_unique<Buffer>(*rpc,weight_bytes);
                pack(t,static_cast<BuddyQ8Tile*>(w->ptr));
                current=std::move(w);
            } catch(const std::runtime_error&) {return disable("weight allocation or packing");}
        }
        auto* dst=static_cast<BuddyQ8Input*>(x.ptr);
        std::vector<gguf_dot::Group> quantized(groups*n);
        for(size_t c=0;c<n;c++) for(size_t k=0;k<groups;k++) {
            auto& g=quantized[c*groups+k];
            g=gguf_dot::quantize(input[c].data()+32*k);
            auto& a=dst[c*groups+k];
            vst1q_s8(a.bytes,g.a);
            vst1q_s8(a.bytes+16,g.b);
            a.scale=g.scale;
            a.correction=-128*g.sum;
        }
        result.assign(n,std::vector<float>(260));
        start(current->ptr,n);
        try {
            auto cpu=[&](size_t begin,size_t end) {
                for(size_t r=begin+rows;r<end+rows;r++) {
                    const auto* data=t.row(r).data();
                    size_t c=0;
                    for(;c+1<n;c+=2) {
                        auto v=gguf_dot::product<8,2>(data,quantized.data()+groups*c,8192);
                        result[c][r]=v[0];result[c+1][r]=v[1];
                    }
                    if(c<n) result[c][r]=gguf_dot::product<8,1>(data,quantized.data()+groups*c,8192)[0];
                }
            };
            workers().parallel(260-rows,cpu);
        } catch(...) {finish();throw;}
        auto status=finish();
        if(status) return disable("RPC invocation",status);
        for(size_t c=0;c<n;c++) {
            const float* p=static_cast<const float*>(y.ptr)+c*rows;
            for(size_t r=0;r<rows;r++) if(!std::isfinite(p[r])) return disable("nonfinite result");
            // Rotate the checked lane across requests in every tile.
            for(size_t r=(calls+c)%32;r<rows;r+=32) {
                float expected=gguf_dot::product<8,1>(t.row(r).data(),quantized.data()+groups*c,8192)[0];
                if(std::abs(p[r]-expected)>0.0001f*(1+std::abs(expected))) return disable("mixer mismatch");
            }
            std::copy_n(p,rows,result[c].begin());
        }
        ++calls;tokens+=n;
        return true;
#else
        (void)t;(void)input;(void)result;
        return false;
#endif
    }
};
}
