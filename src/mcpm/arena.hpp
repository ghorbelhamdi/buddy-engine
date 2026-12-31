// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "device.hpp"
#include "model.hpp"
#include "../cache.hpp"

namespace buddy::mcpm {
// An expert's matrix as the kernels read it: the codes and scales of the file's three-bit rows, untouched, in places that
// start on whole words. First every block of 256 weights with its low bits (64 bytes) and high bits (32), then for
// every two blocks their scales (12 bytes each) and the two half floats that go with them.
struct Slot {
    static constexpr size_t weights=size_t(2048)*512,blocks=weights/256,codes=96*blocks,bytes=codes+blocks/2*28;
    static_assert(bytes==110*blocks);
    static void fill(const uint8_t* from,uint8_t* to) {
        uint8_t* side=to+codes;
        for(size_t b=0;b<blocks;b+=2,side+=28) for(size_t half=0;half<2;half++,from+=110,to+=96) {
            std::memcpy(to,from+32,64);
            std::memcpy(to+64,from,32);
            std::memcpy(side+12*half,from+96,12);
            std::memcpy(side+24+2*half,from+108,2);
        }
    }
};

// The experts that are in memory. A layer has room for some of its experts, at most all, in three buffers: the gates, the
// ups and the downs. An expert is at the same place in each, and `place` says where, for the kernels too.
// Memory comes in groups of eight places, so that a layer's room can grow and shrink while the buffers, and every command
// that was recorded with them, stay as they are. Used by one thread, beside the readers.
class Arena {
public:
    static constexpr uint32_t absent=UINT32_MAX;
    static constexpr size_t group=8,group_bytes=3*group*Slot::bytes;
private:
    struct Layer {
        std::array<Device::Buffer,3> stacks;
        std::vector<Device::Piece> groups;   // by number; no data: no memory there now
        std::vector<uint32_t> holds;         // by place
        std::vector<uint64_t> used;          // by expert: when it was last needed
        size_t room=0;                       // places with memory
    };
    struct Job {const uint8_t* mapped; const Mapping* file; size_t offset; uint8_t* to;};
    Device& gpu;
    const Weights& weights;
    const size_t first,experts;
    std::vector<Layer> layers;               // those with experts
    std::map<const Mapping*,DirectFile> files;
    uint64_t now=0;

    std::mutex lock;
    std::condition_variable work,done;
    std::deque<Job> jobs;
    size_t open=0;
    std::exception_ptr failure;
    bool stopped=false;
    std::vector<std::thread> readers;

    void read(const Job& j,uint8_t* bounce) {
        constexpr size_t page=4096;
        const size_t before=j.offset%page,end=before+Slot::bytes;
        const int direct=files.at(j.file).fd;
        ssize_t got=-1;
        if(direct>=0) do got=pread(direct,bounce,(end+page-1)&~(page-1),off_t(j.offset-before)); while(got<0 && errno==EINTR);
        if(got<0 || size_t(got)<end) for(size_t at=before;at<end;at+=size_t(got)) {
            do got=pread(j.file->fd,bounce+at,end-at,off_t(j.offset-before+at)); while(got<0 && errno==EINTR);
            require(got>0,"cannot read an expert");
        }
        Slot::fill(bounce+before,j.to);
    }
    void reader() {
        struct alignas(4096) Page {uint8_t bytes[4096];};
        std::vector<Page> bounce(Slot::bytes/4096+2);
        for(;;) {
            std::unique_lock guard(lock);
            work.wait(guard,[&] {return stopped || !jobs.empty();});
            if(stopped) return;
            const auto job=jobs.front();
            jobs.pop_front();
            guard.unlock();
            std::exception_ptr bad;
            try {read(job,bounce[0].bytes);} catch(...) {bad=std::current_exception();}
            guard.lock();
            if(bad) failure=bad;
            if(!--open) done.notify_all();
        }
    }
    void stop() {
        {std::lock_guard guard(lock);stopped=true;}
        work.notify_all();
        for(auto& r:readers) r.join();
    }
    Layer& at(size_t layer) {return layers.at(layer-first);}
    uint32_t& where(size_t layer,uint32_t expert) {return places.as<uint32_t>()[layer*experts+expert];}
    uint8_t* memory(const Layer& l,uint32_t place,Part p) const {
        return l.groups[place/group].data+(size_t(p)*group+place%group)*Slot::bytes;
    }
    void leave(size_t layer,uint32_t place) {
        auto& held=at(layer).holds[place];
        if(held!=absent) where(layer,held)=absent;
        held=absent;
    }
    void add_group(size_t layer) {
        auto& l=at(layer);
        const auto g=size_t(std::find_if(l.groups.begin(),l.groups.end(),[](auto& p) {return !p.data;})-l.groups.begin());
        auto& piece=l.groups.at(g)=gpu.piece(l.stacks[0],group_bytes);
        std::array<Device::Bind,3> b;
        for(size_t p=0;p<3;p++) b[p]={&l.stacks[p],g*group*Slot::bytes,group*Slot::bytes,piece.memory,p*group*Slot::bytes};
        gpu.bind(b);
        l.room+=group;
    }
    // Gives back the group whose experts were needed least lately.
    void drop_group(size_t layer) {
        auto& l=at(layer);
        size_t worst=0;
        uint64_t least=UINT64_MAX;
        for(size_t g=0;g<l.groups.size();g++) if(l.groups[g].data) {
            uint64_t sum=0;
            for(size_t i=0;i<group;i++) if(auto e=l.holds[g*group+i];e!=absent) sum+=l.used[e];
            if(sum<least) {least=sum;worst=g;}
        }
        for(size_t i=0;i<group;i++) leave(layer,uint32_t(worst*group+i));
        std::array<Device::Bind,3> b;
        for(size_t p=0;p<3;p++) b[p]={&l.stacks[p],worst*group*Slot::bytes,group*Slot::bytes,VK_NULL_HANDLE,0};
        gpu.bind(b);
        gpu.free(l.groups[worst]);
        l.room-=group;
    }
    void start(size_t layer,uint32_t expert,uint32_t place) {
        auto& l=at(layer);
        leave(layer,place);
        l.holds[place]=expert;
        std::lock_guard guard(lock);
        for(auto p:{Part::gate,Part::up,Part::down}) {
            const auto t=weights.expert(layer,expert,p);
            jobs.push_back({t.data.data(),t.file,size_t(t.data.data()-t.file->bytes.data()),memory(l,place,p)});
            ++open;
        }
    }
    void finish() {
        work.notify_all();
        std::unique_lock guard(lock);
        done.wait(guard,[&] {return !open;});
        if(failure) std::rethrow_exception(std::exchange(failure,nullptr));
    }
public:
    Device::Buffer places;                   // [layer * experts + expert]: where the expert is
    uint64_t misses=0;                       // experts read because a token needed them
    double seconds=0;                        // and the time that took
    const size_t least,all;                  // room in bytes: for the smallest arena that works, for every expert

    // least_places: what a layer keeps at all costs, more than one step needs of it.
    Arena(Device& g,const Weights& w,size_t bytes,size_t threads,size_t least_places=48)
        :gpu(g),weights(w),first(w.sizes.first_expert_layer),experts(w.sizes.experts),layers(w.sizes.layers-first),
         least(layers.size()*std::min((least_places+group-1)/group,(experts+group-1)/group)*group_bytes),
         all(layers.size()*((experts+group-1)/group)*group_bytes) {
        auto& s=w.sizes;
        require(s.width==2048 && s.hidden==512 && s.used==16 && s.experts>=16 && s.experts<=256,"the GPU kernels are for experts of 2048 x 512, 16 a token");
        for(size_t l=first;l<s.layers;l++) for(auto p:{Part::gate,Part::up,Part::down}) {
            const auto t=w.expert(l,0,p);
            require(t.type==11,"the GPU kernels are for experts in Q3_K");
            files.try_emplace(t.file,*t.file,true);
        }
        require(!layers.empty() && threads>=1 && threads<=16,"no experts, or a bad number of readers");
        const size_t groups=(experts+group-1)/group;
        require(gpu.largest_binding>=groups*group*Slot::bytes,"the GPU cannot see all experts of a layer at once");
        require(gpu.in_pieces,"the GPU driver cannot add memory to a buffer (sparse binding)");
        require(bytes>=least,"too little memory for the experts");
        for(auto& l:layers) {
            for(auto& b:l.stacks) b=gpu.addresses(groups*group*Slot::bytes,group*Slot::bytes);
            l.groups.resize(groups);
            l.holds.assign(groups*group,absent);
            l.used.assign(experts,0);
        }
        places=gpu.buffer(s.layers*experts*4);
        std::ranges::fill(places.as<uint32_t>(),absent);
        resize(bytes);
        try {for(size_t i=0;i<threads;i++) readers.emplace_back(&Arena::reader,this);} catch(...) {stop();throw;}
    }
    Arena(const Arena&)=delete;
    ~Arena() {stop();}

    const Device::Buffer& stack(size_t layer,Part p) const {return layers.at(layer-first).stacks[size_t(p)];}
    size_t room(size_t layer) const {return std::min(layers.at(layer-first).room,experts);}
    size_t bytes() const {
        size_t n=0;
        for(auto& l:layers) n+=l.room/group*group_bytes;
        return n;
    }
    uint32_t place(size_t layer,uint32_t expert) const {return places.as<uint32_t>()[layer*experts+expert];}
    bool holds(size_t layer,uint32_t expert) const {return place(layer,expert)!=absent;}
    const uint8_t* bytes_of(size_t layer,uint32_t expert,Part p) const {
        require(holds(layer,expert),"the expert is not in memory");
        return memory(layers.at(layer-first),place(layer,expert),p);
    }
    // As much of this memory as whole groups take, shared evenly between the layers. The GPU must be idle.
    // Gives back first; what stays keeps its experts.
    void resize(size_t bytes) {
        const size_t groups=std::clamp(bytes,least,all)/group_bytes,n=layers.size();
        auto target=[&](size_t i) {return (groups/n+(i<groups%n))*group;};
        for(size_t i=0;i<n;i++) while(layers[i].room>target(i)) drop_group(first+i);
        for(size_t i=0;i<n;i++) while(layers[i].room<target(i)) add_group(first+i);
    }
    // These experts of a layer are there when it returns, whichever others have to go. The GPU must be idle.
    void need(size_t layer,std::span<const uint32_t> ids) {
        auto& l=at(layer);
        ++now;
        size_t missing=0;
        for(auto e:ids) {
            l.used.at(e)=now;
            missing+=!holds(layer,e);
        }
        if(!missing) return;
        const auto begin=std::chrono::steady_clock::now();
        // empty places first, then the experts that were not needed for the longest time
        std::vector<std::pair<uint64_t,uint32_t>> free;
        for(uint32_t p=0;p<l.holds.size();p++) if(l.groups[p/group].data) {
            const auto e=l.holds[p];
            if(e==absent) free.emplace_back(0,p);
            else if(l.used[e]!=now) free.emplace_back(l.used[e]+1,p);
        }
        std::ranges::sort(free);
        size_t next=0;
        try {
            for(auto e:ids) if(!holds(layer,e)) {
                require(next<free.size(),"more experts needed at once than the layer has room for");
                const auto place=free[next++].second;
                start(layer,e,place);
                where(layer,e)=place;
            }
            finish();
        } catch(...) {
            forget(layer);
            throw;
        }
        misses+=missing;
        seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    }
    // Experts for the places that are still empty, before anything asks for them.
    void fill() {
        for(size_t layer=first;layer<first+layers.size();layer++) {
            auto& l=at(layer);
            uint32_t e=0;
            try {
                for(uint32_t p=0;p<l.holds.size();p++) if(l.groups[p/group].data && l.holds[p]==absent) {
                    while(e<experts && holds(layer,e)) ++e;
                    if(e==experts) break;
                    start(layer,e,p);
                    where(layer,e)=p;
                }
                finish();
            } catch(...) {
                forget(layer);
                throw;
            }
        }
    }
    void touch(size_t layer,std::span<const uint32_t> ids) {
        ++now;
        for(auto e:ids) at(layer).used.at(e)=now;
    }
    // A failed read leaves places with wrong bytes: nothing of the layer counts any more.
    void forget(size_t layer) {
        std::unique_lock guard(lock);
        done.wait(guard,[&] {return !open;});
        failure=nullptr;
        guard.unlock();
        for(uint32_t p=0;p<at(layer).holds.size();p++) leave(layer,p);
    }
};
}
