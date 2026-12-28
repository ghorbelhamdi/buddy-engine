// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <optional>
#include "gguf.hpp"
#ifdef BUDDY_VULKAN
#include "vulkan_arena.hpp"
#include "gpu_experts.hpp"
#endif
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <iostream>
#include <list>
#include <mutex>
#include <thread>

namespace buddy {
struct ExpertBank {
    const Tensor *gate,*up,*down;
};
struct ExpertViews {
    Tensor gate,up,down;
    ExpertBank bank() const { return {&gate,&up,&down}; }
};
inline ExpertBank bank_for(const Model& m,int layer) {
    auto p="blk."+std::to_string(layer)+".ffn_";
    return {&m.at(p+"gate_exps.weight"),&m.at(p+"up_exps.weight"),&m.at(p+"down_exps.weight")};
}

// A regular descriptor is always available on the mapped source. A second
// descriptor is used for aligned reads only if it resolves to the same inode.
struct DirectFile {
    int fd=-1;
    DirectFile(const Mapping& src,bool enable) {
#ifdef O_DIRECT
        if(!enable) return;
        fd=open(src.source.c_str(),O_RDONLY|O_DIRECT|O_CLOEXEC);
        if(fd<0) return;
        struct stat original{}, reopened{};
        if(fstat(src.fd,&original) || fstat(fd,&reopened) ||
            original.st_dev!=reopened.st_dev || original.st_ino!=reopened.st_ino) {
            close(fd); fd=-1;
        }
#else
        (void)src;(void)enable;
#endif
    }
    DirectFile(const DirectFile&)=delete;
    ~DirectFile() { if(fd>=0) close(fd); }
};

class ExpertCache {
    static constexpr size_t page=4096;
    static constexpr int none=-1;
    using Clock=std::chrono::steady_clock;
    static size_t align(size_t n) {return (n+page-1)&~(page-1);}
    struct Slot {
        int key=none;
        bool ready=false;
        std::exception_ptr failure;
        size_t bytes=0,direct_bytes=0;
        std::unique_ptr<ExpertViews> views;
        std::array<std::optional<Tensor>,3> parts;   // gate, up, down as their reads finish (each read by its own reader)
        int remaining=0;
    };
    struct Storage {
        uint8_t* p=nullptr;
        size_t size=0;
#ifdef BUDDY_VULKAN
        std::unique_ptr<VulkanArena> vk;
        std::unique_ptr<GpuExperts> gpu;   // slots in GPU storage buffers, computed on by the GPU expert path
#endif
        void init(size_t count,size_t step,bool vulkan,bool compute=false) {
            size_t bytes=count*step;
            if(compute) {
#ifdef BUDDY_VULKAN
                gpu=std::make_unique<GpuExperts>(count,step);
                size=bytes;
                return;
#else
                throw std::runtime_error("build with VULKAN=1 to enable GPU experts");
#endif
            }
            if(vulkan) {
#ifdef BUDDY_VULKAN
                vk=std::make_unique<VulkanArena>();
                vk->init(count,step);
                size=bytes;
                return;
#else
                throw std::runtime_error("build with VULKAN=1 to enable Vulkan cache");
#endif
            }
            auto ptr=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
            require(ptr!=MAP_FAILED,"cannot reserve expert arena");
            p=static_cast<uint8_t*>(ptr); size=bytes;
        }
        uint8_t* slot(size_t idx,size_t step) {
#ifdef BUDDY_VULKAN
            if(gpu) return gpu->slot(idx);
            if(vk) return vk->at(idx);
#endif
            return p+idx*step;
        }
        ~Storage() {if(p) munmap(p,size);}
    } storage;
    std::vector<ExpertBank> banks;
    std::map<const Mapping*,DirectFile> files;
    size_t stride=0;
    std::vector<Slot> slots;
    std::vector<int> lookup;
    // Only the inference thread owns LRU ordering and slot allocation.
    std::list<int> available;
    std::vector<std::list<int>::iterator> where;
    std::mutex lock;
    std::condition_variable work,done;
    bool stopped=false;
    std::deque<int> queue;
    std::vector<std::thread> readers;
public:
    // Where one matrix of an expert is, and how it is coded: experts of one layer may differ.
    struct Ref {
        const Tensor* tensor=nullptr;
        size_t offset=0,bytes=0;   // in the tensor's file
        uint32_t type=0;
        size_t padded() const {return align(offset%page+bytes);}
    };
    // part: 0 gate, 1 up, 2 down
    const Ref& ref(int layer,int part,int id) const {return refs.at(size_t(layer)*256+size_t(id))[size_t(part)];}
private:
    std::vector<std::array<Ref,3>> refs;   // by key, filled once
    static Ref locate(const Tensor& t,int id) {
        require(t.file && t.rank==3 && t.dim[2]==256,"invalid routed expert bank");
        const auto e=t.expert(size_t(id));
        require(e.bytes<=64u<<20,"expert matrix too large");
        return {&t,size_t(e.data.data()-t.file->bytes.data()),e.bytes,e.type};
    }
    Tensor transfer(const Ref& r,uint8_t* dst,size_t& read_bytes,size_t& direct_read) const {
        const Tensor& t=*r.tensor;
        const size_t n=r.bytes,off=r.offset;
        const size_t prefix=off%page, padded=align(prefix+n);
        require(off<=t.file->bytes.size() && n<=t.file->bytes.size()-off,
                "expert range exceeds file");
        int direct=files.at(t.file).fd;
        bool copied=false;
        if(direct>=0 && uintptr_t(dst)%page==0) {
            ssize_t r;
            do {r=pread(direct,dst,padded,off-prefix);} while(r<0 && errno==EINTR);
            if(r>=0 && size_t(r)>=prefix+n) {
                direct_read+=size_t(r);
                copied=true;
            }
        }
        if(!copied) {
            size_t pos=0;
            while(pos<n) {
                ssize_t r=pread(t.file->fd,dst+prefix+pos,n-pos,off+pos);
                if(r<0 && errno==EINTR) continue;
                require(r>0,"expert read failed");
                pos+=r;
            }
        }
        Tensor view=t;
        view.type=r.type;
        view.dim[2]=1;
        view.layout();
        view.data={dst+prefix,n};
        view.file=nullptr;
        read_bytes+=n;
        return view;
    }
    // One of a slot's three matrices (job = slot * 3 + part): the three go to different readers, so a single miss
    // takes about the time of its largest read rather than of all three in a row.
    void load_part(int idx,int part,size_t& read_bytes,size_t& direct_read) {
        const auto& r=refs.at(slots[idx].key);
        uint8_t* p=storage.slot(idx,stride);
        for(int k=0;k<part;k++) p+=r[size_t(k)].padded();
        slots[idx].parts[size_t(part)].emplace(transfer(r[size_t(part)],p,read_bytes,direct_read));
    }
    void reader() {
        for(;;) {
            std::unique_lock guard(lock);
            work.wait(guard,[this]{return stopped || !queue.empty();});
            if(stopped) return;
            int job=queue.front(); queue.pop_front();
            guard.unlock();
            int idx=job/3,part=job%3;
            size_t read_bytes=0,direct_read=0;
            std::exception_ptr failure;
            try {load_part(idx,part,read_bytes,direct_read);}
            catch(...) {failure=std::current_exception();}
            guard.lock();
            auto& slot=slots[idx];
            slot.bytes+=read_bytes; slot.direct_bytes+=direct_read;
            if(failure && !slot.failure) slot.failure=failure;
            if(--slot.remaining==0) {
                try {
                    if(!slot.failure) slot.views=std::make_unique<ExpertViews>(ExpertViews{std::move(*slot.parts[0]),std::move(*slot.parts[1]),std::move(*slot.parts[2])});
                } catch(...) {slot.failure=std::current_exception();}
                for(auto& part:slot.parts) part.reset();
                slot.ready=true;
                done.notify_all();
            }
        }
    }
    void shutdown() {
        { std::lock_guard guard(lock);stopped=true; }
        work.notify_all();
        for(auto& r:readers) if(r.joinable()) r.join();
    }
    void pin(int idx) {available.erase(where[idx]);}
    void release(int idx) {
        available.push_front(idx);
        where[idx]=available.begin();
    }
    // (wake: false when the caller wakes the readers itself, once for several)
    int start_read(int key,bool wake=true) {
        require(!available.empty(),"every expert slot is in use");
        int idx=available.back();
        if(ahead && slots[idx].key!=none) {
            // Evict the least popular of a bounded set of old, unpinned
            // entries. Ties keep strict LRU order.
            size_t limit=8;
            for(auto it=available.rbegin();it!=available.rend() && limit; ++it,--limit) {
                int candidate=*it;
                if(slots[candidate].key==none ||
                   popularity(slots[candidate].key)<popularity(slots[idx].key)) idx=candidate;
                if(slots[idx].key==none) break;
            }
        }
        pin(idx);
        auto& slot=slots[idx];
        if(slot.key!=none) {lookup[slot.key]=none; ++evictions;}
        slot=Slot{};
        slot.key=key;
        slot.remaining=3;
        lookup[key]=idx;
        {
            std::lock_guard guard(lock);
            for(int part=0;part<3;part++) queue.push_back(idx*3+part);
        }
        if(wake) work.notify_all();
        return idx;
    }
    // Update frequency once per layer visit. Scores fade by half after
    // eight inactive visits, without scanning the full 10,240-key table.
    struct Score {
        uint32_t last=0;
        uint16_t value=0;
    };
    std::array<uint32_t,40> epochs{};
    std::array<Score,40*256> history{};
    std::vector<int> predicted;
    size_t ahead=0;
    unsigned popularity(int key) const {
        auto& item=history[key];
        auto elapsed=epochs[key/256]-item.last;
        return item.value >> std::min(15u,elapsed/8);
    }
    void touch(int key) {
        auto& item=history[key];
        item.value=uint16_t(std::min(65535u,popularity(key)+1));
        item.last=epochs[key/256];
    }
    void await(int idx) {
        auto start=Clock::now();
        auto& slot=slots[idx];
        std::unique_lock guard(lock);
        done.wait(guard,[&]{return slot.ready;});
        wait_seconds+=std::chrono::duration<double>(Clock::now()-start).count();
        if(slot.failure) std::rethrow_exception(slot.failure);
        bytes+=slot.bytes;
        direct_bytes+=slot.direct_bytes;
    }
    bool failed=false;
public:
    uint64_t hits=0,misses=0,evictions=0,bytes=0,direct_bytes=0;
    uint64_t prefetches=0,useful=0;
    double wait_seconds=0;
    size_t capacity() const {return slots.size();}
    size_t reserved() const {return storage.size;}
    ExpertCache(const Model& m,size_t budget,size_t threads,bool direct=true,bool vulkan=false,size_t lookahead=0,bool compute=false)
        :ahead(lookahead) {
        require(ahead<=8,"prefetch must be between zero and eight");
        require(threads>=1 && threads<=16,"readers must be in [1,16]");
        for(int layer=0;layer<40;++layer) {
            auto bank=bank_for(m,layer);
            banks.push_back(bank);
            for(const auto* t:{bank.gate,bank.up,bank.down}) {
                if(compute) {
                    require(t->type==block2,"--gpu-experts requires a full 2-bit expert overlay");
                    bool down=t==bank.down;
                    require(t->dim[0]==(down?512:2048) && t->dim[1]==(down?2048:512),
                            "unexpected GPU expert dimensions");
                }
                require(t->file,"routed experts need a file");
                files.try_emplace(t->file,*t->file,direct);
            }
            // a slot holds the largest expert, each matrix with what its page alignment in the file adds
            for(int id=0;id<256;id++) {
                auto& r=refs.emplace_back(std::array{locate(*bank.gate,id),locate(*bank.up,id),locate(*bank.down,id)});
                stride=std::max(stride,r[0].padded()+r[1].padded()+r[2].padded());
            }
        }
        lookup.assign(banks.size()*256,none);
        size_t count=std::min(lookup.size(),budget/stride);
        require(count>0,"expert budget below one slot");
        require(!compute || count>=16,"GPU experts need at least 16 slots");
        storage.init(count,stride,vulkan,compute);
        slots.resize(count);
        where.resize(count);
        for(size_t i=0;i<count;++i) release(i);
        try {
            for(size_t i=0;i<threads;i++) readers.emplace_back(&ExpertCache::reader,this);
        } catch(...) { shutdown();throw; }
    }
    ~ExpertCache() {shutdown();}
    void report(std::ostream& out) const {
#ifdef BUDDY_VULKAN
        if(storage.vk) out<<"vulkan_allocated="<<storage.vk->allocated_bytes()<<" ";
#endif
        out<<"expert_cache slots="<<capacity()<<" reserved="<<reserved()
           <<" occupied_slot_bytes="<<(lookup.size()-std::count(lookup.begin(),lookup.end(),none))*stride
           <<" hits="<<hits<<" misses="<<misses<<" evictions="<<evictions
           <<" payload_bytes="<<bytes<<" direct_bytes="<<direct_bytes
           <<" prefetches="<<prefetches<<" useful="<<useful
           <<" wait_seconds="<<wait_seconds<<'\n';
    }

    // Called at the boundary before next-layer attention. Confidence comes
    // solely from earlier selections. No changes to router logits or weights.
    void prefetch(int layer) {
        if(!ahead) return;
        require(!failed && layer>=0 && layer<int(banks.size()) && predicted.empty(),"prefetch sequence");
        if(epochs[layer]<2) return;
        std::vector<int> candidates;
        for(int key=layer*256;key<(layer+1)*256;key++) {
            if(lookup[key]==none && popularity(key)>=2) candidates.push_back(key);
        }
        std::sort(candidates.begin(),candidates.end(),[&](int a,int b) {
            if(popularity(a)!=popularity(b)) return popularity(a)>popularity(b);
            return history[a].last>history[b].last;
        });
        auto target=std::min({ahead,candidates.size(),capacity()/4});
        for(size_t i=0;i<target;i++) {
            predicted.push_back(start_read(candidates[i]));
            ++prefetches;
        }
    }

#ifdef BUDDY_VULKAN
    GpuExperts* gpu() {return storage.gpu.get();}
#else
    void* gpu() {return nullptr;}
#endif
    // Pin every selected expert of a layer (misses start reading) for a consumer that needs them together (the GPU
    // expert path). acquire_start returns slot indices in the order of ids and whether each was already resident;
    // acquire_finish waits for the reads. Give the slots back with release_all.
    // Start reading the given experts of a layer that are not cached (at most `limit`), to be consumed by that
    // layer's next acquire_start (as prefetch(): unused reads are awaited and released there).
    size_t prefetch_ids(int layer,std::span<const int> ids,size_t limit) {
        require(!failed && layer>=0 && layer<int(banks.size()) && predicted.empty(),"prefetch sequence");
        for(int id:ids) {
            if(predicted.size()>=std::min(limit,capacity()/4) || available.empty()) break;
            int key=256*layer+id;
            if(id<0 || id>=256 || lookup[key]!=none) continue;
            predicted.push_back(start_read(key));
            ++prefetches;
        }
        return predicted.size();
    }
    // The reads started for a layer that will not run now (its prompt was cancelled): waited for and given back.
    void drop_prefetches() {
        for(int idx:predicted) {
            try {await(idx); release(idx);} catch(...) {failed=true;}
        }
        predicted.clear();
    }
    // A step failed while it held experts, or one of its reads did: nothing is served until recover().
    void broken() {failed=true;}
    // Before a request: after a failure, every read is waited for and the cache begins empty (it stayed unusable, and
    // with it every later request, until the engine was started again).
    void recover() {
        if(!failed) return;
        {
            std::unique_lock guard(lock);
            done.wait(guard,[&]{return std::all_of(slots.begin(),slots.end(),[](const Slot& s) {return s.key==none || s.ready;});});
        }
#ifdef BUDDY_VULKAN
        if(storage.gpu) storage.gpu->recover();
#endif
        predicted.clear();
        available.clear();
        std::fill(lookup.begin(),lookup.end(),none);
        for(size_t i=0;i<slots.size();i++) {slots[i]=Slot{}; release(int(i));}
        failed=false;
        std::fprintf(stderr,"expert cache emptied after a failed step\n");
    }
    struct Acquired { std::vector<int> slots; std::vector<bool> resident; std::vector<int> in_flight; };
    Acquired acquire_start(int layer,std::span<const int> ids) {
        require(!failed && layer>=0 && layer<int(banks.size()),"invalid cache state or layer");
        std::array<bool,256> seen{};
        for(int id:ids) {
            require(id>=0 && id<256 && !seen[id],"invalid or duplicate expert");
            seen[id]=true;
        }
        require(ids.size()<=capacity(),"cache smaller than one layer's experts");
        failed=true;
        ++epochs[layer];
        Acquired a;
        for(int idx:predicted) {
            auto key=slots[idx].key;
            require(key/256==layer,"wrong prefetch layer");
            if(seen[key%256]) {a.in_flight.push_back(idx); ++useful;}
            else {await(idx);release(idx);}
        }
        for(int id:ids) {
            int key=256*layer+id;
            touch(key);
            int idx=lookup[key];
            bool prefetched=idx!=none && std::find(predicted.begin(),predicted.end(),idx)!=predicted.end();
            if(prefetched || idx==none) ++misses;
            else {pin(idx); ++hits;}
            a.slots.push_back(idx);
            a.resident.push_back(!prefetched && idx!=none);
        }
        predicted.clear();
        // Pin every hit before a miss can evict a later selection.
        for(size_t i=0;i<ids.size();++i) if(a.slots[i]==none) {
            a.slots[i]=start_read(256*layer+ids[i],false);
            a.in_flight.push_back(a.slots[i]);
        }
        if(!a.in_flight.empty()) work.notify_all();
        return a;
    }
    void acquire_finish(Acquired& a) {
        for(int idx:a.in_flight) await(idx);
        a.in_flight.clear();
        failed=false;
    }
    const ExpertViews& views(int idx) const {return *slots.at(idx).views;}
    // Where a slot's gate, up and down data are (or will be once its reads finish): known from the slot alone.
    std::array<const uint8_t*,3> addresses(int idx) {
        const auto& refs_of=refs.at(slots.at(idx).key);
        uint8_t* p=storage.slot(idx,stride);
        std::array<const uint8_t*,3> a{};
        for(size_t k=0;k<3;k++) {
            a[k]=p+refs_of[k].offset%page;
            p+=refs_of[k].padded();
        }
        return a;
    }
    void release_all(std::span<const int> indices) {for(int idx:indices) release(idx);}

    struct Selection {int id;ExpertBank weights;};
    using Group=std::span<const Selection>;
    // One submitting thread. Pin all resident selections before allocating
    // misses. A slot never changes until its synchronous consumer returns.
    template<class Shared,class Consume>
    void visit(int layer,std::span<const int> ids,Shared shared,Consume consume) {
        visit_groups(layer,ids,shared,1,[&](Group g){consume(g[0].id,g[0].weights);});
    }
    template<class Shared,class Consume>
    void visit_groups(int layer,std::span<const int> ids,Shared shared,size_t width,Consume consume) {
        require(width>=1 && width<=4,"invalid reader group");
        require(!failed && layer>=0 && layer<int(banks.size()),"invalid cache state or layer");
        std::array<bool,256> seen{};
        for(int id:ids) {
            require(id>=0 && id<256 && !seen[id],"invalid or duplicate expert");
            seen[id]=true;
        }
        failed=true; // a callback or I/O exception invalidates this session
        std::vector<int> cached,missing;
        std::deque<int> in_flight;
        ++epochs[layer];
        // Predicted entries remain pinned until their I/O completes.
        for(int idx:predicted) {
            auto key=slots[idx].key;
            require(key/256==layer,"wrong prefetch layer");
            if(seen[key%256]) {in_flight.push_back(idx); ++useful;}
            else {await(idx);release(idx);}
        }
        for(int id:ids) {
            int key=256*layer+id;
            touch(key);
            int idx=lookup[key];
            if(idx!=none && std::find(predicted.begin(),predicted.end(),idx)!=predicted.end()) {
                ++misses;
                continue;
            }
            if(idx==none) {missing.push_back(key); ++misses;}
            else {pin(idx);cached.push_back(idx);++hits;}
        }
        predicted.clear();
        size_t next=0;
        auto fill=[&] {
            while(next<missing.size() && !available.empty() && in_flight.size()<2*readers.size())
                in_flight.push_back(start_read(missing[next++]));
        };
        fill();
        shared();
        auto deliver=[&](std::span<const int> indices) {
            std::array<Selection,4> group{};
            for(size_t j=0;j<indices.size();j++) {
                auto& slot=slots[indices[j]];
                group[j]={slot.key%256,slot.views->bank()};
            }
            consume(Group(group).first(indices.size()));
            for(int idx:indices) release(idx);
            fill();
        };
        for(size_t j=0;j<cached.size();j+=width)
            deliver(std::span<const int>(cached).subspan(j,std::min(width,cached.size()-j)));
        while(!in_flight.empty()) {
            std::array<int,4> ready{};
            size_t n=std::min(width,in_flight.size());
            for(size_t j=0;j<n;j++) {
                ready[j]=in_flight.front();
                in_flight.pop_front();
                await(ready[j]);
            }
            deliver(std::span<const int>(ready).first(n));
        }
        failed=false;
    }
};
}
