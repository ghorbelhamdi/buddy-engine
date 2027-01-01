// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "device.hpp"
#include "model.hpp"
#include "../cache.hpp"
#include "../workers.hpp"
#include <linux/aio_abi.h>
#include <sys/syscall.h>

namespace buddy::mcpm {
namespace spv {
#include "spv_m_unpack.inc"
#include "spv_m_unpack_down.inc"
}
// An expert's matrix: 4096 blocks of 256 three-bit weights, as many bytes in the file as in the kernels' memory, where
// they are in other places (shaders/m_unpack.comp puts them there, shaders/m_q3.glsl describes them).
struct Slot {static constexpr size_t blocks=4096,bytes=110*blocks;};

// The experts that are in memory. A layer has room for some of its experts, at most all, in three buffers: the gates, the
// ups and the downs. An expert is at the same place in each, and `place` says where, for the kernels too.
// Memory comes in groups of eight places, so that a layer's room can grow and shrink while the buffers, and every command
// that was recorded with them, stay as they are. Used by one thread, beside the readers.
// The readers put the file's bytes straight into memory that the GPU sees, and the GPU moves them to their places.
class Arena {
public:
    static constexpr uint32_t absent=UINT32_MAX;
    static constexpr size_t group=8,group_bytes=3*group*Slot::bytes,most_a_token=16;
private:
    struct Layer {
        std::array<Device::Buffer,3> stacks;
        std::vector<Device::Piece> groups;   // by number; no data: no memory there now
        std::vector<uint32_t> holds;         // by place
        std::vector<uint64_t> used;          // by expert: when it was last needed
        std::vector<float> recent,steady;    // by expert: the share of tokens that used it, of the last few and of the last hundred or so
        size_t room=0;                       // places with memory
        float keen(uint32_t e) const {return recent[e]+steady[e];}
        // How often an expert was needed that had n others needed more lately, for n in eights; it fades.
        std::vector<float> depths;
        std::array<VkCommandBuffer,2> unpack{};
        VkCommandBuffer unpack_later{},unpack_ahead{};
    };
    struct Job {const Mapping* file; size_t offset; uint8_t* to;};   // a matrix
    static constexpr size_t landing=32;           // experts between the file and their places, at most
public:
    static constexpr size_t later=24,later_a_layer=8;   // and those that are read while the GPU computes, behind them
private:
    Device& gpu;
    const Weights& weights;
    const size_t first,experts;
    std::vector<Layer> layers;               // those with experts
    std::map<const Mapping*,DirectFile> files;
    uint64_t now=0;
    Device::Buffer raw,moves,move_counts;    // the landing places; [half][expert]: from which to which place; dispatch sizes
    Device::Kernel unpack,unpack_down;

    std::mutex lock;
    std::condition_variable work,done;
    std::deque<Job> jobs;
    size_t open=0;
    std::exception_ptr failure;
    bool stopped=false;
    std::vector<std::thread> readers;
    aio_context_t queue=0;                   // the system's own, which needs no readers; 0: not allowed here
    std::vector<iocb> asked;
    std::vector<Job> pending;
    size_t in_queue=0;
    // Read ahead of being needed, in a queue of their own.
    struct Wish {size_t layer; uint32_t expert;};
    aio_context_t queue_later=0;
    std::vector<iocb> asked_later;
    std::vector<Job> pending_later;
    std::vector<Wish> wishes;
    size_t in_queue_later=0;
    size_t ahead_of=SIZE_MAX;                // the layer all wishes are for, which then use both halves
    size_t side_later=0;                     // the GPU may still empty one half while the other one fills

    bool direct(const Job& j) const {return files.at(j.file).fd>=0 && j.offset%4096==0;}
    // got: bytes that are there already; negative: none, and not that way
    void read(const Job& j,ssize_t got) {
        // (through the page cache if the file, its system or the GPU's memory does not allow the direct way)
        for(size_t at=got<0?0:size_t(got);at<Slot::bytes;at+=size_t(got)) {
            do got=pread(j.file->fd,j.to+at,Slot::bytes-at,off_t(j.offset+at)); while(got<0 && errno==EINTR);
            require(got>0,"cannot read an expert");
        }
    }
    void read(const Job& j) {
        ssize_t got=-1;
        if(direct(j)) do got=pread(files.at(j.file).fd,j.to,Slot::bytes,off_t(j.offset)); while(got<0 && errno==EINTR);
        read(j,got);
    }
    // Takes jobs while there are any. `guard` holds the lock before and after.
    void work_off(std::unique_lock<std::mutex>& guard) {
        while(!jobs.empty()) {
            const auto job=jobs.front();
            jobs.pop_front();
            guard.unlock();
            std::exception_ptr bad;
            try {read(job);} catch(...) {bad=std::current_exception();}
            guard.lock();
            if(bad) failure=bad;
            if(!--open) done.notify_all();
        }
    }
    void reader() {
        prefer_fast_cores();
        std::unique_lock guard(lock);
        while(!stopped) {
            work.wait(guard,[&] {return stopped || !jobs.empty();});
            if(!stopped) work_off(guard);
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
    void add_group(size_t layer,Device::Piece memory={}) {
        auto& l=at(layer);
        const auto g=size_t(std::find_if(l.groups.begin(),l.groups.end(),[](auto& p) {return !p.data;})-l.groups.begin());
        auto& piece=l.groups.at(g)=memory.data?memory:gpu.piece(l.stacks[0],group_bytes);
        std::array<Device::Bind,3> b;
        for(size_t p=0;p<3;p++) b[p]={&l.stacks[p],g*group*Slot::bytes,group*Slot::bytes,piece.memory,p*group*Slot::bytes};
        try {gpu.bind(b);} catch(...) {gpu.free(piece); throw;}   // (addresses without memory don't count)
        l.room+=group;
    }
    // Takes away the memory of the group whose experts are used least.
    Device::Piece drop_group(size_t layer) {
        auto& l=at(layer);
        size_t worst=0;
        float least=INFINITY;
        for(size_t g=0;g<l.groups.size();g++) if(l.groups[g].data) {
            float sum=0;
            for(size_t i=0;i<group;i++) if(auto e=l.holds[g*group+i];e!=absent) sum+=l.keen(e);
            if(sum<least) {least=sum;worst=g;}
        }
        for(size_t i=0;i<group;i++) leave(layer,uint32_t(worst*group+i));
        std::array<Device::Bind,3> b;
        for(size_t p=0;p<3;p++) b[p]={&l.stacks[p],worst*group*Slot::bytes,group*Slot::bytes,VK_NULL_HANDLE,0};
        gpu.bind(b);
        l.room-=group;
        return std::exchange(l.groups[worst],{});
    }
    struct Load {uint32_t expert,place;};
    // These experts are on their way to the first landing places of this half of them.
    void start(size_t layer,std::span<const Load> loads,size_t side) {
        std::vector<Job> all;
        for(size_t i=0;i<loads.size();i++) for(auto p:{Part::gate,Part::up,Part::down}) {
            const auto t=weights.expert(layer,loads[i].expert,p);
            all.push_back({t.file,size_t(t.data.data()-t.file->bytes.data()),raw.data+((side*landing/2+i)*3+size_t(p))*Slot::bytes});
        }
        size_t given=0;
        if(queue && std::ranges::all_of(all,[&](auto& j) {return direct(j);})) {
            asked.assign(all.size(),{});
            std::vector<iocb*> list;
            for(size_t i=0;i<all.size();i++) {
                auto& a=asked[i];
                a.aio_data=i;
                a.aio_lio_opcode=IOCB_CMD_PREAD;
                a.aio_fildes=uint32_t(files.at(all[i].file).fd);
                a.aio_buf=uint64_t(all[i].to);
                a.aio_nbytes=Slot::bytes;
                a.aio_offset=int64_t(all[i].offset);
                list.push_back(&a);
            }
            pending=all;
            while(given<all.size()) {
                const auto n=syscall(__NR_io_submit,queue,long(all.size()-given),list.data()+given);
                if(n<=0) break;
                given+=size_t(n);
            }
            in_queue=given;
        }
        if(given==all.size()) return;
        {
            std::lock_guard guard(lock);
            jobs.insert(jobs.end(),all.begin()+long(given),all.end());
            open+=all.size()-given;
        }
        work.notify_all();
    }
    // What was started has landed when it returns, or it throws, and nothing is under way any more.
    void finish() {
        std::exception_ptr bad;
        while(in_queue) {
            std::array<io_event,16> events;
            const auto n=syscall(__NR_io_getevents,queue,1L,long(std::min(in_queue,events.size())),events.data(),nullptr);
            if(n<0 && errno==EINTR) continue;
            if(n<=0) std::terminate();       // (memory that the system may still write to cannot be used or given back)
            in_queue-=size_t(n);
            for(long i=0;i<n;i++) try {read(pending[events[size_t(i)].data],ssize_t(events[size_t(i)].res));}
                                  catch(...) {bad=std::current_exception();}
        }
        std::unique_lock guard(lock);
        work_off(guard);
        done.wait(guard,[&] {return !open;});
        if(failure) bad=std::exchange(failure,nullptr);
        if(bad) std::rethrow_exception(bad);
    }
    bool is_ahead(size_t layer,uint32_t e) const {return ahead_of==layer && std::ranges::find(wishes,e,&Wish::expert)!=wishes.end();}
    void finish_later() {
        while(in_queue_later) {
            std::array<io_event,16> events;
            const auto n=syscall(__NR_io_getevents,queue_later,1L,long(std::min(in_queue_later,events.size())),events.data(),nullptr);
            if(n<0 && errno==EINTR) continue;
            if(n<=0) std::terminate();
            in_queue_later-=size_t(n);
            for(long i=0;i<n;i++) try {read(pending_later[events[size_t(i)].data],ssize_t(events[size_t(i)].res));}
                                  catch(...) {wishes[events[size_t(i)].data/3].expert=absent;}   // (then it is not there)
        }
    }
    VkCommandBuffer place_all(size_t layer,std::span<const Load> loads,bool busy=false) {
        auto& l=at(layer);
        for(auto& x:loads) {
            leave(layer,x.place);
            l.holds[x.place]=x.expert;
            where(layer,x.expert)=x.place;
        }
        try {return load(layer,loads,busy);}
        catch(...) {forget(layer); throw;}
    }
    // The GPU's part for the experts that have landed there.
    VkCommandBuffer move(size_t layer,std::span<const Load> loads,size_t side) {
        auto to=moves.as<std::array<uint32_t,2>>().subspan(side*landing/2);
        for(size_t i=0;i<loads.size();i++) to[i]={uint32_t(side*landing/2+i),loads[i].place};
        move_counts.as<uint32_t>()[6*side+1]=move_counts.as<uint32_t>()[6*side+4]=uint32_t(loads.size());
        return at(layer).unpack[side];
    }
    // Reads them all; half of the landing places fill while the GPU empties the others. The last ones are left for the
    // command buffer it returns.
    VkCommandBuffer load(size_t layer,std::span<const Load> loads,bool busy) {
        VkCommandBuffer last{};
        // those read ahead are at the end
        size_t there=0;
        while(there<loads.size() && is_ahead(layer,loads[loads.size()-1-there].expert)) ++there;
        if(there && !busy) {
            finish_later();
            auto to=moves.as<std::array<uint32_t,2>>().subspan(landing+layers.size()*later_a_layer);
            uint32_t n=0;
            std::vector<Load> again;
            for(auto& x:loads.last(there)) {
                const auto w=std::ranges::find(wishes,x.expert,&Wish::expert);
                if(w==wishes.end()) again.push_back(x);      // (it could not be read)
                else to[n++]={uint32_t(landing+size_t(w-wishes.begin())),x.place};
            }
            auto counts=move_counts.as<uint32_t>().subspan(6*(2+layers.size()));
            counts[1]=counts[4]=n;
            gpu.wait();
            if(n) {
                gpu.submit({&at(layer).unpack_ahead,1});
                gpu.wait();                  // (the next layer's are read to the same places)
            }
            landed+=n;
            last=load(layer,loads.first(loads.size()-there),busy);
            if(again.empty()) return last;
            if(last) {gpu.submit({&last,1}); gpu.wait();}
            return load(layer,again,busy);
        }
        for(size_t n=0,side=0;n<loads.size();side^=1) {
            const auto part=loads.subspan(n,std::min(landing/2,loads.size()-n));
            if(!busy) gpu.wait();            // (for what empties this half)
            start(layer,part,side);
            if(last) gpu.submit({&last,1});
            finish();
            last=move(layer,part,side);
            n+=part.size();
        }
        if(!busy) gpu.wait();
        return last;
    }
public:
    Device::Buffer places;                   // [layer * experts + expert]: where the expert is
    uint64_t misses=0;                       // experts read because a token needed them
    double seconds=0;                        // and the time that took
    uint64_t landed=0;                       // experts read while the GPU computed
    double waited=0;                         // and the time it had to wait for them
    const size_t least,all;                  // room in bytes: for the smallest arena that works, for every expert

    // The least memory that writing works with: 48 places a layer.
    static size_t smallest(const Sizes& s) {return (s.layers-s.first_expert_layer)*(std::min<size_t>(48,s.experts)+group-1)/group*group_bytes;}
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
            l.recent.assign(experts,0);
            l.steady.assign(experts,0);
            l.depths.assign(groups+1,0);
        }
        raw=gpu.buffer((landing+2*later)*3*Slot::bytes);
        moves=gpu.buffer((landing+layers.size()*later_a_layer+2*later)*8);
        move_counts=gpu.buffer((3+layers.size())*6*4,true);
        for(size_t i=0;i<3+layers.size();i++) std::ranges::copy(std::array<uint32_t,6>{4,0,1,16,0,1},move_counts.as<uint32_t>().begin()+long(6*i));
        unpack=gpu.kernel(spv::spv_m_unpack,3,8);
        unpack_down=gpu.kernel(spv::spv_m_unpack_down,3,8);
        for(auto& l:layers) {
            std::array<VkDescriptorSet,3> sets;
            for(size_t p=0;p<3;p++) sets[p]=gpu.set(p==2?unpack_down:unpack,{&raw,&moves,&l.stacks[p]});
            for(uint32_t side=0;side<4;side++) {
                const auto c=(side<2?l.unpack[side]:side==2?l.unpack_later:l.unpack_ahead)=gpu.record();
                const auto i=uint32_t(side==2?&l-layers.data():layers.size()),entry=side<2?side:2+i,
                           from=side<2?side*uint32_t(landing/2):uint32_t(landing+i*later_a_layer);
                for(uint32_t p=0;p<3;p++) {
                    gpu.use(c,p==2?unpack_down:unpack,sets[p]);
                    gpu.push(c,unpack,std::array<uint32_t,2>{p,from});
                    gpu.dispatch(c,move_counts,2*entry+(p==2));
                }
                gpu.finish(c);
            }
        }
        places=gpu.buffer(s.layers*experts*4);
        std::ranges::fill(places.as<uint32_t>(),absent);
        resize(bytes);
        if(syscall(__NR_io_setup,unsigned(landing*3),&queue)<0) queue=0;
        if(syscall(__NR_io_setup,unsigned(2*later*3),&queue_later)<0) queue_later=0;
        try {for(size_t i=0;i<threads;i++) readers.emplace_back(&Arena::reader,this);} catch(...) {stop();throw;}
    }
    Arena(const Arena&)=delete;
    ~Arena() {
        stop();
        finish_later();
        if(queue_later) syscall(__NR_io_destroy,queue_later);
        if(queue) syscall(__NR_io_destroy,queue);
    }

    const Device::Buffer& stack(size_t layer,Part p) const {return layers.at(layer-first).stacks[size_t(p)];}
    size_t room(size_t layer) const {return std::min(layers.at(layer-first).room,experts);}
    size_t room() const {return std::min(experts,std::ranges::min_element(layers,{},&Layer::room)->room);}   // of the layer that has least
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
        for(size_t i=0;i<n;i++) while(layers[i].room>target(i)) {
            auto memory=drop_group(first+i);
            gpu.free(memory);
        }
        for(size_t i=0;i<n;i++) while(layers[i].room<target(i)) add_group(first+i);
    }
    // These experts of a layer, whichever others have to go. They are there once the command buffer it returns, if any,
    // has run. The GPU must be idle, or `busy` with work that touches none of the experts that are not among these; then
    // there may be no more than half of the landing places' number of them.
    VkCommandBuffer need(size_t layer,std::span<const uint32_t> ids,bool busy=false) {
        auto& l=at(layer);
        const auto before=now;
        touch(layer,ids);
        std::vector<Load> loads;
        for(auto e:ids) {
            if(!holds(layer,e)) loads.push_back({e,0});
        }
        if(loads.empty()) return {};
        const auto begin=std::chrono::steady_clock::now();
        std::ranges::stable_partition(loads,[&](auto& x) {return !is_ahead(layer,x.expert);});
        // empty places first, then the experts that are used least
        std::vector<std::tuple<float,uint64_t,uint32_t>> free;
        for(uint32_t p=0;p<l.holds.size();p++) if(l.groups[p/group].data) {
            const auto e=l.holds[p];
            if(e==absent) free.emplace_back(-1.f,0,p);
            else if(l.used[e]<=before) free.emplace_back(l.keen(e),l.used[e],p);
        }
        require(loads.size()<=free.size(),"more experts needed at once than the layer has room for");
        std::ranges::partial_sort(free,free.begin()+long(loads.size()));
        for(size_t i=0;i<loads.size();i++) loads[i].place=std::get<2>(free[i]);
        require(!busy || loads.size()<=landing/2,"too many experts at once");
        const auto last=place_all(layer,loads,busy);
        misses+=loads.size();
        seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        return last;
    }
    // Starts reading these, the first ones if they are too many, without waiting. Nothing if the last ones have not been
    // taken by land() yet.
    template<class List> void wish(const List& list,bool one_layer=false) {
        if(!wishes.empty() || !queue_later) return;
        const size_t room=one_layer?2*later:later,start=one_layer?0:side_later*later;
        asked_later.clear();
        pending_later.clear();
        std::vector<size_t> of(layers.size(),0);
        for(const auto& [layer,e]:list) {
            if(wishes.size()==room) break;
            if(holds(layer,e) || (!one_layer && of[layer-first]==later_a_layer)) continue;
            std::array<Job,3> three;
            for(auto p:{Part::gate,Part::up,Part::down}) {
                const auto t=weights.expert(layer,e,p);
                three[size_t(p)]={t.file,size_t(t.data.data()-t.file->bytes.data()),raw.data+((landing+start+wishes.size())*3+size_t(p))*Slot::bytes};
            }
            if(!std::ranges::all_of(three,[&](auto& j) {return direct(j);})) continue;   // (one that lies across pages in the file)
            ++of[layer-first];
            wishes.push_back({layer,e});
            pending_later.insert(pending_later.end(),three.begin(),three.end());
        }
        if(wishes.empty()) return;
        asked_later.assign(pending_later.size(),{});
        std::vector<iocb*> refs;
        for(size_t i=0;i<pending_later.size();i++) {
            auto& a=asked_later[i];
            a.aio_data=i;
            a.aio_lio_opcode=IOCB_CMD_PREAD;
            a.aio_fildes=uint32_t(files.at(pending_later[i].file).fd);
            a.aio_buf=uint64_t(pending_later[i].to);
            a.aio_nbytes=Slot::bytes;
            a.aio_offset=int64_t(pending_later[i].offset);
            refs.push_back(&a);
        }
        size_t given=0;
        while(given<refs.size()) {
            const auto n=syscall(__NR_io_submit,queue_later,long(refs.size()-given),refs.data()+given);
            if(n<=0) break;
            given+=size_t(n);
        }
        in_queue_later=given;
        while(wishes.size()*3>given) wishes.pop_back();     // (whole experts only)
    }
    // Nearly all experts of this layer will be needed: starts reading those that are not there. need() then finds them.
    // The GPU may be at work, but not with what an earlier call read.
    void ahead(size_t layer) {
        forget_wishes();
        std::vector<std::pair<size_t,uint32_t>> list;
        for(uint32_t e=0;e<experts;e++) if(!holds(layer,e)) list.emplace_back(layer,e);
        std::ranges::sort(list,std::greater{},[&](auto& x) {return at(layer).keen(x.second);});
        wish(list,true);
        if(!wishes.empty()) ahead_of=layer;
    }
    void forget_wishes() {
        finish_later();
        wishes.clear();
        ahead_of=SIZE_MAX;
    }
    // What was wished for gets places, those whose experts are used least. The GPU must be idle; the command
    // buffers have to run before anything that uses the experts.
    void land(std::vector<VkCommandBuffer>& out) {
        if(ahead_of!=SIZE_MAX) forget_wishes();
        if(wishes.empty() && !in_queue_later) return;
        const auto begin=std::chrono::steady_clock::now();
        finish_later();
        waited+=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        std::vector<uint32_t> n(layers.size(),0);
        for(size_t w=0;w<wishes.size();w++) {
            const auto [layer,e]=wishes[w];
            if(e==absent || holds(layer,e)) continue;
            auto& l=at(layer);
            uint32_t to=absent;
            std::pair<float,uint64_t> least{INFINITY,0};
            for(uint32_t p=0;p<l.holds.size();p++) if(l.groups[p/group].data) {
                const auto held=l.holds[p];
                const auto now=held==absent?std::pair(-1.f,uint64_t(0)):std::pair(l.keen(held),l.used[held]);
                if(now<least) {least=now; to=p;}
            }
            leave(layer,to);
            l.holds[to]=e;
            where(layer,e)=to;
            l.used[e]=++now;
            moves.as<std::array<uint32_t,2>>()[landing+(layer-first)*later_a_layer+n[layer-first]++]={uint32_t(landing+side_later*later+w),to};
            ++landed;
        }
        for(size_t i=0;i<layers.size();i++) if(n[i]) {
            auto counts=move_counts.as<uint32_t>().subspan(6*(2+i));
            counts[1]=counts[4]=n[i];
            out.push_back(layers[i].unpack_later);
        }
        wishes.clear();
        side_later^=1;
    }
    // Experts for the places that are still empty, before anything asks for them.
    void fill() {
        for(size_t layer=first;layer<first+layers.size();layer++) {
            auto& l=at(layer);
            std::vector<Load> loads;
            uint32_t e=0;
            for(uint32_t p=0;p<l.holds.size();p++) if(l.groups[p/group].data && l.holds[p]==absent) {
                while(e<experts && holds(layer,e)) ++e;
                if(e==experts) break;
                loads.push_back({e++,p});
            }
            if(const auto last=place_all(layer,loads)) {
                gpu.submit({&last,1});
                gpu.wait();
            }
        }
    }
    // These were needed, the last ones most: they stay longest.
    void touch(size_t layer,std::span<const uint32_t> ids) {
        auto& l=at(layer);
        if(ids.size()<=most_a_token && l.room<experts) for(auto e:ids)
            if(const auto when=l.used.at(e);when) ++l.depths[size_t(std::ranges::count_if(l.used,[&](auto u) {return u>when;}))/group];
        for(auto e:ids) l.used.at(e)=++now;
    }
    // Of so many tokens, how many used each expert or wanted it.
    void note(size_t layer,std::span<const uint32_t> counts,size_t tokens) {
        auto& l=at(layer);
        const float fast=std::pow(0.5f,float(tokens)),slow=std::pow(0.98f,float(tokens));
        for(size_t e=0;e<experts;e++) {
            const float share=float(counts[e])/float(tokens);
            l.recent[e]=fast*l.recent[e]+(1-fast)*share;
            l.steady[e]=slow*l.steady[e]+(1-slow)*share;
        }
    }
    // Moves a group's memory from the layer that would miss it least to the one that would use it most, if that clearly
    // pays: some layers of this model come back to the same experts far more than others. The GPU must be idle.
    bool balance() {
        size_t to=layers.size(),from=layers.size();
        float gain=0,loss=INFINITY;
        for(size_t i=0;i<layers.size();i++) {
            auto& l=layers[i];
            const size_t g=l.room/group;
            if(l.room<experts && l.depths[g]>gain) {gain=l.depths[g]; to=i;}
            if(g*group>least/layers.size()/group_bytes*group && l.depths[g-1]<loss) {loss=l.depths[g-1]; from=i;}
        }
        const bool pays=to<layers.size() && from<layers.size() && from!=to && gain>1.2f*loss+4;
        if(pays) add_group(first+to,drop_group(first+from));
        for(auto& l:layers) for(auto& d:l.depths) d*=0.9f;
        return pays;
    }
    // A failed read leaves places with wrong bytes: nothing of the layer counts any more.
    void forget(size_t layer) {
        gpu.wait();                          // (it may still work on the experts that were there)
        std::unique_lock guard(lock);
        done.wait(guard,[&] {return !open;});
        failure=nullptr;
        guard.unlock();
        for(uint32_t p=0;p<at(layer).holds.size();p++) leave(layer,p);
    }
};
}
