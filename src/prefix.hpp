// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mtp.hpp"
#include <cerrno>
#include <cstdlib>
#include <sys/syscall.h>
#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace buddy::prefix {
// Private, local cache. CRC detects accidental damage. The caller must
// control the directory, since a checksum does not authenticate a file.
struct Checksum {
    uint32_t value=~0u;
    void update(const void* ptr,size_t size) {
        auto p=static_cast<const uint8_t*>(ptr);
#if defined(__ARM_FEATURE_CRC32)
        for(;size>=8;size-=8,p+=8) value=__crc32cd(value,load<uint64_t>(p));
        for(;size;--size) value=__crc32cb(value,*p++);
#else
        static constexpr auto table=[] {
            std::array<uint32_t,256> entries{};
            for(unsigned i=0;i<256;i++) {
                uint32_t x=i;
                for(int b=0;b<8;b++) x=(x>>1)^((x&1)?0x82f63b78u:0);
                entries[i]=x;
            }
            return entries;
        }();
        for(;size;--size) value=(value>>8)^table[(value^*p++)&255];
#endif
    }
    uint32_t finish() const {return ~value;}
};

// When Android launches the engine through /system/bin/linker64,
// /proc/self/exe can identify the linker instead of our executable.
inline const char* executable="/proc/self/exe";

inline std::vector<uint64_t> identity(const Model& m,bool mtp,bool gpu_experts,bool npu) {
    // All lengths except sequence length are inferred from the live model.
    std::vector<uint64_t> key{0x3158465059445542ULL,4,gguf_dot::enabled,mtp,gpu_experts,npu,
                              m.shards.size()+1,bool(m.overrides)};
    auto stamp=[&](const struct stat& st) {
        for(auto v:std::array<uint64_t,7>{uint64_t(st.st_dev),uint64_t(st.st_ino),
            uint64_t(st.st_size),uint64_t(st.st_mtim.tv_sec),uint64_t(st.st_mtim.tv_nsec),
            uint64_t(st.st_ctim.tv_sec),uint64_t(st.st_ctim.tv_nsec)}) key.push_back(v);
    };
    struct stat st{};
    // The engine by its bytes, not its file's dates: an app update that brings the same engine writes the file anew
    // (a new inode and time), and every saved state was refused after it. Read once: 3 MB, a few ms.
    static const std::array<uint64_t,2> engine=[] {
        Checksum sum; uint64_t size=0;
        FILE* f=std::fopen(executable,"rb");
        require(f!=nullptr,"cannot identify prefix engine");
        std::vector<char> block(1<<16);
        for(size_t n;(n=std::fread(block.data(),1,block.size(),f))>0;size+=n) sum.update(block.data(),n);
        bool ok=!std::ferror(f);
        std::fclose(f);
        require(ok && size>0,"cannot identify prefix engine");
        return std::array<uint64_t,2>{size,sum.finish()};
    }();
    key.push_back(engine[0]); key.push_back(engine[1]);
    auto file=[&](const Mapping& f) {
        require(fstat(f.fd,&st)==0,"cannot identify prefix weights");
        stamp(st);
    };
    file(m.main.file);
    for(auto& shard:m.shards) file(shard->file);
    if(m.overrides) file(m.overrides->file);
    return key;
}

enum class Publication { exclusive, managed_system };

struct Writer {
    std::string temp;
    int fd=-1;
    Checksum crc;
    explicit Writer(const std::string& path):temp(path+".tmp-XXXXXX") {
        fd=mkstemp(temp.data());
        require(fd>=0,"cannot create private prefix file");
    }
    Writer(const Writer&)=delete;
    ~Writer() {
        if(fd>=0) close(fd);
        if(!temp.empty()) unlink(temp.c_str());
    }
    void bytes(const void* ptr,size_t size) {
        auto p=static_cast<const uint8_t*>(ptr);
        crc.update(ptr,size);
        while(size) {
            ssize_t n=write(fd,p,size);
            if(n<0 && errno==EINTR) continue;
            require(n>0,"prefix write failed");
            p+=n; size-=n;
        }
    }
    void floats(const Vec& v,size_t count) {
        require(v.size()==count,"inconsistent prefix state");
        bytes(v.data(),count*sizeof(float));
    }
    void publish(const char* path,Publication mode) {
        uint32_t check=crc.finish();
        bytes(&check,sizeof(check));
        require(fsync(fd)==0,"prefix sync failed");
        int rc=close(fd); fd=-1;
        require(rc==0,"prefix close failed");
        if(mode==Publication::managed_system) {
            require(rename(temp.c_str(),path)==0,"cannot replace system checkpoint");
            temp.clear();
            return;
        }
        // Atomic publication without creating hard links in PRoot.
#ifdef SYS_renameat2
        constexpr unsigned no_replace=1;
        if(syscall(SYS_renameat2,AT_FDCWD,temp.c_str(),AT_FDCWD,path,no_replace)==0) {
            temp.clear();
            return;
        }
        require(errno==ENOSYS || errno==EINVAL || errno==EOPNOTSUPP,
                "cannot publish prefix file (exists or rename failed)");
#endif
        require(link(temp.c_str(),path)==0,"cannot publish prefix file (exists or links unsupported)");
    }
};

struct Reader {
    int fd=-1;
    Checksum crc;
    explicit Reader(const char* path) {
        fd=open(path,O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
        require(fd>=0,"cannot open prefix file");
    }
    Reader(const Reader&)=delete;
    ~Reader() {close(fd);}
    void bytes(void* ptr,size_t size) {
        auto p=static_cast<uint8_t*>(ptr);
        auto left=size;
        while(left) {
            ssize_t n=read(fd,p,left);
            if(n<0 && errno==EINTR) continue;
            require(n>0,"truncated prefix state");
            p+=n;left-=n;
        }
        crc.update(ptr,size);
    }
    void floats(Vec& v,size_t count) {
        v.resize(count);
        bytes(v.data(),count*sizeof(float));
    }
    void verify() {
        uint32_t expected=crc.finish(),actual=0;
        bytes(&actual,sizeof(actual));
        char extra=0;
        require(expected==actual && read(fd,&extra,1)==0,"damaged or oversized prefix state");
    }
};

template<class IO,class Layer>
void attention(IO& io,Layer& layer,size_t n) {
    io.floats(layer.keys,512*n);
    io.floats(layer.values,512*n);
    io.floats(layer.index.pooled,(n/SparseKeys::group)*SparseKeys::dimension);
    io.bytes(layer.index.pending.data(),SparseKeys::dimension*sizeof(float));
}

template<class IO,class State>
void sequence(IO& io,State& state) {
    io.floats(state.ple_history,9*8192);
    for(size_t i=0;i<state.states.size();i++) {
        auto& layer=state.states[i];
        if(i%4==3) attention(io,layer,state.history.size());
        else {
            io.floats(layer.conv,3*8192);
            io.floats(layer.memory,32*128*128);
        }
    }
}

inline void prime(Reference& ref,Speculator* spec,std::span<const uint32_t> tokens) {
    require(!tokens.empty() && tokens.size()<Reference::context-ref.history.size(),
            "prefix must leave space for the request");
    if(spec) {
        spec->prefill(tokens,false);
        return;
    }
    while(!tokens.empty()) {
        auto part=tokens.first(std::min<size_t>(ref.prompt_step(),tokens.size()));
        if(part.size()<tokens.size()) ref.expect(part.size(),tokens.subspan(part.size()));
        ref.forward(part,Reference::Scores::none);
        tokens=tokens.subspan(part.size());
    }
}
inline void save(const char* path,const Reference& ref,const Speculator* spec,
                 Publication mode=Publication::exclusive) {
    uint64_t n=ref.history.size();
    require(n && n<Reference::context,"invalid saved prefix size");
    require(!spec || (&spec->target==&ref && spec->draft.position==n),"draft prefix mismatch");
    auto key=identity(ref.model,bool(spec),ref.cache && ref.cache->gpu(),ref.npu!=nullptr);
    Writer out(path);
    out.bytes(key.data(),key.size()*sizeof(uint64_t));
    out.bytes(&n,sizeof(n));
    out.bytes(ref.history.data(),n*sizeof(uint32_t));
    sequence(out,ref);
    if(spec) {
        attention(out,spec->draft.state,n);
        out.floats(spec->previous,8192);
    }
    out.publish(path,mode);
}

// How many leading tokens a saved state's history shares with a prompt, and how long that history is ({0,0} when the
// file is missing or was saved by another model, build or mode). Reads the header only.
struct Match {size_t shared=0,saved=0; bool full() const {return saved && shared==saved;}};
inline Match shared_prefix(const char* path,const Model& model,bool mtp,bool gpu_experts,bool npu,
                           std::span<const uint32_t> prompt) {
    try {
        auto key=identity(model,mtp,gpu_experts,npu);
        Reader in(path);
        std::vector<uint64_t> stored(key.size());
        in.bytes(stored.data(),stored.size()*sizeof(uint64_t));
        if(stored!=key) return {};
        uint64_t n=0;
        in.bytes(&n,sizeof(n));
        if(!n || n>Reference::context) return {};
        std::vector<uint32_t> history(n);
        in.bytes(history.data(),n*sizeof(uint32_t));
        size_t shared=0;
        while(shared<n && shared<prompt.size() && history[shared]==prompt[shared]) ++shared;
        return {shared,size_t(n)};
    } catch(const std::exception&) {return {};}
}
// Always validate a detached state before modifying the running model.
struct Snapshot {
    SequenceState target;
    LayerState draft;
    Vec previous;
    static Snapshot read_file(const char* path,const Model& model,bool mtp,
                              std::span<const uint32_t> prompt,bool gpu_experts=false,bool npu=false) {
        auto key=identity(model,mtp,gpu_experts,npu);
        Reader in(path);
        struct stat st{};
        require(fstat(in.fd,&st)==0 && S_ISREG(st.st_mode),"invalid prefix file");
        std::vector<uint64_t> stored(key.size());
        in.bytes(stored.data(),stored.size()*sizeof(uint64_t));
        require(stored==key,"incompatible prefix model, build or execution mode");
        uint64_t n=0;
        in.bytes(&n,sizeof(n));
        require(n && n<prompt.size() && prompt.size()<=Reference::context,"prefix needs a nonempty suffix");
        Snapshot result;
        result.target.history.resize(n);
        in.bytes(result.target.history.data(),n*sizeof(uint32_t));
        require(std::ranges::equal(result.target.history,prompt.first(n)),"prefix token mismatch");
        sequence(in,result.target);
        if(mtp) {
            attention(in,result.draft,n);
            in.floats(result.previous,8192);
        }
        in.verify();
        return result;
    }
    size_t install(Reference& ref,Speculator* spec) && {
        require(ref.history.empty() && bool(spec)==!previous.empty() &&
                (!spec || &spec->target==&ref),"incompatible prefix target");
        static_cast<SequenceState&>(ref)=std::move(target);
        if(spec) {
            spec->previous=std::move(previous);
            spec->draft.state=std::move(draft);
            spec->draft.position=ref.history.size();
        }
        return ref.history.size();
    }
};
}
