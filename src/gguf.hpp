// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <memory>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace buddy {
using Bytes = std::span<const uint8_t>;
using View = std::string_view;
static_assert(std::endian::native == std::endian::little && sizeof(size_t)==8);
inline void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
inline size_t mul(size_t a, size_t b) {
    require(!a || b <= SIZE_MAX/a, "size overflow");
    return a*b;
}

struct Mapping {
    Bytes bytes;
    std::string source;
    int fd=-1;
    explicit Mapping(const char* path) : source(path) {
        fd = open(path, O_RDONLY|O_CLOEXEC);
        if (fd < 0) throw std::runtime_error(std::string("open failed: ")+path);
        struct stat st{};
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 24) {
            close(fd);
            throw std::runtime_error("invalid file");
        }
        auto p = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if(p==MAP_FAILED) {
            close(fd);
            throw std::runtime_error("mmap failed");
        }
        bytes = Bytes(static_cast<const uint8_t*>(p), st.st_size);
    }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    ~Mapping() { close(fd); munmap(const_cast<uint8_t*>(bytes.data()), bytes.size()); }
};

struct Cursor {
    Bytes rest;
    Bytes take(size_t n) {
        require(n<=rest.size(), "truncated GGUF");
        auto data=rest.first(n);
        rest=rest.subspan(n);
        return data;
    }
    template<class T> T get() {
        T x;
        std::memcpy(&x,take(sizeof(T)).data(),sizeof(T));
        return x;
    }
    View str() {
        auto data=take(get<uint64_t>());
        return {reinterpret_cast<const char*>(data.data()), data.size()};
    }
};

struct Value {
    uint32_t type;
    size_t count;
    bool array;
    Bytes data;
    std::vector<View> strings;

    explicit Value(Cursor& c) : type(c.get<uint32_t>()), count(1), array(type==9) {
        if (array) {
            type=c.get<uint32_t>();
            count=c.get<uint64_t>();
        }
        constexpr uint8_t widths[]={1,1,2,2,4,4,4,1,0,0,8,8,8};
        require(type<13 && type!=9, "invalid metadata type");
        if(type==8) {
            require(count<=c.rest.size()/8 && count<=4000000, "invalid string count");
            strings.reserve(count);
            for(size_t i=0;i<count;++i) strings.push_back(c.str());
        } else data=c.take(mul(count,widths[type]));
    }
    uint64_t number(size_t i=0) const {
        require(i<count && type!=6 && type!=8 && type!=12,"expected integer");
        uint64_t v=0;
        size_t width=data.size()/count;
        std::memcpy(&v,data.data()+i*width,width);
        return v;
    }
    float real() const {
        require(type==6 && count==1,"expected float32");
        return Cursor{data}.get<float>();
    }
    View text() const {
        require(type==8 && !array,"expected string");
        return strings.at(0);
    }
};

inline constexpr uint32_t bme_magic = 0x31454d42; // "BME1"
inline constexpr uint32_t block2 = 0x10002, block4 = 0x10004;
// Smaller routed experts (FORMAT.md): the same 2-bit codes under one-byte scales, and base-3 and base-5 weights.
inline constexpr uint32_t plane2 = 0x10012, trit = 0x10013, five = 0x10015;
inline constexpr uint32_t bank = 0x10020;           // each expert has an encoding of its own, listed in the first page
inline constexpr uint32_t rotated_inputs = 0x100;   // with trit and five: the weights are stored for rotated inputs
inline constexpr size_t bme_align = 4096;
struct BankRecord { uint64_t offset; uint32_t type, bytes; };   // offset from the tensor's first byte
static_assert(sizeof(BankRecord)==16);

struct Tensor {
    View name;
    std::array<size_t,4> dim{1,1,1,1};
    uint32_t rank, type;
    size_t offset, stride, rows, bytes;   // (a bank has no stride: see expert())
    Bytes data;
    const Mapping* file=nullptr;
    Bytes row(size_t i) const {
        require(i<rows && type!=bank, "row outside tensor");
        return data.subspan(i*stride,stride);
    }
    uint32_t encoding() const { return type>=0x10000 ? type&~rotated_inputs : type; }
    bool rotated() const { return type>=0x10000 && (type&rotated_inputs); }
    bool packed() const {
        const auto e=encoding();
        return e==trit || e==five || (!rotated() && (e==block2 || e==block4 || e==plane2));
    }
    // One expert's matrix, with its own encoding. Tensors of rank 1 and 2 are a single expert.
    Tensor expert(size_t id) const {
        require(id<dim[2] && dim[3]==1,"expert outside tensor");
        Tensor e=*this;
        e.dim[2]=1;
        if(type==bank) {
            BankRecord r;
            std::memcpy(&r,data.subspan(id*sizeof(r),sizeof(r)).data(),sizeof(r));
            e.type=r.type;
            e.layout();
            e.data=data.subspan(r.offset,r.bytes);
        } else {
            e.layout();
            e.data=data.subspan(id*e.bytes,e.bytes);
        }
        return e;
    }
    // Every record of a bank, before anything is read through it.
    void check_bank() const {
        require(rank==3 && dim[2]<=bme_align/sizeof(BankRecord) && data.size()>=bme_align,"bad expert bank");
        size_t end=bme_align;
        for(size_t id=0;id<dim[2];id++) {
            BankRecord r;
            std::memcpy(&r,data.data()+id*sizeof(r),sizeof(r));
            Tensor e=*this;
            e.type=r.type;
            e.dim[2]=1;
            require(e.packed(),"unknown encoding in an expert bank");
            e.layout();
            require(r.offset%bme_align==0 && r.offset>=end && r.offset<=data.size() && r.bytes==e.bytes
                    && r.bytes<=data.size()-r.offset,"bad record in an expert bank");
            end=r.offset+r.bytes;
        }
    }
    // foreign: the converter's view of a GGUF file with encodings only it reads (or skips).
    explicit Tensor(Cursor& c,bool native=false,bool foreign=false) {
        size_t size=0;
        if(native) {
            type=c.get<uint32_t>();
            rank=c.get<uint32_t>();
            offset=c.get<uint64_t>();
            size=c.get<uint64_t>();
            for(auto& d:dim) d=c.get<uint64_t>();
            name=c.str();
        } else {
            name=c.str();
            rank=c.get<uint32_t>();
        }
        require(rank>=1 && rank<=4 && !name.empty(),"invalid tensor header");
        for(unsigned i=0;i<rank;++i) {
            if(!native) dim[i]=c.get<uint64_t>();
            require(dim[i]>0,"empty dimension");
        }
        if(native) {
            for(unsigned i=rank;i<4;i++) require(dim[i]==1,"noncanonical BME shape");
        } else {
            type=c.get<uint32_t>();
            offset=c.get<uint64_t>();
            require(type<0x10000,"BME encoding inside GGUF");
        }
        layout(foreign);
        if(type==bank) bytes=size;
        if(native) require(size==bytes,"incorrect BME byte count");
    }
    void layout(bool foreign=false) {
        rows=mul(mul(dim[1],dim[2]),dim[3]);
        stride=bytes=0;
        if(type==bank) return;
        if(packed()) {
            // weights a block, and its bytes
            auto [block,width]=[&]() -> std::pair<size_t,size_t> {
                switch(encoding()) {
                    case block2: return {64,20};
                    case block4: return {64,36};
                    case plane2: return {256,68};   // (whole words: four blocks of 64 with their scales)
                    case trit: return {512,108};
                    default: return {128,40};
                }
            }();
            require(dim[0]%block==0,"packed width is not whole blocks");
            stride=mul(dim[0]/block,width);
            bytes=mul(stride,rows);
            return;
        }
        // GGML storage layout, elements per block and bytes per block.
        static constexpr std::pair<size_t,size_t> layouts[]={
            {1,4},{1,2},{32,18},{32,20},{},{},{32,22},{32,24},{32,34},{32,40},
            {256,84},{256,110},{256,144},{256,176},{256,210},{256,292},
            {256,66},{256,74},{256,98},{256,50},{32,18},{256,110},{256,82},
            {256,136},{1,1},{1,2},{1,4},{1,8},{1,8},{256,56},{1,2}
        };
        if(foreign && type>=std::size(layouts)) {
            // ternary and five-level stacks; anything else is not looked at
            if(type==67 || type==64) {
                const size_t block=type==67?512:128;
                require(dim[0]%block==0,"bad quantized row");
                stride=mul(dim[0]/block,type==67?108:40);
                bytes=mul(stride,rows);
            }
            return;
        }
        require(type<std::size(layouts),"unknown tensor type");
        auto [block,width]=layouts[type];
        require(block && dim[0]%block==0,"bad quantized row");
        stride=mul(dim[0]/block,width);
        bytes=mul(stride,rows);
    }
};

struct Directory {
    std::map<View,Value> meta;
    std::vector<Tensor> tensors;
    Bytes raw_meta;
    bool native=false, overlay=false;
    size_t payload=0;
    void parse(Bytes bytes,bool header_only=false,bool foreign=false) {
        Cursor c{bytes};
        auto magic=c.get<uint32_t>();
        native=magic==bme_magic;
        size_t metadata_size=0;
        if(native) {
            auto flags=c.get<uint32_t>();
            require(flags<=1,"bad BME flags");
            overlay=flags==1;
        } else require(magic==0x46554747 && c.get<uint32_t>()==3,"expected GGUF v3 or BME1");
        size_t nt=c.get<uint64_t>(), nm=c.get<uint64_t>();
        if(native) metadata_size=c.get<uint64_t>();
        Bytes before=c.rest;
        require(nt<=100000 && nm<=100000,"implausible header counts");
        for(size_t i=0;i<nm;++i) {
            auto k=c.str();
            require(meta.try_emplace(k,c).second,"duplicate metadata");
        }
        raw_meta=before.first(before.size()-c.rest.size());
        require(!native || raw_meta.size()==metadata_size,"bad BME metadata size");
        tensors.reserve(nt);
        for(size_t i=0;i<nt;++i) tensors.emplace_back(c,native,foreign);
        size_t align=meta.count("general.alignment") ? meta.at("general.alignment").number() : 32;
        if(native) align=bme_align;
        require(std::has_single_bit(align) && align<=65536,"invalid alignment");
        auto header=bytes.size()-c.rest.size();
        c.take((-header)%align);
        payload=bytes.size()-c.rest.size();
        std::sort(tensors.begin(),tensors.end(),[](auto& a,auto& b){return a.offset<b.offset;});
        size_t end=0;
        for(auto& t:tensors) {
            auto size=t.bytes;
            require(t.offset%align==0 && t.offset>=end && t.offset<=SIZE_MAX-payload
                    && size<=SIZE_MAX-payload-t.offset,"invalid tensor extent");
            if(!header_only) {
                require(t.offset<=c.rest.size() && size<=c.rest.size()-t.offset,"truncated tensor");
                t.data=c.rest.subspan(t.offset,size);
                if(t.type==bank) t.check_bank();
            }
            end=t.offset+size;
        }
    }
};

// The models this engine knows, by the file's architecture.
enum class Family {qwen4, minicpm5};
inline Family family(const Directory& d) {
    auto name=d.meta.at("general.architecture").text();
    if(name=="minicpm5_moe") return Family::minicpm5;
    require(name=="qwen4exp","wrong architecture");
    return Family::qwen4;
}

struct Shard : Directory {
    Mapping file;
    explicit Shard(const char* path,bool foreign=false):file(path) {
        parse(file.bytes,false,foreign);
        for(auto& tensor:tensors) tensor.file=&file;
    }
};

struct Model {
    Shard main;
    Family kind;
    std::vector<std::unique_ptr<Shard>> shards;
    std::map<View,const Tensor*> index;
    std::unique_ptr<Shard> overrides;
    std::map<size_t,std::span<const int8_t>> signs;   // of the input rotation, by width
    Model(const char* first,const char* second,const char* overlay=nullptr)
        :Model(std::vector<const char*>{first,second},overlay) {}
    explicit Model(const std::vector<const char*>& paths,const char* overlay=nullptr)
        :main(paths.at(0)),kind(family(main)) {
        size_t count=main.tensors.size();
        for(size_t i=1;i<paths.size();++i) {
            shards.push_back(std::make_unique<Shard>(paths[i]));
            count+=shards.back()->tensors.size();
        }
        for(size_t i=0;i<paths.size();++i) {
            auto& s=i==0?main:*shards[i-1];
            require(!s.overlay,"standalone shards required");
            if(paths.size()>1 || s.meta.contains("split.count")) {
                require(s.meta.at("split.no").number()==i
                    && s.meta.at("split.count").number()==paths.size()
                    && s.meta.at("split.tensors.count").number()==count,"inconsistent shards");
            }
            for(auto& t:s.tensors) {
                require(t.type!=bank && !t.rotated(),"expert encoding outside an overlay");
                require(index.emplace(t.name,&t).second,"duplicate tensor");
            }
        }
        require(kind!=Family::qwen4 || index.contains("per_layer_token_embd.weight"),"missing PLE table");
        require(kind==Family::qwen4 || !overlay,"overlays are for Qwen4 files");
        require(index.contains("token_embd.weight"),"missing embedding table");
        require(at("token_embd.weight").dim[1]==main.meta.at("tokenizer.ggml.tokens").count,
                "vocabulary size mismatch");
        if(overlay) {
            overrides=std::make_unique<Shard>(overlay);
            auto& o=*overrides;
            require(o.overlay && std::ranges::equal(o.raw_meta, main.raw_meta),"mismatched overlay metadata");
            std::vector<size_t> widths;   // that need their signs
            for(auto& t:o.tensors) {
                if(t.name.starts_with("rotation.signs.")) {
                    require(t.rank==1 && t.type==24 && t.dim[0]%512==0 && t.name==sign_name(t.dim[0]),"bad rotation signs");
                    std::span<const int8_t> v(reinterpret_cast<const int8_t*>(t.data.data()),t.data.size());
                    require(std::ranges::all_of(v,[](int8_t s) {return s==1 || s==-1;}),"bad rotation signs");
                    require(signs.emplace(t.dim[0],v).second,"duplicate tensor");
                    continue;
                }
                require(index.contains(t.name),"overlay tensor missing in the model");
                auto& base=index.at(t.name);
                require((t.packed() || t.type==bank) && base->type<0x10000 && t.rank==base->rank && t.dim==base->dim,
                        "bad overlay tensor");
                bool turned=t.rotated();
                if(t.type==bank) for(size_t i=0;i<t.dim[2];i++) turned|=t.expert(i).rotated();
                require((!turned && t.type!=bank) || routed_expert(t.name),"expert encoding on another tensor");
                if(turned) widths.push_back(t.dim[0]);
                base=&t;
            }
            for(auto w:widths) require(signs.contains(w),"missing rotation signs");
        }
        if(const char* v=std::getenv("BUDDY_PIN_CORE"); v && *v=='1' && kind==Family::qwen4) {
            pin_core();
            std::fprintf(stderr,"pinned %zu core tensors, %.1f MiB\n",pinned.size(),pinned_bytes/1048576.0);
        }
    }
    const Tensor& at(View k) const { return *index.at(k); }
    static std::string sign_name(size_t width) { return "rotation.signs."+std::to_string(width)+".weight"; }
    // The experts a router chooses from: layers 0 to 39. (The draft block after them always takes plain inputs.)
    static bool routed_expert(View n) {
        for(int layer=0;layer<40;layer++) for(auto part:{"gate","up","down"})
            if(n=="blk."+std::to_string(layer)+".ffn_"+part+"_exps.weight") return true;
        return false;
    }

    // BUDDY_PIN_CORE=1: copy every tensor read in full on each token (all but the routed experts and the two
    // row-gathered embedding tables) into memory owned by the engine, and drop those file pages from the page
    // cache. Streaming experts then cannot evict the core (measured: attention swung 121-273 ms/step when the
    // 10 GB expert overlay competed with the mmapped core). Experts stay file-backed for the expert cache.
    std::vector<std::unique_ptr<uint8_t[]>> pinned;
    size_t pinned_bytes=0;
    static bool pin_candidate(View n) {
        return !n.ends_with("_exps.weight") && n!="per_layer_token_embd.weight" && n!="token_embd.weight";
    }
    void pin_core() {
        auto pin=[&](Shard& s) {
            for(auto& t:s.tensors) {
                if(!pin_candidate(t.name) || t.data.empty() || !t.file) continue;
                auto buf=std::make_unique<uint8_t[]>(t.data.size());
                std::memcpy(buf.get(),t.data.data(),t.data.size());
                const off_t off=off_t(t.data.data()-t.file->bytes.data());
#if defined(POSIX_FADV_DONTNEED)
                posix_fadvise(t.file->fd,off,off_t(t.data.size()),POSIX_FADV_DONTNEED);
#endif
                pinned_bytes+=t.data.size();
                t.data=Bytes(buf.get(),t.data.size());
                pinned.push_back(std::move(buf));
            }
        };
        pin(main);
        for(auto& s:shards) pin(*s);
    }
};
}
