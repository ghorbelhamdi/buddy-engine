// SPDX-License-Identifier: Apache-2.0
#include "weights.hpp"
#include "workers.hpp"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <iostream>
#include <set>
#include <sys/statvfs.h>
#include <sys/syscall.h>

using namespace buddy;

// Write alongside the destination. Rename into place only after all bytes
// have reached the filesystem. Never truncate an input or existing model.
class OutputFile {
    std::string tmp, dest;
    int fd;
public:
    size_t pos=0;
    explicit OutputFile(const char* path):tmp(std::string(path)+".XXXXXX"),dest(path) {
        struct stat st{};
        require(lstat(path,&st)<0 && errno==ENOENT,"destination exists or inaccessible");
        fd=mkstemp(tmp.data());
        require(fd>=0,"cannot create temporary output");
    }
    OutputFile(const OutputFile&)=delete;
    ~OutputFile() {close(fd);if(!tmp.empty()) unlink(tmp.c_str());}
    void space(size_t need) {
        struct statvfs st{};
        require(!fstatvfs(fd,&st) && need<=mul(st.f_bavail,st.f_frsize),"insufficient free space");
    }
    void bytes(const void* ptr,size_t n) {
        auto src=static_cast<const uint8_t*>(ptr);
        while(n) {
            ssize_t r=write(fd,src,std::min(n,size_t(4<<20)));
            if(r<0 && errno==EINTR) continue;
            require(r>0,"write failed");
            n-=r; pos+=r; src+=r;
        }
    }
    template<class T> void put(T v) { bytes(&v,sizeof(v)); }
    void pad() {
        static constexpr uint8_t zeros[bme_align]={};
        bytes(zeros,(-pos)%bme_align);
    }
    void finish() {
        require(fsync(fd)==0,"cannot flush output");
        // RENAME_NOREPLACE. Hard links may be emulated using symlinks in PRoot.
        require(syscall(SYS_renameat2,AT_FDCWD,tmp.c_str(),AT_FDCWD,dest.c_str(),1u)==0,
                "cannot publish completed output");
        tmp.clear();
    }
};

template<int bits> void encode(OutputFile& output,const Tensor& t) {
    using B=packed::Block<bits>;
    size_t blocks=t.dim[0]/64;
    size_t chunk=std::max(size_t(1),(2u<<20)/sizeof(B)/blocks);
    std::vector<B> slab(chunk*blocks);
    for(size_t begin=0;begin<t.rows;begin+=chunk) {
        size_t rows=std::min(chunk,t.rows-begin);
        workers().parallel(rows,[&](size_t a,size_t b) {
            std::vector<float> decoded(t.dim[0]);
            for(size_t r=a;r<b;++r) {
                decode(t,begin+r,decoded);
                for(size_t i=0;i<blocks;++i)
                    slab[r*blocks+i]=packed::pack<bits>(std::span<const float,64>(decoded.data()+64*i,64));
            }
        });
        output.bytes(slab.data(),rows*blocks*sizeof(B));
    }
}

uint32_t format(const Tensor& t) {
    if(t.rank<2 || t.dim[0]%64 || t.name.ends_with("ffn_gate_inp.weight")) return t.type;
    if(t.name.ends_with("_exps.weight")) return block2;
    if(t.name.ends_with("_norm.weight") || t.name.find("norm_")!=View::npos) return t.type;
    return block4;
}

// A forward-only source lets a PC transcode a GGUF shard larger than the
// available disk space. Keep the header and at most one conversion tile.
struct PipeSource {
    std::vector<uint8_t> header,buffer;
    size_t position=0;
    Directory dir;
    explicit PipeSource() : header(32u<<20) {
        auto n=std::fread(header.data(),1,header.size(),stdin);
        require(!std::ferror(stdin),"cannot read stream header");
        header.resize(n);
        dir.parse(header,true);
    }
    void read(size_t n) {
        buffer.resize(n);
        size_t in_header=position<header.size()?std::min(n,header.size()-position):0;
        if(in_header) std::memcpy(buffer.data(),header.data()+position,in_header);
        if(n>in_header) require(std::fread(buffer.data()+in_header,1,n-in_header,stdin)==n-in_header,
                                "truncated stream payload");
        position+=n;
    }
    void tensor(OutputFile& output,const Tensor& source,uint32_t type) {
        size_t target=dir.payload+source.offset;
        require(target>=position && source.stride<=16u<<20,"invalid streamed extent");
        while(position<target) read(std::min(size_t(1u<<20),target-position));
        Tensor tile=source;
        size_t capacity=std::max(size_t(1),(4u<<20)/source.stride);
        for(size_t begin=0;begin<source.rows;begin+=capacity) {
            tile.rows=std::min(capacity,source.rows-begin);
            read(tile.rows*tile.stride);
            tile.data=buffer;
            if(type==tile.type) output.bytes(buffer.data(),buffer.size());
            else if(type==block2) encode<2>(output,tile);
            else encode<4>(output,tile);
        }
    }
    void drain() {
        buffer.resize(1u<<20);
        while(std::fread(buffer.data(),1,buffer.size(),stdin)) {}
        require(!std::ferror(stdin),"error reading input trailer");
    }
};

// An overlay is checked against its base shard's metadata. --base FILE takes that metadata (and the tensor
// shapes to check) from the head of another quantization of the same revision, e.g. experts converted from
// Q8_0 laid over the original IQ1_S shard. Only the first 32 MiB of FILE are read: the GGUF header suffices.
struct BaseHeader {
    std::vector<uint8_t> bytes;
    Directory dir;
    explicit BaseHeader(const char* path) : bytes(32u<<20) {
        FILE* f=std::fopen(path,"rb");
        require(f!=nullptr,"cannot open --base file");
        bytes.resize(std::fread(bytes.data(),1,bytes.size(),f));
        std::fclose(f);
        dir.parse(bytes,true);
        require(!dir.native,"--base must be an original GGUF shard");
    }
};

int main(int argc,char** argv) try {
    std::unique_ptr<BaseHeader> base;
    if(argc>2 && View(argv[1])=="--base") {
        base=std::make_unique<BaseHeader>(argv[2]);
        argc-=2; argv+=2;
    }
    require(argc>=4,"usage: buddy-convert [--base GGUF] INPUT OUTPUT pack|copy|overlay|plan [TENSOR ...]");
    std::unique_ptr<PipeSource> stream;
    std::unique_ptr<Shard> file;
    if(View(argv[1])=="-") stream=std::make_unique<PipeSource>();
    else file=std::make_unique<Shard>(argv[1]);
    const Directory& in=stream ? stream->dir : static_cast<const Directory&>(*file);
    require(!in.overlay,"expected a source shard");
    View mode=argv[3];
    bool overlay=mode=="overlay";
    require(overlay || mode=="copy" || mode=="pack" || mode=="plan","invalid mode");
    require(!base || overlay,"--base applies to overlays only");
    require(overlay ? argc>4 : argc==4,"only overlays take a nonempty tensor list");
    std::set<View> requested(argv+4,argv+argc), names;
    std::vector<std::pair<const Tensor*,Tensor>> entries;
    // the metadata written is the base's when --base is given: size the header from it
    const Directory& meta_from=base ? base->dir : in;
    size_t extent=0,header=32+meta_from.raw_meta.size();
    for(auto& t:in.tensors) {
        require(names.insert(t.name).second,"duplicate tensor");
        if(overlay && !requested.erase(t.name)) continue;
        auto& dst=entries.emplace_back(&t,t).second;
        if(mode!="copy") dst.type=format(t);
        if(overlay) require(dst.packed(),"tensor excluded from packing");
        if(base) {
            auto it=std::find_if(base->dir.tensors.begin(),base->dir.tensors.end(),[&](const Tensor& b){return b.name==t.name;});
            require(it!=base->dir.tensors.end() && it->rank==t.rank && it->dim==t.dim,"tensor missing or shaped differently in --base");
        }
        dst.layout();
        dst.offset=extent;
        size_t bytes=mul(dst.stride,dst.rows);
        require(extent<=INT64_MAX-bme_align && bytes<=INT64_MAX-bme_align-extent,"file too large");
        extent+=bytes;
        extent+=(-extent)%bme_align;
        header+=64+dst.name.size();
    }
    require(requested.empty() && !entries.empty(),"missing requested tensors");
    header+=(-header)%bme_align;
    std::cerr<<entries.size()<<" tensors, "<<header+extent<<" bytes\n";
    if(mode=="plan") return 0;
    OutputFile output(argv[2]);
    output.space(header+extent);
    output.put(bme_magic);
    output.put(uint32_t(overlay));
    output.put(uint64_t(entries.size()));
    output.put(uint64_t(meta_from.meta.size()));
    output.put(uint64_t(meta_from.raw_meta.size()));
    output.bytes(meta_from.raw_meta.data(),meta_from.raw_meta.size());
    for(auto& [src,t]:entries) {
        output.put(t.type); output.put(t.rank); output.put(t.offset);
        output.put(t.stride*t.rows);
        for(auto d:t.dim) output.put(d);
        output.put(t.name.size()); output.bytes(t.name.data(),t.name.size());
    }
    output.pad();
    for(auto& [src,t]:entries) {
        require(output.pos==header+t.offset,"bad archive offset");
        if(stream) stream->tensor(output,*src,t.type);
        else if(t.type==src->type) output.bytes(src->data.data(),src->data.size());
        else if(t.type==block2) encode<2>(output,*src);
        else encode<4>(output,*src);
        output.pad();
    }
    require(output.pos==header+extent,"wrong archive extent");
    if(stream) stream->drain();
    output.finish();
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"buddy-convert: "<<e.what()<<'\n';
    return 1;
}
