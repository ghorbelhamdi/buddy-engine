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
#if defined(__linux__) && __has_include(<linux/f2fs.h>)
#include <linux/types.h>
#include <linux/f2fs.h>
#include <sys/ioctl.h>
#endif

using namespace buddy;

// Write alongside the destination. Rename into place only after all bytes
// have reached the filesystem. Never truncate an input or existing model.
class OutputFile {
    std::string tmp, dest;
    int fd;
    bool reserved=false;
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
        if(pos==0) reserve(need);
    }
    // Reserve whole free regions of the storage up front, where the file system can (F2FS: a pinned file). On a nearly
    // full phone a file written as it comes lands in small gaps, and random reads of its experts took up to twice as
    // long. Without this the file is only slower to read, so a refusal is not an error.
    void reserve(size_t need) {
#ifdef F2FS_IOC_SET_PIN_FILE
        __u32 on=1;
        if(ioctl(fd,F2FS_IOC_SET_PIN_FILE,&on)!=0) return;
        if(fallocate(fd,0,0,off_t(need))==0) {reserved=true; return;}
        on=0;
        (void)ioctl(fd,F2FS_IOC_SET_PIN_FILE,&on);
        (void)ftruncate(fd,off_t(pos));
#else
        (void)need;
#endif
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
    // Everything written so far reaches the storage and leaves the page cache (the files are larger than the memory).
    void settle() {
        require(fdatasync(fd)==0,"cannot flush output");
        posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED);
    }
    const char* path() const {return tmp.c_str();}
    void finish() {
        require(!reserved || ftruncate(fd,off_t(pos))==0,"cannot set the output's size");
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

// Smaller experts for an existing 2-bit overlay (FORMAT.md, "Smaller routed experts"):
//   shrink   the overlay's own weights: codes copied, scales rounded to a byte (plane2)
//   mix      gate and up of the experts that INPUT holds as ternary; everything else as shrink does
//   ternary  all routed experts from INPUT
class Smaller {
    struct Job {
        View name;
        uint32_t rank,type;
        std::array<size_t,4> dim;
        std::vector<Tensor> parts;     // the source matrices, one an expert
        std::vector<uint32_t> types;   // and what each becomes
        std::vector<uint8_t> raw;      // or the content itself
        size_t offset=0,bytes=0;
    };
    const Shard& ours;
    const Shard* theirs;
    std::map<View,const Tensor*> in;
    std::vector<Job> jobs;
    std::vector<std::string> names;    // of the sign tensors

    static uint32_t smaller(uint32_t type) {return type==block2?plane2:type;}
    static Job plain(const Tensor& t) {return {t.name,t.rank,t.type,t.dim,{},{},{}};}
    static Job shrunk(const Tensor& t) {
        auto j=plain(t);
        j.type=smaller(t.type);
        for(size_t id=0;id<t.dim[2];id++) {
            j.parts.push_back(t.expert(id));
            j.types.push_back(j.type);
        }
        return j;
    }
    const Value& meta(View suffix) const {
        const Value* found=nullptr;
        for(auto& [key,value]:theirs->meta) if(key.ends_with(suffix)) {
            require(!found,"ambiguous rotation metadata");
            found=&value;
        }
        require(found,"missing rotation metadata");
        return *found;
    }
    const Tensor& source(const std::string& name) const {
        auto it=in.find(name);
        require(it!=in.end(),"expert tensor missing in the input");
        return *it->second;
    }
    // A stack of matrices as the input stores them, under our type numbers, after its rotation is checked.
    struct Stack {
        Tensor t;
        Tensor at(size_t i) const {
            require(i<t.dim[2],"expert map outside its stack");
            Tensor e=t;
            e.dim[2]=1;
            e.type=(t.type==67?trit:five)|rotated_inputs;
            e.layout();
            e.data=t.data.subspan(i*e.bytes,e.bytes);
            return e;
        }
    };
    Stack stack(const std::string& name,uint32_t type,const Tensor& like) const {
        auto& t=source(name);
        require(t.type==type && t.rank==3 && t.dim[0]==like.dim[0] && t.dim[1]==like.dim[1],
                "expert stack of another type or shape");
        auto& listed=meta(".hadamard.weight_names");
        auto& sizes=meta(".hadamard.block_sizes");
        require(sizes.count==listed.strings.size(),"rotation list");
        size_t at=0;
        while(at<listed.strings.size() && listed.strings[at]!=name) at++;
        require(at<listed.strings.size(),"expert stack without rotated inputs");
        const auto size=sizes.number(at);
        require((size?size:meta(".hadamard.block_size").number())==packed::turn,"rotation block size");
        return {t};
    }
    // Place of each expert in a stack, -1 where it is in the other one.
    std::vector<int> places(const std::string& name,size_t experts,size_t held) const {
        auto& t=source(name);
        require(t.type==0 && t.data.size()==experts*4,"expert map shape");
        std::vector<int> map(experts);
        std::vector<bool> taken(held);
        size_t n=0;
        for(size_t i=0;i<experts;i++) {
            const float v=load<float>(t.data.data()+4*i);
            require(v>=-1 && v<float(held) && v==std::floor(v),"bad place in an expert map");
            map[i]=int(v);
            if(map[i]<0) continue;
            require(!taken[size_t(map[i])],"two experts in one place");
            taken[size_t(map[i])]=true;
            n++;
        }
        require(n==held,"expert stack not full");
        return map;
    }
    Job from_input(const Tensor& t,bool all) const {
        const std::string name(t.name),tag=name.substr(0,name.rfind('.')),layer=name.substr(0,name.find(".ffn_"));
        auto j=plain(t);
        if(name.find("ffn_down_exps")!=std::string::npos) {
            if(!all) return shrunk(t);
            auto s=stack(name,64,t);
            require(s.t.dim[2]==t.dim[2],"expert count");
            j.type=five|rotated_inputs;
            for(size_t id=0;id<t.dim[2];id++) j.parts.push_back(s.at(id));
        } else {
            auto lo=stack(name,67,t),hi=stack(tag+"_hi.weight",64,t);
            const auto where=places(layer+".ffn_gu_map_lo.weight",t.dim[2],lo.t.dim[2]);
            const auto other=places(layer+".ffn_gu_map_hi.weight",t.dim[2],hi.t.dim[2]);
            j.type=bank;
            for(size_t id=0;id<t.dim[2];id++) {
                require((where[id]<0)!=(other[id]<0),"an expert needs exactly one place");
                j.parts.push_back(where[id]>=0 ? lo.at(size_t(where[id])) : all ? hi.at(size_t(other[id])) : t.expert(id));
            }
        }
        for(auto& p:j.parts) j.types.push_back(smaller(p.type));
        return j;
    }
    void add_signs(const std::set<size_t>& widths) {
        require(meta(".hadamard.transform").text()=="normalized-sylvester-walsh-hadamard"
                && meta(".hadamard.axis").text()=="input-last-dimension"
                && meta(".hadamard.sign_mode").text()=="explicit","unknown input rotation");
        auto &sizes=meta(".hadamard.sign_widths"),&values=meta(".hadamard.sign_values");
        size_t at=0;
        std::map<size_t,std::vector<uint8_t>> found;
        for(size_t i=0;i<sizes.count;i++) {
            const size_t n=sizes.number(i);
            require(n<=values.count-at,"rotation signs too short");
            if(widths.contains(n)) {
                auto& v=found[n];
                require(v.empty(),"two sign vectors of one width");
                for(size_t k=0;k<n;k++) {
                    const auto s=int32_t(values.number(at+k));
                    require(s==1 || s==-1,"bad rotation sign");
                    v.push_back(uint8_t(int8_t(s)));
                }
            }
            at+=n;
        }
        require(at==values.count && found.size()==widths.size(),"rotation signs of the experts");
        names.reserve(found.size());
        for(auto& [n,v]:found) {
            names.push_back(Model::sign_name(n));
            jobs.push_back({names.back(),1,24,{n,1,1,1},{},{},std::move(v)});
        }
    }
    static void forget(const Tensor& t) {
        const uintptr_t page=4096,a=(uintptr_t(t.data.data())+page-1)&~(page-1),b=uintptr_t(t.data.data()+t.data.size())&~(page-1);
        if(a>=b || !t.file) return;
        madvise(reinterpret_cast<void*>(a),b-a,MADV_DONTNEED);
        posix_fadvise(t.file->fd,off_t(a-uintptr_t(t.file->bytes.data())),off_t(b-a),POSIX_FADV_DONTNEED);
    }
    static void write(OutputFile& output,const Tensor& t,uint32_t type) {
        if(type==t.type) return output.bytes(t.data.data(),t.data.size());
        require(t.type==block2 && type==plane2,"unknown conversion");
        const size_t blocks=t.dim[0]/64;
        std::vector<uint8_t> out(t.rows*blocks*17);
        workers().parallel(t.rows,[&](size_t begin,size_t end) {
            for(size_t r=begin;r<end;r++) {
                const uint8_t* src=t.row(r).data();
                uint8_t* row=out.data()+r*blocks*17;
                for(size_t b=0;b<blocks;b++) {
                    row[b]=packed::small_code(load<float>(src+20*b));
                    std::memcpy(row+blocks+16*b,src+20*b+4,16);
                }
            }
        });
        output.bytes(out.data(),out.size());
    }
    // What was written, read again from the storage through the engine's own reader, against its source.
    void check(const char* path) const {
        Shard made(path);
        require(made.overlay && made.tensors.size()==jobs.size(),"written directory");
        size_t copied=0,rounded=0,scales=0;
        double worst=0,squares=0;
        for(size_t i=0;i<jobs.size();i++) {
            auto& j=jobs[i];
            auto& t=made.tensors[i];
            require(t.name==j.name && t.type==j.type && t.rank==j.rank && t.dim==j.dim && t.bytes==j.bytes,"written tensor");
            if(!j.raw.empty()) require(std::ranges::equal(t.data,j.raw),"written signs");
            for(size_t id=0;id<j.parts.size();id++) {
                const auto got=t.expert(id);
                const auto& src=j.parts[id];
                require(got.type==j.types[id] && got.rows==src.rows,"written expert");
                if(got.type==src.type) {
                    require(std::ranges::equal(got.data,src.data),"copied expert differs");
                    if(got.encoding()==five) for(size_t p=38;p<got.data.size();p+=40) {
                        const float d=half(load<uint16_t>(got.data.data()+p));
                        require(std::isfinite(d) && d>=0,"bad five-level scale");
                    }
                    copied++;
                    continue;
                }
                const size_t blocks=got.dim[0]/64;
                for(size_t r=0;r<got.rows;r++) {
                    const uint8_t *a=got.row(r).data(),*b=src.row(r).data();
                    for(size_t k=0;k<blocks;k++) {
                        require(std::memcmp(a+blocks+16*k,b+20*k+4,16)==0,"copied codes differ");
                        const float is=packed::small_scale(a[k]),was=load<float>(b+20*k);
                        const double off=was==0 ? is : std::abs(double(is)/was-1);
                        require(off<=0.016,"rounded scale too far off");
                        worst=std::max(worst,off);
                        squares+=off*off;
                        scales++;
                    }
                }
                rounded++;
            }
            forget(t);
            for(auto& p:j.parts) forget(p);
        }
        std::cerr<<"read back: "<<copied<<" matrices identical, "<<rounded<<" with the same codes and rounded scales";
        if(scales) std::cerr<<" (at most "<<100*worst<<"% off, rms "<<100*std::sqrt(squares/double(scales))<<"%)";
        std::cerr<<'\n';
    }
public:
    Smaller(const Shard& overlay,const Shard* input,View mode,std::set<View> requested) : ours(overlay),theirs(input) {
        require(ours.overlay,"expected an overlay of 2-bit experts");
        const bool all=requested.empty();
        if(theirs) {
            require(!theirs->native && theirs->meta.at("general.architecture").text()=="qwen4exp","wrong architecture");
            for(auto& t:theirs->tensors) require(in.emplace(t.name,&t).second,"duplicate tensor");
        }
        std::set<size_t> widths;
        std::set<View> taken;
        for(auto& t:ours.tensors) {
            if(!all && !requested.erase(t.name)) continue;
            require(t.packed() && !t.rotated(),"expected an overlay of 2-bit experts");
            taken.insert(t.name);
            const bool replace=theirs && Model::routed_expert(t.name);
            jobs.push_back(replace ? from_input(t,mode=="ternary") : shrunk(t));
            // both sign vectors, also where only gate and up are rotated
            if(replace) widths.insert(t.dim[0]);
        }
        require(requested.empty() && !jobs.empty(),"missing requested tensors");
        // one input basis for the two matrices that read the same vector
        if(theirs) for(auto name:taken) if(Model::routed_expert(name)) {
            std::string pair(name);
            const auto g=pair.find("ffn_gate"),u=pair.find("ffn_up");
            if(g!=std::string::npos) pair.replace(g,8,"ffn_up");
            else if(u!=std::string::npos) pair.replace(u,6,"ffn_gate");
            require(taken.contains(View(pair)),"gate and up of a layer go together");
        }
        if(!widths.empty()) add_signs(widths);
    }
    void run(const char* path) {
        std::map<uint32_t,size_t> count;
        size_t extent=0,header=32+ours.raw_meta.size();
        for(auto& j:jobs) {
            j.offset=extent;
            j.bytes=j.type==bank?bme_align:j.raw.size();
            for(size_t i=0;i<j.parts.size();i++) {
                Tensor p=j.parts[i];
                p.type=j.types[i];
                p.layout();
                count[p.type]++;
                if(j.type==bank) j.bytes+=(-j.bytes)%bme_align;
                j.bytes+=p.bytes;
            }
            extent+=j.bytes+(-j.bytes)%bme_align;
            header+=64+j.name.size();
        }
        header+=(-header)%bme_align;
        std::cerr<<jobs.size()<<" tensors, "<<header+extent<<" bytes;";
        for(auto [type,n]:count) std::cerr<<' '<<n<<" matrices of 0x"<<std::hex<<type<<std::dec;
        std::cerr<<'\n';
        OutputFile output(path);
        output.space(header+extent);
        output.put(bme_magic);
        output.put(uint32_t(1));
        output.put(uint64_t(jobs.size()));
        output.put(uint64_t(ours.meta.size()));
        output.put(uint64_t(ours.raw_meta.size()));
        output.bytes(ours.raw_meta.data(),ours.raw_meta.size());
        for(auto& j:jobs) {
            output.put(j.type); output.put(j.rank); output.put(uint64_t(j.offset)); output.put(uint64_t(j.bytes));
            for(auto d:j.dim) output.put(uint64_t(d));
            output.put(uint64_t(j.name.size())); output.bytes(j.name.data(),j.name.size());
        }
        output.pad();
        for(auto& j:jobs) {
            require(output.pos==header+j.offset,"bad archive offset");
            output.bytes(j.raw.data(),j.raw.size());
            if(j.type==bank) {
                size_t at=bme_align;
                for(size_t i=0;i<j.parts.size();i++) {
                    Tensor p=j.parts[i];
                    p.type=j.types[i];
                    p.layout();
                    at+=(-at)%bme_align;
                    output.put(BankRecord{at,p.type,uint32_t(p.bytes)});
                    at+=p.bytes;
                }
                output.pad();
            }
            for(size_t i=0;i<j.parts.size();i++) {
                if(j.type==bank) output.pad();
                write(output,j.parts[i],j.types[i]);
            }
            output.pad();
            output.settle();
            for(auto& p:j.parts) forget(p);
        }
        require(output.pos==header+extent,"wrong archive extent");
        check(output.path());
        output.finish();
    }
};

int main(int argc,char** argv) try {
    if(argc>1 && View(argv[1])=="--with") {
        const View mode=argc>5?argv[5]:"";
        require((mode=="mix" || mode=="ternary"),"usage: buddy-convert --with OVERLAY GGUF OUTPUT mix|ternary [TENSOR ...]");
        Shard overlay(argv[2]),input(argv[3],true);
        Smaller(overlay,&input,mode,{argv+6,argv+argc}).run(argv[4]);
        return 0;
    }
    if(argc>3 && View(argv[3])=="shrink") {
        Shard overlay(argv[1]);
        Smaller(overlay,nullptr,"shrink",{argv+4,argv+argc}).run(argv[2]);
        return 0;
    }
    std::unique_ptr<BaseHeader> base;
    if(argc>2 && View(argv[1])=="--base") {
        base=std::make_unique<BaseHeader>(argv[2]);
        argc-=2; argv+=2;
    }
    require(argc>=4,"usage: buddy-convert [--base GGUF] INPUT OUTPUT pack|copy|overlay|plan|shrink [TENSOR ...]");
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
        size_t bytes=dst.bytes;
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
        output.put(t.bytes);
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
