// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "prefix.hpp"
#include <dirent.h>
#include <sys/file.h>
#include <sys/statvfs.h>
#include <cstring>

namespace buddy::prefix {
// A few committed system checkpoints per private directory (slots: buddy-system.bps, buddy-system-1.bps, ...), each
// with its prompt's tokens next to it (.tokens, independent of the build, for a warm-up after an update). Agents' system
// prompts differ between chats after a shared start (a chat's own folder, tools loaded by a chat), so one slot would
// keep being replaced by the latest chat's; the longest one that is a prefix of a prompt is restored. Keep an
// exclusive lock so a second server cannot discard a writer's temporary file.
class SystemCache {
public:
    static constexpr int slots=3;
private:
    int directory=-1;
    std::string root;
    static std::string name(int slot) {return slot?"buddy-system-"+std::to_string(slot)+".bps":"buddy-system.bps";}
    bool owned(int dir,const char* entry) const {
        struct stat st{};
        return fstatat(dir,entry,&st,AT_SYMLINK_NOFOLLOW)==0 && S_ISREG(st.st_mode)
               && st.st_uid==geteuid() && !(st.st_mode&0077) && st.st_nlink==1;
    }
    void remove_interrupted() const {
        auto copy=dup(directory);
        if(copy<0) return;
        auto entries=fdopendir(copy);
        if(!entries) {close(copy);return;}
        while(auto e=readdir(entries)) {
            View entry=e->d_name;
            for(int i=0;i<slots;i++) {
                auto start=name(i)+".tmp-";
                if(entry.starts_with(start) && entry.size()==start.size()+6 && owned(directory,e->d_name))
                    unlinkat(directory,e->d_name,0);
            }
        }
        closedir(entries);
    }
    std::string tokens_file(int slot) const {auto n=name(slot); return root+"/"+n.substr(0,n.size()-4)+".tokens";}
    void save_tokens(int slot,std::span<const uint32_t> system) const {
        std::string tmp=tokens_file(slot)+".tmp";
        int fd=open(tmp.c_str(),O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC|O_NOFOLLOW,0600);
        if(fd<0) {std::remove(tokens_file(slot).c_str());return;}
        FILE* f=fdopen(fd,"wb");
        if(!f) {close(fd);std::remove(tmp.c_str());std::remove(tokens_file(slot).c_str());return;}
        uint64_t n=system.size();
        bool ok=std::fwrite("BTOK1\0\0\0",1,8,f)==8 && std::fwrite(&n,8,1,f)==1 && std::fwrite(system.data(),4,n,f)==n;
        ok=std::fclose(f)==0 && ok;
        if(ok && std::rename(tmp.c_str(),tokens_file(slot).c_str())==0) return;
        // not written: the old list would name another prompt than the state now in this slot
        std::remove(tmp.c_str());
        std::remove(tokens_file(slot).c_str());
    }
public:
    explicit SystemCache(const char* dir_path) {
        if(!dir_path || !*dir_path) return;
        root=dir_path;
        if(mkdir(dir_path,0700)<0 && errno!=EEXIST) return;
        int dir=open(dir_path,O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);
        if(dir<0) return;
        struct stat st{};
        if(fstat(dir,&st) || st.st_uid!=geteuid() || (st.st_mode&0077) ||
           flock(dir,LOCK_EX|LOCK_NB)) {
            close(dir);
            return;
        }
        directory=dir;
        remove_interrupted();
    }
    SystemCache(const SystemCache&)=delete;
    ~SystemCache() {if(directory>=0) close(directory);}
    bool enabled() const {return directory>=0;}
    std::string path(int slot) const {return root+"/"+name(slot);}
    bool exists(int slot) const {return enabled() && owned(directory,name(slot).c_str());}
    // the saved prompt's tokens of a slot (empty: none)
    std::vector<uint32_t> saved_tokens(int slot) const {
        std::vector<uint32_t> t;
        if(!enabled()) return t;
        int fd=open(tokens_file(slot).c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
        if(fd<0) return t;
        FILE* f=fdopen(fd,"rb");
        if(!f) {close(fd);return t;}
        char magic[8]; uint64_t n=0;
        if(std::fread(magic,1,8,f)==8 && !std::memcmp(magic,"BTOK1",5) && std::fread(&n,8,1,f)==1 && n && n<Reference::context) {
            t.resize(n);
            if(std::fread(t.data(),4,n,f)!=n) t.clear();
        }
        std::fclose(f);
        return t;
    }
    // a slot was used: the least recently used one is replaced first
    void used(int slot) const {
        if(exists(slot)) utimensat(directory,name(slot).c_str(),nullptr,AT_SYMLINK_NOFOLLOW);
    }
    // where a state for these tokens goes: the slot holding the same tokens, an empty one, else the least recently used
    int slot_for(std::span<const uint32_t> system) const {
        int empty=-1,oldest=0;
        timespec when{};
        for(int i=0;i<slots;i++) {
            struct stat st{};
            if(fstatat(directory,name(i).c_str(),&st,AT_SYMLINK_NOFOLLOW)!=0) {if(empty<0) empty=i; continue;}
            if(std::ranges::equal(saved_tokens(i),system)) return i;
            if(i==0 || st.st_mtim.tv_sec<when.tv_sec || (st.st_mtim.tv_sec==when.tv_sec && st.st_mtim.tv_nsec<when.tv_nsec)) {
                when=st.st_mtim; oldest=i;
            }
        }
        return empty>=0?empty:oldest;
    }
    // true when the state was saved
    bool store(const Reference& ref,const Speculator* spec,std::span<const uint32_t> system) const {
        if(!std::ranges::equal(ref.history,system)) return false;
        return store(system,48000,[&](const char* to) {save(to,ref,spec,Publication::managed_system);});
    }
    // write(path): the state of these tokens, so many bytes each
    template<class Write> bool store(std::span<const uint32_t> system,uint64_t bytes_a_token,Write&& write) const {
        if(!enabled() || system.empty()) return false;
        int slot=slot_for(system);
        struct stat st{};
        if(fstatat(directory,name(slot).c_str(),&st,AT_SYMLINK_NOFOLLOW)==0) {
            if(!owned(directory,name(slot).c_str())) return false;
        } else if(errno!=ENOENT) return false;
        // A 16K state may approach 820 MiB. Leave additional free space
        // for the running app and preserve the previous file on failure.
        struct statvfs space{};
        if(fstatvfs(directory,&space)!=0 || !space.f_frsize ||
           space.f_bavail < ((256ull<<20)+system.size()*bytes_a_token)/space.f_frsize) {
            std::fprintf(stderr,"system_cache not saved: too little free storage\n");
            return false;
        }
        try {
            write(path(slot).c_str());
            save_tokens(slot,system);
            std::fprintf(stderr,"system_cache saved_tokens=%zu slot=%d\n",system.size(),slot);
            return true;
        } catch(const std::runtime_error&) {
            std::fprintf(stderr,"system_cache write unavailable, continuing in memory\n");
            return false;
        }
    }
};
}
