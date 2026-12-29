// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <deque>
#include <future>
#include <sys/mman.h>
#include <unistd.h>
#include "weights.hpp"
#include "gguf_dot.hpp"
#include <cmath>
#include <exception>
#include <numeric>
#include "workers.hpp"
#include "thermal.hpp"
#include "hexagon.hpp"
#include "profile.hpp"
#include "cache.hpp"
#ifdef BUDDY_VULKAN
#include "vulkan_output.hpp"
#endif
#include <functional>
#include <iostream>
#include <memory>
#include <utility>

namespace buddy {
using Vec=std::vector<float>;
using Input=std::span<const float>;
using Output=std::span<float>;
inline float sigmoid(float x) {return 1.f/(1.f+std::exp(-x));}
inline float silu(float x) {return x*sigmoid(x);}
inline float dot(Input a,Input b) {
    require(a.size()==b.size(),"dot width");
    float s[8]={};
    size_t i=0;
    for(;i+8<=a.size();i+=8)
        for(int j=0;j<8;++j) s[j]+=a[i+j]*b[i+j];
    float sum=std::accumulate(s,s+8,0.f);
    for(;i<a.size();++i) sum+=a[i]*b[i];
    return sum;
}
// dot() of one row with four columns in one pass: the same sums, and a processor's multipliers stay busy.
inline std::array<float,4> dot4(const std::array<const float*,4>& x,Input w) {
    float s[4][8]={};
    size_t i=0;
    for(;i+8<=w.size();i+=8)
        for(int c=0;c<4;c++) for(int j=0;j<8;++j) s[c][j]+=x[size_t(c)][i+j]*w[i+j];
    std::array<float,4> sums;
    for(size_t c=0;c<4;c++) {
        sums[c]=std::accumulate(s[c],s[c]+8,0.f);
        for(size_t k=i;k<w.size();++k) sums[c]+=x[c][k]*w[k];
    }
    return sums;
}
inline void norm(Output a,Input weights) {
    require(a.size()==weights.size(),"norm width");
    float inv=1.f/std::sqrt(dot(a,a)/a.size()+1e-6f);
    for(size_t i=0;i<a.size();i++) a[i]=a[i]*inv*weights[i];
}
inline void softmax(Output v) {
    float max=*std::max_element(v.begin(),v.end()),total=0;
    for(auto& x:v) total+=(x=std::exp(x-max));
    for(auto& x:v) x/=total;
}
inline Vec row(const Tensor& t,size_t index=0) {
    Vec values(t.dim[0]);
    decode(t,index,values);
    return values;
}

using Batch=std::vector<Vec>;
// Scale the input once per 64 activations and reuse for every output channel.
// Use memcpy loads for the encoded rows: mapped bytes may not own C++ objects.
// The two forms of a row: blocks with their scales, read as they are, and the expert encodings, through expert_block.
template<int bits> struct BlockRows {
    using B=packed::Block<bits>;
    static bool fits(const Tensor& t) {return t.stride==t.dim[0]/64*sizeof(B);}
    static B at(const Tensor&,const uint8_t* row,size_t,size_t b) {return load<B>(row+b*sizeof(B));}
};
struct ExpertRows {
    static bool fits(const Tensor& t) {return t.packed();}
    static packed::Codes at(const Tensor& t,const uint8_t* row,size_t blocks,size_t b) {
        return expert_block(t.encoding(),row,blocks,b);
    }
};
template<class Rows> inline void packed_project(const Tensor& t,std::span<const Input> inputs,
                                              std::span<Output> outputs,size_t expert) {
    size_t blocks=t.dim[0]/64, rows=t.dim[1];
    require(Rows::fits(t) && expert<t.dim[2] &&
            inputs.size()==outputs.size(),"invalid packed matrix");
    std::vector<packed::Activation> activations(mul(inputs.size(),blocks));
    for(size_t c=0;c<inputs.size();c++) {
        require(inputs[c].size()==t.dim[0] && outputs[c].size()==rows,"packed column shape");
        for(size_t k=0;k<blocks;++k)
            activations[c*blocks+k]=packed::quantize(std::span<const float,64>(inputs[c].data()+64*k,64));
    }
    auto compute=[&](size_t begin,size_t end) {
        for(size_t r=begin;r<end;r++) {
            const auto* p=t.row(expert*rows+r).data();
            for(size_t c=0;c<inputs.size();++c) {
                const auto* x=activations.data()+c*blocks;
                float sum=0;
                for(size_t k=0;k<blocks;++k) {
                    const auto w=Rows::at(t,p,blocks,k);
                    sum+=packed::dot64(w,x[k])*w.scale*x[k].scale;
                }
                outputs[c][r]=sum;
            }
        }
    };
    if(!serial_rows && rows*t.dim[0]*inputs.size()>=2000000) workers().parallel(rows,compute);
    else compute(0,rows);
}
inline void packed_dispatch(const Tensor& t,std::span<const Input> inputs,
                             std::span<Output> outputs,size_t expert) {
    if(t.type==block2) packed_project<BlockRows<2>>(t,inputs,outputs,expert);
    else if(t.type==block4) packed_project<BlockRows<4>>(t,inputs,outputs,expert);
    else packed_project<ExpertRows>(t,inputs,outputs,expert);
}

// Straightforward reference implementation. The backend can replace matvec
// without changing attention, state transitions or MoE selection.
inline Vec matvec(const Tensor& t,Input x,size_t expert=0) {
    if(t.type==bank) return matvec(t.expert(expert),x);
    size_t rows=t.dim[1];
    require(t.dim[0]==x.size() && expert<t.dim[2],"projection shape");
    Vec result(rows);
    if(gguf_dot::enabled) {
        std::array<Output,1> y{result};
        if(gguf_dot::project(t,std::array<Input,1>{x},y,expert)) return result;
    }
    if(t.packed()) {
        Output y=result;
        packed_dispatch(t,{&x,1},{&y,1},expert);
        return result;
    }
    auto compute=[&](size_t begin,size_t end) {
        Vec w(x.size());
        for(size_t r=begin;r<end;r++) {
            decode(t,expert*rows+r,w);
            result[r]=dot(x,w);
        }
    };
    if(!serial_rows && rows*x.size()>=2000000) {
        workers().parallel(rows,compute);
    } else compute(0,rows);
    return result;
}

// Decode the output rows for many query columns together. This also applies
// to the subset of tokens routed to an expert, without an expanded weight copy.

inline Batch project(const Tensor& t,const Batch& x,size_t expert=0) {
    require(!x.empty() && expert<t.dim[2],"empty projection or bad expert");
    if(t.type==bank) return project(t.expert(expert),x);
    if(x.size()==1) {
        Batch only;
        only.push_back(matvec(t,x[0],expert));
        return only;
    }
    for(auto& col:x) require(col.size()==t.dim[0],"batch projection width");
    size_t rows=t.dim[1];
    Batch result(x.size(),Vec(rows));
    if(gguf_dot::enabled && gguf_dot::project(t,x,result,expert)) return result;
    if(t.packed()) {
        std::vector<Input> inputs(x.begin(),x.end());
        std::vector<Output> outputs(result.begin(),result.end());
        packed_dispatch(t,inputs,outputs,expert);
        return result;
    }
    // Sixteen decoded rows against 64 columns at a time, both within a core's cache: a prompt chunk's columns (8 MB for
    // 1024) were read again for every row.
    auto compute=[&](size_t begin,size_t end) {
        constexpr size_t rows_at_once=16,columns_at_once=64;
        const size_t width=t.dim[0];
        Vec decoded(rows_at_once*width);
        for(size_t c0=0;c0<x.size();c0+=columns_at_once) for(size_t r0=begin;r0<end;r0+=rows_at_once) {
            const size_t c1=std::min(x.size(),c0+columns_at_once),r1=std::min(end,r0+rows_at_once);
            auto w=[&](size_t r) {return Output(decoded).subspan((r-r0)*width,width);};
            for(size_t r=r0;r<r1;r++) decode(t,expert*rows+r,w(r));
            size_t c=c0;
            for(;c+4<=c1;c+=4) for(size_t r=r0;r<r1;r++) {
                const auto y=dot4({x[c].data(),x[c+1].data(),x[c+2].data(),x[c+3].data()},w(r));
                for(size_t k=0;k<4;k++) result[c+k][r]=y[k];
            }
            for(;c<c1;c++) for(size_t r=r0;r<r1;r++) result[c][r]=dot(x[c],w(r));
        }
    };
    if(!serial_rows && rows*t.dim[0]*x.size()>=2000000) {
        workers().parallel(rows,compute);
    } else compute(0,rows);
    return result;
}

// Single-sequence Qwen4 sparse attention. Each completed group contributes
// one normalized, rotated key. The incomplete group stays visible in full.
struct SparseKeys {
    static constexpr size_t group=4, dimension=128, heads=4, budget=2048;
    Vec pooled;
    std::array<float,dimension> pending{};
    static void rotate(Output v,size_t position) {
        require(v.size()>=64,"rotary dimension");
        for(int j=0;j<32;++j) {
            float theta=float(position)*std::pow(1e7f,-float(j)/32);
            float c=std::cos(theta),s=std::sin(theta),a=v[j],b=v[32+j];
            v[j]=a*c-b*s;
            v[j+32]=a*s+b*c;
        }
    }
    void append(size_t pos,Input raw,Input weights) {
        require(raw.size()==dimension && weights.size()==dimension &&
                pooled.size()==pos/group*dimension,"index key shape or position");
        for(size_t j=0;j<dimension;j++) pending[j]+=raw[j];
        if((pos+1)%group) return;
        for(auto& v:pending) v/=group;
        norm(pending,weights);
        rotate(pending,pos+1-group);
        pooled.insert(pooled.end(),pending.begin(),pending.end());
        pending.fill(0);
    }
    static bool sparse(size_t count) {return count/group>budget/group;}
    // An empty selection means the whole causal history is visible.
    std::vector<uint32_t> select(size_t count,Output q,Input weights) const {
        require(pooled.size()==count/group*dimension,"index history");
        if(!sparse(count)) return {};
        require(q.size()==heads*dimension && weights.size()==dimension,"index query shape");
        for(size_t h=0;h<heads;h++) {
            auto head=q.subspan(h*dimension,dimension);
            norm(head,weights);
            rotate(head,count-1);
        }
        std::vector<uint32_t> ids(count/group);
        std::iota(ids.begin(),ids.end(),0);
        Vec scores(ids.size());
        for(size_t b=0;b<ids.size();b++) {
            auto key=Input(pooled).subspan(b*dimension,dimension);
            for(size_t h=0;h<heads;h++)
                scores[b]+=std::max(0.f,dot(q.subspan(h*dimension,dimension),key));
            // The common 1/sqrt(dimension) factor cannot change the ranking.
        }
        auto end=ids.begin()+budget/group;
        std::nth_element(ids.begin(),end,ids.end(),[&](uint32_t a,uint32_t b){
            return scores[a]==scores[b]?a<b:scores[a]>scores[b];
        });
        std::sort(ids.begin(),end);
        std::vector<uint32_t> selected;
        selected.reserve(budget+group-1);
        for(auto i=ids.begin();i!=end;++i)
            for(size_t j=0;j<group;j++) selected.push_back(*i*group+j);
        for(size_t j=count-count%group;j<count;j++) selected.push_back(j);
        return selected;
    }
};
// A writing step reads the last token and up to verify_columns-1 drafts. BUDDY_DRAFTS: how many at most (1 to 5, 3 without it).
inline constexpr size_t verify_columns=6;
inline size_t drafts_max() {
    static const size_t n=[] {const char* v=getenv("BUDDY_DRAFTS"); return v?std::clamp<size_t>(size_t(std::atoi(v)),1,verify_columns-1):size_t(3);}();
    return n;
}
#ifdef BUDDY_VULKAN
class GpuLayers;
// Ordinary batches still fit the eight-column expert path, including a chunk tail.
inline constexpr size_t gpu_batch=8;
inline const bool draft_group=[] {
    const char* v=std::getenv("BUDDY_DRAFT_GROUP");
    return v && View(v)=="8";
}();
// Only grouped experts can return more than eight routed sums at once.
// The tiled kernels use the default K-quant reduction trees.
inline const size_t gpu_chunk_batch=[] {
    const char* v=std::getenv("BUDDY_PROMPT_TILE");
    return v && View(v)=="32" && !getenv("BUDDY_ROUTE_EXPERTS") && !getenv("BUDDY_K_LANES")
           ?size_t(32):gpu_batch;
}();
// Tokens of a prompt read in one step. With the GPU layers a step goes layer by layer (forward_chunk), and every
// routed expert a layer needs is read once per step, so longer steps read less: a step of 64 tokens touches about
// 86% of a layer's experts, one of 1024 all of them once for 16 times the tokens. A cut-off read keeps whole steps.
inline const size_t prompt_chunk=[] {
    const char* v=std::getenv("BUDDY_PROMPT_CHUNK");
    long n=v?std::strtol(v,nullptr,10):1024;
    return size_t(std::clamp(n,64L,2048L));
}();
#endif
// The CPU and NPU paths' step (the mixers take at most 64 columns at once).
inline constexpr size_t cpu_chunk=64;
struct LayerState {
    SparseKeys index;
    Vec conv, memory, keys, values;
};
struct SequenceState {
    std::array<LayerState,40> states;
    Vec ple_history;
    std::vector<uint32_t> history;
};
struct Reference : SequenceState {
    static constexpr size_t context=32768;
    const Model& model;
    std::string prefix;
    ExpertCache* cache;
    bool parallel_experts=false,profile=false;
    std::function<void()> on_step;   // called after every forward step (live progress); history.size() is current
    std::function<void(size_t)> on_partial;   // within a layer-major prompt chunk: tokens read so far, estimated by the work done
    // Live progress counts a chunk's tokens in parts of about equal time: its start (embeddings, layer 0), the 39 layers
    // after it and, with drafts, the draft head's reading of the same tokens (Speculator::prefill sets draft_parts).
    size_t draft_parts=0;
    size_t unread=0;   // tokens in history that progress doesn't count yet: the draft head still has to read them
    size_t shown() const {return history.size()-std::min(unread,history.size());}
    // A forward step that did not finish left some layers ahead of others: the state can't be continued (a cancelled
    // chunk puts its layers back first, and clears this).
    bool mid_step=false;
    PromptTimes* prompt_times=nullptr;
    void phase(PromptTimes::Phase next) {if(prompt_times) prompt_times->enter(next);}
    // Tokens of a prompt to give forward() at once.
    size_t prompt_step() const {
#ifdef BUDDY_VULKAN
        if(layers) return prompt_chunk;
#endif
        return cpu_chunk;
    }
#ifdef BUDDY_VULKAN
    static constexpr size_t gpu_positions=32768;   // the GPU path covers the whole context (sparse attention included)
    GpuLayers* layers=nullptr;   // --gpu-layers: decode steps on the GPU (src/gpu_layers.hpp)
    bool gpu_state=false;        // the GPU holds the newest recurrent and KV state
    void sync_states(bool to_gpu);
    void gpu_verified(size_t accepted);
#endif
    // The CPU copy of the sequence state is replaced (reset, prefix install): the GPU copy is stale.
    void state_replaced() {
#ifdef BUDDY_VULKAN
        gpu_state=false;
#endif
    }
    // About to read the CPU copy (snapshots, saved prefixes): bring it up to date from the GPU.
    void state_to_cpu() {
#ifdef BUDDY_VULKAN
        if(layers && gpu_state) sync_states(false);
#endif
    }
#ifdef BUDDY_VULKAN
    void draft_upload(const LayerState& st,size_t count);
    Vec draft_predict(const Vec& e,const Vec& previous,size_t pos);
    void draft_download(LayerState& st,size_t count);
    void draft_observe(const Vec& e,const Vec& previous,size_t pos);
    void draft_stage(size_t c,const Vec& e,const Vec& previous,size_t pos);
#endif
#ifdef BUDDY_VULKAN
    std::unique_ptr<VulkanOutput> gpu;
#endif
    hexagon::Mixer* npu=nullptr;
    std::unique_ptr<thermal::Scheduler> scheduler;
    std::function<void()> check_request;
    void poll_thermal() const {if(scheduler) scheduler->poll(check_request);}
    void enable_thermal() {
        bool hardware=false;
#ifdef BUDDY_VULKAN
        hardware=gpu && gpu->hardware_gpu();
#endif
        scheduler=std::make_unique<thermal::Scheduler>(hardware,profile);
        poll_thermal();
    }
    void enable_gpu_output() {
#ifdef BUDDY_VULKAN
        auto device=std::make_unique<VulkanOutput>();
        device->prepare(model.at("output.weight"));
        gpu=std::move(device);
#else
        throw std::runtime_error("GPU output requires VULKAN=1");
#endif
    }
    explicit Reference(const Model& m,ExpertCache* cache=nullptr):model(m),cache(cache) {
        auto check=[&](View name,size_t expected) {
            require(m.main.meta.at("qwen4exp."+std::string(name)).number()==expected,
                    "unsupported Qwen4 geometry");
        };
        check("block_count",41); check("embedding_length",2048);
        check("expert_count",256); check("expert_used_count",8);
        check("hyper_connection.count",4); check("ssm.state_size",128);
        check("attention.head_count",16); check("attention.head_count_kv",2);
        check("attention.key_length",256); check("full_attention_interval",4);
        check("attention.indexer.key_length",SparseKeys::dimension);
        check("attention.indexer.head_count",SparseKeys::heads);
        check("attention.indexer.top_k",SparseKeys::budget);
        const auto& ratios=m.main.meta.at("qwen4exp.attention.compress_ratios");
        for(size_t i=3;i<40;i+=4)
            require(ratios.number(i)==SparseKeys::group,"unsupported QSA grouping");
        require(m.main.meta.at("qwen4exp.context_length").number()>=context,"unsupported context");
    }
    const Tensor& weight(const std::string& base) const {
        return model.at(prefix+base+".weight");
    }
    Vec linear(const std::string& name,Input x,size_t e=0) const {
        return matvec(weight(name),x,e);
    }
    Vec grouped(Vec h,const std::string& name) const {
        Vec w=row(weight(name));
        require(w.size()==8192 && h.size()==8192,"stream width");
        for(size_t c=0;c<8192;c+=2048)
            norm(Output(h).subspan(c,2048),Input(w).subspan(c,2048));
        return h;
    }
    struct Mix {Vec x; std::array<float,4> gain{};};
    // Batch both projections across the prompt chunk or verification pair.
    // The four residual streams still use a separate normalization per token.
    std::vector<Mix> mix_batch(std::span<const Vec> streams,const std::string& tag,bool head=false) const {
        Batch normalized(streams.begin(),streams.end());
        auto w=row(weight(tag+"_norm"));
        require(w.size()==8192,"stream norm width");
        for(auto& col:normalized) {
            require(col.size()==8192,"stream width");
            for(size_t j=0;j<8192;j+=2048)
                norm(Output(col).subspan(j,2048),Input(w).subspan(j,2048));
        }
        auto& matrix=weight(tag+(head?"_down":"_down_inject"));
        Batch down;
        if(!npu || head || (scheduler && !scheduler->allow_hvx()) || !npu->run(matrix,normalized,down))
            down=project(matrix,normalized);
        std::vector<Mix> result(streams.size());
        for(size_t c=0;c<streams.size();c++) {
            require(down[c].size()==(head?256:260),"hyper projection");
            if(!head) for(int j=0;j<4;++j)
                result[c].gain[j]=2*sigmoid(down[c][256+j]*0.25f);
            down[c].resize(256);
            for(auto& x:down[c]) x=silu(x*0.25f);
        }
        auto gates=project(weight(tag+"_up"),down);
        for(size_t c=0;c<streams.size();c++) {
            require(gates[c].size()==8192,"hyper gates");
            result[c].x.resize(2048);
            for(int i=0;i<8192;++i)
                result[c].x[i%2048]+=0.25f*normalized[c][i]*sigmoid(gates[c][i]);
        }
        return result;
    }
    Mix mix(const Vec& streams,const std::string& tag,bool head=false) const {
        auto result=mix_batch({&streams,1},tag,head);
        return std::move(result[0]);
    }
    static void combine(Vec& streams,const Mix& m,Input y) {
        require(y.size()==2048,"residual width");
        for(int i=0;i<8192;++i) streams[i]+=m.gain[i/2048]*y[i%2048];
    }
    struct Route { size_t col; int rank; float coefficient; };
#ifdef BUDDY_VULKAN
    // Routed experts of one layer on the GPU (overlay experts): resident experts start at once, overlap() runs
    // on the CPU meanwhile (the shared expert), misses follow once read. Adds the routed sums to out.
    template<class Overlap>
    void routed_gpu(const Batch& x,int layer,const std::array<std::vector<Route>,256>& routes,const std::vector<int>& active,
                    Batch& out,Overlap&& overlap) const {
            auto* gpu=cache->gpu();
            auto acq=cache->acquire_start(layer,active);
            std::array<int,256> where{};
            std::array<bool,256> ready{};
            for(size_t i=0;i<active.size();i++) {where[active[i]]=acq.slots[i]; ready[active[i]]=acq.resident[i];}
            std::vector<GpuExperts::Route> list;
            std::vector<uint8_t> resident;
            std::vector<int> pending_ids;
            for(size_t c=0;c<x.size();++c) {
                std::array<std::pair<int,float>,8> order{};
                for(int id:active) for(auto r:routes[id]) if(r.col==c) order[r.rank]={id,r.coefficient};
                for(auto [id,coeff]:order) {
                    list.push_back({0,0,0,0,uint32_t(c),coeff,cache->ref(layer,0,id).type,cache->ref(layer,2,id).type});
                    resident.push_back(ready[id]);
                    pending_ids.push_back(id);
                }
            }
            // a slot's views exist once its read has finished: fill the routes of resident experts now
            auto locate=[&](size_t s) {
                const auto& v=cache->views(where[pending_ids[s]]);
                auto g=gpu->locate(v.gate.data.data()), u=gpu->locate(v.up.data.data()), d=gpu->locate(v.down.data.data());
                require(g.first==u.first && u.first==d.first,"expert split across chunks");
                list[s].chunk=g.first; list[s].gate=g.second; list[s].up=u.second; list[s].down=d.second;
            };
            for(size_t s=0;s<list.size();s++) if(resident[s]) locate(s);
            // misses keep a placeholder location (chunk 0, offset 0) in the first submission, which skips them; their
            // real locations go to the second submission once read
            gpu->start(x,list,resident);
            overlap();                      // CPU work while the GPU runs the resident experts and readers load misses
            cache->acquire_finish(acq);
            for(size_t s=0;s<list.size();s++) if(!resident[s]) locate(s);
            gpu->finish(list);
            for(size_t c=0;c<x.size();++c) {
                auto y=gpu->result(c);
                require(y.size()==out[c].size(),"gpu expert width");
                for(size_t j=0;j<y.size();++j) out[c][j]+=y[j];
            }
            cache->release_all(acq.slots);
    }
    // (the cache takes the GPU path only when every routed expert has an encoding it reads)
    bool gpu_experts_usable() const { return cache && cache->gpu(); }
#endif
    Batch feedforward(const Batch& x,int layer,Profile& stats) const {
        // An expert with rotated weights takes rotated inputs; its outputs are plain either way.
        auto routed=[&](const Tensor& weights,const Batch& in) {
            if(!weights.rotated()) return project(weights,in);
            Batch turned=in;
            for(auto& v:turned) packed::rotate(v,model.signs.at(v.size()));
            return project(weights,turned);
        };
        auto ffn=[&](ExpertBank bank,int id,const Batch& in) {
            Batch gate=routed(bank.gate->expert(id),in);
            Batch up=routed(bank.up->expert(id),in);
            for(size_t c=0;c<in.size();++c) {
                require(gate[c].size()==up[c].size(),"expert dimensions");
                for(size_t i=0;i<up[c].size();i++) up[c][i]*=silu(gate[c][i]);
            }
            return routed(bank.down->expert(id),up);
        };
        auto scores=project(weight("ffn_gate_inp"),x);
        Batch out;
        auto shared=[&] {
            out=ffn({&weight("ffn_gate_shexp"),&weight("ffn_up_shexp"),&weight("ffn_down_shexp")},0,x);
            Vec gate=row(weight("ffn_gate_inp_shexp"));
            for(size_t c=0;c<x.size();++c) {
                float share=sigmoid(dot(gate,x[c]));
                for(auto& v:out[c]) v*=share;
            }
            stats.mark(stats.shared);
        };
        std::array<std::vector<Route>,256> routes;
        std::vector<int> active;
        for(size_t c=0;c<x.size();++c) {
            auto& sc=scores[c];
            require(sc.size()==256,"expected 256 experts");
            std::array<int,256> ids;
            std::iota(ids.begin(),ids.end(),0);
            std::partial_sort(ids.begin(),ids.begin()+8,ids.end(),[&](int a,int b){
                return sc[a]==sc[b] ? a<b : sc[a]>sc[b];
            });
            Vec selected(8);
            for(int i=0;i<8;i++) selected[i]=sc[ids[i]];
            softmax(selected);
            for(int i=0;i<8;i++) {
                if(routes[ids[i]].empty()) active.push_back(ids[i]);
                routes[ids[i]].push_back({c,i,selected[i]});
            }
        }
#ifdef BUDDY_VULKAN
        // GPU expert path: every (column, expert) pair of the step on the GPU in one submission while the CPU computes
        // the shared expert. Prompt batches (more columns) stay on the CPU path below.
        if(x.size()<=GpuExperts::max_cols && gpu_experts_usable() && cache->holds(layer,active)) {
            routed_gpu(x,layer,routes,active,out,shared);
            return out;
        }
#endif
        // Preserve routing order during accumulation for deterministic results.
        std::vector<std::array<std::pair<float,Vec>,8>> partial(x.size());
        auto consume=[&](int id,ExpertBank bank) {
            Batch columns;
            for(auto r:routes[id]) columns.push_back(x[r.col]);
            Batch expert=ffn(bank,cache?0:id,columns);
            for(size_t j=0;j<columns.size();++j) {
                auto r=routes[id][j];
                require(expert[j].size()==out[r.col].size(),"expert width");
                partial[r.col][r.rank]={r.coefficient,std::move(expert[j])};
            }
        };
        auto run=[&](ExpertCache::Group group) {
            if(parallel_experts && group.size()>=2) {
                // A worker processes complete experts. Keep the CPU mode of
                // the submitting thread and avoid nested row parallelism.
                const bool integer=gguf_dot::enabled;
                std::atomic<size_t> next{0};
                workers().parallel(4,[&](size_t,size_t) {
                    struct Restore {
                        bool dot=gguf_dot::enabled, serial=serial_rows;
                        ~Restore() {gguf_dot::enabled=dot;serial_rows=serial;}
                    } restore;
                    gguf_dot::enabled=integer;
                    serial_rows=true;
                    for(size_t j=next++;j<group.size();j=next++)
                        consume(group[j].id,group[j].weights);
                });
            } else for(auto& entry:group) consume(entry.id,entry.weights);
        };
        if(cache) cache->visit_groups(layer,active,shared,parallel_experts?4:1,run);
        else {
            auto bank=bank_for(model,layer);
            shared();
            std::vector<ExpertCache::Selection> group;
            group.reserve(active.size());
            for(auto id:active) group.push_back({id,bank});
            run(group);
        }
        for(size_t c=0;c<x.size();++c)
            for(auto& [coeff,y]:partial[c])
                for(size_t j=0;j<y.size();++j) out[c][j]+=coeff*y[j];
        return out;
    }

    // One four-tap FIR filter per channel, oldest tap first.
    Vec convolve(Input x,Vec& past,const Tensor& bank,size_t dilation) const {
        size_t n=x.size();
        require(bank.rows==n && bank.dim[0]==4,"convolution shape");
        if(past.empty()) past.resize(3*dilation*n);
        Vec y(n);
        std::array<float,4> taps;
        for(size_t i=0;i<n;++i) {
            decode(bank,i,taps);
            float a=taps[3]*x[i];
            for(int j=0;j<3;++j) a+=past[j*dilation*n+i]*taps[j];
            y[i]=silu(a);
        }
        std::memmove(past.data(),past.data()+n,(past.size()-n)*sizeof(float));
        std::copy(x.begin(),x.end(),past.end()-n);
        return y;
    }
    // The per-layer embedding of a token, added to its streams after layer 0. Its first half depends on the token
    // and the two before it only (ple_embedding, then the key and value projections), so a prompt chunk computes
    // it for all its tokens at once (forward_chunk); ple_finish() is the part that reads the streams.
    Vec ple_embedding(uint32_t token,std::span<const uint32_t> before) {
        auto get=[&](std::string name,int i=0){
            return model.main.meta.at("qwen4exp.ple."+name).number(i);
        };
        auto& table=model.at("per_layer_token_embd.weight");
        // rows of the 5 GB table are read at random: no read-ahead (a fault read ~112 KB for the 4 KB it needed)
        static const bool random_access=[&] {
            const uintptr_t page=uintptr_t(sysconf(_SC_PAGESIZE)),a=uintptr_t(table.data.data())&~(page-1);
            const uintptr_t b=uintptr_t(table.data.data()+table.data.size());
            return madvise(reinterpret_cast<void*>(a),b-a,MADV_RANDOM)==0;
        }();
        (void)random_access;
        Vec emb(2048);
        std::array<uint64_t,16> rows;
        uint64_t hash=token*get("layer_multipliers");
        auto end=get("eos_token_id");
        bool boundary=false;
        for(size_t age=1;age<=2;age++) {
            uint64_t id=before.size()<age || boundary ? end : before[before.size()-age];
            boundary=id==end;
            hash^=id*get("layer_multipliers",age);
            for(size_t g=0;g<8;g++) {
                int h=(age-1)*8+g;
                size_t vocab=get("head_vocab_sizes",h);
                require(vocab>0,"empty PLE table");
                rows[size_t(h)]=hash%vocab+get("head_offsets",h);
            }
        }
        // all sixteen asked for before the first is touched: the storage reads them side by side
        static const uintptr_t page=uintptr_t(sysconf(_SC_PAGESIZE));
        for(auto r:rows) {
            const uintptr_t a=uintptr_t(table.data.data())+uintptr_t(r)*table.stride,b=a+table.stride,first=a&~(page-1);
            madvise(reinterpret_cast<void*>(first),b-first,MADV_WILLNEED);
        }
        for(size_t h=0;h<rows.size();h++) decode(table,rows[h],Output(emb).subspan(h*128,128));
        return emb;
    }
    // The token-only half for a whole prompt chunk (ple_embedding, then the key and value projections), on a thread of its
    // own. It needs the chunk's tokens and the two before them, no layer: the next chunk's is prepared while the GPU reads
    // this one, or the GPU would wait seconds for it between two chunks. Same bits, whenever it runs.
    struct PleChunk {
        std::vector<uint32_t> tokens;   // up to two before the chunk, then the chunk's
        size_t before=0;
        std::shared_ptr<std::atomic<bool>> stop=std::make_shared<std::atomic<bool>>(false);
        std::future<std::pair<Batch,Batch>> result;
        PleChunk()=default;
        PleChunk(const PleChunk&)=delete;
        ~PleChunk() {*stop=true;}   // (no longer wanted: the future then waits for its thread, a fraction of a second)
        // it holds this chunk's rows (and perhaps more after them)
        bool covers(std::span<const uint32_t> history,std::span<const uint32_t> chunk) const {
            const size_t n=std::min<size_t>(history.size(),2);
            return result.valid() && before==n && tokens.size()>=n+chunk.size() &&
                   std::equal(history.end()-ptrdiff_t(n),history.end(),tokens.begin()) &&
                   std::equal(chunk.begin(),chunk.end(),tokens.begin()+ptrdiff_t(n));
        }
    };
    std::unique_ptr<PleChunk> ple_next;
    std::vector<uint32_t> upcoming;   // the prompt right after the step now read, as far as the next step takes it
    // A caller that reads a long prompt says before each step what follows it. (Only a whole step: a shorter one may end
    // with tokens outside its chunk, and what follows it is short or not known yet.)
    void expect(size_t step,std::span<const uint32_t> after) {
        upcoming.clear();
#ifdef BUDDY_VULKAN
        if(layers && step==prompt_chunk && step%gpu_chunk_batch==0) {
            after=after.first(std::min(after.size(),step));
            upcoming.assign(after.begin(),after.end());
        }
#else
        (void)step; (void)after;
#endif
    }
    void expect_nothing() {upcoming.clear(); ple_next.reset();}
    std::unique_ptr<PleChunk> ple_chunk(std::span<const uint32_t> history,std::span<const uint32_t> chunk) {
        auto job=std::make_unique<PleChunk>();
        job->before=std::min<size_t>(history.size(),2);
        job->tokens.assign(history.end()-ptrdiff_t(job->before),history.end());
        job->tokens.insert(job->tokens.end(),chunk.begin(),chunk.end());
        const Tensor& key=model.at("blk.1.ple_key.weight");     // the per-layer embedding weights live under layer 1
        const Tensor& value=model.at("blk.1.ple_value.weight");
        job->result=std::async(std::launch::async,[this,&key,&value,all=job->tokens,at=job->before,stop=job->stop,
                                                   dot=gguf_dot::enabled,limit=worker_limit] {
            gguf_dot::enabled=dot; worker_limit=limit;   // (both are per thread: this one's are the request's)
            const size_t n=all.size()-at;
            auto go_on=[&] {if(*stop) throw std::runtime_error("prompt chunk no longer wanted");};
            const bool times=getenv("BUDDY_CHUNK_TIMES")!=nullptr;
            const auto t0=std::chrono::steady_clock::now();
            Batch embs(n);
            // eight threads: the table rows are random reads of a 5 GB file, and the storage serves them in parallel
            {
                // (a failure in one is the request's, not the process's: kept, and thrown once all have ended)
                const size_t lanes=8;
                std::array<std::exception_ptr,lanes> failure;
                auto lane=[&](size_t w) {
                    try {
                        for(size_t c=w;c<n;c+=lanes) {
                            go_on();
                            embs[c]=ple_embedding(all[at+c],std::span<const uint32_t>(all).first(at+c));
                        }
                    } catch(...) {failure[w]=std::current_exception();}
                };
                std::vector<std::future<void>> pool;   // (they join by themselves, also when one can't be started)
                for(size_t w=0;w<lanes;w++) pool.push_back(std::async(std::launch::async,lane,w));
                for(auto& t:pool) t.get();
                for(auto& e:failure) if(e) std::rethrow_exception(e);
            }
            const auto t1=std::chrono::steady_clock::now();
            std::pair<Batch,Batch> out;
            for(size_t c=0;c<n;c+=256) {   // (in blocks, so that a stop doesn't wait for all of them; the same bits)
                go_on();
                Batch part(std::make_move_iterator(embs.begin()+ptrdiff_t(c)),std::make_move_iterator(embs.begin()+ptrdiff_t(std::min(n,c+256))));
                for(auto& v:project(key,part)) out.first.push_back(std::move(v));
                go_on();
                for(auto& v:project(value,part)) out.second.push_back(std::move(v));
            }
            if(times)
                std::fprintf(stderr,"chunk ple: table %.0f ms, projections %.0f ms\n",
                             std::chrono::duration<double,std::milli>(t1-t0).count(),
                             std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t1).count());
            return out;
        });
        return job;
    }
    // The first half of ple() for a token that will run next (or a draft that may), on a thread of its own: its table
    // rows and projections need the token and the two before it, not the layers. ple() waits for it.
    struct PleAhead {
        std::array<uint32_t,3> tokens;   // the token, the one before, the one before that
        std::future<std::pair<Vec,Vec>> result;
    };
    std::deque<PleAhead> ple_jobs;
    static std::array<uint32_t,3> ple_tokens(uint32_t token,std::span<const uint32_t> before) {
        const size_t n=before.size();
        return {token,n>0?before[n-1]:UINT32_MAX,n>1?before[n-2]:UINT32_MAX};
    }
    // before: the tokens before it (at least the last two)
    void ple_ahead(uint32_t token,std::span<const uint32_t> before) {
        static const bool off=getenv("BUDDY_NO_PLE_AHEAD")!=nullptr;
        if(off) return;
        const auto key=ple_tokens(token,before);
        for(auto& j:ple_jobs) if(j.tokens==key) return;
        while(ple_jobs.size()>=2*verify_columns) ple_jobs.pop_front();
        std::vector<uint32_t> last(before.end()-ptrdiff_t(std::min<size_t>(before.size(),2)),before.end());
        const Tensor &kw=model.at("blk.1.ple_key.weight"),&vw=model.at("blk.1.ple_value.weight");
        ple_jobs.push_back({key,std::async(std::launch::async,[this,token,&kw,&vw,last=std::move(last),dot=gguf_dot::enabled] {
            // (these are per thread; the worker lanes belong to the request's thread)
            auto begin=[dot] {gguf_dot::enabled=dot; serial_rows=true; prefer_fast_cores();};
            begin();
            auto emb=ple_embedding(token,last);
            auto key=std::async(std::launch::async,[&] {begin(); return matvec(kw,emb,0);});
            auto value=matvec(vw,emb,0);
            return std::pair{key.get(),std::move(value)};
        })});
    }
    void ple(Vec& streams,uint32_t token) {
        const auto key=ple_tokens(token,history);
        for(auto j=ple_jobs.begin();j!=ple_jobs.end();++j) if(j->tokens==key) {
            auto job=std::move(j->result);
            ple_jobs.erase(j);
            auto [k,v]=job.get();
            ple_finish(streams,k,v);
            return;
        }
        auto emb=ple_embedding(token,history);
        ple_finish(streams,linear("ple_key",emb),linear("ple_value",emb));
    }
    void ple_finish(Vec& streams,const Vec& key,const Vec& value) {
        auto k=grouped(key,"ple_norm_key");
        auto q=grouped(streams,"ple_norm_query");
        require(value.size()==2048,"PLE width");
        Vec gated(8192);
        for(int i=0;i<8192;i+=2048) {
            float s=dot(Input(k).subspan(i,2048),Input(q).subspan(i,2048))/std::sqrt(2048.f);
            float g=sigmoid(s==0 ? 0 : std::copysign(std::sqrt(std::max(std::abs(s),1e-6f)),s));
            for(int j=0;j<2048;j++) gated[i+j]=value[j]*g;
        }
        auto conv=convolve(grouped(gated,"ple_norm_conv"),ple_history,weight("ple_conv1d"),3);
        for(int j=0;j<8192;j++) streams[j]+=conv[j]+gated[j];
    }
    Vec delta(Input z,Input ba,LayerState& st,Input a,Input dt,Input w,LayerState* proposal=nullptr) {
        require(z.size()==12288 && ba.size()==64 && a.size()==32 && dt.size()==32,"DeltaNet dimensions");
        // The tentative second step writes to separate buffers. Never undo
        // a recurrent update by subtraction, which would lose precision.
        auto& next=proposal?*proposal:st;
        if(proposal) next.conv=st.conv;
        Vec qkv=convolve(Input(z).first(8192),next.conv,weight("ssm_conv1d"),1);
        for(int i=0;i<4096;i+=128) {
            auto v=Output(qkv).subspan(i,128);
            float inv=1/std::sqrt(dot(v,v)+1e-6f);
            for(auto& val:v) val*=inv;
        }
        if(st.memory.empty()) st.memory.resize(32*128*128);
        if(proposal) next.memory.resize(st.memory.size());
        Vec result(4096);
        // Heads are independent (own state rows, own output slice): spread them over the lanes.
        // Each head is still computed by one lane in the same order, so results do not change.
        auto heads=[&](size_t h0,size_t h1) {
        for(int h=int(h0);h<int(h1);++h) {
            auto q=Input(qkv).subspan((h%16)*128,128);
            auto k=Input(qkv).subspan(2048+(h%16)*128,128);
            float alpha=dt[h]+ba[32+h];
            float decay=std::exp(a[h]*(alpha>20 ? alpha : std::log1p(std::exp(alpha))));
            float beta=sigmoid(ba[h]);
            auto y=Output(result).subspan(128*h,128);
            for(int j=0;j<128;++j) {
                auto mem=Output(st.memory).subspan((128*h+j)*128,128);
                float diff=beta*(qkv[4096+128*h+j]-dot(mem,k)*decay);
                auto updated=Output(next.memory).subspan((128*h+j)*128,128);
                for(int l=0;l<128;++l) updated[l]=mem[l]*decay+diff*k[l];
                y[j]=dot(updated,q)/std::sqrt(128.f);
            }
            norm(y,w);
            for(int j=0;j<128;++j) y[j]*=sigmoid(z[8192+128*h+j]);
        }
        };
        if(serial_rows) heads(0,32);
        else workers().parallel(32,heads);
        return result;
    }
    void append_kv(Vec& k,Input v,LayerState& st,size_t pos,Input raw_key,Input key_norm) {
        st.index.append(pos,raw_key,key_norm);
        auto wnk=row(weight("attn_k_norm"));
        require(k.size()==512 && v.size()==512 && st.keys.size()==512*pos &&
                st.values.size()==512*pos,"attention state dimensions");
        for(int h=0;h<2;++h) {
            auto head=Output(k).subspan(h*256,256);
            norm(head,wnk); SparseKeys::rotate(head,pos);
        }
        st.keys.insert(st.keys.end(),k.begin(),k.end());
        st.values.insert(st.values.end(),v.begin(),v.end());
    }
    Vec attention(Vec& qg,Vec& k,Input v,LayerState& st,size_t pos,
                  Input raw_key,Output query,Input key_norm,Input query_norm) {
        append_kv(k,v,st,pos,raw_key,key_norm);
        auto selected=st.index.select(pos+1,query,query_norm);
        auto wnq=row(weight("attn_q_norm"));
        require(qg.size()==8192,"attention query dimensions");
        Vec y(4096),scores(selected.empty()?pos+1:selected.size());
        auto offset=[&](size_t j){return 512*(selected.empty()?j:selected[j]);};
        for(int h=0;h<16;++h) {
            auto q=Output(qg).subspan(h*512,256);
            norm(q,wnq); SparseKeys::rotate(q,pos);
            size_t base=h/8*256;
            for(size_t j=0;j<scores.size();++j)
                scores[j]=dot(q,Input(st.keys).subspan(offset(j)+base,256))/16;
            softmax(scores);
            for(size_t j=0;j<scores.size();++j)
                for(int d=0;d<256;d++) y[h*256+d]+=scores[j]*st.values[offset(j)+base+d];
            for(int d=0;d<256;d++) y[h*256+d]*=sigmoid(qg[h*512+256+d]);
        }
        return y;
    }
    Batch process_attention(const Batch& x,LayerState& st,size_t base,bool full,LayerState* proposal=nullptr) {
        Batch out(x.size());
        if(!full) {
            auto z=project(weight("attn_qkv_gate"),x);
            auto ba=project(weight("ssm_beta_alpha"),x);
            auto a=row(model.at(prefix+"ssm_a"));
            auto dt=row(model.at(prefix+"ssm_dt.bias"));
            auto w=row(weight("ssm_norm"));
            for(size_t c=0;c<x.size();c++) out[c]=delta(z[c],ba[c],st,a,dt,w,c==1?proposal:nullptr);
            return project(weight("ssm_out"),out);
        }
        auto qg=project(weight("attn_q"),x);
        auto k=project(weight("attn_k"),x);
        auto v=project(weight("attn_v"),x);
        auto raw=project(weight("indexer.k_proj"),x);
        auto kn=row(weight("indexer.k_norm"));
        auto qn=row(weight("indexer.q_norm"));
        Batch queries(x.size());
        if(SparseKeys::sparse(base+x.size())) queries=project(weight("indexer.q_proj"),x);
        for(size_t c=0;c<x.size();c++) {
            if(c==1 && proposal) proposal->index.pending=st.index.pending;
            out[c]=attention(qg[c],k[c],v[c],st,base+c,raw[c],queries[c],kn,qn);
        }
        return project(weight("attn_output"),out);
    }
    struct Verification {
        std::array<LayerState,40> scratch;
        std::array<Vec,verify_columns-1> ple;   // before each draft column
        // accepted: how many of the step's drafts (the CPU path always has one) are kept
        void finish(Reference& target,size_t accepted,size_t drafts=1) {
            require(accepted<=drafts && drafts<verify_columns,"verified drafts");
            if(accepted<drafts) {
                target.history.resize(target.history.size()-(drafts-accepted));
                target.ple_history.swap(ple[accepted]);
            }
#ifdef BUDDY_VULKAN
            if(target.gpu_state) {target.gpu_verified(accepted); return;}   // the GPU holds the states
#endif
            require(drafts==1,"one draft a step on the CPU");
            const bool accept=accepted;
            size_t n=target.history.size();
            for(size_t i=0;i<scratch.size();i++) {
                auto& state=target.states[i];
                auto& tmp=scratch[i];
                if(i%4==3) {
                    if(!accept) {
                        state.keys.resize(n*512);
                        state.values.resize(n*512);
                        state.index.pooled.resize(n/SparseKeys::group*SparseKeys::dimension);
                        state.index.pending=tmp.index.pending;
                    }
                } else if(accept) {
                    state.memory.swap(tmp.memory);
                    state.conv.swap(tmp.conv);
                }
            }
        }
    };
    enum class Scores { all, last, none };
#ifdef BUDDY_VULKAN
    struct Verification;
    Batch forward_gpu(std::span<const uint32_t> tokens,Scores mode,Batch* hidden,Verification* verify);
    void forward_chunk(std::span<const uint32_t> tokens,Batch* hidden);
#endif
    Batch forward(std::span<const uint32_t> tokens,Scores mode=Scores::all,
                  Batch* hidden=nullptr,Verification* verify=nullptr) {
        require(!verify || (tokens.size()>=2 && tokens.size()<=verify_columns),"verification needs a token and its drafts");
        size_t count=tokens.size(),base=history.size();
        require(count>0 && count<=std::max<size_t>(512,prompt_step()) && base<=context && count<=context-base,"batch or context overflow");
        struct Step {
            Reference& ref; int thrown=std::uncaught_exceptions();
            ~Step() {
                ref.phase(PromptTimes::session);
                if(std::uncaught_exceptions()==thrown) ref.mid_step=false;
#ifdef BUDDY_VULKAN
                else if(ref.mid_step && ref.layers && ref.cache) ref.cache->broken();   // (a GPU step that failed: see there)
#endif
            }
        } step{*this};
        phase(PromptTimes::forward);
        mid_step=true;
#ifdef BUDDY_VULKAN
        if(layers) {
            if(((count==1 && !verify) || (count>=2 && verify)) && base+count<=gpu_positions) return forward_gpu(tokens,mode,hidden,verify);
            if(count>2 && !verify && base+count<=gpu_positions && !getenv("BUDDY_CPU_PREFILL")) {
                // a prompt batch: eight tokens per GPU step while more than eight are left and no scores are asked for
                // them (the weights are read once for all eight), else two (both are real tokens, so the second
                // column is always kept), else one. BUDDY_PREFILL_COLS=2: pairs only.
                static const bool wide=!getenv("BUDDY_PREFILL_COLS") || std::atoi(getenv("BUDDY_PREFILL_COLS"))>2;
                Batch all_hidden,logits;
                size_t i=0;
                // whole groups layer by layer (the last token, which may be scored, and what is left go below)
                if(wide && mode!=Scores::all && count>2*gpu_batch && !getenv("BUDDY_COLUMN_PREFILL")) {
                    // (without scores every whole group goes in the chunk; with them the last token stays out)
                    i=(count-(mode==Scores::none?0:1))/gpu_chunk_batch*gpu_chunk_batch;
                    if(i) {
                        forward_chunk(tokens.first(i),hidden?&all_hidden:nullptr);
                        if(on_step) on_step();
                    }
                }
                while(i<count) {
                    const size_t B=gpu_batch;
                    size_t n=wide && mode!=Scores::all && count-i>B?B:count-i>=2?2:1;
                    bool last_step=i+n==count;
                    Scores m=mode==Scores::all?Scores::all:(last_step && mode==Scores::last)?Scores::last:Scores::none;
                    Batch h;
                    Batch part;
                    if(n==B) part=forward_gpu(tokens.subspan(i,B),m,hidden?&h:nullptr,nullptr);
                    else if(n==2) {
                        Verification pair;
                        part=forward_gpu(tokens.subspan(i,2),m,hidden?&h:nullptr,&pair);
                        gpu_verified(1);
                    } else part=forward_gpu(tokens.subspan(i,1),m,hidden?&h:nullptr,nullptr);
                    for(auto& v:part) logits.push_back(std::move(v));
                    for(auto& v:h) all_hidden.push_back(std::move(v));
                    i+=n;
                    if(on_step) on_step();
                }
                if(hidden) *hidden=std::move(all_hidden);
                return logits;
            }
            if(gpu_state) sync_states(false);
        }
#endif
        Profile stats(profile);
        Batch h(count);
        for(size_t c=0;c<count;c++) {
            auto embed=row(model.at("token_embd.weight"),tokens[c]);
            require(embed.size()==2048,"embedding dimension");
            for(int j=0;j<4;++j) h[c].insert(h[c].end(),embed.begin(),embed.end());
        }
        stats.mark(stats.embed);
        for(int i=0;i<40;++i) {
            if(check_request) check_request();
            poll_thermal();
            prefix="blk."+std::to_string(i)+".";
            if(cache) cache->prefetch(i);
            Batch inputs(count);
            if(i==1) {
                for(size_t c=0;c<count;c++) {
                    if(verify && c==1) verify->ple[0]=ple_history;
                    ple(h[c],tokens[c]);
                    history.push_back(tokens[c]);
                }
            }
            auto residuals=mix_batch(h,"hc_attn");
            for(size_t c=0;c<count;c++) inputs[c]=std::move(residuals[c].x);
            stats.mark(stats.mix);
            auto y=process_attention(inputs,states[i],base,i%4==3,verify?&verify->scratch[i]:nullptr);
            stats.mark(stats.attention);
            for(size_t c=0;c<count;c++) combine(h[c],residuals[c],y[c]);
            residuals=mix_batch(h,"hc_ffn");
            for(size_t c=0;c<count;c++) inputs[c]=std::move(residuals[c].x);
            stats.mark(stats.mix);
            auto results=feedforward(inputs,i,stats);
            stats.mark(stats.routed);
            for(size_t c=0;c<count;c++) combine(h[c],residuals[c],results[c]);
        }
        prefix.clear();
        return head(h,mode,hidden,stats,base,count);
    }
    Batch head(Batch& h,Scores mode,Batch* hidden,Profile& stats,size_t base,size_t count) {
        if(mode==Scores::none) {
            if(hidden) *hidden=std::move(h);
            stats.report(base,count);
            return {};
        }
        Batch inputs;
        // Every token has already updated the recurrent and KV state. Generation
        // samples only the final position, so skip earlier vocabulary projections.
        auto visible=std::span<const Vec>(h).last(mode==Scores::last?1:count);
        for(auto& head:mix_batch(visible,"output_hc",true))
            inputs.push_back(std::move(head.x));
        if(hidden) *hidden=std::move(h);
        poll_thermal();
        Batch logits;
#ifdef BUDDY_VULKAN
        if(gpu && (!scheduler || scheduler->use_gpu())) logits=gpu->run(inputs);
        else
#endif
            logits=project(weight("output"),inputs);
        for(auto& column:logits)
            for(auto v:column) require(std::isfinite(v),"nonfinite logits");
        stats.mark(stats.head);
        stats.report(base,count);
        return logits;
    }
    Vec prefill(std::span<const uint32_t> tokens,size_t chunk=64) {
        require(chunk && chunk<=512 && !tokens.empty() && tokens.size()<=context-history.size(),
                "invalid prompt size or chunk");
        while(tokens.size()>chunk) {
            forward(tokens.first(chunk),Scores::none);
            tokens=tokens.subspan(chunk);
        }
        auto final=forward(tokens,Scores::last);
        return std::move(final.front());
    }
};
}
#ifdef BUDDY_VULKAN
#include "gpu_layers.hpp"   // (the GPU halves of Reference's members, for whatever includes this file alone)
#endif
