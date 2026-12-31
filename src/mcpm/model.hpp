// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../gguf.hpp"
#include "../../vendor/json.hpp"

namespace buddy::mcpm {
// MiniCPM5's mixture of experts, as its file describes it.
struct Sizes {
    size_t layers, width, heads, key_heads, head, dense, first_expert_layer;
    size_t experts, used, hidden, shared_hidden, vocabulary, context;
    float epsilon, theta, scale;
};
enum class Part {gate, up, down};

// The tensors of a MiniCPM5 file, all looked at once: every shape is right, and nothing is there that this engine does
// not know. The experts come either as three stacks a layer or packed, each expert's three matrices together.
class Weights {
    struct Place {size_t offset; uint32_t type;};              // in a packed expert
    struct Packed {const Tensor* data=nullptr; size_t stride=0; std::array<Place,3> parts{};};
    std::vector<Packed> packed;                                // by layer
    std::vector<std::array<const Tensor*,3>> stacks;
    static constexpr const char* names[]={"ffn_gate_exps","ffn_up_exps","ffn_down_exps"};

    uint64_t number(const char* key) const {
        auto& v=model.main.meta.at("minicpm5_moe."+std::string(key));
        require(!v.array,"expected one number");
        return v.number();
    }
    float real(const char* key) const {return model.main.meta.at("minicpm5_moe."+std::string(key)).real();}
    std::array<size_t,2> shape(Part p) const {
        return p==Part::down?std::array{sizes.hidden,sizes.width}:std::array{sizes.width,sizes.hidden};
    }
    static uint32_t type_of(const std::string& name) {
        static const std::map<std::string,uint32_t> types={{"F32",0},{"F16",1},{"Q4_0",2},{"Q4_1",3},{"Q5_0",6},{"Q8_0",8},
                                                         {"Q3_K",11},{"Q4_K",12},{"Q5_K",13},{"Q6_K",14}};
        const auto hit=types.find(name);
        require(hit!=types.end(),"unknown type of packed experts");
        return hit->second;
    }
    Tensor matrix(const Tensor& from,Part p,uint32_t type,size_t offset) const {
        Tensor t=from;
        const auto [columns,rows]=shape(p);
        t.dim={columns,rows,1,1};
        t.rank=2;
        t.type=type;
        t.layout();
        require(offset<=from.data.size() && t.bytes<=from.data.size()-offset,"expert outside its tensor");
        t.data=from.data.subspan(offset,t.bytes);
        return t;
    }
    void read_layout() {
        using Json=nlohmann::json;
        const auto text=model.main.meta.at("les.moe.layout").text();
        const auto layout=Json::parse(text);
        require(layout.at("layout")=="expert_major_packed","unknown layout of packed experts");
        for(auto& entry:layout.at("layers")) {
            const auto layer=entry.at("layer").get<size_t>();
            require(layer>=sizes.first_expert_layer && layer<sizes.layers && !packed[layer].data
                    && entry.at("n_expert")==sizes.experts && entry.at("n_expert_used")==sizes.used
                    && entry.at("n_ff_exp")==sizes.hidden && entry.at("groups").size()==1,"unknown layout of packed experts");
            auto& group=entry.at("groups")[0];
            const auto name=group.at("tensor_name").get<std::string>();
            require(group.at("expert_begin")==0 && group.at("expert_count")==sizes.experts
                    && name==block(layer,"moe_exps_packed.weight") && model.index.contains(name),"unknown layout of packed experts");
            Packed p;
            p.data=&model.at(name);
            p.stride=group.at("expert_stride").get<size_t>();
            require(p.data->type==24 && mul(p.stride,sizes.experts)==p.data->bytes && group.at("tensors").size()==3,
                    "bad packed experts");
            std::vector<std::pair<size_t,size_t>> taken;
            for(auto part:{Part::gate,Part::up,Part::down}) {
                const auto n=size_t(part);
                auto& parts=group.at("tensors");
                const auto t=std::find_if(parts.begin(),parts.end(),[&](auto& t){return t.at("tensor_family")==names[n];});
                require(t!=parts.end(),"bad packed experts");
                p.parts[n]={t->at("offset_in_expert").template get<size_t>(),type_of(t->at("type").template get<std::string>())};
                const auto m=matrix(*p.data,part,p.parts[n].type,p.parts[n].offset);
                // ("ne" is no help: the makers' file gives 2048 x 512 for the down matrix too, whose rows have 512)
                require(t->at("bytes_per_expert")==m.bytes
                        && p.parts[n].offset<=p.stride && m.bytes<=p.stride-p.parts[n].offset,"bad packed experts");
                taken.emplace_back(p.parts[n].offset,p.parts[n].offset+m.bytes);
            }
            std::sort(taken.begin(),taken.end());
            require(taken[0].second<=taken[1].first && taken[1].second<=taken[2].first,"bad packed experts");
            packed[layer]=p;
        }
    }
public:
    const Model& model;
    Sizes sizes;
    static std::string block(size_t layer,View name) {return "blk."+std::to_string(layer)+"."+std::string(name);}

    explicit Weights(const Model& m):model(m) {
        require(m.kind==Family::minicpm5,"not a MiniCPM5 file");
        auto& meta=m.main.meta;
        auto& s=sizes;
        s.layers=number("block_count");
        s.width=number("embedding_length");
        s.heads=number("attention.head_count");
        s.key_heads=number("attention.head_count_kv");
        s.head=number("attention.key_length");
        s.dense=number("feed_forward_length");
        s.first_expert_layer=number("leading_dense_block_count");
        s.experts=number("expert_count");
        s.used=number("expert_used_count");
        s.hidden=number("expert_feed_forward_length");
        s.shared_hidden=mul(s.hidden,number("expert_shared_count"));
        s.vocabulary=meta.at("tokenizer.ggml.tokens").count;
        s.context=number("context_length");
        s.epsilon=real("attention.layer_norm_rms_epsilon");
        s.theta=real("rope.freq_base");
        s.scale=real("expert_weights_scale");
        require(s.layers && s.layers<=1024 && s.first_expert_layer<=s.layers && s.width && s.head%2==0 && s.head
                && s.key_heads && s.heads%s.key_heads==0 && s.heads && s.used && s.used<=s.experts && s.hidden
                && s.shared_hidden && s.dense && s.epsilon>0 && s.theta>1 && s.scale>0,"unsupported MiniCPM5 sizes");
        require(number("attention.value_length")==s.head && number("rope.dimension_count")==s.head
                && number("expert_weights_norm")==1,"unsupported MiniCPM5 variant");
        // (absent: the sigmoid all files of this model use)
        if(meta.contains("minicpm5_moe.expert_gating_func")) require(number("expert_gating_func")==2,"unsupported expert gating");
        for(auto& [key,v]:meta) require(!key.starts_with("minicpm5_moe.rope.scaling") && key!="minicpm5_moe.expert_group_count",
                                       "unsupported MiniCPM5 variant");
        if(meta.contains("les.moe.requires")) for(auto feature:meta.at("les.moe.requires").strings)
            require(feature=="moe.expert_major_packed_v1","unknown layout of packed experts");
        packed.resize(s.layers);
        stacks.resize(s.layers);
        if(meta.contains("les.moe.layout")) read_layout();

        size_t known=0;
        auto expect=[&](const std::string& name,size_t columns,size_t rows=1,size_t depth=1,bool plain=false)->const Tensor* {
            const auto hit=m.index.find(name);
            if(hit==m.index.end()) throw std::runtime_error("missing tensor "+name);
            auto& t=*hit->second;
            if(t.dim!=std::array<size_t,4>{columns,rows,depth,1} || (plain && t.type!=0))
                throw std::runtime_error("unexpected shape of "+name);
            ++known;
            return &t;
        };
        const size_t inner=mul(s.heads,s.head),keys=mul(s.key_heads,s.head);
        expect("token_embd.weight",s.width,s.vocabulary);
        expect("output_norm.weight",s.width,1,1,true);
        expect("output.weight",s.width,s.vocabulary);
        for(size_t l=0;l<s.layers;l++) {
            auto at=[&](View name) {return block(l,name);};
            expect(at("attn_norm.weight"),s.width,1,1,true);
            expect(at("attn_q.weight"),s.width,inner);
            expect(at("attn_gate.weight"),s.width,inner);
            expect(at("attn_k.weight"),s.width,keys);
            expect(at("attn_v.weight"),s.width,keys);
            expect(at("attn_output.weight"),inner,s.width);
            expect(at("ffn_norm.weight"),s.width,1,1,true);
            const bool routed=l>=s.first_expert_layer;
            const std::string end=routed?"_shexp.weight":".weight";
            const size_t hidden=routed?s.shared_hidden:s.dense;
            expect(at("ffn_gate"+end),s.width,hidden);
            expect(at("ffn_up"+end),s.width,hidden);
            expect(at("ffn_down"+end),hidden,s.width);
            if(!routed) continue;
            expect(at("ffn_gate_inp.weight"),s.width,s.experts,1,true);
            expect(at("exp_probs_b.bias"),s.experts,1,1,true);
            if(packed[l].data) ++known;
            else for(auto p:{Part::gate,Part::up,Part::down}) {
                const auto [columns,rows]=shape(p);
                stacks[l][size_t(p)]=expect(at(std::string(names[size_t(p)])+".weight"),columns,rows,s.experts);
            }
            // a guess of the next layer's experts that some files carry; not used
            for(auto extra:{"ffn_gate_inp_pred.weight","ffn_gate_inp_pred_prev.weight"}) known+=m.index.contains(at(extra));
        }
        require(known==m.index.size(),"unknown tensors in a MiniCPM5 file");
    }
    Weights(const Weights&)=delete;
    Weights& operator=(const Weights&)=delete;
    const Tensor& at(View name) const {return model.at(name);}
    const Tensor& at(size_t layer,View name) const {return model.at(block(layer,name));}
    // One matrix of one expert, a tensor of rank 2 whichever way the file keeps it.
    Tensor expert(size_t layer,size_t id,Part p) const {
        require(layer>=sizes.first_expert_layer && layer<sizes.layers && id<sizes.experts,"no such expert");
        const auto n=size_t(p);
        if(auto& from=packed[layer];from.data) return matrix(*from.data,p,from.parts[n].type,id*from.stride+from.parts[n].offset);
        auto& stack=*stacks[layer][n];
        return matrix(stack,p,stack.type,id*(stack.bytes/sizes.experts));
    }
};
}
