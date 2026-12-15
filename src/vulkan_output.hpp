// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "vulkan_arena.hpp"
#include <iostream>

namespace buddy {
// Separate device lifetime from the optional expert cache. One synchronous
// submit per group of up to eight columns. Keep immutable weights resident.
class VulkanOutput final : private VulkanArena {
    static constexpr uint32_t width=2048, columns=8, tile_rows=62080;
    struct Buffer {
        VkBuffer buffer{};
        VkDeviceMemory memory{};
        void* mapped=nullptr;
        size_t bytes=0;
    };
    Buffer io;
    std::vector<Buffer> tiles;
    uint32_t rows=0;
    VkDescriptorSetLayout layout{};
    VkPipelineLayout pl{};
    VkPipeline pipeline{};
    VkShaderModule shader{};
    VkDescriptorPool pool{};
    std::vector<VkDescriptorSet> sets;
    VkCommandPool commands{};
    VkCommandBuffer cmd{};
    VkQueue queue{};
    VkFence fence{};
    bool pending=false;
#define VK_FN(name) PFN_vk##name name=nullptr;
#define VK_CALLS(F) F(CreateBuffer) F(GetBufferMemoryRequirements) F(BindBufferMemory) F(DestroyBuffer) \
    F(CreateDescriptorSetLayout) F(DestroyDescriptorSetLayout) F(CreatePipelineLayout) F(DestroyPipelineLayout) \
    F(CreateShaderModule) F(DestroyShaderModule) F(CreateComputePipelines) F(DestroyPipeline) \
    F(CreateDescriptorPool) F(DestroyDescriptorPool) F(AllocateDescriptorSets) F(UpdateDescriptorSets) \
    F(GetDeviceQueue) F(CreateCommandPool) F(DestroyCommandPool) F(AllocateCommandBuffers) \
    F(CreateFence) F(DestroyFence) F(ResetFences) F(WaitForFences) F(QueueSubmit) F(DeviceWaitIdle) \
    F(ResetCommandPool) F(BeginCommandBuffer) F(EndCommandBuffer) F(CmdBindPipeline) \
    F(CmdBindDescriptorSets) F(CmdPushConstants) F(CmdDispatch) F(CmdPipelineBarrier)
    VK_CALLS(VK_FN)
#undef VK_FN
    static void check(VkResult r) {
        if(r!=VK_SUCCESS) throw std::runtime_error("Vulkan output error "+std::to_string(int(r)));
    }
    void allocate(Buffer& b,size_t bytes) {
        require(bytes<=limits.maxStorageBufferRange,"output tile exceeds storage range");
        b.bytes=bytes;
        VkBufferCreateInfo ci{};
        ci.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        ci.size=bytes;ci.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        check(CreateBuffer(device,&ci,nullptr,&b.buffer));
        VkMemoryRequirements req{};
        GetBufferMemoryRequirements(device,b.buffer,&req);
        VkMemoryAllocateInfo ai{};
        ai.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize=req.size;
        constexpr auto flags=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for(uint32_t i=0;i<memory_types.memoryTypeCount;++i) {
            if(!(req.memoryTypeBits&(1u<<i))) continue;
            if((memory_types.memoryTypes[i].propertyFlags&flags)!=flags) continue;
            ai.memoryTypeIndex=i;
            check(allocate_memory(device,&ai,nullptr,&b.memory));
            check(BindBufferMemory(device,b.buffer,b.memory,0));
            check(map_memory(device,b.memory,0,bytes,0,&b.mapped));
            return;
        }
        throw std::runtime_error("GPU needs host-visible coherent storage");
    }
    void release(Buffer& b) {
        if(b.mapped) unmap_memory(device,b.memory);
        if(b.buffer) DestroyBuffer(device,b.buffer,nullptr);
        if(b.memory) free_memory(device,b.memory,nullptr);
    }
public:
    bool hardware_gpu() const {return hardware;}
    ~VulkanOutput() {
        if(pending) DeviceWaitIdle(device);
        if(fence) DestroyFence(device,fence,nullptr);
        if(commands) DestroyCommandPool(device,commands,nullptr);
        if(pool) DestroyDescriptorPool(device,pool,nullptr);
        if(pipeline) DestroyPipeline(device,pipeline,nullptr);
        if(shader) DestroyShaderModule(device,shader,nullptr);
        if(pl) DestroyPipelineLayout(device,pl,nullptr);
        if(layout) DestroyDescriptorSetLayout(device,layout,nullptr);
        release(io);
        for(auto& t:tiles) release(t);
    }
    void prepare(const Tensor& t) {
        require(!rows && t.type==12 && t.dim[0]==width && t.stride==1152 &&
                t.rows && t.rows<=248320 && t.rows==t.dim[1] &&
                t.data.size()==t.rows*t.stride,"GPU output requires Q4_K rows of width 2048");
        rows=uint32_t(t.rows);
        init(0,1,true);
#define VK_LOAD(name) name=symbol<PFN_vk##name>("vk" #name);
        VK_CALLS(VK_LOAD)
#undef VK_LOAD
#undef VK_CALLS
        GetDeviceQueue(device,family,0,&queue);
        tiles.resize((rows+tile_rows-1)/tile_rows);
        allocate(io,columns*(width+rows)*sizeof(float));
        for(size_t i=0;i<tiles.size();++i) {
            auto& b=tiles[i];
            size_t offset=i*tile_rows*t.stride;
            allocate(b,std::min(tile_rows*t.stride,t.data.size()-offset));
            std::memcpy(b.mapped,t.data.data()+offset,b.bytes);
            unmap_memory(device,b.memory);b.mapped=nullptr;
        }
        VkDescriptorSetLayoutBinding bindings[2]{};
        for(unsigned i=0;i<2;++i)
            bindings[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo li{};
        li.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.bindingCount=2;li.pBindings=bindings;
        check(CreateDescriptorSetLayout(device,&li,nullptr,&layout));
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,8};
        VkPipelineLayoutCreateInfo pi{};
        pi.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pi.setLayoutCount=1;pi.pSetLayouts=&layout;
        pi.pushConstantRangeCount=1;pi.pPushConstantRanges=&range;
        check(CreatePipelineLayout(device,&pi,nullptr,&pl));
        static constexpr uint32_t code[]={
#include "output_spv.inc"
        };
        VkShaderModuleCreateInfo si{};
        si.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        si.codeSize=sizeof(code);si.pCode=code;
        check(CreateShaderModule(device,&si,nullptr,&shader));
        VkComputePipelineCreateInfo ci{};
        ci.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=shader;ci.stage.pName="main";
        ci.layout=pl;
        check(CreateComputePipelines(device,VK_NULL_HANDLE,1,&ci,nullptr,&pipeline));
        uint32_t n=uint32_t(tiles.size());
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,2*n};
        VkDescriptorPoolCreateInfo di{};
        di.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        di.maxSets=n;di.poolSizeCount=1;di.pPoolSizes=&size;
        check(CreateDescriptorPool(device,&di,nullptr,&pool));
        std::vector<VkDescriptorSetLayout> layouts(n,layout);
        VkDescriptorSetAllocateInfo ai{};
        ai.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool=pool;ai.descriptorSetCount=n;ai.pSetLayouts=layouts.data();
        sets.resize(n);
        check(AllocateDescriptorSets(device,&ai,sets.data()));
        for(uint32_t i=0;i<n;++i) {
            VkDescriptorBufferInfo buffers[]={{tiles[i].buffer,0,tiles[i].bytes},{io.buffer,0,io.bytes}};
            VkWriteDescriptorSet writes[2]{};
            for(unsigned j=0;j<2;++j) {
                auto& w=writes[j];w.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet=sets[i];w.dstBinding=j;w.descriptorCount=1;
                w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w.pBufferInfo=&buffers[j];
            }
            UpdateDescriptorSets(device,2,writes,0,nullptr);
        }
        VkCommandPoolCreateInfo pc{};
        pc.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;pc.queueFamilyIndex=family;
        check(CreateCommandPool(device,&pc,nullptr,&commands));
        VkCommandBufferAllocateInfo ac{};
        ac.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ac.commandPool=commands;ac.commandBufferCount=1;
        check(AllocateCommandBuffers(device,&ac,&cmd));
        VkFenceCreateInfo fi{};fi.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        check(CreateFence(device,&fi,nullptr,&fence));
        std::cerr<<"Vulkan output device="<<device_name<<" weight_bytes="<<t.data.size()<<" io_bytes="<<io.bytes<<"\n";
    }
    using Matrix=std::vector<std::vector<float>>;
    Matrix run(const Matrix& x) {
        require(fence && !pending && !x.empty(),"GPU output state");
        Matrix out(x.size(),std::vector<float>(rows));
        auto data=static_cast<float*>(io.mapped);
        for(size_t start=0;start<x.size();start+=columns) {
            uint32_t n=uint32_t(std::min<size_t>(columns,x.size()-start));
            for(uint32_t j=0;j<n;++j) {
                require(x[start+j].size()==width,"GPU output input shape");
                std::memcpy(data+j*width,x[start+j].data(),width*sizeof(float));
            }
            check(ResetCommandPool(device,commands,0));
            VkCommandBufferBeginInfo begin{};begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            check(BeginCommandBuffer(cmd,&begin));
            CmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);
            for(uint32_t i=0;i<sets.size();++i) {
                CmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&sets[i],0,nullptr);
                uint32_t args[]={i*tile_rows,rows};
                CmdPushConstants(cmd,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(args),args);
                CmdDispatch(cmd,std::min(tile_rows,rows-args[0]),n,1);
            }
            VkMemoryBarrier barrier{};
            barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
            CmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                               0,1,&barrier,0,nullptr,0,nullptr);
            check(EndCommandBuffer(cmd));
            VkSubmitInfo submit{};submit.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submit.commandBufferCount=1;submit.pCommandBuffers=&cmd;
            check(ResetFences(device,1,&fence));
            check(QueueSubmit(queue,1,&submit,fence));
            pending=true;
            check(WaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX));
            pending=false;
            for(uint32_t j=0;j<n;++j)
                std::memcpy(out[start+j].data(),data+columns*width+j*rows,rows*sizeof(float));
        }
        return out;
    }
};
}
