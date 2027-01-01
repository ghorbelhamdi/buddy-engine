// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../gguf.hpp"
#include <chrono>
#include <fstream>
#include <dlfcn.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

namespace buddy::mcpm {
// The GPU as MiniCPM5's kernels use it: one queue, storage buffers the CPU sees too, command buffers that are recorded
// once and submitted many times, dispatches whose size a kernel can change, and buffers whose memory comes and goes in
// pieces. Used by one thread. A step waits for the one before it.
class Device {
public:
    // Memory is taken from the system when a buffer is made, not when it is written.
    struct Buffer {
        VkBuffer handle{};
        VkDeviceMemory memory{};
        uint8_t* data=nullptr;
        size_t size=0;
        template<class T> std::span<T> as() const {return {reinterpret_cast<T*>(data),size/sizeof(T)};}
    };
    // What a kernel sees of a buffer: all of it, or so many bytes from there on.
    struct Range {
        const Buffer* buffer;
        size_t at=0,bytes=0;
        Range(const Buffer* b):buffer(b),bytes(b->size) {}
        Range(const Buffer* b,size_t at,size_t bytes):buffer(b),at(at),bytes(bytes) {}
    };
    struct Kernel {
        VkDescriptorSetLayout set{};
        VkPipelineLayout layout{};
        VkPipeline pipe{};
        uint32_t bindings=0,push=0,uniforms=0;
        VkDescriptorType type(uint32_t i) const {return uniforms>>i&1?VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;}
    };
    struct Piece {VkDeviceMemory memory{}; uint8_t* data=nullptr;};
private:
    void* library=nullptr;
#define BUDDY_VK(X) X(DestroyInstance) X(EnumeratePhysicalDevices) X(GetPhysicalDeviceProperties2) X(GetPhysicalDeviceFeatures2) \
    X(GetPhysicalDeviceQueueFamilyProperties) X(GetPhysicalDeviceMemoryProperties) X(CreateDevice) X(DestroyDevice) X(DeviceWaitIdle) \
    X(GetDeviceQueue) X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements) X(AllocateMemory) X(FreeMemory) \
    X(BindBufferMemory) X(MapMemory) X(CreateShaderModule) X(DestroyShaderModule) X(CreateDescriptorSetLayout) \
    X(DestroyDescriptorSetLayout) X(CreatePipelineLayout) X(DestroyPipelineLayout) X(CreateComputePipelines) X(DestroyPipeline) \
    X(CreatePipelineCache) X(GetPipelineCacheData) X(DestroyPipelineCache) \
    X(CreateDescriptorPool) X(DestroyDescriptorPool) X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CreateCommandPool) \
    X(DestroyCommandPool) X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer) X(CmdBindPipeline) \
    X(CmdBindDescriptorSets) X(CmdPushConstants) X(CmdDispatch) X(CmdDispatchIndirect) X(CmdPipelineBarrier) X(CreateFence) \
    X(DestroyFence) X(ResetFences) X(WaitForFences) X(GetFenceStatus) X(QueueSubmit) X(QueueBindSparse) X(CreateQueryPool) \
    X(DestroyQueryPool) X(CmdResetQueryPool) X(CmdWriteTimestamp) X(GetQueryPoolResults)
#define BUDDY_VK_POINTER(name) PFN_vk##name name=nullptr;
    BUDDY_VK(BUDDY_VK_POINTER)
#undef BUDDY_VK_POINTER
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkQueue queue{};
    VkPhysicalDeviceMemoryProperties memory{};
    VkCommandPool commands{};
    VkFence fence{};
    VkQueryPool stamps{};
    VkPipelineCache compiled{};
    std::string compiled_file;
    size_t compiled_before=0;
    std::vector<VkDescriptorPool> pools;
    std::vector<Kernel> kernels;
    std::vector<Buffer> buffers;
    std::vector<VkDeviceMemory> pieces;
    float tick=0;
    bool running=false;

    static void check(VkResult r,const char* what) {
        if(r!=VK_SUCCESS) throw std::runtime_error("gpu: "+std::string(what)+" failed ("+std::to_string(int(r))+")");
    }
    void close() noexcept {
        if(device) {
            DeviceWaitIdle(device);
            for(auto& k:kernels) {
                DestroyPipeline(device,k.pipe,nullptr);
                DestroyPipelineLayout(device,k.layout,nullptr);
                DestroyDescriptorSetLayout(device,k.set,nullptr);
            }
            for(auto p:pools) DestroyDescriptorPool(device,p,nullptr);
            for(auto& b:buffers) {
                DestroyBuffer(device,b.handle,nullptr);
                FreeMemory(device,b.memory,nullptr);
            }
            for(auto p:pieces) FreeMemory(device,p,nullptr);
            if(stamps) DestroyQueryPool(device,stamps,nullptr);
            if(compiled) DestroyPipelineCache(device,compiled,nullptr);
            if(fence) DestroyFence(device,fence,nullptr);
            if(commands) DestroyCommandPool(device,commands,nullptr);
            DestroyDevice(device,nullptr);
        }
        if(instance && DestroyInstance) DestroyInstance(instance,nullptr);
        if(library) dlclose(library);
    }
    uint32_t memory_type(uint32_t allowed) const {
        constexpr VkMemoryPropertyFlags coherent=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for(auto want:{coherent|VK_MEMORY_PROPERTY_HOST_CACHED_BIT,coherent})
            for(uint32_t t=0;t<memory.memoryTypeCount;t++)
                if((allowed>>t&1) && (memory.memoryTypes[t].propertyFlags&want)==want) return t;
        throw std::runtime_error("gpu: no memory that the CPU sees");
    }
    Piece take(size_t bytes,uint32_t type) {
        VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        info.allocationSize=bytes;
        info.memoryTypeIndex=type;
        Piece p;
        check(AllocateMemory(device,&info,nullptr,&p.memory),"memory");
        void* at=nullptr;
        if(auto r=MapMemory(device,p.memory,0,VK_WHOLE_SIZE,0,&at);r!=VK_SUCCESS) {
            FreeMemory(device,p.memory,nullptr);
            check(r,"mapping");
        }
        p.data=static_cast<uint8_t*>(at);
        return p;
    }
    VkBuffer handle(size_t bytes,VkBufferUsageFlags usage,VkBufferCreateFlags flags=0) {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.flags=flags;
        info.size=bytes;
        info.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|usage;
        if(bytes<=65536) info.usage|=VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        VkBuffer b{};
        check(CreateBuffer(device,&info,nullptr,&b),"buffer");
        return b;
    }
    VkMemoryRequirements needs(VkBuffer b) const {
        VkMemoryRequirements r;
        GetBufferMemoryRequirements(device,b,&r);
        return r;
    }
    void open() {
#ifdef __ANDROID__
        library=dlopen("libvulkan.so",RTLD_NOW|RTLD_LOCAL);
#else
        library=dlopen("libvulkan.so.1",RTLD_NOW|RTLD_LOCAL);
#endif
        require(library!=nullptr,"gpu: no Vulkan loader");
        const auto get=reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(library,"vkGetInstanceProcAddr"));
        require(get!=nullptr,"gpu: vkGetInstanceProcAddr is missing");
        const auto create=reinterpret_cast<PFN_vkCreateInstance>(get(nullptr,"vkCreateInstance"));
        require(create!=nullptr,"gpu: vkCreateInstance is missing");
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion=VK_API_VERSION_1_3;
        VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        info.pApplicationInfo=&app;
        check(create(&info,nullptr,&instance),"Vulkan 1.3");
#define BUDDY_VK_LOAD(name) name=reinterpret_cast<PFN_vk##name>(get(instance,"vk" #name)); require(name!=nullptr,"gpu: vk" #name " is missing");
        BUDDY_VK(BUDDY_VK_LOAD)
#undef BUDDY_VK_LOAD
#undef BUDDY_VK
        uint32_t n=1;
        EnumeratePhysicalDevices(instance,&n,&physical);
        require(n==1,"gpu: none found");
        // What the kernels need, asked before anything is made: a start that cannot work ends here, with the reason.
        VkPhysicalDeviceVulkan11Properties p11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        properties.pNext=&p11;
        GetPhysicalDeviceProperties2(physical,&properties);
        const auto& p=properties.properties;
        name=p.deviceName;
        tick=p.limits.timestampPeriod;
        largest_binding=p.limits.maxStorageBufferRange;
        require(p.deviceType==VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || p.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                "gpu: the Vulkan driver is a software renderer, not the phone's own");
        require(p.apiVersion>=VK_API_VERSION_1_3,"gpu: needs Vulkan 1.3");
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features.pNext=&f13;
        GetPhysicalDeviceFeatures2(physical,&features);
        require(f13.shaderIntegerDotProduct,"gpu: needs integer dot products");
        require(p.limits.maxComputeWorkGroupInvocations>=512 && p.limits.maxComputeWorkGroupSize[0]>=512
                && p.limits.maxPerStageDescriptorStorageBuffers>=10 && p.limits.maxComputeSharedMemorySize>=16384,
                "gpu: needs workgroups of 512, 10 buffers a kernel and 16 KiB of shared memory");
        GetPhysicalDeviceQueueFamilyProperties(physical,&n,nullptr);
        std::vector<VkQueueFamilyProperties> families(n);
        GetPhysicalDeviceQueueFamilyProperties(physical,&n,families.data());
        uint32_t family=0;
        while(family<n && !(families[family].queueFlags&VK_QUEUE_COMPUTE_BIT)) ++family;
        require(family<n,"gpu: no compute queue");
        in_pieces=features.features.sparseBinding && features.features.sparseResidencyBuffer
                  && (families[family].queueFlags&VK_QUEUE_SPARSE_BINDING_BIT);
        const float priority=1;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex=family;
        q.queueCount=1;
        q.pQueuePriorities=&priority;
        VkPhysicalDeviceVulkan13Features use13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        use13.shaderIntegerDotProduct=VK_TRUE;
        VkPhysicalDeviceFeatures2 use{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        use.pNext=&use13;
        use.features.sparseBinding=use.features.sparseResidencyBuffer=in_pieces;
        VkDeviceCreateInfo d{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        d.pNext=&use;
        d.queueCreateInfoCount=1;
        d.pQueueCreateInfos=&q;
        check(CreateDevice(physical,&d,nullptr,&device),"device");
        GetDeviceQueue(device,family,0,&queue);
        GetPhysicalDeviceMemoryProperties(physical,&memory);
        VkCommandPoolCreateInfo c{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        c.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        c.queueFamilyIndex=family;
        check(CreateCommandPool(device,&c,nullptr,&commands),"command pool");
        VkFenceCreateInfo f{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(CreateFence(device,&f,nullptr,&fence),"fence");
        VkQueryPoolCreateInfo t{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        t.queryType=VK_QUERY_TYPE_TIMESTAMP;
        t.queryCount=most_stamps;
        check(CreateQueryPool(device,&t,nullptr,&stamps),"timestamps");
    }
public:
    static constexpr uint32_t most_stamps=512;
    uint32_t marks=0;                        // not 0: every barrier that is recorded writes the timestamp of this number, and the next
    std::string name;
    bool in_pieces=false;                    // buffers without memory of their own are possible
    size_t largest_binding=0;
    uint64_t submissions=0;

    // compiled: a file where the driver's compiled kernels are kept from one start to the next, which saves seconds;
    // empty: none. A file of another driver, or a damaged one, is ignored by the driver.
    explicit Device(std::string file={}):compiled_file(std::move(file)) {
        try {
            open();
            std::string old;
            if(!compiled_file.empty()) {
                std::ifstream f(compiled_file,std::ios::binary);
                old.assign(std::istreambuf_iterator<char>(f),{});
            }
            compiled_before=old.size();
            VkPipelineCacheCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
            info.initialDataSize=old.size();
            info.pInitialData=old.data();
            if(CreatePipelineCache(device,&info,nullptr,&compiled)!=VK_SUCCESS) compiled={};
        } catch(...) {close();throw;}
    }
    // After the last kernel: keeps what was compiled.
    void keep_compiled() {
        size_t size=0;
        if(!compiled || compiled_file.empty() || GetPipelineCacheData(device,compiled,&size,nullptr)!=VK_SUCCESS || size==compiled_before) return;
        std::string data(size,0);
        if(GetPipelineCacheData(device,compiled,&size,data.data())!=VK_SUCCESS) return;
        const auto next=compiled_file+".new";
        std::ofstream f(next,std::ios::binary);
        f.write(data.data(),std::streamsize(size));
        f.close();
        if(!f || std::rename(next.c_str(),compiled_file.c_str())) std::remove(next.c_str());
    }
    Device(const Device&)=delete;
    ~Device() {close();}

    // sizes: a kernel's counts are read from it (dispatch(..., Buffer, offset))
    Buffer buffer(size_t bytes,bool sizes=false) {
        require(bytes && bytes%4==0,"gpu: bad buffer size");
        Buffer b;
        b.size=bytes;
        b.handle=handle(bytes,sizes?VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT:0);
        const auto r=needs(b.handle);
        try {
            const auto p=take(r.size,memory_type(r.memoryTypeBits));
            b.memory=p.memory;
            b.data=p.data;
        } catch(...) {DestroyBuffer(device,b.handle,nullptr);throw;}
        buffers.push_back(b);
        check(BindBufferMemory(device,b.handle,b.memory,0),"binding memory");
        return b;
    }
    // A buffer that is only a range of addresses until bind() puts pieces of memory behind parts of it. A kernel must not
    // touch the rest.
    Buffer addresses(size_t bytes,size_t step) {
        Buffer b;
        b.size=bytes;
        b.handle=handle(bytes,0,VK_BUFFER_CREATE_SPARSE_BINDING_BIT|VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT);
        buffers.push_back(b);
        const auto r=needs(b.handle);
        require(step%r.alignment==0,"gpu: its memory comes in larger pieces than an expert group");
        return b;
    }
    Piece piece(const Buffer& of,size_t bytes) {
        const auto p=take(bytes,memory_type(needs(of.handle).memoryTypeBits));
        pieces.push_back(p.memory);
        return p;
    }
    void free(Piece& p) {
        std::erase(pieces,p.memory);
        FreeMemory(device,p.memory,nullptr);
        p={};
    }
    struct Bind {const Buffer* buffer; size_t at,bytes; VkDeviceMemory memory; size_t from;};   // no memory: takes it away
    void bind(std::span<const Bind> all) {
        require(!running,"gpu: busy");
        std::vector<VkSparseMemoryBind> parts;
        std::vector<VkSparseBufferMemoryBindInfo> infos;
        for(auto& b:all) parts.push_back({b.at,b.bytes,b.memory,b.from,0});
        for(size_t i=0;i<all.size();i++) infos.push_back({all[i].buffer->handle,1,&parts[i]});
        VkBindSparseInfo info{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
        info.bufferBindCount=uint32_t(infos.size());
        info.pBufferBinds=infos.data();
        check(ResetFences(device,1,&fence),"fence");
        check(QueueBindSparse(queue,1,&info,fence),"binding pieces");
        running=true;
        wait();
    }

    // uniforms: a bit for each binding that is a uniform buffer in the shader
    Kernel kernel(std::span<const uint32_t> code,uint32_t bindings,uint32_t push,uint32_t uniforms=0) {
        Kernel k;
        k.bindings=bindings;
        k.push=push;
        k.uniforms=uniforms;
        std::vector<VkDescriptorSetLayoutBinding> b;
        for(uint32_t i=0;i<bindings;i++) b.push_back({i,k.type(i),1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr});
        VkDescriptorSetLayoutCreateInfo s{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        s.bindingCount=bindings;
        s.pBindings=b.data();
        check(CreateDescriptorSetLayout(device,&s,nullptr,&k.set),"set layout");
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,push};
        VkPipelineLayoutCreateInfo l{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        l.setLayoutCount=1;
        l.pSetLayouts=&k.set;
        l.pushConstantRangeCount=push?1:0;
        l.pPushConstantRanges=&range;
        check(CreatePipelineLayout(device,&l,nullptr,&k.layout),"kernel layout");
        VkShaderModuleCreateInfo m{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        m.codeSize=code.size_bytes();
        m.pCode=code.data();
        VkShaderModule module{};
        check(CreateShaderModule(device,&m,nullptr,&module),"shader");
        VkComputePipelineCreateInfo p{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        p.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,nullptr,0,VK_SHADER_STAGE_COMPUTE_BIT,module,"main",nullptr};
        p.layout=k.layout;
        const auto r=CreateComputePipelines(device,compiled,1,&p,nullptr,&k.pipe);
        DestroyShaderModule(device,module,nullptr);
        check(r,"kernel");
        kernels.push_back(k);
        return k;
    }
    VkDescriptorSet set(const Kernel& k,std::initializer_list<Range> of) {
        require(of.size()==k.bindings,"gpu: wrong number of buffers");
        VkDescriptorSet s{};
        VkDescriptorSetAllocateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        info.descriptorSetCount=1;
        info.pSetLayouts=&k.set;
        if(!pools.empty()) info.descriptorPool=pools.back();
        if(pools.empty() || AllocateDescriptorSets(device,&info,&s)!=VK_SUCCESS) {
            const VkDescriptorPoolSize sizes[]={{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1024},{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,256}};
            VkDescriptorPoolCreateInfo p{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            p.maxSets=128;
            p.poolSizeCount=2;
            p.pPoolSizes=sizes;
            check(CreateDescriptorPool(device,&p,nullptr,&pools.emplace_back()),"descriptor pool");
            info.descriptorPool=pools.back();
            check(AllocateDescriptorSets(device,&info,&s),"descriptor set");
        }
        std::vector<VkDescriptorBufferInfo> b;
        std::vector<VkWriteDescriptorSet> w;
        for(auto& x:of) {
            require(x.bytes<=largest_binding,"this GPU cannot see a buffer of this size at once");
            b.push_back({x.buffer->handle,x.at,x.bytes});
        }
        for(uint32_t i=0;i<b.size();i++) {
            VkWriteDescriptorSet x{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            x.dstSet=s;
            x.dstBinding=i;
            x.descriptorCount=1;
            x.descriptorType=k.type(i);
            x.pBufferInfo=&b[i];
            w.push_back(x);
        }
        UpdateDescriptorSets(device,uint32_t(w.size()),w.data(),0,nullptr);
        return s;
    }

    // Recording. A command buffer starts by waiting for the writes of the one before it.
    VkCommandBuffer record() {
        VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        info.commandPool=commands;
        info.commandBufferCount=1;
        VkCommandBuffer c{};
        check(AllocateCommandBuffers(device,&info,&c),"command buffer");
        restart(c);
        return c;
    }
    void restart(VkCommandBuffer c) {
        const VkCommandBufferBeginInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(BeginCommandBuffer(c,&info),"recording");
        barrier(c);
    }
    // What was written before can be read after it: by kernels, as their sizes, and by the CPU once the fence is through.
    void barrier(VkCommandBuffer c) {
        VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        m.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
        m.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_UNIFORM_READ_BIT;
        CmdPipelineBarrier(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&m,0,nullptr,0,nullptr);
        if(marks) stamp(c,marks++);
    }
    void barrier_sizes(VkCommandBuffer c) {
        VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        m.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
        m.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_UNIFORM_READ_BIT|VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
        CmdPipelineBarrier(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                           0,1,&m,0,nullptr,0,nullptr);
        if(marks) stamp(c,marks++);
    }
    // Dispatches before it have read their sizes when a kernel after it writes them. It does not wait for their work.
    void before_sizes_change(VkCommandBuffer c) {
        CmdPipelineBarrier(c,VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,0,nullptr,0,nullptr,0,nullptr);
    }
    void use(VkCommandBuffer c,const Kernel& k,VkDescriptorSet s) {
        CmdBindPipeline(c,VK_PIPELINE_BIND_POINT_COMPUTE,k.pipe);
        CmdBindDescriptorSets(c,VK_PIPELINE_BIND_POINT_COMPUTE,k.layout,0,1,&s,0,nullptr);
    }
    template<class T> void push(VkCommandBuffer c,const Kernel& k,const T& value) {
        require(sizeof value==k.push,"gpu: wrong push constants");
        CmdPushConstants(c,k.layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof value,&value);
    }
    void dispatch(VkCommandBuffer c,uint32_t x,uint32_t y=1,uint32_t z=1) {CmdDispatch(c,x,y,z);}
    void dispatch(VkCommandBuffer c,const Buffer& sizes,size_t entry) {CmdDispatchIndirect(c,sizes.handle,entry*sizeof(VkDispatchIndirectCommand));}
    void stamp(VkCommandBuffer c,uint32_t i) {
        if(!i) CmdResetQueryPool(c,stamps,0,most_stamps);
        CmdWriteTimestamp(c,i?VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT:VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,stamps,i);
    }
    std::vector<double> milliseconds(uint32_t count) const {
        std::vector<uint64_t> t(count);
        check(GetQueryPoolResults(device,stamps,0,count,count*8,t.data(),8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"timestamps");
        std::vector<double> ms;
        for(auto x:t) ms.push_back(double(x-t[0])*double(tick)*1e-6);
        return ms;
    }
    double milliseconds(uint32_t from,uint32_t to) const {const auto t=milliseconds(to+1); return t[to]-t[from];}
    void finish(VkCommandBuffer c) {
        VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        m.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
        m.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        CmdPipelineBarrier(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&m,0,nullptr,0,nullptr);
        check(EndCommandBuffer(c),"recording");
    }
    void submit(std::span<const VkCommandBuffer> all) {
        require(!running,"gpu: busy");
        check(ResetFences(device,1,&fence),"fence");
        VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        info.commandBufferCount=uint32_t(all.size());
        info.pCommandBuffers=all.data();
        check(QueueSubmit(queue,1,&info,fence),"submission");
        running=true;
        ++submissions;
    }
    // Asked again and again for the first 40 ms: waking up from the driver's own wait takes longer.
    void wait() {
        if(!running) return;
        const auto start=std::chrono::steady_clock::now();
        VkResult r;
        while((r=GetFenceStatus(device,fence))==VK_NOT_READY && std::chrono::steady_clock::now()-start<std::chrono::milliseconds(40)) {
            const timespec nap{0,20000};
            nanosleep(&nap,nullptr);
        }
        if(r==VK_NOT_READY) r=WaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX);
        check(r,"waiting");
        running=false;
    }
};
}
