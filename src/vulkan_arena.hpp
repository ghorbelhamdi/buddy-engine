// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gguf.hpp"
#include <mutex>
#include <dlfcn.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

namespace buddy {
// Shared Vulkan device setup and optional host-side cache. Device memory is
// not guaranteed unswappable. Measure residency under load on the target.
class VulkanArena {
protected:
    uint32_t family=0;
    VkPhysicalDeviceMemoryProperties memory_types{};
    VkPhysicalDeviceLimits limits{};
    std::string device_name;
    bool hardware=false;
    void* loader=nullptr;
    VkInstance instance=VK_NULL_HANDLE;
    VkDevice device=VK_NULL_HANDLE;
    PFN_vkDestroyInstance destroy_instance=nullptr;
    PFN_vkDestroyDevice destroy_device=nullptr;
    PFN_vkAllocateMemory allocate_memory=nullptr;
    PFN_vkFreeMemory free_memory=nullptr;
    PFN_vkMapMemory map_memory=nullptr;
    PFN_vkUnmapMemory unmap_memory=nullptr;
    uint32_t type=UINT32_MAX;
    struct Chunk {VkDeviceMemory handle=VK_NULL_HANDLE; void* data=nullptr;};
    std::vector<Chunk> chunks;
    size_t slots=0,stride=0,per_chunk=0,allocated=0;
    std::mutex lock;
    template<class P> P symbol(const char* name) {
        auto fn=reinterpret_cast<P>(dlsym(loader,name));
        require(fn!=nullptr,"missing Vulkan 1.0 entry point");
        return fn;
    }
public:
    VulkanArena()=default;
    VulkanArena(const VulkanArena&)=delete;
    ~VulkanArena() {
        for(auto& c:chunks) {
            if(c.data) unmap_memory(device,c.handle);
            if(c.handle) free_memory(device,c.handle,nullptr);
        }
        if(device) destroy_device(device,nullptr);
        if(instance) destroy_instance(instance,nullptr);
        if(loader) dlclose(loader);
    }
    void init(size_t count,size_t step,bool compute=false) {
        slots=count; stride=step;
        per_chunk=std::max(size_t(1),(32u<<20)/stride);
        chunks.resize((slots+per_chunk-1)/per_chunk);
#ifdef __ANDROID__
        loader=dlopen("libvulkan.so",RTLD_NOW|RTLD_LOCAL);
#else
        loader=dlopen("libvulkan.so.1",RTLD_NOW|RTLD_LOCAL);
#endif
        require(loader!=nullptr,"Vulkan loader unavailable");
        destroy_instance=symbol<PFN_vkDestroyInstance>("vkDestroyInstance");
        destroy_device=symbol<PFN_vkDestroyDevice>("vkDestroyDevice");
        allocate_memory=symbol<PFN_vkAllocateMemory>("vkAllocateMemory");
        free_memory=symbol<PFN_vkFreeMemory>("vkFreeMemory");
        map_memory=symbol<PFN_vkMapMemory>("vkMapMemory");
        unmap_memory=symbol<PFN_vkUnmapMemory>("vkUnmapMemory");
        VkInstanceCreateInfo ci{};
        ci.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        auto create=symbol<PFN_vkCreateInstance>("vkCreateInstance");
        require(create(&ci,nullptr,&instance)==VK_SUCCESS,"cannot create Vulkan instance");
        auto enumerate=symbol<PFN_vkEnumeratePhysicalDevices>("vkEnumeratePhysicalDevices");
        uint32_t n=0;
        require(enumerate(instance,&n,nullptr)==VK_SUCCESS && n,"no Vulkan devices");
        std::vector<VkPhysicalDevice> devices(n);
        require(enumerate(instance,&n,devices.data())==VK_SUCCESS,"device enumeration failed");
        auto memory=symbol<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties");
        auto queues=symbol<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");
        auto properties=symbol<PFN_vkGetPhysicalDeviceProperties>("vkGetPhysicalDeviceProperties");
        auto create_device=symbol<PFN_vkCreateDevice>("vkCreateDevice");
        for(auto gpu:devices) {
            VkPhysicalDeviceProperties props{};
            properties(gpu,&props);
            if(props.limits.maxMemoryAllocationCount<chunks.size()) continue;
            VkPhysicalDeviceMemoryProperties mem{};
            memory(gpu,&mem);
            uint32_t qn=0;
            queues(gpu,&qn,nullptr);
            if(!qn) continue;
            std::vector<VkQueueFamilyProperties> families(qn);
            queues(gpu,&qn,families.data());
            for(uint32_t i=0;i<mem.memoryTypeCount;++i) {
                auto m=mem.memoryTypes[i];
                constexpr auto required=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
                if(!compute && ((m.propertyFlags&required)!=required || mem.memoryHeaps[m.heapIndex].size<count*step)) continue;
                float priority=0.5f;
                VkDeviceQueueCreateInfo q{};
                q.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
                q.queueCount=1; q.pQueuePriorities=&priority;
                while(q.queueFamilyIndex<qn) {
                    auto f=families[q.queueFamilyIndex];
                    if(f.queueCount && (!compute || (f.queueFlags&VK_QUEUE_COMPUTE_BIT))) break;
                    ++q.queueFamilyIndex;
                }
                if(q.queueFamilyIndex==qn) continue;
                VkDeviceCreateInfo dc{};
                dc.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
                dc.queueCreateInfoCount=1; dc.pQueueCreateInfos=&q;
                VkDevice candidate=VK_NULL_HANDLE;
                if(create_device(gpu,&dc,nullptr,&candidate)!=VK_SUCCESS) continue;
                type=i;device=candidate;
                family=q.queueFamilyIndex; memory_types=mem; limits=props.limits;
                device_name=props.deviceName;
                hardware=props.deviceType==VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                         props.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
                return;
            }
        }
        throw std::runtime_error(compute?"no Vulkan compute queue":"no usable host-cached Vulkan heap for this budget");
    }
    uint8_t* at(size_t index) {
        std::lock_guard guard(lock);
        size_t group=index/per_chunk;
        auto& c=chunks.at(group);
        if(!c.data) {
            VkMemoryAllocateInfo req{};
            req.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            req.allocationSize=std::min(per_chunk,slots-group*per_chunk)*stride;
            req.memoryTypeIndex=type;
            VkDeviceMemory block=VK_NULL_HANDLE;
            require(allocate_memory(device,&req,nullptr,&block)==VK_SUCCESS,"Vulkan allocation failed");
            c.handle=block;
            void* ptr=nullptr;
            require(map_memory(device,block,0,req.allocationSize,0,&ptr)==VK_SUCCESS,"Vulkan map failed");
            c.data=ptr; allocated+=req.allocationSize;
        }
        return static_cast<uint8_t*>(c.data)+(index%per_chunk)*stride;
    }
    size_t allocated_bytes() const {return allocated;}
};
}
