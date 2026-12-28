// SPDX-License-Identifier: Apache-2.0
// GPU time of one routed expert for each row layout of shaders/moe_layout.glsl, on synthetic weights: gate + up,
// h quantization (plain and rotated), down, whole layers of eight routes, and the prompt kernels. Every kernel's output is
// checked against a scalar CPU computation from the same codes. Weights sit in the memory type the expert cache uses and
// consecutive dispatches read different experts, so they come from memory rather than from the GPU's caches. The layouts
// take turns within every repetition, so a clock change hits all of them alike. No model files needed.
// Build and run: tests/gpu_layout_bench.sh [reps] [experts per layout]
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

static void ck(VkResult r, const char* what) { if (r != VK_SUCCESS) { fprintf(stderr, "%s failed: %d\n", what, int(r)); exit(1); } }
static void need(bool ok, const char* what) { if (!ok) { fprintf(stderr, "FAILED: %s\n", what); exit(1); } }

struct Buf { VkBuffer b{}; VkDeviceMemory m{}; uint8_t* p{}; size_t n{}; template<class T> T* as() const { return reinterpret_cast<T*>(p); } };
struct Pipe { VkDescriptorSetLayout dsl{}; VkPipelineLayout pl{}; VkPipeline pipe{}; VkDescriptorSet set{}; uint32_t push = 0; };

struct Gpu {
    VkInstance inst{}; VkPhysicalDevice pd{}; VkDevice dev{}; VkQueue q{}; uint32_t qi = 0; float tick = 1;
    VkPhysicalDeviceMemoryProperties mp{}; VkDescriptorPool pool{}; VkCommandPool cp{}; VkQueryPool queries{};
    Gpu() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
        ck(vkCreateInstance(&ici, nullptr, &inst), "instance");
        uint32_t n = 1; vkEnumeratePhysicalDevices(inst, &n, &pd); need(pd != VK_NULL_HANDLE, "no Vulkan device");
        VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(pd, &pr); tick = pr.limits.timestampPeriod;
        printf("device %s, timestamp tick %.2f ns\n", pr.deviceName, tick);
        need(pr.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU, "software renderer: preload the system Vulkan loader");
        uint32_t qn = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qf(qn); vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qf.data());
        while (qi < qn && !(qf[qi].queueFlags & VK_QUEUE_COMPUTE_BIT)) qi++;
        float prio = 1; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex = qi; qci.queueCount = 1; qci.pQueuePriorities = &prio;
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; f13.shaderIntegerDotProduct = VK_TRUE;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.pNext = &f13; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        ck(vkCreateDevice(pd, &dci, nullptr, &dev), "device"); vkGetDeviceQueue(dev, qi, 0, &q); vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 768};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 96; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
        ck(vkCreateDescriptorPool(dev, &dpi, nullptr, &pool), "pool");
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci.queueFamilyIndex = qi;
        ck(vkCreateCommandPool(dev, &cpci, nullptr, &cp), "command pool");
        VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 2;
        ck(vkCreateQueryPool(dev, &qpi, nullptr, &queries), "queries");
    }
    Buf make(size_t bytes) {
        Buf b; b.n = bytes;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bci.size = bytes; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        ck(vkCreateBuffer(dev, &bci, nullptr, &b.b), "buffer");
        VkMemoryRequirements req; vkGetBufferMemoryRequirements(dev, b.b, &req);
        const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        uint32_t t = 0; for (; t < mp.memoryTypeCount; t++) if ((req.memoryTypeBits >> t & 1) && (mp.memoryTypes[t].propertyFlags & want) == want) break;
        need(t < mp.memoryTypeCount, "no cached host-visible memory");
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize = req.size; mai.memoryTypeIndex = t;
        ck(vkAllocateMemory(dev, &mai, nullptr, &b.m), "memory"); vkBindBufferMemory(dev, b.b, b.m, 0);
        ck(vkMapMemory(dev, b.m, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&b.p)), "map"); std::memset(b.p, 0, bytes);
        return b;
    }
    Pipe pipe(const std::string& path, std::vector<Buf> bufs, uint32_t push) {
        std::ifstream f(path, std::ios::binary); std::vector<char> spv((std::istreambuf_iterator<char>(f)), {}); need(spv.size() > 100, path.c_str());
        Pipe p; p.push = push;
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize = spv.size(); smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
        VkShaderModule sm; ck(vkCreateShaderModule(dev, &smi, nullptr, &sm), "shader");
        std::vector<VkDescriptorSetLayoutBinding> b;
        for (uint32_t i = 0; i < bufs.size(); i++) b.push_back({i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dl.bindingCount = uint32_t(b.size()); dl.pBindings = b.data();
        ck(vkCreateDescriptorSetLayout(dev, &dl, nullptr, &p.dsl), "set layout");
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &p.dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
        ck(vkCreatePipelineLayout(dev, &pli, nullptr, &p.pl), "pipeline layout");
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr}; cpi.layout = p.pl;
        ck(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &p.pipe), "pipeline");
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dai.descriptorPool = pool; dai.descriptorSetCount = 1; dai.pSetLayouts = &p.dsl;
        ck(vkAllocateDescriptorSets(dev, &dai, &p.set), "set");
        for (uint32_t i = 0; i < bufs.size(); i++) {
            VkDescriptorBufferInfo dbi{bufs[i].b, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; w.dstSet = p.set; w.dstBinding = i; w.descriptorCount = 1; w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo = &dbi;
            vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
        }
        return p;
    }
    // GPU time in microseconds of what `body` records
    double run(const std::function<void(VkCommandBuffer)>& body) {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ai.commandPool = cp; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VkCommandBuffer c; ck(vkAllocateCommandBuffers(dev, &ai, &c), "command buffer");
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; vkBeginCommandBuffer(c, &bi);
        vkCmdResetQueryPool(c, queries, 0, 2);
        vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries, 0);
        body(c);
        vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, 1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        ck(vkEndCommandBuffer(c), "end");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &c;
        ck(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE), "submit"); ck(vkQueueWaitIdle(q), "wait");
        uint64_t t[2]; ck(vkGetQueryPoolResults(dev, queries, 0, 2, 16, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "timestamps");
        vkFreeCommandBuffers(dev, cp, 1, &c);
        return double(t[1] - t[0]) * tick / 1000;
    }
};
static void barrier(VkCommandBuffer c) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}
static void use(VkCommandBuffer c, const Pipe& p) {
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe); vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &p.set, 0, nullptr);
}
static void go(VkCommandBuffer c, const Pipe& p, const void* push, uint32_t x, uint32_t y = 1) {
    vkCmdPushConstants(c, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.push, push); vkCmdDispatch(c, x, y, 1);
}

// ---- layouts: writers for synthetic matrices --------------------------------------------------------------------
enum { BLOCK2, PLANE2H, PLANE2, PLANE3, TRIT, TERN2, FIVE, LAYOUTS };
static const char* names[LAYOUTS] = {"block2", "plane2h", "plane2", "plane3", "trit", "tern2", "five"};
static int levels(int f) { return f <= PLANE2 ? 4 : f <= TERN2 ? 3 : 5; }
static float value(int f, int code) { return f <= PLANE2 ? 2.f * code - 3 : f <= TERN2 ? code - 1.f : code - 2.f; }
static size_t row_bytes(int f, size_t cols) {
    const size_t b = cols / 64;
    switch (f) { case BLOCK2: case FIVE: return 20 * b; case PLANE2H: return 18 * b; case PLANE2: return 17 * b; case TERN2: return 16 * b + b / 2; default: return b / 8 * 108; }
}
static float half_value(uint16_t h) { return std::ldexp(float((h & 1023) + 1024), int(h >> 10) - 25); }   // normal, positive
static float small_value(int k) { return k ? std::ldexp(float(32 + k % 32), k / 32 - 14) : 0.f; }
static float log_value(int k) { return k ? float(std::exp2((k - 328) / 32.0)) : 0.f; }
// a byte of n digits of base 3, first digit most significant: the smallest fraction of 256 that is not below q / 3^n
static uint8_t trits(const uint8_t* u, int n, int step) { int q = 0, d = 1; for (int i = 0; i < n; i++) { q = 3 * q + u[i * step]; d *= 3; } return uint8_t((256 * q + d - 1) / d); }

struct Matrix { std::vector<uint8_t> code; std::vector<float> scale; };   // code per weight, scale per 64
static void row(int f, std::mt19937& rng, size_t cols, uint8_t* u, float* s, uint8_t* out) {
    const size_t blocks = cols / 64;
    for (size_t i = 0; i < cols; i++) u[i] = uint8_t(rng() % uint32_t(levels(f)));
    std::memset(out, 0, row_bytes(f, cols));
    auto log_code = [&] { return uint8_t(110 + rng() % 90); };
    auto half_code = [&] { return uint16_t((7 + rng() % 5) << 10 | (rng() & 1023)); };   // 2^-8 .. 2^-3
    auto plain = [&](size_t at, size_t b) { for (int i = 0; i < 64; i++) out[at + i % 16] |= uint8_t(u[b * 64 + i] << (2 * (i / 16))); };
    if (f == BLOCK2) for (size_t b = 0; b < blocks; b++) { s[b] = 0.003f * float(1 + rng() % 30); std::memcpy(out + 20 * b, &s[b], 4); plain(20 * b + 4, b); }
    if (f == PLANE2H) for (size_t b = 0; b < blocks; b++) { uint16_t h = half_code(); s[b] = half_value(h); std::memcpy(out + 2 * b, &h, 2); plain(2 * blocks + 16 * b, b); }
    if (f == PLANE2) for (size_t b = 0; b < blocks; b++) { out[b] = rng() % 50 ? log_code() : 0; s[b] = small_value(out[b]); plain(blocks + 16 * b, b); }
    if (f == TERN2) for (size_t b = 0; b < blocks; b++) { if (b % 2 == 0) out[b / 2] = log_code(); s[b] = log_value(out[b / 2]); plain(blocks / 2 + 16 * b, b); }
    if (f == PLANE3) for (size_t b = 0; b < blocks; b++) {
        if (b % 2 == 0) out[b / 2] = log_code();
        s[b] = log_value(out[b / 2]);
        for (size_t w = 0; w < 3; w++) for (size_t l = 0; l < 4; l++) out[blocks / 2 + 12 * b + 4 * w + l] = trits(u + 64 * b + 20 * w + l, 5, 4);
        if (b % 4 == 0) for (size_t l = 0; l < 4; l++) out[blocks / 2 + 12 * blocks + b + l] = trits(u + 64 * b + 60 + l, 4, 64);
    }
    if (f == TRIT) for (size_t B = 0; B < blocks / 8; B++) for (size_t p = 0; p < 4; p++) {
        uint8_t* o = out + 108 * B; const uint8_t* v = u + 512 * B + 128 * p;
        o[p] = log_code(); s[8 * B + 2 * p] = s[8 * B + 2 * p + 1] = log_value(o[p]);
        uint8_t* qs = o + 12 + 24 * p;
        for (size_t c = 0; c < 4; c++) {
            for (size_t l = 0; l < 4; l++) qs[4 * c + l] = trits(v + 32 * c + l, 5, 4);
            for (size_t l = 0; l < 2; l++) { uint8_t t[5]; std::memcpy(t, v + 32 * c + 20 + 4 * l, 4); t[4] = v[32 * c + 28 + l]; qs[16 + 2 * c + l] = trits(t, 5, 1); }
        }
        for (size_t h = 0; h < 2; h++) { const uint8_t t[4] = {v[64 * h + 30], v[64 * h + 31], v[64 * h + 62], v[64 * h + 63]}; o[4 + 2 * p + h] = trits(t, 4, 1); }
    }
    if (f == FIVE) for (size_t B = 0; B < blocks / 2; B++) {
        uint8_t* o = out + 40 * B; const uint8_t* v = u + 128 * B; uint64_t rest = 0;
        for (size_t c = 0; c < 4; c++) for (size_t j = 0; j < 4; j++) {
            const uint8_t* w = v + 32 * c + j;
            auto three = [&](size_t at) { return (128 * (25 * w[at] + 5 * w[at + 4] + w[at + 8]) + 124) / 125; };
            const int pair = (32 * (5 * w[24] + w[28]) + 24) / 25;
            o[8 * c + j] = uint8_t(three(0) << 1 | (pair & 1)); o[8 * c + 4 + j] = uint8_t(three(12) << 1 | (pair >> 1 & 1));
            rest |= uint64_t(pair >> 2) << (12 * c + 3 * j);
        }
        std::memcpy(o + 32, &rest, 6); const uint16_t h = half_code(); std::memcpy(o + 38, &h, 2); s[2 * B] = s[2 * B + 1] = half_value(h);
    }
}

static constexpr size_t GR = 512, GC = 2048, DR = 2048, DC = 512, KIND = 3;   // KIND: different experts; the rest repeat them at their own addresses
struct Experts { Matrix m[KIND][3]; Buf w; size_t matrix = 0, stride = 0; };
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(int argc, char** argv) {
    need(argc > 1, "usage: gpu_layout_bench SPV_DIR [reps=30] [experts=48]");
    const std::string dir = argv[1]; const int reps = argc > 2 ? atoi(argv[2]) : 30;
    const uint32_t N = argc > 3 ? uint32_t(atoi(argv[3])) : 48; need(N >= 16 && N <= 128 && N % 16 == 0, "experts: 16 .. 128, a multiple of 16");
    Gpu g; std::mt19937 rng(7);
    Buf x = g.make(8 * GC), xs = g.make(8 * 32 * 4), xsum = g.make(8 * 32 * 4), h = g.make(N * GR * 4), hq = g.make(N * GR), hs = g.make(N * 8 * 4), hsum = g.make(N * 8 * 4);
    Buf spans = g.make(64), parts = g.make(N * DR * 4), y = g.make(8 * DR * 4), list = g.make(N * 4), table = g.make(N * 32);
    std::normal_distribution<float> gauss;
    for (size_t b = 0; b < 8 * 32; b++) {
        float v[64], peak = 0; int sum = 0; for (float& a : v) { a = gauss(rng); peak = std::max(peak, std::abs(a)); }
        for (int i = 0; i < 64; i++) { int q = int(std::lround(v[i] / (peak / 127))); x.as<int8_t>()[b * 64 + size_t(i)] = int8_t(q); sum += q; }
        xs.as<float>()[b] = peak / 127 * 0.05f; xsum.as<int>()[b] = sum;
    }
    std::vector<Experts> ex(LAYOUTS);
    size_t total = 0;
    for (int f = 0; f < LAYOUTS; f++) {
        auto& e = ex[size_t(f)]; e.matrix = GR * row_bytes(f, GC); need(e.matrix == DR * row_bytes(f, DC) && e.matrix % 4096 == 0, "matrix bytes");
        e.stride = 3 * e.matrix; e.w = g.make(e.stride * N); total += e.w.n;
        std::vector<std::thread> pool;
        for (size_t k = 0; k < KIND; k++) pool.emplace_back([&, k, f] {
            std::mt19937 r(uint32_t(100 * f) + uint32_t(k));
            for (size_t part = 0; part < 3; part++) {
                const size_t rows = part == 2 ? DR : GR, cols = part == 2 ? DC : GC; auto& m = e.m[k][part];
                m.code.resize(rows * cols); m.scale.resize(rows * cols / 64);
                for (size_t i = 0; i < rows; i++) row(f, r, cols, &m.code[i * cols], &m.scale[i * cols / 64], e.w.p + k * e.stride + part * e.matrix + i * row_bytes(f, cols));
            }
        });
        for (auto& t : pool) t.join();
        for (size_t k = KIND; k < N; k++) std::memcpy(e.w.p + k * e.stride, e.w.p + (k % KIND) * e.stride, e.stride);
    }
    printf("%.0f MB of weights, %u experts a layout, %d repetitions\n", double(total) / 1e6, N, reps);
    // every layout's experts lie at the same places counted in experts; the table is written per layout before a run
    auto place = [&](int gate, int down) {
        auto* t = table.as<uint32_t>(); const auto &a = ex[size_t(gate)], &d = ex[size_t(down)];
        for (uint32_t s = 0; s < N; s++) {
            const size_t e = (s * 7) % N; const float coeff = 0.125f;
            uint32_t v[8] = {0, uint32_t(e * a.stride / 4), 0, uint32_t((e * a.stride + a.matrix) / 4), 0, uint32_t((e * d.stride + 2 * d.matrix) / 4), s % 8, 0};
            std::memcpy(&v[7], &coeff, 4); std::memcpy(t + 8 * s, v, 32);
        }
    };
    auto kind = [&](uint32_t s) { return size_t((s * 7) % N) % KIND; };
    struct Kernel { Pipe gate, down, gate2, down2, gate_group, down_group; uint32_t gx, dx; };
    std::map<std::string, std::pair<int, Kernel>> kernels; std::vector<std::string> order;
    const uint32_t lg = getenv("LPR") ? uint32_t(atoi(getenv("LPR"))) : 4;
    auto add = [&](const std::string& name, int f, const std::string& suffix, bool one_shader) {
        const Buf& w = ex[size_t(f)].w; Kernel k;
        k.gate = g.pipe(dir + "/gate" + suffix, {table, table, x, xs, xsum, h, w}, 16); k.gate2 = one_shader ? k.gate : g.pipe(dir + "/gate2" + suffix, {table, table, x, xs, xsum, h, w}, 16); k.gx = uint32_t(GR) / (64 / lg);
        k.down = g.pipe(dir + "/down" + suffix, {table, table, hq, hs, hsum, spans, parts, w}, 16); k.down2 = one_shader ? k.down : g.pipe(dir + "/down2" + suffix, {table, table, hq, hs, hsum, spans, parts, w}, 16); k.dx = uint32_t(DR) / 32;
        k.gate_group = g.pipe(dir + "/gate_group" + suffix, {list, x, xs, xsum, h, w}, 24); k.down_group = g.pipe(dir + "/down_group" + suffix, {list, hq, hs, hsum, parts, w}, 24);
        kernels[name] = {f, k}; order.push_back(name);
    };
    add("today", BLOCK2, "_today.spv", true);
    for (int f = 0; f < LAYOUTS; f++) { const std::string s = "_" + std::to_string(f) + ".spv"; add(names[f], f, s, false); }
    Pipe quant = g.pipe(dir + "/quant.spv", {h, hq, hs, hsum}, 8), rotate = g.pipe(dir + "/quant_rotate.spv", {h, hq, hs, hsum}, 72), sum = g.pipe(dir + "/sum.spv", {table, spans, parts, y}, 8);
    struct { uint32_t rows = 512, blocks = 8, signs[16]; } turn; for (auto& s : turn.signs) s = rng();

    auto gates = [&](VkCommandBuffer c, const Kernel& k, uint32_t first, uint32_t count, uint32_t pair) {
        const Pipe& q = pair ? k.gate2 : k.gate; use(c, q); for (uint32_t s = first; s < first + count; s++) { uint32_t p[4] = {512, 32, s, pair ? s + pair : ~0u}; go(c, q, p, k.gx); }
    };
    auto downs = [&](VkCommandBuffer c, const Kernel& k, uint32_t first, uint32_t count, uint32_t pair) {
        const Pipe& q = pair ? k.down2 : k.down; use(c, q); for (uint32_t s = first; s < first + count; s++) { uint32_t p[4] = {2048, 8, s, pair ? s + pair : ~0u}; go(c, q, p, k.dx); }
    };
    auto quants = [&](VkCommandBuffer c, bool turned) { uint32_t p[2] = {512, 8}; if (turned) { use(c, rotate); go(c, rotate, &turn, N); } else { use(c, quant); go(c, quant, p, 8, N); } };

    const double limit = getenv("LIMIT") ? atof(getenv("LIMIT")) : 2e-5;
    // ---- correctness: scalar arithmetic on the codes, for the first three slots (all three kinds) ----
    auto dot_row = [&](int f, const Matrix& m, size_t r, size_t cols, const int8_t* q, const float* qs) {
        double t = 0; for (size_t b = 0; b < cols / 64; b++) { double d = 0; for (size_t i = 0; i < 64; i++) d += double(value(f, m.code[r * cols + 64 * b + i])) * q[64 * b + i]; t += d * m.scale[r * cols / 64 + b] * qs[b]; } return t;
    };
    auto expect_h = [&](int f, uint32_t s, uint32_t col, const char* who) {
        const auto& e = ex[size_t(f)].m[kind(s)]; double worst = 0, norm = 0;
        const float* got = h.as<float>() + s * GR;
        for (size_t r = 0; r < GR; r++) {
            const double a = dot_row(f, e[0], r, GC, x.as<int8_t>() + col * GC, xs.as<float>() + col * 32), b = dot_row(f, e[1], r, GC, x.as<int8_t>() + col * GC, xs.as<float>() + col * 32);
            const double v = b * a / (1 + std::exp(-a)); worst = std::max(worst, std::abs(v - got[r])); norm = std::max(norm, std::abs(v));
        }
        if (!(norm > 0 && worst / norm < limit)) { fprintf(stderr, "FAILED: %s %s h slot %u: %.2e\n", who, names[f], s, worst / norm); exit(1); }
        return worst / norm;
    };
    auto expect_part = [&](int f, uint32_t s, uint32_t input, const char* who) {
        const auto& e = ex[size_t(f)].m[kind(s)]; double worst = 0, norm = 0;
        for (size_t r = 0; r < DR; r++) { const double v = dot_row(f, e[2], r, DC, hq.as<int8_t>() + input * GR, hs.as<float>() + input * 8); worst = std::max(worst, std::abs(v - parts.as<float>()[input * DR + r])); norm = std::max(norm, std::abs(v)); }
        if (!(norm > 0 && worst / norm < limit)) { fprintf(stderr, "FAILED: %s %s down slot %u: %.2e\n", who, names[f], s, worst / norm); exit(1); }
        return worst / norm;
    };
    auto group = [&](VkCommandBuffer c, const Pipe& k, int f, uint32_t tokens, bool down) {   // each expert over `tokens` of the N routes
        const auto& e = ex[size_t(f)]; use(c, k);
        for (uint32_t i = 0; i < N / 4; i++) {
            const uint32_t at = uint32_t(((i * 7) % N) * e.stride / 4), n = uint32_t(e.matrix / 4);
            uint32_t p[6] = {down ? 2048u : 512u, down ? 8u : 32u, (i * tokens) % N, tokens, down ? at + 2 * n : at, down ? 0 : at + n};
            go(c, k, p, down ? 16 : 4, (tokens + 3) / 4);
        }
    };
    // list: route = token * 8 + rank with token < 8 and route < N, so every route has its own output
    for (uint32_t i = 0; i < N; i++) list.as<uint32_t>()[i] = (i * 5) % std::min(N, 64u);
    for (const auto& name : order) {
        const auto& [f, k] = kernels[name]; place(f, f); double worst = 0;
        std::memset(h.p, 0, h.n); std::memset(parts.p, 0, parts.n);
        g.run([&](VkCommandBuffer c) { gates(c, k, 0, N, 0); barrier(c); quants(c, false); barrier(c); downs(c, k, 0, N, 0); });
        for (uint32_t s = 0; s < 3; s++) worst = std::max({worst, expect_h(f, s, s % 8, "single"), expect_part(f, s, s, "single")});
        std::memset(h.p, 0, h.n); std::memset(parts.p, 0, parts.n);
        g.run([&](VkCommandBuffer c) { gates(c, k, 0, 1, 3); barrier(c); quants(c, false); barrier(c); downs(c, k, 0, 1, 3); });   // slot 0's expert for slot 3's column too
        { const float* a = h.as<float>() + 3 * GR; std::vector<float> keep(a, a + GR); std::memcpy(h.p, keep.data(), GR * 4); worst = std::max(worst, expect_h(f, 0, 3, "pair")); worst = std::max(worst, expect_part(f, 0, 3, "pair")); }
        std::memset(h.p, 0, h.n); std::memset(parts.p, 0, parts.n);
        g.run([&](VkCommandBuffer c) { group(c, k.gate_group, f, 4, false); });
        { const uint32_t r = list.as<uint32_t>()[0]; const float* a = h.as<float>() + r * GR; std::vector<float> keep(a, a + GR); std::memcpy(h.p, keep.data(), GR * 4); worst = std::max(worst, expect_h(f, 0, r / 8, "group")); }
        g.run([&](VkCommandBuffer c) { quants(c, false); barrier(c); group(c, k.down_group, f, 4, true); });
        worst = std::max(worst, expect_part(f, 0, list.as<uint32_t>()[0], "group"));
        printf("  %-8s single, pair, prompt outputs match the CPU, worst difference %.1e of the largest value\n", name.c_str(), worst);
    }
    {   // the rotating quantizer against a direct sum over 512 x 512 signs
        for (size_t i = 0; i < N * GR; i++) h.as<float>()[i] = gauss(rng);
        const std::vector<float> before(h.as<float>(), h.as<float>() + N * GR);
        g.run([&](VkCommandBuffer c) { quants(c, true); });
        double worst = 0; int off = 0;
        for (uint32_t s = 0; s < 4; s++) for (size_t b = 0; b < 8; b++) {
            double v[64], peak = 0; int total8 = 0;
            for (size_t i = 0; i < 64; i++) {
                double t = 0; for (size_t j = 0; j < 512; j++) { double a = before[s * GR + j]; if (turn.signs[j / 32] >> (j % 32) & 1) a = -a; t += std::popcount((64 * b + i) & j) & 1 ? -a : a; }
                v[i] = t / std::sqrt(512.0); peak = std::max(peak, std::abs(v[i]));
            }
            const double scale = hs.as<float>()[s * 8 + b]; worst = std::max(worst, std::abs(scale * 127 / peak - 1));
            for (size_t i = 0; i < 64; i++) { const int q = hq.as<int8_t>()[s * GR + 64 * b + i]; total8 += q; need(std::abs(q * scale - v[i]) < scale * 0.501, "rotated value"); off += q != int(std::lround(v[i] / (peak / 127))); }
            need(total8 == hsum.as<int>()[s * 8 + b], "rotated sum");
        }
        need(worst < 1e-5 && off <= 4 && !std::memcmp(before.data(), h.p, h.n), "rotating quantizer");
        printf("  rotating quantizer matches a direct sum: scale %.1e, %d of 2048 values round the other way, h unchanged\n", worst, off);
    }
    // ---- timing ----
    const uint32_t tokens = getenv("TOKENS") ? uint32_t(atoi(getenv("TOKENS"))) : 4; need(tokens && N % tokens == 0, "TOKENS must divide the experts");
    std::map<std::string, std::vector<double>> t;
    struct Mix { const char* name; const char* gate; const char* gate_hi; const char* down; bool turned; };   // gate_hi: two of the eight routes when given
    const Mix mixes[] = {{"layer today", "today", nullptr, "today", false}, {"layer plane2h", "plane2h", nullptr, "plane2h", false}, {"layer plane2", "plane2", nullptr, "plane2", false},
        {"layer trit/five/five", "trit", "five", "five", true}, {"layer plane3/five/five", "plane3", "five", "five", true}, {"layer trit/plane2/plane2", "trit", "plane2", "plane2", false}, {"layer plane3/plane2/plane2", "plane3", "plane2", "plane2", false}, {"layer tern2/plane2/plane2", "tern2", "plane2", "plane2", false}};
    // the gate/up sets of a mixed layer need both layouts' places: slots 6 and 7 of each layer get the second layout's
    auto place_mix = [&](const Mix& m) {
        const int a = kernels[m.gate].first, d = kernels[m.down].first; place(a, d);
        if (m.gate_hi) { const auto& e2 = ex[size_t(kernels[m.gate_hi].first)]; for (uint32_t s = 0; s < N; s++) if (s % 8 >= 6) { const size_t e = (s * 7) % N; table.as<uint32_t>()[8 * s + 1] = uint32_t(e * e2.stride / 4); table.as<uint32_t>()[8 * s + 3] = uint32_t((e * e2.stride + e2.matrix) / 4); } }
    };
    for (int r = -2; r < reps; r++) {   // two warm-up rounds
        auto keep = [&](const std::string& what, double us, double per) { if (r >= 0) t[what].push_back(us / per); };
        for (size_t i = 0; i < order.size(); i++) {
            const auto& name = order[(i + size_t(r + 2)) % order.size()]; const auto& [f, k] = kernels[name]; place(f, f);
            keep(name + " gate", g.run([&](VkCommandBuffer c) { gates(c, k, 0, N, 0); }), N);
            keep(name + " down", g.run([&](VkCommandBuffer c) { downs(c, k, 0, N, 0); }), N);
            keep(name + " gate2", g.run([&](VkCommandBuffer c) { gates(c, k, 0, N / 2, N / 2); }), N / 2);
            keep(name + " down2", g.run([&](VkCommandBuffer c) { downs(c, k, 0, N / 2, N / 2); }), N / 2);
            keep(name + " ggroup", g.run([&](VkCommandBuffer c) { group(c, k.gate_group, f, tokens, false); }), N / 4 * tokens);
            keep(name + " dgroup", g.run([&](VkCommandBuffer c) { group(c, k.down_group, f, tokens, true); }), N / 4 * tokens);
        }
        keep("quant", g.run([&](VkCommandBuffer c) { quants(c, false); }), N); keep("quant rotate", g.run([&](VkCommandBuffer c) { quants(c, true); }), N);
        for (const auto& m : mixes) {
            place_mix(m); const Kernel &a = kernels[m.gate].second, &b = kernels[m.gate_hi ? m.gate_hi : m.gate].second, &d = kernels[m.down].second;
            keep(m.name, g.run([&](VkCommandBuffer c) {
                for (uint32_t s = 0; s < N; s += 8) {
                    barrier(c); if (m.gate_hi) { gates(c, a, s, 6, 0); gates(c, b, s + 6, 2, 0); } else gates(c, a, s, 8, 0);
                    barrier(c);
                    if (m.turned) { use(c, rotate); go(c, rotate, &turn, 8); } else { uint32_t p[2] = {512, 8}; use(c, quant); go(c, quant, p, 8, 8); }   // (slots 0..7: only the time matters)
                    barrier(c); downs(c, d, s, 8, 0); barrier(c);
                    use(c, sum); uint32_t p[2] = {2048, 0}; go(c, sum, p, 8);
                }
            }), N / 8);
        }
    }
    auto med = [&](const std::string& n) { return median(t.at(n)); };
    auto low = [&](const std::string& n) { return *std::min_element(t.at(n).begin(), t.at(n).end()); };
    printf("\nGPU microseconds a route, median (minimum); prompt kernels: %u tokens an expert\n%-9s %9s %16s %16s %16s %16s %16s %16s\n", tokens, "layout", "matrix", "gate+up", "down", "gate+up 2 col", "down 2 col", "gate+up prompt", "down prompt");
    for (const auto& n : order) {
        printf("%-9s %9zu", n.c_str(), ex[size_t(kernels[n].first)].matrix);
        for (const char* w : {" gate", " down", " gate2", " down2", " ggroup", " dgroup"}) printf("    %5.2f (%5.2f)", med(n + w), low(n + w));
        printf("\n");
    }
    printf("\nh quantization a route: plain %.2f (%.2f), rotated %.2f (%.2f)\n", med("quant"), low("quant"), med("quant rotate"), low("quant rotate"));
    printf("\neight routes of one column with barriers and sum, microseconds a layer, median (minimum); the second gate/up layout has 2 of 8 routes\n");
    for (const auto& m : mixes) printf("%-28s %7.1f (%7.1f)  %+6.1f%%\n", m.name, med(m.name), low(m.name), 100 * (med(m.name) / med("layer today") - 1));
    return 0;
}
