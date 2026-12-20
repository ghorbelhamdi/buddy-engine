// SPDX-License-Identifier: Apache-2.0
// Check four consecutive blocks, including the state consumed by the next block.
#include "gpu_test.hpp"
#include "../src/spv_delta_conv.inc"
#include "../src/spv_delta_rec.inc"
#include "../src/spv_delta_conv8.inc"
#include "../src/spv_delta_rec8.inc"
#include "../src/spv_delta_finish.inc"

int main() try {
    Gpu gpu;
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(gpu.pd, &pr);
    require(pr.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU, "hardware Vulkan required");
    std::mt19937 rng(15);
    auto random = [&](size_t n) {
        auto b = gpu.buffer(n * 4);
        for (size_t i = 0; i < n; i++) static_cast<float*>(b.p)[i] = std::uniform_real_distribution<float>(-1, 1)(rng);
        return b;
    };
    constexpr uint32_t cols = 32;
    auto Z = random(cols * 12288), T = random(8192 * 4), BA = random(cols * 64), P = random(192);
    for (size_t i = 0; i < 32; i++) static_cast<float*>(P.p)[i] = -0.02f * float(i + 1);
    using Buf = Gpu::Buf;
    struct State { Buf history, memory, qkv, y, q, scale, sum; };
    auto state = [&] {
        return State{random(3 * 8192), random(32 * 128 * 128), random(cols * 8192), random(cols * 4096),
                     random(cols * 1024), random(cols * 128), random(cols * 128)};
    };
    State a = state(), b = state();
    std::memcpy(b.history.p, a.history.p, a.history.n);
    std::memcpy(b.memory.p, a.memory.p, a.memory.n);
    Gpu::Pipe pipes[5];
    for (int i = 0; i < 2; i++) {
        auto& s = i ? b : a;
        pipes[2 * i] = gpu.pipeline(i ? code(spv_delta_conv8) : code(spv_delta_conv), {&Z, &s.history, &T, &s.qkv}, 4);
    }
    pipes[1] = gpu.pipeline(code(spv_delta_rec), {&a.qkv, &Z, &BA, &P, &a.memory, &a.memory, &a.y, &a.q, &a.scale, &a.sum}, 4);
    pipes[3] = gpu.pipeline(code(spv_delta_rec8), {&b.qkv, &BA, &P, &b.memory, &b.y}, 4);
    pipes[4] = gpu.pipeline(code(spv_delta_finish), {&Z, &P, &b.y, &b.q, &b.scale, &b.sum}, 4);
    auto verify = [&] {
        auto same = [](Buf x, Buf y, const char* name) { require(!std::memcmp(x.p, y.p, x.n), name); };
        same(a.history, b.history, "history"); same(a.qkv, b.qkv, "qkv"); same(a.memory, b.memory, "memory");
        same(a.y, b.y, "y"); same(a.q, b.q, "int8"); same(a.scale, b.scale, "scales"); same(a.sum, b.sum, "sums");
    };
    auto us = measure(gpu, pr.limits.timestampPeriod, cols, [&](VkCommandBuffer cmd, bool block) {
        for (uint32_t c = 0; c < cols; c += block ? 8 : 1) {
            for (int i = 0; i < (block ? 3 : 2); i++) {
                auto& p = pipes[2 * block + i];
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &p.ds, 0, nullptr);
                vkCmdPushConstants(cmd, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &c);
                vkCmdDispatch(cmd, i == 0 ? 64 : block && i == 1 ? 128 : 32, i == 2 ? 8 : 1, 1);
            }
        }
    }, verify);
    printf("conv + rec us/col  single %.2f  block %.2f\n", us[0], us[1]);
    destroy(gpu, pipes, {Z, T, BA, P, a.history, a.memory, a.qkv, a.y, a.q, a.scale, a.sum,
                         b.history, b.memory, b.qkv, b.y, b.q, b.scale, b.sum});
    vkDestroyDescriptorPool(gpu.dev, gpu.pool, nullptr);
    vkDestroyDevice(gpu.dev, nullptr); vkDestroyInstance(gpu.inst, nullptr);
} catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
