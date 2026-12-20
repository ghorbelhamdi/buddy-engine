// SPDX-License-Identifier: Apache-2.0
#include "gpu_test.hpp"
#include "../src/spv_attn_split_heads.inc"
#include "../src/spv_attn_prompt.inc"

int main() {
    Gpu gpu;
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu.pd, &props);
    require(props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU, "hardware Vulkan required");
    auto q = gpu.buffer(32 * 8192 * 4), k = gpu.buffer(32768 * 512 * 4), v = gpu.buffer(k.n);
    auto sel = gpu.buffer(32 * 2056 * 4), tok = gpu.buffer(32 * 16);
    auto a = gpu.buffer(32 * 16 * 17 * 258 * 4), b = gpu.buffer(a.n);
    Gpu::Pipe pipes[] = {gpu.pipeline(code(spv_attn_split_heads), {&q, &k, &v, &sel, &a, &tok}, 4),
                         gpu.pipeline(code(spv_attn_prompt), {&q, &k, &v, &sel, &b, &tok}, 4)};
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> next(-1.5f, 1.5f);
    for (auto buf : {q, k, v}) for (size_t j = 0; j < buf.n / 4; j++) static_cast<float*>(buf.p)[j] = next(rng);
    for (uint32_t cols : {8u, 32u}) for (uint32_t start : {0u, 125u, 1024u, 2047u, 5709u, 32736u}) {
        for (uint32_t c = 0; c < cols; c++) {
            uint32_t count = start + c + 1, groups = count / 4;
            uint32_t n = groups > 512 ? 2048 + count % 4 : count;
            uint32_t t[] = {count - 1, n, groups > 512, (n + 127) / 128};
            std::memcpy(static_cast<uint32_t*>(tok.p) + 4 * c, t, 16);
            if (groups <= 512) continue;
            auto* rows = static_cast<uint32_t*>(sel.p) + 2056 * c;
            uint32_t left = 512;
            for (uint32_t g = 0; g < groups; g++) if (rng() % (groups - g) < left) {
                for (uint32_t i = 0; i < 4; i++) *rows++ = g * 4 + i;
                left--;
            }
            for (uint32_t i = groups * 4; i < count; i++) *rows++ = i;
        }
        std::memset(a.p, 255, a.n);
        std::memset(b.p, 255, b.n);
        auto times = measure(gpu, props.limits.timestampPeriod, cols, [&](VkCommandBuffer cmd, bool prompt) {
            auto& p = pipes[prompt];
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &p.ds, 0, nullptr);
            uint32_t zero = 0;
            vkCmdPushConstants(cmd, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &zero);
            vkCmdDispatch(cmd, 4, 17, cols);
        });
        require(!std::memcmp(a.p, b.p, a.n), "attention partials differ");
        for (uint32_t c = 0; c < cols; c++) for (uint32_t h = 0; h < 16; h++) {
            auto* p = static_cast<float*>(a.p) + (16 * c + h) * 17 * 258;
            uint32_t chunks = static_cast<uint32_t*>(tok.p)[4 * c + 3];
            for (uint32_t j = 0; j < chunks * 258; j++) require(std::isfinite(p[j]), "missing attention partial");
        }
        printf("%2u columns at %5u: %.2f -> %.2f us/token (%.2fx), identical\n", cols, start, times[0], times[1], times[0] / times[1]);
    }
    destroy(gpu, pipes, {q, k, v, sel, tok, a, b});
    vkDestroyDescriptorPool(gpu.dev, gpu.pool, nullptr);
    vkDestroyDevice(gpu.dev, nullptr); vkDestroyInstance(gpu.inst, nullptr);
}
