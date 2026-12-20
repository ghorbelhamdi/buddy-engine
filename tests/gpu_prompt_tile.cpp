// SPDX-License-Identifier: Apache-2.0
// clang++ -std=c++20 -O3 -march=armv8.2-a+dotprod tests/gpu_prompt_tile.cpp -lvulkan -o build/gpu_prompt_tile
#include "gpu_test.hpp"
#include "../src/spv_q4k_matvec8.inc"
#include "../src/spv_q5k_matvec8.inc"
#include "../src/spv_q8_0_matvec8.inc"
#include "../src/spv_prompt_q4.inc"
#include "../src/spv_prompt_q5.inc"
#include "../src/spv_prompt_q5_pairs.inc"
#include "../src/spv_prompt_q5_short.inc"
#include "../src/spv_prompt_q8.inc"
#include "../src/spv_f32_matvec8.inc"
#include "../src/spv_prompt_f32.inc"

struct Shape { uint32_t bits, rows, width; };
static void check(Gpu& gpu, Shape shape, double ns) {
    auto [bits, rows, width] = shape;
    const bool q8 = bits == 8;
    uint32_t groups = width / 32, lanes = q8 ? 32 : bits == 4 ? 4 : 8;
    lanes = std::min(lanes, q8 ? groups : groups / 2);
    uint32_t type = q8 ? 8 : bits + 8;
    size_t block = q8 ? 34 : bits == 4 ? 144 : 176;
    auto W = gpu.buffer(rows * groups * block / (q8 ? 1 : 8));
    auto X = gpu.buffer(32 * width), XS = gpu.buffer(32 * groups * 4), SUM = gpu.buffer(XS.n);
    auto A = gpu.buffer(32 * rows * 4), B = gpu.buffer(A.n);
    std::memset(A.p, 255, A.n);
    std::memset(B.p, 255, B.n);
    std::mt19937 rng(42);
    auto* w = static_cast<uint8_t*>(W.p);
    for (size_t i = 0; i < W.n; i += block) {
        for (size_t k = 0; k < block; k++) w[i + k] = uint8_t(rng());
        uint16_t d = uint16_t((q8 ? 0x1000 : 0x0800) + rng() % 1024);
        uint16_t m = uint16_t(0x1400 + rng() % 1024);
        std::memcpy(w + i, &d, 2);
        if (!q8) std::memcpy(w + i + 2, &m, 2);
    }
    Batch x(32, Vec(width));
    std::normal_distribution<float> normal;
    for (size_t c = 0; c < 32; c++) {
        if (c) for (float& v : x[c]) v = normal(rng);
        for (size_t j = 0; j < groups; j++) {
            size_t i = c * groups + j;
            auto q = gguf_dot::quantize(x[c].data() + 32 * j);
            vst1q_s8(static_cast<int8_t*>(X.p) + 32 * i, q.a);
            vst1q_s8(static_cast<int8_t*>(X.p) + 32 * i + 16, q.b);
            static_cast<float*>(XS.p)[i] = q.scale;
            static_cast<int*>(SUM.p)[i] = q.sum;
        }
    }
    // GGUF tensor header for the CPU path.
    std::vector<uint8_t> header;
    auto put = [&](auto v) {
        auto p = reinterpret_cast<const uint8_t*>(&v);
        header.insert(header.end(), p, p + sizeof v);
    };
    put(uint64_t(1)); put('w'); put(2u); put(uint64_t(width)); put(uint64_t(rows)); put(type); put(uint64_t(0));
    Cursor cursor{header};
    Tensor tensor(cursor);
    tensor.data = {w, W.n};
    gguf_dot::enabled = true;
    Batch ref = project(tensor, x);

    auto make = [&](Bytes shader, Gpu::Buf& y, uint32_t col, uint32_t push) {
        X.offset = col * width; XS.offset = SUM.offset = col * groups * 4; y.offset = col * rows * 4;
        if (q8) return gpu.pipeline(shader, {&W, &X, &XS, &y}, push);
        return gpu.pipeline(shader, {&W, &X, &XS, &SUM, &y}, push);
    };
    Gpu::Pipe pipes[5];
    for (uint32_t j = 0; j < 4; j++)
        pipes[j] = make(q8 ? code(spv_q8_0_matvec8) : bits == 4 ? code(spv_q4k_matvec8) : code(spv_q5k_matvec8), A, 8 * j, q8 ? 24 : 36);
    pipes[4] = make(q8 ? code(spv_prompt_q8) : bits == 4 ? code(spv_prompt_q4) : code(spv_prompt_q5), B, 0, 8);
    auto us = measure(gpu, ns, 32, [&](VkCommandBuffer cmd, bool tile) {
        for (int j = tile ? 4 : 0; j < (tile ? 5 : 4); j++) {
            auto& p = pipes[j];
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &p.ds, 0, nullptr);
            uint32_t kpc[9] = {rows, groups / 8, lanes, 8, rows};
            uint32_t pc[6] = {rows, groups, width / 4, rows, lanes, 8};
            vkCmdPushConstants(cmd, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, tile ? 8 : q8 ? 24 : 36, tile || q8 ? pc : kpc);
            uint32_t strip = tile ? (q8 ? 2 : bits == 4 ? 8 : 4) : 64 / lanes;
            vkCmdDispatch(cmd, (rows + strip - 1) / strip, 1, 1);
        }
    });
    double maxgpu = 0, maxcpu = 0, err = 0, norm = 0;
    for (size_t i = 0; i < rows * 32; i++) {
        double a = static_cast<float*>(A.p)[i], b = static_cast<float*>(B.p)[i], y = ref[i / rows][i % rows];
        require(std::isfinite(a) && std::isfinite(b) && std::isfinite(y), "nonfinite result");
        maxgpu = std::max(maxgpu, std::abs(a - b)); maxcpu = std::max(maxcpu, std::abs(b - y));
        err += (b - y) * (b - y); norm += y * y;
    }
    printf("q%u %5u x %4u  x8 %7.2f  x32 %7.2f us/col  max vs x8 %.3g  CPU %.3g rel L2 %.3g\n",
           bits, rows, width, us[0], us[1], maxgpu, maxcpu, sqrt(err / norm));
    fflush(stdout);
    require(!std::memcmp(A.p, B.p, A.n), "x8 mismatch");
    require(maxcpu < 0.001 && err < 1e-10 * norm, "CPU mismatch");
    if (bits == 5) {
        auto pairs = make(width == 256 ? code(spv_prompt_q5_short) : code(spv_prompt_q5_pairs), A, 0, 8);
        std::memset(A.p, 255, A.n);
        auto times = measure(gpu, ns, 32, [&](VkCommandBuffer cmd, bool split) {
            auto& p = split ? pairs : pipes[4];
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &p.ds, 0, nullptr);
            uint32_t pc[] = {rows, groups};
            vkCmdPushConstants(cmd, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
            vkCmdDispatch(cmd, (rows + 3) / 4, 1, 1);
        });
        require(!std::memcmp(A.p, B.p, A.n), "Q5 pairs mismatch");
        printf("q5 %5u x %4u  x32 %.2f -> pairs %.2f us/col, identical\n", rows, width, times[0], times[1]);
        destroy(gpu, {&pairs, 1}, {});
    }
    destroy(gpu, pipes, {W, X, XS, SUM, A, B});
}

// The router and indexer use four x8 workgroup rows in the wider dispatch.
static void check_f32(Gpu& gpu, uint32_t rows, double ns) {
    constexpr uint32_t width = 2048;
    auto W = gpu.buffer(rows * width * 4), X = gpu.buffer(32 * width * 4);
    auto A = gpu.buffer(32 * rows * 4), B = gpu.buffer(A.n);
    std::mt19937 rng(37);
    for (auto& b : {W, X}) for (size_t i = 0; i < b.n / 4; i++)
        static_cast<float*>(b.p)[i] = std::uniform_real_distribution<float>(-1, 1)(rng);
    std::memset(A.p, 255, A.n);
    std::memset(B.p, 0, B.n);
    Gpu::Pipe pipes[5];
    pipes[4] = gpu.pipeline(code(spv_prompt_f32), {&W, &X, &B}, 12);
    for (unsigned j = 0; j < 4; j++) {
        X.offset = j * 8 * width * 4; A.offset = j * 8 * rows * 4;
        pipes[j] = gpu.pipeline(code(spv_f32_matvec8), {&W, &X, &A}, 12);
    }
    auto us = measure(gpu, ns, 32, [&](VkCommandBuffer cmd, bool tile) {
        for (int j = tile ? 4 : 0; j < (tile ? 5 : 4); j++) {
            auto& p = pipes[j];
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &p.ds, 0, nullptr);
            uint32_t pc[3] = {rows, width, tile ? 32u : 8u};
            vkCmdPushConstants(cmd, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pc);
            vkCmdDispatch(cmd, rows / 4, tile ? 4 : 1, 1);
        }
    });
    require(!std::memcmp(A.p, B.p, A.n), "f32 x8 mismatch");
    printf("f32 %4u x %4u  x8 %7.2f  x32 %7.2f us/col  identical\n", rows, width, us[0], us[1]);
    destroy(gpu, pipes, {W, X, A, B});
}

int main() try {
    Gpu gpu;
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(gpu.pd, &pr);
    printf("workgroup %u shared %u storage buffers %u alignment %zu\n", pr.limits.maxComputeWorkGroupInvocations,
           pr.limits.maxComputeSharedMemorySize, pr.limits.maxPerStageDescriptorStorageBuffers, size_t(pr.limits.minStorageBufferOffsetAlignment));
    require(pr.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU, "hardware Vulkan required");
    for (Shape s : {Shape{4, 12288, 2048}, {4, 8192, 256}, {4, 2048, 4096}, {4, 8192, 2048},
                    {5, 512, 2048}, {5, 2048, 512}, {5, 2048, 4096}, {5, 8192, 2048}, {5, 8192, 256},
                    {8, 260, 8192}, {8, 64, 2048}, {8, 8192, 256}})
        check(gpu, s, pr.limits.timestampPeriod);
    for (uint32_t rows : {128, 256}) check_f32(gpu, rows, pr.limits.timestampPeriod);
    vkDestroyDescriptorPool(gpu.dev, gpu.pool, nullptr);
    vkDestroyDevice(gpu.dev, nullptr); vkDestroyInstance(gpu.inst, nullptr);
} catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
