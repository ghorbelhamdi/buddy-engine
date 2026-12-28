// SPDX-License-Identifier: Apache-2.0
// The expert inputs of a prompt chunk, shared between the workers: the bytes the plain loop gives, and what both take.
// Needs neither a GPU nor a model.
#include "../src/gpu_expert_chunks.hpp"
#include <iostream>
#include <random>
using namespace buddy;

int main() try {
    constexpr size_t most = 1024;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    std::vector<std::vector<float>> x(most, std::vector<float>(2048));
    for (auto& t : x) for (auto& v : t) v = normal(rng);
    std::fill(x[3].begin() + 64, x[3].begin() + 128, 0.f);   // (a block without a scale)
    std::vector<int8_t> signs(2048);
    for (auto& s : signs) s = rng() % 2 ? 1 : -1;
    std::vector<const float*> in;
    for (auto& t : x) in.push_back(t.data());
    struct Memory {   // host memory in place of the GPU's; 0x5a where nothing was written
        std::array<std::vector<uint8_t>, 6> bytes;
        std::array<ExpertChunks::Inputs, 2> to;
        Memory(const Memory&) = delete;
        Memory() {
            for (size_t i = 0; i < 6; i++) bytes[i].assign(most * (i % 3 ? 32 * 4 : 2048), 0x5a);
            auto of = [&](size_t i) { ExpertChunks::Buffer b; b.data = bytes[i].data(); b.size = bytes[i].size(); return b; };
            for (size_t k = 0; k < 2; k++) to[k] = {of(3 * k), of(3 * k + 1), of(3 * k + 2)};
        }
    };
    const size_t limit = worker_limit, from = ExpertChunks::shared_from;
    for (size_t T : {size_t(1), size_t(33), from - 1, from, from + 1, most - 3, most})
        for (auto reads : {std::array{true, false}, std::array{false, true}, std::array{true, true}}) {
            Memory want;
            for (size_t t = 0; t < T; t++) for (size_t k = 0; k < 2; k++) if (reads[k]) {
                auto v = x[t];
                if (k) packed::rotate(v, signs);
                for (size_t b = 0; b < 32; b++) {
                    auto& to = want.to[k];
                    reinterpret_cast<float*>(to.scale.data)[t * 32 + b] = packed::quantize_sum(std::span<const float, 64>(v.data() + 64 * b, 64),
                        reinterpret_cast<int8_t*>(to.q.data) + 2048 * t + 64 * b, reinterpret_cast<int32_t*>(to.sum.data)[t * 32 + b]);
                }
            }
            for (size_t lanes : {size_t(1), size_t(2), limit}) {
                worker_limit = lanes;
                Memory got;
                ExpertChunks::inputs(std::span(in).first(T), signs, reads, got.to);
                require(got.bytes == want.bytes, "prompt inputs differ between one thread and several");
            }
            worker_limit = limit;
        }
    Memory m;
    for (auto reads : {std::array{false, true}, std::array{true, true}}) {
        std::array<double, 2> best{1e9, 1e9};
        for (size_t k = 0; k < 2; k++) {
            worker_limit = k ? limit : 1;
            for (int i = 0; i < 20; i++) {
                auto t0 = std::chrono::steady_clock::now();
                ExpertChunks::inputs(in, signs, reads, m.to);
                best[k] = std::min(best[k], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
        }
        std::cout << "inputs of " << most << " tokens, " << (reads[0] ? "plain and rotated" : "rotated") << ": " << best[0]
                  << " ms on one thread, " << best[1] << " on " << workers().size() << "\n";
    }
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
