// SPDX-License-Identifier: Apache-2.0
// The GPU paths of the routed experts, on real experts of an overlay read through the expert cache, against the CPU path:
// writing (everything resident; split around misses; the separate submissions of --gpu-experts) for 1 to 6 and 8 columns,
// and the prompt kernels. Needs no dense weights on the GPU: under 700 MB of memory. With an overlay of some layers
// only, the others stand in for the rest.
// usage: gpu_overlay_test SHARD1 SHARD2 OVERLAY [LAYER ...]        (LD_PRELOAD the system's Vulkan loader in Termux)
// TEST_CACHE_MIB (300), TEST_REPS (0: no timings), TEST_TOKENS (largest prompt chunk, 256)
#include "../src/forward.hpp"
#include "../src/gpu_expert_chunks.hpp"
#include <deque>
#include <random>
#include <set>
using namespace buddy;

namespace buddy {
struct ExpertSubmit {   // GpuLayers' part: record() in a command buffer of its own, then the sums
    static double run(GpuExperts& g, const std::function<void(VkCommandBuffer)>& record) {
        static VkQueryPool stamps{};
        if (!stamps) {
            VkQueryPoolCreateInfo q{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; q.queryType = VK_QUERY_TYPE_TIMESTAMP; q.queryCount = 2;
            g.check(g.CreateQueryPool(g.device, &q, nullptr, &stamps), "query pool");
        }
        g.ResetCommandBuffer(g.cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        g.BeginCommandBuffer(g.cmd, &bi);
        g.CmdResetQueryPool(g.cmd, stamps, 0, 2);
        g.barrier(g.cmd);
        g.CmdWriteTimestamp(g.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, stamps, 0);
        record(g.cmd);
        g.CmdWriteTimestamp(g.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, stamps, 1);
        g.host_barrier(g.cmd);
        g.EndCommandBuffer(g.cmd);
        g.ResetFences(g.device, 1, &g.fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &g.cmd;
        g.check(g.QueueSubmit(g.queue, 1, &si, g.fence), "submit");
        g.wait(g.fence);
        uint64_t t[2];
        g.check(g.GetQueryPoolResults(g.device, stamps, 0, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "stamps");
        return double(t[1] - t[0]) * g.timestamp_ns * 1e-3;
    }
    static Vec sum(GpuExperts& g, size_t c) { auto* p = reinterpret_cast<const float*>(g.y.data) + 2048 * c; return Vec(p, p + 2048); }
};
}
using Routing = ExpertChunks::Routing;

// The routed sums as Reference::feedforward computes them without the GPU.
struct Oracle {
    const Model& m;
    std::map<std::pair<const float*, int>, Vec> done;   // of one set of inputs: cleared with it
    Vec product(const Tensor& t, const Vec& x) const {
        if (!t.rotated()) return matvec(t, x);
        Vec v = x;
        packed::rotate(v, m.signs.at(v.size()));
        return matvec(t, v);
    }
    const Vec& expert(int layer, int id, const Vec& x) {
        auto& y = done[{x.data(), id}];
        if (y.empty()) {
            auto bank = bank_for(m, layer);
            auto g = product(bank.gate->expert(size_t(id)), x), u = product(bank.up->expert(size_t(id)), x);
            for (size_t i = 0; i < u.size(); i++) u[i] *= silu(g[i]);
            y = product(bank.down->expert(size_t(id)), u);
        }
        return y;
    }
    Vec sum(int layer, const Vec& x, const Routing& r) {
        Vec y(2048);
        for (size_t k = 0; k < 8; k++) { auto& e = expert(layer, int(r.ids[k]), x); for (size_t j = 0; j < y.size(); j++) y[j] += r.coeff[k] * e[j]; }
        return y;
    }
};
// rms of the difference over the rms of the values. The integer products are the same on both sides. h can differ in its
// last bits, and where that turns one int8 of it by one, a column moves by up to about 1e-3; without that it is 1e-6.
static double worst = 0;
static size_t compared = 0, turned_over = 0;
static void compare(std::span<const float> got, const Vec& want, const char* what) {
    double e = 0, n = 0;
    for (size_t j = 0; j < want.size(); j++) { double d = got[j] - want[j]; e += d * d; n += double(want[j]) * want[j]; }
    const double off = std::sqrt(e / n);
    worst = std::max(worst, off);
    compared++; turned_over += off > 1e-5;
    if (!(off < 2e-3)) throw std::runtime_error(std::string(what) + ": GPU and CPU differ by " + std::to_string(off));
}

int main(int argc, char** argv) try {
    require(argc >= 4, "usage: gpu_overlay_test SHARD1 SHARD2 OVERLAY [LAYER ...]");
    Model m(argv[1], argv[2], argv[3]);
    auto env = [](const char* n, long d) { const char* v = getenv(n); return size_t(v ? std::atol(v) : d); };
    const size_t reps = env("TEST_REPS", 0), tokens = env("TEST_TOKENS", 256);
    // layers the overlay lacks: those it has instead
    std::vector<int> have;
    auto name = [&](int layer, const char* part) { return "blk." + std::to_string(layer) + ".ffn_" + part + "_exps.weight"; };
    for (int l = 0; l < 40; l++) if (m.at(name(l, "gate")).type >= 0x10000 && m.at(name(l, "down")).type >= 0x10000) have.push_back(l);
    require(!have.empty(), "no expert layer in the overlay");
    for (int l = 0; l < 40; l++) if (!std::ranges::count(have, l)) for (auto part : {"gate", "up", "down"}) m.index.at(name(l, part)) = &m.at(name(have[size_t(l) % have.size()], part));
    std::vector<int> layers;
    for (int i = 4; i < argc; i++) layers.push_back(std::atoi(argv[i]));
    if (layers.empty()) layers = {have.front(), have[have.size() / 2]};

    ExpertCache cache(m, env("TEST_CACHE_MIB", 300) << 20, 4, true, false, 0, true);
    auto& gpu = *cache.gpu();
    std::printf("%s, %zu slots\n", gpu.device_name.c_str(), cache.capacity());
    require(cache.holds_a_layer(), "cache too small");
    std::mt19937 rng(20);
    std::normal_distribution<float> normal;
    auto pick = [&](const std::vector<int>& from) { return from[rng() % from.size()]; };
    auto route = [&](const std::vector<std::vector<int>>& kinds, const std::vector<int>& near) {
        Routing r; std::set<int> used; float left = 1;
        for (size_t k = 0; k < 8; k++) {   // all kinds of experts, and some that other columns took
            int id;
            do id = k % 3 == 2 && !near.empty() ? pick(near) : pick(kinds[k % kinds.size()]); while (used.contains(id) && (used.size() < 7 || (id = pick(kinds[0]), used.contains(id))));
            used.insert(id); r.ids[k] = uint32_t(id); r.coeff[k] = k == 7 ? left : left * 0.4f; left -= k == 7 ? 0 : r.coeff[k];
        }
        r.share = 0;
        return r;
    };
    ExpertChunks chunks(gpu, tokens, reps > 0);
    for (int layer : layers) {
        Oracle oracle{m, {}};
        std::map<uint32_t, std::vector<int>> by_type;
        for (int id = 0; id < 256; id++) by_type[cache.ref(layer, 0, id).type].push_back(id);
        std::vector<std::vector<int>> kinds;
        std::printf("layer %d:", layer);
        for (auto& [t, ids] : by_type) { kinds.push_back(ids); std::printf(" %zu experts of 0x%x", ids.size(), t); }
        std::printf(", down 0x%x\n", cache.ref(layer, 2, 0).type);
        auto place = [&](int id, int slot, uint32_t col, float coeff) {
            auto at = cache.addresses(slot);
            auto g = gpu.locate(at[0]), u = gpu.locate(at[1]), d = gpu.locate(at[2]);
            require(g.first == u.first && u.first == d.first, "expert split across chunks");
            return GpuExperts::Route{g.first, g.second, u.second, d.second, col, coeff, cache.ref(layer, 0, id).type, cache.ref(layer, 2, id).type};
        };
        for (size_t C : {1u, 2u, 3u, 4u, 5u, 6u, 8u}) {
            Batch x(C, Vec(2048));
            oracle.done.clear();
            for (auto& c : x) for (auto& v : c) v = normal(rng);
            for (size_t i = 64; i < 128; i++) x[0][i] = 0;   // (a block without a scale)
            std::vector<Routing> r;
            std::vector<int> ids;
            for (size_t c = 0; c < C; c++) {
                r.push_back(route(kinds, ids));
                for (auto id : r[c].ids) if (!std::ranges::count(ids, int(id))) ids.push_back(int(id));
            }
            std::vector<Vec> want;
            for (size_t c = 0; c < C; c++) want.push_back(oracle.sum(layer, x[c], r[c]));
            // resident: which of ids were cached; everything read before, some of it, nothing
            std::vector<Vec> first;
            for (size_t kept : {ids.size(), ids.size() / 2, size_t(1), size_t(0)}) {
                cache.broken(); cache.recover();   // (empty)
                if (kept) { auto a = cache.acquire_start(layer, std::span(ids).first(kept)); cache.acquire_finish(a); cache.release_all(a.slots); }
                auto a = cache.acquire_start(layer, ids);
                require(size_t(std::ranges::count(a.resident, true)) == kept, "unexpected cache contents");
                std::vector<GpuExperts::Route> list;
                std::vector<uint8_t> resident;
                for (size_t c = 0; c < C; c++) for (size_t k = 0; k < 8; k++) {
                    size_t i = size_t(std::ranges::find(ids, int(r[c].ids[k])) - ids.begin());
                    list.push_back(place(ids[i], a.slots[i], uint32_t(c), r[c].coeff[k])); resident.push_back(a.resident[i]);
                }
                if (kept && kept < ids.size()) gpu.start_resident(x, list, resident);   // as Reference::forward_gpu
                cache.acquire_finish(a);
                if (!gpu.split) gpu.prepare(x, list);
                ExpertSubmit::run(gpu, [&](VkCommandBuffer c) { gpu.record(c); });
                std::vector<Vec> got;
                for (size_t c = 0; c < C; c++) { got.push_back(ExpertSubmit::sum(gpu, c)); compare(got[c], want[c], "writing"); }
                if (first.empty()) first = got;
                else require(first == got, "a step with misses differs from one without");
                if (kept == ids.size() && reps) {
                    std::vector<double> us;
                    for (size_t i = 0; i < reps; i++) { gpu.prepare(x, list); us.push_back(ExpertSubmit::run(gpu, [&](VkCommandBuffer c) { gpu.record(c); })); }
                    std::ranges::sort(us);
                    std::printf("  %zu columns: %.0f us a layer (median of %zu, lowest %.0f)\n", C, us[reps / 2], reps, us[0]);
                }
                // --gpu-experts without --gpu-layers: two submissions of its own
                gpu.start(x, list, resident);
                gpu.finish(list);
                for (size_t c = 0; c < C; c++) compare(gpu.result(c), want[c], "separate submissions");
                cache.release_all(a.slots);
            }
        }
        // a prompt chunk: tokens that share a few experts, and the largest one with any of them
        std::vector<int> few, any(256);
        std::iota(any.begin(), any.end(), 0);
        for (int i = 0; i < 40; i++) few.push_back(pick(kinds[size_t(i) % kinds.size()]));
        for (size_t T : std::set<size_t>{1, 8, 9, 33, ExpertChunks::shared_from, tokens}) {
            if (T > tokens) continue;
            Batch x(T, Vec(2048));
            oracle.done.clear();
            for (auto& c : x) for (auto& v : c) v = normal(rng);
            std::vector<Routing> r;
            std::vector<int> ids;
            for (size_t t = 0; t < T; t++) {
                r.push_back(T == tokens ? route({any}, {}) : route(kinds, few));
                for (auto id : r[t].ids) if (!std::ranges::count(ids, int(id))) ids.push_back(int(id));
            }
            auto a = cache.acquire_start(layer, ids);
            cache.acquire_finish(a);
            std::array<GpuExperts::Route, 256> where{};
            for (size_t i = 0; i < ids.size(); i++) where[size_t(ids[i])] = place(ids[i], a.slots[i], 0, 0);
            std::vector<const float*> in;
            for (auto& v : x) in.push_back(v.data());
            chunks.run(in, r, where);
            {   // the inputs from one thread and from several: the same bits, and what they take (other tokens' in
                // between, so that nothing left over passes for them)
                const std::vector<const float*> others(in.rbegin(), in.rend());
                const size_t limit = worker_limit;
                auto all = [&] { auto* p = reinterpret_cast<const float*>(chunks.sums().data); return Vec(p, p + 2048 * T); };
                std::array<double, 2> ms{1e9, 1e9};
                const Vec before = all();
                for (size_t i = 0; i < 2 * std::max<size_t>(1, reps); i++) {
                    worker_limit = i % 2 ? limit : 1;
                    chunks.run(others, r, where);   // (and the threads exist before the clock starts)
                    auto t0 = std::chrono::steady_clock::now();
                    chunks.run(in, r, where, [&] { auto& best = ms[i % 2]; best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); });
                    require(all() == before, "a prompt's sums depend on the number of threads");
                }
                worker_limit = limit;
                if (T == tokens && reps) std::printf("  inputs of %zu tokens: %.2f ms on one thread, %.2f on %zu\n", T, ms[0], ms[1], workers().size());
            }
            for (size_t t = 0; t < T; t += std::max<size_t>(1, T / 24))   // (the CPU takes its time)
                compare({reinterpret_cast<const float*>(chunks.sums().data) + 2048 * t, 2048}, oracle.sum(layer, x[t], r[t]), "prompt");
            if (T == tokens && reps) {
                for (auto& p : chunks.phase) p = 0;
                for (size_t i = 0; i < reps; i++) chunks.run(in, r, where);
                std::printf("  prompt of %zu, %zu experts: gate/up %.2f, quantize %.2f, down %.2f, sum %.2f ms a layer\n", T, ids.size(), 1e3 * chunks.phase[0] / double(reps),
                            1e3 * chunks.phase[1] / double(reps), 1e3 * chunks.phase[2] / double(reps), 1e3 * chunks.phase[3] / double(reps));
            }
            cache.release_all(a.slots);
        }
    }
    bool refused = false;
    try { gpu.support(block4, block4); } catch (const std::runtime_error& e) { refused = true; }
    require(refused, "an encoding without kernels was accepted");
    cache.report(std::cout);
    require(turned_over * 5 < compared, "too many differences between GPU and CPU");
    std::printf("GPU and CPU agree: %zu columns, %zu of them off by more than 1e-5, at most %.2e of the values\n", compared, turned_over, worst);
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
