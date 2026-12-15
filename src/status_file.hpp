// SPDX-License-Identifier: Apache-2.0
#pragma once
// Live progress for the app (BUDDY_STATUS_FILE): one fixed-size line rewritten in place,
//   "reading <done> <total> <tokens/s> <seconds> <skin C> <cooling 0|1>"
//   "writing <tokens> <tokens/s> <seconds> <skin C> <cooling 0|1>"
//   "preparing <done> <total> <tokens/s> <seconds> <skin C> <cooling 0|1>"   (warm-up of a saved system prompt)
//   "idle <skin C> <cooling 0|1>"
// each followed by "<reused> <prompt> <limit C>": the prompt's tokens restored from a saved state, the prompt's size
// (0 0 outside a request) and the skin temperature the engine pauses at. BUDDY_SKIN_LIMIT_FILE: a file holding that
// limit, read again every second (the app's slider), so it applies while the engine runs.
// Written after every step and once a second (temperature, cooling pauses). The speed is measured over the last ~2 s (writing) or ~10 s (reading).
// No prompt text, ever.
#include "thermal.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>

namespace buddy {
class StatusFile {
    int fd = -1;
    using Clock = std::chrono::steady_clock;
    Clock::time_point since;
    std::deque<std::pair<Clock::time_point, size_t>> window;
    double last_rate = 0;
    std::atomic<bool> paused{false};   // a cooling pause since the last speed sample: the window starts over after it
    std::mutex lock;
    std::condition_variable wake;
    std::string base = "idle";
    size_t reused = 0, prompt = 0;
    float skin = NAN;
    bool stopping = false;
    thermal::Sensors sensors;
    std::thread refresher;
    void put() {   // with lock held
        if (fd < 0) return;
        char line[128];
        int n = std::snprintf(line, sizeof line, "%s %.1f %d %zu %zu %.0f", base.c_str(), skin, int(thermal::cooling.load()),
                              reused, prompt, thermal::skin_limit());
        if (n < 0) return;
        for (int i = std::min(n, int(sizeof line) - 1); i < int(sizeof line) - 1; i++) line[i] = ' ';
        line[sizeof line - 1] = '\n';
        (void) !pwrite(fd, line, sizeof line, 0);
    }
    void set(std::string text) { std::lock_guard g(lock); base = std::move(text); put(); }
    // over the last ~span: 2 s while writing; 10 s while reading a prompt, whose updates come in uneven steps (layers
    // of a chunk, then a few small steps for the rest)
    double rate(size_t count, std::chrono::seconds span = std::chrono::seconds(2)) {
        auto now = Clock::now();
        if (paused.exchange(false)) window.clear();   // (the speed shown until then stays)
        window.emplace_back(now, count);
        while (window.size() > 2 && now - window[1].first >= span) window.pop_front();
        double dt = std::chrono::duration<double>(now - window.front().first).count();
        if (window.size() >= 2 && dt > 0.05) last_rate = double(count - window.front().second) / dt;
        return last_rate;
    }
public:
    StatusFile() {
        const char* path = std::getenv("BUDDY_STATUS_FILE");
        if (!path || !*path) return;
        fd = open(path, O_WRONLY | O_CREAT | O_CLOEXEC, 0600);
        if (fd < 0) return;
        set("idle");
        refresher = std::thread([this] {
            std::unique_lock g(lock);
            while (!stopping) {
                g.unlock();
                float t = sensors.read().skin;   // outside the lock: sysfs reads
                thermal::refresh_skin_limit();   // (also while idle: the app shows the limit)
                g.lock();
                skin = t;
                if (thermal::cooling.load()) paused = true;
                put();
                wake.wait_for(g, std::chrono::seconds(1), [this] { return stopping; });
            }
        });
    }
    StatusFile(const StatusFile&) = delete;
    ~StatusFile() {
        { std::lock_guard g(lock); stopping = true; }
        wake.notify_all();
        if (refresher.joinable()) refresher.join();
        if (fd >= 0) close(fd);
    }
    // a new phase: the speed window starts over
    void begin() { since = Clock::now(); window.clear(); last_rate = 0; }
    void reading(size_t done, size_t total) {
        char t[96];
        double r = rate(done, std::chrono::seconds(10));
        std::snprintf(t, sizeof t, "reading %zu %zu %.2f %.1f", done, total, r, std::chrono::duration<double>(Clock::now() - since).count());
        set(t);
    }
    void preparing(size_t done, size_t total) {   // warm-up: an agent's system prompt read ahead of its chats
        char t[96];
        double r = rate(done, std::chrono::seconds(10));
        std::snprintf(t, sizeof t, "preparing %zu %zu %.2f %.1f", done, total, r, std::chrono::duration<double>(Clock::now() - since).count());
        set(t);
    }
    void writing(size_t tokens) {
        char t[96];
        double r = rate(tokens);
        std::snprintf(t, sizeof t, "writing %zu %.2f %.1f", tokens, r, std::chrono::duration<double>(Clock::now() - since).count());
        set(t);
    }
    // this request's prompt: how much of it a saved state gave (shown by the app as the part not read again)
    void request(size_t restored, size_t total) { std::lock_guard g(lock); reused = restored; prompt = total; }
    void idle() { { std::lock_guard g(lock); reused = prompt = 0; } set("idle"); }
};
}
