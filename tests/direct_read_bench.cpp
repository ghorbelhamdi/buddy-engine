// SPDX-License-Identifier: Apache-2.0
// Random expert-sized reads from a model file with O_DIRECT (page cache bypassed) vs buffered pread, at several
// queue depths (threads). Decides whether an own expert cache filled by direct reads beats the page cache.
// usage: direct_read_bench FILE [block_kib=960] [reads=600]
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <random>
#include <thread>
#include <unistd.h>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: direct_read_bench FILE [block_kib] [reads]\n"); return 1; }
    const size_t block = size_t(argc > 2 ? atoi(argv[2]) : 960) * 1024;
    const int reads = argc > 3 ? atoi(argv[3]) : 600;
    int probe = open(argv[1], O_RDONLY);
    off_t size = lseek(probe, 0, SEEK_END);
    close(probe);
    for (int direct = 1; direct >= 0; direct--) {
        for (int qd : {1, 4, 8, 16}) {
            std::vector<off_t> offs(reads);
            std::mt19937_64 rng(42 + qd + direct * 100);   // fresh offsets per run: avoid warm page cache hits
            for (auto& o : offs) o = off_t((rng() % uint64_t((size - block) / 4096)) * 4096);
            std::atomic<int> next{0};
            std::atomic<long long> bytes{0};
            auto t0 = std::chrono::steady_clock::now();
            std::vector<std::thread> th;
            for (int t = 0; t < qd; t++) th.emplace_back([&] {
                int fd = open(argv[1], O_RDONLY | (direct ? O_DIRECT : 0));
                if (fd < 0) { perror("open"); return; }
                void* buf = nullptr;
                if (posix_memalign(&buf, 4096, block)) return;
                for (int i; (i = next++) < reads;) {
                    ssize_t r = pread(fd, buf, block, offs[i]);
                    if (r > 0) bytes += r; else { perror("pread"); break; }
                }
                free(buf);
                close(fd);
            });
            for (auto& t : th) t.join();
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("%-8s qd %2d: %d reads of %zu KiB in %.2f s = %.0f MB/s, %.2f ms per read per lane\n",
                   direct ? "O_DIRECT" : "buffered", qd, reads, block / 1024, s, bytes / s / 1e6, s * 1000 * qd / reads);
        }
    }
    return 0;
}
