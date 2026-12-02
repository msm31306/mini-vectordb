// Concurrency stress test for sanitizers:
//   clang++ -std=c++17 -O1 -g -fsanitize=thread  -Isrc/cpp tests/cpp/stress.cpp -o /tmp/stress && /tmp/stress
//   clang++ -std=c++17 -O1 -g -fsanitize=address,undefined -Isrc/cpp tests/cpp/stress.cpp -o /tmp/stress && /tmp/stress
#include <cstdio>
#include <random>
#include <thread>
#include <vector>

#include "hnsw.hpp"

int main() {
    const int d = 16, n = 3000;
    std::mt19937 rng(1);
    std::normal_distribution<float> g;
    std::vector<float> X(size_t(n) * d);
    for (auto& x : X) x = g(rng);
    mvdb::HNSWIndex idx(d, mvdb::Metric::L2, 8, 50);
    for (int i = 0; i < 500; ++i) idx.add(&X[size_t(i) * d], i);

    std::thread writer([&] {
        for (int i = 500; i < n; ++i) {
            idx.add(&X[size_t(i) * d], i);
            if (i % 7 == 0) idx.remove(i - 300);
        }
    });
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t)
        readers.emplace_back([&, t] {
            for (int i = 0; i < 2000; ++i) {
                auto r = idx.search(&X[size_t((i * 7 + t) % n) * d], 10, 32);
                if (r.ids.empty()) std::abort();
            }
        });
    writer.join();
    for (auto& r : readers) r.join();
    std::printf("ok, %zu live\n", idx.size());
}
