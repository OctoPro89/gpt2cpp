// Minimal persistent thread pool with a blocking parallel_for.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace gpt {
    class ThreadPool {
    public:
        using RangeFn = std::function<void(size_t begin, size_t end)>;

        // num_threads is the total parallelism, including the calling thread.
        explicit ThreadPool(size_t num_threads);
        ~ThreadPool();
        ThreadPool(const ThreadPool&) = delete;
        ThreadPool& operator=(const ThreadPool&) = delete;

        size_t size() const { return workers_.size() + 1; }

        // Splits [0, n) into contiguous chunks of at least `grain` items and runs
        // fn(begin, end) on them across all threads (the caller participates).
        // Blocks until every chunk is done. Not re-entrant: do not call
        // parallel_for from inside fn.
        void parallel_for(size_t n, const RangeFn& fn, size_t grain = 1);

        // Process-wide pool used by the kernels in ops.cpp.
        static ThreadPool& global();
        static void set_global_threads(size_t n);  // 0 = hardware_concurrency

    private:
        void worker_loop();
        void run_chunks();

        std::vector<std::thread> workers_;
        std::mutex mutex_;
        std::condition_variable cv_work_;
        std::condition_variable cv_done_;
        bool stop_ = false;
        size_t generation_ = 0;
        size_t active_ = 0;

        const RangeFn* fn_ = nullptr;
        size_t n_ = 0;
        size_t chunk_ = 1;
        std::atomic<size_t> next_{0};
    };
}  // namespace gpt
