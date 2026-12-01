#include "threadpool.hpp"

#include <algorithm>
#include <memory>

namespace gpt {
    ThreadPool::ThreadPool(size_t num_threads) {
        if (num_threads == 0) num_threads = std::max(1u, std::thread::hardware_concurrency());
        for (size_t i = 1; i < num_threads; ++i) workers_.emplace_back([this] { worker_loop(); });
    }

    ThreadPool::~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mutex_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) t.join();
    }

    void ThreadPool::run_chunks() {
        for (;;) {
            const size_t b = next_.fetch_add(chunk_, std::memory_order_relaxed);
            if (b >= n_) break;
            (*fn_)(b, std::min(b + chunk_, n_));
        }
    }

    void ThreadPool::worker_loop() {
        size_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mutex_);
                cv_work_.wait(lk, [&] { return stop_ || generation_ != seen; });
                if (stop_) return;
                seen = generation_;
            }
            run_chunks();
            {
                std::lock_guard<std::mutex> lk(mutex_);
                if (--active_ == 0) cv_done_.notify_one();
            }
        }
    }

    void ThreadPool::parallel_for(size_t n, const RangeFn& fn, size_t grain) {
        if (n == 0) return;
        grain = std::max<size_t>(1, grain);
        if (workers_.empty() || n <= grain) {
            fn(0, n);
            return;
        }
        // ~4 chunks per thread for load balancing, but never smaller than `grain`.
        const size_t chunk = std::max(grain, n / (size() * 4));
        {
            std::lock_guard<std::mutex> lk(mutex_);
            fn_ = &fn;
            n_ = n;
            chunk_ = chunk;
            next_.store(0, std::memory_order_relaxed);
            active_ = workers_.size();
            ++generation_;
        }
        cv_work_.notify_all();
        run_chunks();
        std::unique_lock<std::mutex> lk(mutex_);
        cv_done_.wait(lk, [&] { return active_ == 0; });
        fn_ = nullptr;
    }

    namespace {
        std::mutex g_mutex;
        std::unique_ptr<ThreadPool> g_pool;
    }  // namespace

    ThreadPool& ThreadPool::global() {
        std::lock_guard<std::mutex> lk(g_mutex);
        if (!g_pool) g_pool = std::make_unique<ThreadPool>(0);
        return *g_pool;
    }

    void ThreadPool::set_global_threads(size_t n) {
        std::lock_guard<std::mutex> lk(g_mutex);
        g_pool = std::make_unique<ThreadPool>(n);
    }
}  // namespace gpt
