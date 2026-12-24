#pragma once

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#ifndef SEVENTY_WORKERS_CLAIMED
#define SEVENTY_WORKERS_CLAIMED(worker)
#endif

namespace seventy {

/*
 * The worker threads of the expert disk tier (csrc/expert_disk.cu). run(tasks, fn) calls fn(worker, task) once for
 * each task in [0, tasks), on the calling thread (worker 0) and on the pool's threads, and returns when every call of
 * fn has returned. One caller at a time.
 *
 * A thread claims a task under the pool's lock, with the generation of the run that it works for: it takes the task
 * index, the function and the task count of that run together, or none when another run started. A thread that is
 * late (still in the loop of a run that ended) therefore never takes a task index of a later run, never calls a
 * later run's function with an index of its own, and never counts a task of a later run as done.
 *
 * SEVENTY_WORKERS_CLAIMED(worker): a point after each claim, empty in the library (the tests put delays there).
 */
class Workers {
 public:
  explicit Workers(int n) {
    for (int i = 1; i < n; ++i) threads_.emplace_back([this, i] { loop(i); });
  }
  ~Workers() {
    {
      std::lock_guard<std::mutex> g(m_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto &t : threads_) t.join();
  }
  Workers(const Workers &) = delete;
  Workers &operator=(const Workers &) = delete;
  int size() const { return static_cast<int>(threads_.size()) + 1; }
  void run(int tasks, const std::function<void(int, int)> &fn) {
    if (tasks <= 0) return;
    uint64_t gen;
    {
      std::lock_guard<std::mutex> g(m_);
      fn_ = &fn;
      next_ = 0;
      total_ = tasks;
      done_ = 0;
      gen = ++gen_;
    }
    cv_.notify_all();
    work(0, gen);
    std::unique_lock<std::mutex> g(m_);
    done_cv_.wait(g, [this] { return done_ == total_; });
    fn_ = nullptr;
  }

 private:
  void work(int worker, uint64_t gen) {
    for (;;) {
      int task;
      const std::function<void(int, int)> *fn;
      {
        std::lock_guard<std::mutex> g(m_);
        if (gen_ != gen || fn_ == nullptr || next_ >= total_) return;
        task = next_++;
        fn = fn_;
      }
      SEVENTY_WORKERS_CLAIMED(worker);
      (*fn)(worker, task);
      std::lock_guard<std::mutex> g(m_);
      if (++done_ == total_) done_cv_.notify_all();
    }
  }
  void loop(int worker) {
    uint64_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> g(m_);
        cv_.wait(g, [&] { return stop_ || gen_ != seen; });
        if (stop_) return;
        seen = gen_;
      }
      work(worker, seen);
    }
  }
  std::vector<std::thread> threads_;
  std::mutex m_;
  std::condition_variable cv_, done_cv_;
  const std::function<void(int, int)> *fn_ = nullptr;
  int next_ = 0, total_ = 0, done_ = 0;
  uint64_t gen_ = 0;
  bool stop_ = false;
};

}  // namespace seventy
