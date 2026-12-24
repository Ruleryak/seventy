"""The worker threads of the expert disk tier (csrc/disk_workers.h) on the CPU: over many runs of a few tasks each,
with random delays after a thread claims a task (the test point SEVENTY_WORKERS_CLAIMED), every run calls its
function exactly once for each of its tasks, never with an index outside its task count, and returns only after all
of them: a thread that is late for one run never takes a task, the function or a task count of the next run."""

import shutil
import subprocess
from pathlib import Path

import pytest

CSRC = Path(__file__).resolve().parents[1] / "csrc"

PROGRAM = r"""
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <random>
#include <thread>

static thread_local std::minstd_rand rng(std::hash<std::thread::id>{}(std::this_thread::get_id()) & 0x7fffffff);
#define SEVENTY_WORKERS_CLAIMED(worker)                                              \
  do {                                                                               \
    if ((worker) != 0 && rng() % 3 == 0)                                             \
      std::this_thread::sleep_for(std::chrono::microseconds(rng() % 200));           \
  } while (0)
#include "disk_workers.h"

int main() {
  static std::atomic<int> progress{0};
  std::thread([] {
    for (int last = -1;; std::this_thread::sleep_for(std::chrono::seconds(10))) {
      const int now = progress.load();
      if (now == last) {
        std::printf("hang after %d runs\n", now);
        std::fflush(stdout);
        _exit(2);
      }
      last = now;
    }
  }).detach();
  long bad = 0;
  {
    seventy::Workers pool(4);
    for (int call = 0; call < 4000; ++call) {
      const int tasks = 1 + call % 7;
      std::unique_ptr<std::atomic<int>[]> runs(new std::atomic<int>[tasks]);
      for (int i = 0; i < tasks; ++i) runs[i].store(0);
      std::atomic<long> outside{0};
      std::function<void(int, int)> fn = [&](int, int task) {
        if (task < 0 || task >= tasks) {
          outside.fetch_add(1);
          return;
        }
        if (call % 5 == 0) std::this_thread::sleep_for(std::chrono::microseconds(30));
        runs[task].fetch_add(1);
      };
      pool.run(tasks, fn);
      progress.fetch_add(1);
      for (int i = 0; i < tasks; ++i) bad += runs[i].load() != 1;
      bad += outside.load();
    }
  }
  std::printf("bad %ld\n", bad);
  return bad != 0;
}
"""


def test_each_run_calls_each_task_once(tmp_path):
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None or not (CSRC / "disk_workers.h").exists():
        pytest.skip("needs a C++ compiler and the csrc folder")
    src = tmp_path / "workers.cpp"
    src.write_text(PROGRAM)
    exe = tmp_path / "workers"
    subprocess.run([compiler, "-std=c++17", "-O2", "-pthread", f"-I{CSRC}", str(src), "-o", str(exe)], check=True)
    done = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and done.stdout.strip() == "bad 0", (done.returncode, done.stdout, done.stderr)
