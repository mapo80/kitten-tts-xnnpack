// xnnrt::ThreadPool: a pthreadpool owned by shared_ptr (see include/xnnrt/thread_pool.hpp).
#include "xnnrt/thread_pool.hpp"

#include <cstddef>

#include "pthreadpool.h"

namespace xnnrt {

std::shared_ptr<ThreadPool> ThreadPool::create(int num_threads) {
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
  // Same condition as the delegate's own pool: no threads without pthreads.
  (void)num_threads;
  return nullptr;
#else
  if (num_threads <= 1) return nullptr;
  pthreadpool_t pool = pthreadpool_create(static_cast<size_t>(num_threads));
  if (pool == nullptr) return nullptr;
  return std::shared_ptr<ThreadPool>(new ThreadPool(pool));
#endif
}

ThreadPool::ThreadPool(void* pool) : pool_(pool) {}

ThreadPool::~ThreadPool() { pthreadpool_destroy(static_cast<pthreadpool_t>(pool_)); }

int ThreadPool::threadCount() const {
  return static_cast<int>(pthreadpool_get_threads_count(static_cast<pthreadpool_t>(pool_)));
}

void ThreadPool::parallelFor(void (*task)(void* context, size_t index), void* context, size_t count) {
  pthreadpool_parallelize_1d(static_cast<pthreadpool_t>(pool_), task, context, count, 0 /* flags */);
}

}  // namespace xnnrt
