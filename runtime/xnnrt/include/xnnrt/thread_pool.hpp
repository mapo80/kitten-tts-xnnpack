// xnnrt thread pool: one pthreadpool that several interpreters can share.
#pragma once

#include <cstddef>
#include <memory>

namespace xnnrt {

// A pthreadpool for the XNNPACK runtimes (what TfLiteXNNPackDelegateCreate creates per delegate
// when num_threads > 1). Pass it in Options::thread_pool to make interpreters share it instead of
// each creating its own: with Emscripten pthreads every pool thread is a Web Worker taken from
// the fixed PTHREAD_POOL_SIZE pool, so one pool per model can exhaust it.
//
// Sharing rule (XNNPACK's): the runtimes using one pool must not run concurrently, i.e. calls to
// invoke() of the interpreters sharing a pool are made one at a time (from any thread). Results
// do not depend on the pool (XNNPACK's parallel decomposition does not change the arithmetic), so
// a shared pool gives the same outputs as separate pools of the same or another size.
//
// Each interpreter keeps a reference: the pool lives until the last interpreter using it and the
// caller's own reference are gone.
class ThreadPool {
 public:
  // Pool with num_threads threads in total, the calling thread included (pthreadpool_create).
  // Returns nullptr when num_threads <= 1, in Emscripten builds without pthreads, or if the pool
  // cannot be created: interpreters then run single-threaded.
  static std::shared_ptr<ThreadPool> create(int num_threads);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  // Threads of the pool (pthreadpool_get_threads_count), the calling thread included.
  int threadCount() const;

  // Runs task(context, i) for every i in [0, count) on the pool's threads, the calling thread
  // included, and returns when all calls are done (pthreadpool_parallelize_1d, no flags: the
  // floating-point environment of the threads is left alone). For application work that
  // should use the same threads as the models instead of creating its own. Same sharing rule
  // as above: not while an interpreter using this pool is inside invoke(), and never from
  // inside a task.
  void parallelFor(void (*task)(void* context, size_t index), void* context, size_t count);

 private:
  explicit ThreadPool(void* pool);
  friend class Interpreter;  // reads pool_ to hand it to the XNNPACK delegate
  void* pool_;               // pthreadpool_t
};

}  // namespace xnnrt
