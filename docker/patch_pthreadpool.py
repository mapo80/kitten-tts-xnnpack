#!/usr/bin/env python3
"""
pthreadpool for the Emscripten pthread build (simd-threads). Three changes; the single-threaded
variants compile none of these files (they use src/shim.c) and native builds are not affected
(the C changes are under __EMSCRIPTEN__).

1. Real threads (CMakeLists.txt).
   pthreadpool's CMakeLists compiles src/shim.c (a single-threaded stand-in) for
   every Emscripten build, even with -pthread, so XNNPACK never ran in parallel in
   the simd-threads variant. src/pthreads.c supports Emscripten (futexes from
   emscripten/threading.h), so the shim is now used only when
   PTHREADPOOL_EMSCRIPTEN_THREADS is OFF (default). The XNNPACK build passes
   -DPTHREADPOOL_EMSCRIPTEN_THREADS=${ENABLE_THREADING}.

2. The pool structure on a 128-byte boundary (src/memory.c).
   pthreadpool_allocate aligns `struct pthreadpool` to PTHREADPOOL_CACHELINE_SIZE = 64 and its
   atomics are 64 bytes apart, so on a CPU with 128-byte cache lines (Apple Silicon) the heap
   decides which fields share a line: at an address = 0 (mod 128) active_threads and
   has_active_threads are on one line, at 64 (mod 128) has_active_threads shares its line with
   command. That alone moved the corner model (4 threads, Chrome on an M2 Pro) between two
   timing levels 3-6 % apart, at random from the application's point of view: the address
   depends on everything allocated before the first model is loaded (frame buffers, ...).
   The structure is now allocated on a 128-byte boundary, with its size rounded up to 128 so
   that nothing else shares its last line: one layout (the faster one) whatever the heap looks
   like, and on CPUs with 64-byte lines nothing changes (128 is a multiple of 64). Measurements
   and method: docs/OTTIMIZZAZIONI-CPP.md, section 10.5.

3. A spin-wait that lasts (src/threadpool-common.h).
   Between two operators the workers wait for the next command, and the caller waits for the
   workers, in a loop of PTHREADPOOL_SPIN_PAUSE_ITERATIONS = 1000 iterations before sleeping on
   a futex. Natively every iteration executes a pause/yield instruction; WebAssembly has none
   and the atomic fence used instead compiles to nothing, so an iteration is one load and one
   compare: 1000 iterations last about 0.5 microseconds (V8, Apple M2 Pro) and the threads
   went to sleep (memory.atomic.wait32, then a notify and a wake-up) at almost every operator.
   That is where the two levels of point 2 came from: per call of the corner model the threads
   slept 214 times with the structure at 0 (mod 128) and 247 times at 64 (counted; the likely
   reason is that with active_threads on the caller's line the workers' check-ins slow the
   caller's loop down, so that it sees more operators finish), and 7 times with 10000
   iterations at either address. With 10000 iterations (about 5 microseconds on the same machine)
   the corner model at 4 threads went from 3.15 to 2.56 ms and the orientation model from 8.23
   to 6.94 ms; 5000 give almost the same, 2000 half of it, 100000 nothing more on the corner
   model and 2 % on the orientation model. Measured in Chrome on Apple Silicon only: the value
   is to be confirmed on the target devices; -DPTHREADPOOL_SPIN_PAUSE_ITERATIONS=<n> in
   XNNPACK_EXTRA_CFLAGS (tools/verify/build.sh) builds another value without touching this
   script. The threads still sleep right after the last operator of a model
   (XNN_FLAG_YIELD_WORKERS) and when the wait is longer than the loop.

Fails if the expected source is not found, so the patch can't be skipped silently.

Usage: patch_pthreadpool.py <pthreadpool_source_directory>
"""
import os
import sys

if len(sys.argv) != 2:
    sys.exit("usage: patch_pthreadpool.py <pthreadpool_source_directory>")

path = os.path.join(sys.argv[1], "CMakeLists.txt")
with open(path) as f:
    src = f.read()

old = "IF(EMSCRIPTEN)\n  LIST(APPEND PTHREADPOOL_SRCS src/shim.c)"
new = ('OPTION(PTHREADPOOL_EMSCRIPTEN_THREADS "Use real threads (src/pthreads.c) in Emscripten pthread builds" OFF)\n'
       "IF(EMSCRIPTEN AND NOT PTHREADPOOL_EMSCRIPTEN_THREADS)\n  LIST(APPEND PTHREADPOOL_SRCS src/shim.c)")
if src.count(old) != 1:
    sys.exit(f"patch_pthreadpool: expected Emscripten shim selection not found in {path}")
with open(path, "w") as f:
    f.write(src.replace(old, new))
print("=== pthreadpool: shim only when PTHREADPOOL_EMSCRIPTEN_THREADS=OFF ===")


def replace_in(relative_path, replacements):
    """replacements: (old, new, expected count); every one must match exactly."""
    file_path = os.path.join(sys.argv[1], relative_path)
    with open(file_path) as f:
        text = f.read()
    for old_text, new_text, count in replacements:
        if text.count(old_text) != count:
            sys.exit(f"patch_pthreadpool: expected {count} x {old_text!r} in {file_path}, "
                     f"found {text.count(old_text)}")
        text = text.replace(old_text, new_text)
    with open(file_path, "w") as f:
        f.write(text)


# 2. struct pthreadpool on a 128-byte boundary, size rounded up to 128 (Emscripten only)
replace_in("src/memory.c", [
    ('#include "threadpool-object.h"\n',
     '#include "threadpool-object.h"\n'
     "\n"
     "/* document-scanner: boundary of the pool structure (docker/patch_pthreadpool.py) */\n"
     "#if defined(__EMSCRIPTEN__)\n"
     "#define PTHREADPOOL_ALLOCATION_ALIGNMENT 128\n"
     "#else\n"
     "#define PTHREADPOOL_ALLOCATION_ALIGNMENT PTHREADPOOL_CACHELINE_SIZE\n"
     "#endif\n", 1),
    ("  const size_t threadpool_size =\n"
     "      sizeof(struct pthreadpool) + threads_count * sizeof(struct thread_info);\n",
     "  const size_t threadpool_size =\n"
     "      (sizeof(struct pthreadpool) + threads_count * sizeof(struct thread_info) +\n"
     "       PTHREADPOOL_ALLOCATION_ALIGNMENT - 1) &\n"
     "      ~(size_t)(PTHREADPOOL_ALLOCATION_ALIGNMENT - 1);\n", 1),
    ("threadpool = memalign(PTHREADPOOL_CACHELINE_SIZE, threadpool_size);",
     "threadpool = memalign(PTHREADPOOL_ALLOCATION_ALIGNMENT, threadpool_size);", 1),
    ("threadpool = _aligned_malloc(threadpool_size, PTHREADPOOL_CACHELINE_SIZE);",
     "threadpool = _aligned_malloc(threadpool_size, PTHREADPOOL_ALLOCATION_ALIGNMENT);", 1),
    ("posix_memalign((void**)&threadpool, PTHREADPOOL_CACHELINE_SIZE,",
     "posix_memalign((void**)&threadpool, PTHREADPOOL_ALLOCATION_ALIGNMENT,", 1),
    ("threadpool = aligned_alloc(PTHREADPOOL_CACHELINE_SIZE, threadpool_size);",
     "threadpool = aligned_alloc(PTHREADPOOL_ALLOCATION_ALIGNMENT, threadpool_size);", 2),
])
print("=== pthreadpool: pool structure on a 128-byte boundary (Emscripten) ===")

# 3. spin-wait of 10000 iterations in the Emscripten build (1000 last about half a microsecond)
replace_in("src/threadpool-common.h", [
    ("#else\n"
     "\n"
     "#define PTHREADPOOL_SPIN_YIELD_ITERATIONS 0\n"
     "#define PTHREADPOOL_SPIN_PAUSE_ITERATIONS 1000\n"
     "#endif  // defined(__ANDROID__)\n",
     "#elif defined(__EMSCRIPTEN__)\n"
     "/* document-scanner: no pause instruction in WebAssembly, an iteration is a load and a\n"
     " * compare (docker/patch_pthreadpool.py) */\n"
     "#define PTHREADPOOL_SPIN_YIELD_ITERATIONS 0\n"
     "#ifndef PTHREADPOOL_SPIN_PAUSE_ITERATIONS\n"
     "#define PTHREADPOOL_SPIN_PAUSE_ITERATIONS 10000\n"
     "#endif\n"
     "#else\n"
     "\n"
     "#define PTHREADPOOL_SPIN_YIELD_ITERATIONS 0\n"
     "#define PTHREADPOOL_SPIN_PAUSE_ITERATIONS 1000\n"
     "#endif  // defined(__ANDROID__)\n", 1),
])
print("=== pthreadpool: spin-wait of 10000 iterations (Emscripten) ===")
