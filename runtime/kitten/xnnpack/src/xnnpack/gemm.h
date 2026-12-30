// The few XNNPACK definitions that its generated GEMM kernels need.
#pragma once
#include <stddef.h>
#include <stdint.h>

#define XNN_LIKELY(x) (__builtin_expect(!!(x), 1))
#define XNN_UNLIKELY(x) (__builtin_expect(!!(x), 0))
#define XNN_UNPREDICTABLE(x) (__builtin_unpredictable(!!(x)))
#define XNN_OOB_READS

struct xnn_f32_default_params {
  char unused;
};
