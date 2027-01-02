/*
 * Lightweight multi-platform parallel-for range dispatcher.
 *
 * Uses OpenMP when built with -fopenmp, Apple Grand Central Dispatch (GCD) on
 * macOS (zero external dependencies, unlocks all P+E cores), and falls back to
 * serial execution elsewhere so plain `-std=c11 ... -lm` builds link with zero
 * extra flags.
 */

#ifndef GPU_BOOTSTRAP_PARALLEL_H
#define GPU_BOOTSTRAP_PARALLEL_H

#include "gpu_bootstrap.h"

#include <stddef.h>
#include <stdint.h>

#if defined(_OPENMP)
#include <omp.h>
#elif defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

typedef void (*gb_range_fn)(int64_t lo, int64_t hi, void* ctx);

#if !defined(_OPENMP) && defined(__APPLE__)
typedef struct {
  gb_range_fn fn;
  void* ctx;
  int64_t total;
  int64_t nchunks;
} gb_gcd_ctx_t;

static inline void gb_gcd_trampoline(void* raw, size_t idx) {
  const gb_gcd_ctx_t* g = (const gb_gcd_ctx_t*)raw;
  int64_t c = (int64_t)idx;
  int64_t base = g->total / g->nchunks;
  int64_t rem = g->total % g->nchunks;
  int64_t lo = c * base + (c < rem ? c : rem);
  int64_t hi = lo + base + (c < rem ? 1 : 0);
  if (lo < hi) g->fn(lo, hi, g->ctx);
}
#endif

static inline void gb_parallel_for(int64_t total, int threads, gb_range_fn fn, void* ctx) {
  if (total <= 0) return;
  int avail = gb_threads_available();
  int nthreads = (threads > 0) ? threads : avail;
  if (nthreads <= 1 || total <= 1) {
    fn(0, total, ctx);
    return;
  }
#if defined(_OPENMP)
  int64_t nchunks = (int64_t)nthreads * 4;
  if (nchunks > total) nchunks = total;
  int64_t base = total / nchunks;
  int64_t rem = total % nchunks;
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
  for (int64_t c = 0; c < nchunks; ++c) {
    int64_t lo = c * base + (c < rem ? c : rem);
    int64_t hi = lo + base + (c < rem ? 1 : 0);
    fn(lo, hi, ctx);
  }
#elif defined(__APPLE__)
  int64_t nchunks = (nthreads >= avail) ? ((int64_t)avail * 8) : (int64_t)nthreads;
  if (nchunks > total) nchunks = total;
  gb_gcd_ctx_t g = {fn, ctx, total, nchunks};
  dispatch_apply_f((size_t)nchunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &g,
                   gb_gcd_trampoline);
#else
  (void)avail;
  fn(0, total, ctx);
#endif
}

#endif /* GPU_BOOTSTRAP_PARALLEL_H */
