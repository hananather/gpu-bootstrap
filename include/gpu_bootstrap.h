/*
 * gpu_bootstrap.h - Public C11 API for gpu-bootstrap.
 *
 * Matrix-free bootstrap resampling across multi-core CPUs (OpenMP + AVX-512),
 * NVIDIA GPUs (CUDA), and Apple Silicon GPUs (Metal). Every backend uses
 * counter-based Philox4x32-r draws so results are bit-reproducible regardless
 * of how work is partitioned across threads, SIMD lanes, or GPU warps.
 */

#ifndef GPU_BOOTSTRAP_H
#define GPU_BOOTSTRAP_H

#include <stddef.h>
#include <stdint.h>

#if !defined(__cplusplus) && defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199901L
#define GB_RESTRICT restrict
#else
#define GB_RESTRICT
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes returned by all native API entry points. */
typedef enum {
  GB_OK = 0,
  GB_ERR_INVALID_ARG = -1,
  GB_ERR_NO_DEVICE = -2,
  GB_ERR_ALLOC = -3,
  GB_ERR_RUNTIME = -4
} gb_status_t;

/* Weight distributions for matrix-free weighted sums T = W Phi. */
typedef enum {
  GB_WEIGHT_POISSON = 0,    /* Poisson(1) weights via 16-bit or 32-bit CDF inversion. */
  GB_WEIGHT_RADEMACHER = 1  /* +/-1 wild bootstrap weights (1 bit per weight). */
} gb_weight_scheme_t;

/* Accumulation precision modes for T = W Phi. */
typedef enum {
  GB_ACCUM_FP64 = 0,        /* Exact IEEE-754 double accumulation. */
  GB_ACCUM_FP32 = 1,        /* Single-precision tile accumulation. */
  GB_ACCUM_COMPENSATED = 2  /* Neumaier-compensated single-precision tile accumulation. */
} gb_accum_mode_t;

/* CUDA kernel schedule variants for stratified Rao-Wu. */
typedef enum {
  GB_CUDA_RAO_WU_BLOCK = 0,       /* One thread block per replicate. */
  GB_CUDA_RAO_WU_WARP = 1,        /* One 32-lane warp per replicate (global y). */
  GB_CUDA_RAO_WU_WARP_SHARED = 2  /* One warp per replicate, y staged in shared memory. */
} gb_cuda_rao_wu_variant_t;

/* CUDA kernel variants for i.i.d. multinomial moments. */
typedef enum {
  GB_CUDA_IID_PLAIN_GLOBAL = 0,
  GB_CUDA_IID_PLAIN_SHARED = 1,
  GB_CUDA_IID_UNROLLED_GLOBAL = 2,
  GB_CUDA_IID_UNROLLED_SHARED = 3
} gb_cuda_iid_variant_t;

/* Optional configuration for matrix-free T = W Phi (pass NULL for defaults). */
typedef struct {
  gb_weight_scheme_t scheme;   /* Default: GB_WEIGHT_POISSON */
  gb_accum_mode_t accum;       /* Default: GB_ACCUM_FP64 */
  int bits;                    /* 16 or 32 for Poisson (default: 16; ignored for Rademacher). */
  int rounds;                  /* Philox4x32 rounds >= 1 (default: 10). */
  int64_t row0;                /* Starting replicate index >= 0 (default: 0). */
  int block_n;                 /* Tile width along n (default: 64). */
  int threads;                 /* OpenMP thread count; <= 0 uses all available (default: 0). */
  int simulate_fp16_split;     /* Nonzero simulates dynamic-scaled fp16 (hi+lo) split (default: 0). */
} gb_gemm_opts_t;

/* Return default options for gb_implicit_gemm_cpu / gb_weights_cpu. */
static inline gb_gemm_opts_t gb_gemm_opts_default(void) {
  gb_gemm_opts_t opts;
  opts.scheme = GB_WEIGHT_POISSON;
  opts.accum = GB_ACCUM_FP64;
  opts.bits = 16;
  opts.rounds = 10;
  opts.row0 = 0;
  opts.block_n = 64;
  opts.threads = 0;
  opts.simulate_fp16_split = 0;
  return opts;
}

/* -------------------------------------------------------------------------
 * Runtime capability introspection
 * ------------------------------------------------------------------------- */

int gb_threads_available(void);
int gb_simd_bits(void);
int gb_openmp_enabled(void);

/* -------------------------------------------------------------------------
 * Philox4x32-r PRNG and Lemire exact bounded-integer draws
 * ------------------------------------------------------------------------- */

/* In-place Philox4x32 with `rounds` >= 1 rounds (standard is 10). */
gb_status_t gb_philox4x32_r(uint32_t c[4], uint32_t k0, uint32_t k1, int rounds);

/*
 * Draw B x `draws` exact uniform indices in [0, n_h) using Lemire's rejection.
 * Row b uses counter (j / 4, start + b, group, retry).
 * Requires 1 <= n_h <= UINT32_MAX, B >= 1, draws >= 1, draws <= 4 * UINT32_MAX.
 */
gb_status_t gb_draw_indices_cpu(int64_t n_h, int64_t B, int64_t draws, uint32_t group,
                                int64_t start, uint32_t k0, uint32_t k1,
                                uint32_t* GB_RESTRICT out);

/* -------------------------------------------------------------------------
 * Stratified Rao-Wu survey bootstrap (CPU OpenMP + AVX-512)
 *
 * Preconditions:
 *   - `ytilde` holds stratum-centered observations (y_i - ybar_h), length offset[H].
 *   - `offset` has length H + 1 with offset[0] == 0 and strictly increasing entries
 *     (n_h = offset[h+1] - offset[h] in [1, INT32_MAX]).
 *   - `scale` has length H, typically N_h * sqrt(1 - n_h / N_h) / (n_h - 1) for n_h > 1.
 *   - `out` has length B.
 *   - If `record > 0` and `index != NULL`, `index` must hold min(record, B) * (offset[H] - H)
 *     uint32 entries.
 *   - `threads <= 0` selects gb_threads_available().
 * ------------------------------------------------------------------------- */

gb_status_t gb_rao_wu_cpu(const double* GB_RESTRICT ytilde, const int64_t* GB_RESTRICT offset,
                          const double* GB_RESTRICT scale, int64_t H, int64_t B, int64_t start,
                          uint32_t k0, uint32_t k1, int64_t record, int threads,
                          double* GB_RESTRICT out, uint32_t* GB_RESTRICT index);

gb_status_t gb_rao_wu_cpu_simd(const double* GB_RESTRICT ytilde,
                               const int64_t* GB_RESTRICT offset,
                               const double* GB_RESTRICT scale, int64_t H, int64_t B,
                               int64_t start, uint32_t k0, uint32_t k1, int64_t record,
                               int threads, double* GB_RESTRICT out,
                               uint32_t* GB_RESTRICT index);

/* -------------------------------------------------------------------------
 * i.i.d. moments bootstrap (CPU OpenMP + AVX-512)
 *
 * Preconditions:
 *   - `F` has shape (R, n, C) row-major float32 with R >= 1, 1 <= n <= INT32_MAX, C in {1, 2}.
 *   - `out` has shape (R, B, K) row-major float64 with K = (C == 2 ? 5 : 1).
 *   - If `record > 0` and `index != NULL`, `index` holds R * min(record, B) * n uint32 entries.
 * ------------------------------------------------------------------------- */

gb_status_t gb_iid_moments_cpu(const float* GB_RESTRICT F, int64_t R, int64_t n, int64_t C,
                               int64_t B, int64_t start, uint32_t k0, uint32_t k1,
                               int64_t record, int threads, double* GB_RESTRICT out,
                               uint32_t* GB_RESTRICT index);

gb_status_t gb_iid_moments_cpu_simd(const float* GB_RESTRICT F, int64_t R, int64_t n, int64_t C,
                                    int64_t B, int64_t start, uint32_t k0, uint32_t k1,
                                    int64_t record, int threads, double* GB_RESTRICT out,
                                    uint32_t* GB_RESTRICT index);

/* -------------------------------------------------------------------------
 * Matrix-free weighted sums T = W Phi (CPU OpenMP twin of the GPU kernel)
 *
 * Uses 2D uint32 Philox counter (q, row0 + b, 0, 0) matching the GPU kernel
 * bit for bit. Pass `opts == NULL` for gb_gemm_opts_default().
 * ------------------------------------------------------------------------- */

/* Materialize B x n weight matrix W (int32) for testing and inspection. */
gb_status_t gb_weights_cpu(int64_t n, int64_t B, uint64_t seed, const gb_gemm_opts_t* opts,
                           int32_t* GB_RESTRICT out);

/* Compute T = W Phi where Phi is n x k row-major float64 and out is B x k float64. */
gb_status_t gb_implicit_gemm_cpu(const double* GB_RESTRICT phi, int64_t n, int64_t k, int64_t B,
                                 uint64_t seed, const gb_gemm_opts_t* opts,
                                 double* GB_RESTRICT out);

/* -------------------------------------------------------------------------
 * Statistical estimators and confidence intervals (CPU C11)
 * ------------------------------------------------------------------------- */

/* Compute Pearson correlation from `count` 5-sum rows [sx, sy, sxx, syy, sxy] (n >= 2). */
gb_status_t gb_correlation_from_sums(const double* GB_RESTRICT sums, int64_t count, int64_t n,
                                     double* GB_RESTRICT out);

/* Leave-one-out jackknife correlations for an n x 2 float32 sample F (n >= 3). */
gb_status_t gb_jackknife_correlation(const float* GB_RESTRICT F, int64_t n,
                                     double* GB_RESTRICT out);

/*
 * Compute standard (normal), percentile, and BCa two-sided (1 - alpha) intervals
 * from B >= 2 finite replicates and finite point estimate `theta`.
 * Passing out_bca != NULL requires `jackknife != NULL` with `n >= 2` finite entries.
 */
gb_status_t gb_intervals_from_replicates(const double* replicates, int64_t B, double theta,
                                         const double* jackknife, int64_t n, double alpha,
                                         double out_std[2], double out_pct[2],
                                         double out_bca[2]);

/* -------------------------------------------------------------------------
 * Apple Silicon native Metal backend (compiled on macOS, stubs elsewhere)
 * ------------------------------------------------------------------------- */

int gb_metal_available(void);
const char* gb_metal_device_name(void);

/*
 * Run stratified Rao-Wu on Apple Metal. Same `ytilde`/`offset`/`scale` preconditions
 * as gb_rao_wu_cpu. `threads_per_group == 0` selects a safe device default.
 */
gb_status_t gb_metal_rao_wu(const float* ytilde, const uint32_t* offset, const float* scale,
                            uint32_t H, uint32_t B, uint32_t start, uint32_t k0, uint32_t k1,
                            uint32_t record, uint32_t threads_per_group, float* out,
                            uint32_t* index, double* elapsed_ms);

/* -------------------------------------------------------------------------
 * NVIDIA CUDA native backend (compiled when built with nvcc / USE_CUDA=1)
 * ------------------------------------------------------------------------- */

int gb_cuda_available(void);
gb_status_t gb_cuda_device_name(char* buf, int buf_len);

gb_status_t gb_cuda_rao_wu(const float* ytilde, const uint32_t* offset, const float* scale,
                           uint32_t H, uint32_t B, uint32_t start, uint32_t k0, uint32_t k1,
                           uint32_t record, gb_cuda_rao_wu_variant_t variant, uint32_t block_size,
                           float* out, uint32_t* index, double* kernel_ms);

/*
 * Run i.i.d. multinomial moments on CUDA. Requires 1 <= R <= 65535, C in {1, 2},
 * block_size == 0 or multiple of 32 in [32, 1024]. Output width K = (C == 2 ? 5 : 1).
 */
gb_status_t gb_cuda_iid_moments(const float* F, uint32_t R, uint32_t n, uint32_t C, uint32_t B,
                                uint32_t start, uint32_t k0, uint32_t k1, uint32_t record,
                                gb_cuda_iid_variant_t variant, uint32_t block_size, float* out,
                                uint32_t* index, double* kernel_ms);

/*
 * Run i.i.d. Poisson(1) moments on CUDA. Requires 1 <= R <= 65535, C in {1, 2},
 * start % 4 == 0, block_size == 0 or multiple of 32 in [32, 1024].
 * Output width K = (C == 2 ? 6 : 2), with total replicate weight sum(w_i) in column 0.
 */
gb_status_t gb_cuda_iid_poisson(const float* F, uint32_t R, uint32_t n, uint32_t C, uint32_t B,
                                uint32_t start, uint32_t k0, uint32_t k1, uint32_t block_size,
                                float* out, double* kernel_ms);

/* Resident CUDA Graph handle for zero-host-overhead repeated Rao-Wu launches. */
typedef struct gb_cuda_rao_wu_handle gb_cuda_rao_wu_handle_t;

gb_status_t gb_cuda_rao_wu_create(const float* ytilde, const uint32_t* offset, const float* scale,
                                  uint32_t H, uint32_t B, uint32_t start, uint32_t k0, uint32_t k1,
                                  gb_cuda_rao_wu_variant_t variant, uint32_t block_size,
                                  int use_graph, gb_cuda_rao_wu_handle_t** handle_out);

gb_status_t gb_cuda_rao_wu_run(gb_cuda_rao_wu_handle_t* handle, float* out_host,
                               double* kernel_ms);
void gb_cuda_rao_wu_destroy(gb_cuda_rao_wu_handle_t* handle);

#ifdef __cplusplus
}
#endif

#endif /* GPU_BOOTSTRAP_H */
