/*
 * gpu_bootstrap.h - Public C11 API for gpu-bootstrap.
 *
 * Matrix-free bootstrap resampling across multi-core CPUs (OpenMP + AVX-512),
 * NVIDIA GPUs (CUDA), and Apple Silicon GPUs (Metal). Every backend uses
 * counter-based Philox4x32-10 draws so results are bit-reproducible regardless
 * of how work is partitioned across threads, SIMD lanes, or GPU warps.
 */

#ifndef GPU_BOOTSTRAP_H
#define GPU_BOOTSTRAP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes returned by runtime / GPU entry points. */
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

/* -------------------------------------------------------------------------
 * Runtime capability introspection
 * ------------------------------------------------------------------------- */

int gb_threads_available(void);
int gb_simd_bits(void);
int gb_openmp_enabled(void);

/* -------------------------------------------------------------------------
 * Philox4x32-r PRNG and Lemire exact bounded-integer draws
 * ------------------------------------------------------------------------- */

/* In-place Philox4x32 with `rounds` rounds (standard is 10). */
void gb_philox4x32_r(uint32_t c[4], uint32_t k0, uint32_t k1, int rounds);

/*
 * Draw B x `draws` exact uniform indices in [0, n_h) using Lemire's rejection.
 * Row b uses counter (j / 4, start + b, group, retry).
 */
void gb_draw_indices_cpu(int64_t n_h, int64_t B, int64_t draws, uint32_t group,
                         int64_t start, uint32_t k0, uint32_t k1, uint32_t* out);

/* -------------------------------------------------------------------------
 * Stratified Rao-Wu survey bootstrap (CPU OpenMP + AVX-512)
 * ------------------------------------------------------------------------- */

void gb_rao_wu_cpu(const double* y, const int64_t* offset, const double* scale,
                   int64_t H, int64_t B, int64_t start, uint32_t k0, uint32_t k1,
                   int64_t record, int threads, double* out, uint32_t* index);

void gb_rao_wu_cpu_simd(const double* y, const int64_t* offset, const double* scale,
                        int64_t H, int64_t B, int64_t start, uint32_t k0, uint32_t k1,
                        int64_t record, int threads, double* out, uint32_t* index);

/* -------------------------------------------------------------------------
 * i.i.d. moments bootstrap (CPU OpenMP + AVX-512)
 *
 * F has shape (R, n, C) row-major float32 with C in {1, 2}.
 * out has shape (R, B, K) row-major float64 with K = (C == 2 ? 5 : 1).
 * ------------------------------------------------------------------------- */

void gb_iid_moments_cpu(const float* F, int64_t R, int64_t n, int64_t C, int64_t B,
                        int64_t start, uint32_t k0, uint32_t k1, int64_t record,
                        int threads, double* out, uint32_t* index);

void gb_iid_moments_cpu_simd(const float* F, int64_t R, int64_t n, int64_t C, int64_t B,
                             int64_t start, uint32_t k0, uint32_t k1, int64_t record,
                             int threads, double* out, uint32_t* index);

/* -------------------------------------------------------------------------
 * Matrix-free weighted sums T = W Phi (CPU OpenMP twin of the GPU kernel)
 *
 * Uses 2D uint32 Philox counter (q, row0 + b, 0, 0) matching the Triton GPU
 * implicit GEMM kernel bit for bit.
 * ------------------------------------------------------------------------- */

/* Materialize B x n weight matrix W (int32) for testing and inspection. */
void gb_weights_cpu(int64_t n, int64_t B, uint64_t seed, int scheme, int bits,
                    int rounds, int64_t row0, int threads, int32_t* out);

/*
 * Compute T = W Phi where Phi is n x k row-major float64 and out is B x k float64.
 * When simulate_fp16_split != 0, scales each column into [-1, 1] and splits into
 * IEEE-754 binary16 (hi + lo) halves to mirror the Tensor Core numerical path.
 */
void gb_implicit_gemm_cpu(const double* phi, int64_t n, int64_t k, int64_t B,
                          uint64_t seed, int scheme, int bits, int rounds,
                          int64_t row0, int accum_mode, int block_n,
                          int simulate_fp16_split, int threads, double* out);

/* -------------------------------------------------------------------------
 * Statistical estimators and confidence intervals (CPU C11)
 * ------------------------------------------------------------------------- */

/* Compute Pearson correlation from `count` 5-sum rows [sx, sy, sxx, syy, sxy]. */
void gb_correlation_from_sums(const double* sums, int64_t count, int64_t n, double* out);

/* Leave-one-out jackknife correlations for an n x 2 float32 sample F. */
void gb_jackknife_correlation(const float* F, int64_t n, double* out);

/*
 * Compute standard (normal), percentile, and BCa two-sided (1 - alpha) intervals
 * from B bootstrap replicates, point estimate theta, and n jackknife values.
 */
int gb_intervals_from_replicates(const double* replicates, int64_t B, double theta,
                                 const double* jackknife, int64_t n, double alpha,
                                 double out_std[2], double out_pct[2], double out_bca[2]);

/* -------------------------------------------------------------------------
 * Apple Silicon native Metal backend (compiled on macOS, stubs elsewhere)
 * ------------------------------------------------------------------------- */

int gb_metal_available(void);
const char* gb_metal_device_name(void);

int gb_metal_rao_wu(const float* y, const uint32_t* offset, const float* scale,
                    uint32_t H, uint32_t B, uint32_t start, uint32_t k0, uint32_t k1,
                    uint32_t record, uint32_t threads_per_group, float* out,
                    uint32_t* index, double* elapsed_ms);

/* -------------------------------------------------------------------------
 * NVIDIA CUDA native backend (compiled when built with nvcc / USE_CUDA=1)
 * ------------------------------------------------------------------------- */

int gb_cuda_available(void);
int gb_cuda_device_name(char* buf, int buf_len);

int gb_cuda_rao_wu(const float* y, const uint32_t* offset, const float* scale,
                   uint32_t H, uint32_t B, uint32_t start, uint32_t k0, uint32_t k1,
                   uint32_t record, int variant, uint32_t block_size, float* out,
                   uint32_t* index, double* kernel_ms);

int gb_cuda_iid_moments(const float* F, uint32_t R, uint32_t n, uint32_t C,
                        uint32_t B, uint32_t start, uint32_t k0, uint32_t k1,
                        uint32_t record, int variant, uint32_t block_size,
                        float* out, uint32_t* index, double* kernel_ms);

int gb_cuda_iid_poisson(const float* F, uint32_t R, uint32_t n, uint32_t C,
                        uint32_t B, uint32_t start, uint32_t k0, uint32_t k1,
                        uint32_t block_size, float* out, double* kernel_ms);

/* Resident CUDA Graph handle for zero-host-overhead repeated Rao-Wu launches. */
typedef struct gb_cuda_rao_wu_handle gb_cuda_rao_wu_handle_t;

int gb_cuda_rao_wu_create(const float* y, const uint32_t* offset, const float* scale,
                          uint32_t H, uint32_t B, uint32_t start, uint32_t k0, uint32_t k1,
                          int variant, uint32_t block_size, int use_graph,
                          gb_cuda_rao_wu_handle_t** handle_out);

int gb_cuda_rao_wu_run(gb_cuda_rao_wu_handle_t* handle, float* out_host, double* kernel_ms);
void gb_cuda_rao_wu_destroy(gb_cuda_rao_wu_handle_t* handle);

#ifdef __cplusplus
}
#endif

#endif /* GPU_BOOTSTRAP_H */
