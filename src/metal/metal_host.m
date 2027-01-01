/*
 * Native Apple Metal host runtime for stratified Rao-Wu and matrix-free T = W Phi.
 *
 * Compiles src/metal/rao_wu.metal and src/metal/implicit_gemm.metal directly
 * through Apple's Metal framework and executes on Apple Silicon unified memory
 * with zero Python or PyTorch dependency.
 */

#if !__has_feature(objc_arc)
#error "metal_host.m must be compiled with ARC enabled (-fobjc-arc)"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gpu_bootstrap.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_pipe_rw_thr = nil;
static id<MTLComputePipelineState> g_pipe_rw_thr_rec = nil;
static id<MTLComputePipelineState> g_pipe_rw_sg = nil;
static id<MTLComputePipelineState> g_pipe_rw_sg_rec = nil;
static id<MTLComputePipelineState> g_pipe_gemm_k8 = nil;
static id<MTLComputePipelineState> g_pipe_gemm_k32 = nil;
static char g_device_name[256] = {0};

typedef struct {
  uint32_t n;
  uint32_t k;
  uint32_t B;
  uint32_t k0;
  uint32_t k1;
  uint32_t row0;
  uint32_t q_offset;
  uint32_t scheme;
  uint32_t bits;
  uint32_t rounds;
  uint32_t use_comp;
  uint32_t pad;
} gb_metal_gemm_cfg_t;

static NSString* resolve_shader_path(NSString* filename, const char* env_var,
                                     NSString* sibling_dir) {
  NSFileManager* fm = [NSFileManager defaultManager];

  if (env_var) {
    const char* env_path = getenv(env_var);
    if (env_path && env_path[0] != '\0') {
      NSString* p = [[NSString stringWithUTF8String:env_path] stringByResolvingSymlinksInPath];
      if ([fm fileExistsAtPath:p]) return p;
    }
  }

  if (sibling_dir) {
    NSString* cand = [[sibling_dir stringByAppendingPathComponent:filename] stringByStandardizingPath];
    if ([fm fileExistsAtPath:cand]) return cand;
  }

  /* Search relative to this shared library / executable via dladdr (resolving symlinks). */
  Dl_info info;
  if (dladdr((const void*)gb_metal_available, &info) && info.dli_fname) {
    NSString* resolved =
        [[NSString stringWithUTF8String:info.dli_fname] stringByResolvingSymlinksInPath];
    NSString* bin_dir = [resolved stringByDeletingLastPathComponent];
    NSArray<NSString*>* candidates = @[
      [bin_dir stringByAppendingPathComponent:[@"_native/metal" stringByAppendingPathComponent:filename]],
      [bin_dir stringByAppendingPathComponent:[@"src/metal" stringByAppendingPathComponent:filename]],
      [bin_dir stringByAppendingPathComponent:[@"../src/metal" stringByAppendingPathComponent:filename]],
      [bin_dir stringByAppendingPathComponent:[@"../../src/metal" stringByAppendingPathComponent:filename]],
    ];
    for (NSString* cand in candidates) {
      NSString* std = [cand stringByStandardizingPath];
      if ([fm fileExistsAtPath:std]) return std;
    }
  }

#ifdef GPU_BOOTSTRAP_METAL_SHADER_PATH
  {
    NSString* compile_path = @GPU_BOOTSTRAP_METAL_SHADER_PATH;
    if ([filename isEqualToString:@"rao_wu.metal"] && [fm fileExistsAtPath:compile_path]) {
      return compile_path;
    }
    NSString* compile_dir = [compile_path stringByDeletingLastPathComponent];
    NSString* sib = [[compile_dir stringByAppendingPathComponent:filename] stringByStandardizingPath];
    if ([fm fileExistsAtPath:sib]) return sib;
  }
#endif

  NSString* cwd_rel = [@"src/metal" stringByAppendingPathComponent:filename];
  if ([fm fileExistsAtPath:cwd_rel]) return cwd_rel;

  return nil;
}

static id<MTLComputePipelineState> compile_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib,
                                                    NSString* fn_name) {
  if (!lib) return nil;
  id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
  if (!fn) return nil;
  NSError* err = nil;
  return [dev newComputePipelineStateWithFunction:fn error:&err];
}

static void init_metal_once(void) {
  static dispatch_once_t once_token;
  dispatch_once(&once_token, ^{
    @autoreleasepool {
      id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
      if (!dev) return;

      NSString* rw_path = resolve_shader_path(@"rao_wu.metal", "GPU_BOOTSTRAP_METAL_SHADER", nil);
      if (!rw_path) return;

      NSError* err = nil;
      NSString* rw_src = [NSString stringWithContentsOfFile:rw_path
                                                   encoding:NSUTF8StringEncoding
                                                      error:&err];
      if (!rw_src) return;

      /* Note: newLibraryWithSource may populate `err` with non-fatal warnings. */
      err = nil;
      id<MTLLibrary> rw_lib = [dev newLibraryWithSource:rw_src options:nil error:&err];
      if (!rw_lib) return;

      id<MTLComputePipelineState> pipe_rw_thr =
          compile_pipeline(dev, rw_lib, @"rao_wu_philox_thread");
      id<MTLComputePipelineState> pipe_rw_thr_rec =
          compile_pipeline(dev, rw_lib, @"rao_wu_philox_thread_rec");
      id<MTLComputePipelineState> pipe_rw_sg =
          compile_pipeline(dev, rw_lib, @"rao_wu_philox_simdgroup");
      id<MTLComputePipelineState> pipe_rw_sg_rec =
          compile_pipeline(dev, rw_lib, @"rao_wu_philox_simdgroup_rec");
      if (!pipe_rw_thr || !pipe_rw_thr_rec || !pipe_rw_sg || !pipe_rw_sg_rec) return;

      id<MTLCommandQueue> queue = [dev newCommandQueue];
      if (!queue) return;

      /* Compile implicit GEMM MMA shader with safe math to preserve Neumaier error terms. */
      id<MTLComputePipelineState> pipe_gemm_k8 = nil;
      id<MTLComputePipelineState> pipe_gemm_k32 = nil;
      NSString* rw_dir = [rw_path stringByDeletingLastPathComponent];
      NSString* gemm_path = resolve_shader_path(@"implicit_gemm.metal",
                                                "GPU_BOOTSTRAP_METAL_GEMM_SHADER", rw_dir);
      if (gemm_path) {
        err = nil;
        NSString* gemm_src = [NSString stringWithContentsOfFile:gemm_path
                                                       encoding:NSUTF8StringEncoding
                                                          error:&err];
        if (gemm_src) {
          MTLCompileOptions* gemm_opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
          if (@available(macOS 15.0, *)) {
            gemm_opts.mathMode = MTLMathModeSafe;
          } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            gemm_opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
          }
#else
          gemm_opts.fastMathEnabled = NO;
#endif
          err = nil;
          id<MTLLibrary> gemm_lib = [dev newLibraryWithSource:gemm_src options:gemm_opts error:&err];
          if (gemm_lib) {
            pipe_gemm_k8 = compile_pipeline(dev, gemm_lib, @"implicit_gemm_mma_k8");
            pipe_gemm_k32 = compile_pipeline(dev, gemm_lib, @"implicit_gemm_mma_k32");
          }
        }
      }

      /* Publish globals only after core pipelines and command queue succeed. */
      g_device = dev;
      g_queue = queue;
      g_pipe_rw_thr = pipe_rw_thr;
      g_pipe_rw_thr_rec = pipe_rw_thr_rec;
      g_pipe_rw_sg = pipe_rw_sg;
      g_pipe_rw_sg_rec = pipe_rw_sg_rec;
      g_pipe_gemm_k8 = pipe_gemm_k8;
      g_pipe_gemm_k32 = pipe_gemm_k32;
      const char* name = [[dev name] UTF8String];
      if (name) {
        strncpy(g_device_name, name, sizeof(g_device_name) - 1);
        g_device_name[sizeof(g_device_name) - 1] = '\0';
      }
    }
  });
}

static double command_elapsed_ms(id<MTLCommandBuffer> cmd, const struct timespec* t0,
                                 const struct timespec* t1) {
  if (@available(macOS 10.15, *)) {
    double gs = [cmd GPUStartTime];
    double ge = [cmd GPUEndTime];
    if (gs > 0.0 && ge > gs) return (ge - gs) * 1000.0;
  }
  return (double)(t1->tv_sec - t0->tv_sec) * 1000.0 + (double)(t1->tv_nsec - t0->tv_nsec) / 1e6;
}

int gb_metal_available(void) {
  init_metal_once();
  return (g_device != nil && g_pipe_rw_sg != nil && g_queue != nil) ? 1 : 0;
}

const char* gb_metal_device_name(void) {
  init_metal_once();
  return g_device_name;
}

static gb_status_t validate_rao_wu_metal(const float* ytilde, const uint32_t* offset,
                                         const float* scale, uint32_t H, uint32_t B,
                                         id<MTLComputePipelineState> pipe,
                                         uint32_t* threads_per_group_io,
                                         uint32_t* sg_per_tg_out) {
  if (!ytilde || !offset || !scale || H == 0 || B == 0) return GB_ERR_INVALID_ARG;
  if (offset[0] != 0) return GB_ERR_INVALID_ARG;
  for (uint32_t h = 0; h < H; ++h) {
    if (offset[h + 1] <= offset[h]) return GB_ERR_INVALID_ARG;
  }

  uint32_t simd_w = (uint32_t)[pipe threadExecutionWidth];
  uint32_t max_tpg = (uint32_t)[pipe maxTotalThreadsPerThreadgroup];
  if (simd_w == 0 || max_tpg < simd_w) return GB_ERR_RUNTIME;
  uint32_t max_safe = (max_tpg / simd_w) * simd_w;

  uint32_t tpg = *threads_per_group_io;
  if (tpg == 0) {
    tpg = 128u <= max_safe ? 128u : max_safe;
  } else if (tpg % simd_w != 0 || tpg > max_safe) {
    return GB_ERR_INVALID_ARG;
  }

  *threads_per_group_io = tpg;
  *sg_per_tg_out = tpg / simd_w;
  return GB_OK;
}

static id<MTLBuffer> build_threshold_buffer(const uint32_t* offset, uint32_t H) {
  uint32_t stack_buf[256];
  uint32_t* thr = stack_buf;
  if (H > 256u) {
    thr = (uint32_t*)malloc((size_t)H * sizeof(uint32_t));
    if (!thr) return nil;
  }
  for (uint32_t h = 0; h < H; ++h) {
    uint32_t n_h = offset[h + 1] - offset[h];
    thr[h] = (0u - n_h) % n_h;
  }
  id<MTLBuffer> buf = [g_device newBufferWithBytes:thr
                                            length:(NSUInteger)H * sizeof(uint32_t)
                                           options:MTLResourceStorageModeShared];
  if (thr != stack_buf) free(thr);
  return buf;
}

static int prefer_thread_kernel(uint32_t B, uint32_t n, uint32_t H) {
  uint32_t avg_nh = (H > 0u) ? (n / H) : n;
  return (B >= 4096u) || (B >= 512u && avg_nh < 128u);
}

gb_status_t gb_metal_rao_wu(const float* ytilde, const uint32_t* offset, const float* scale,
                            uint32_t H, uint32_t B, uint32_t start, uint32_t k0, uint32_t k1,
                            uint32_t record, uint32_t threads_per_group, float* out,
                            uint32_t* index, double* elapsed_ms) {
  if (!out) return GB_ERR_INVALID_ARG;
  if (!gb_metal_available()) return GB_ERR_NO_DEVICE;

  uint32_t sg_per_tg = 0;
  gb_status_t st = validate_rao_wu_metal(ytilde, offset, scale, H, B, g_pipe_rw_sg,
                                         &threads_per_group, &sg_per_tg);
  if (st != GB_OK) return st;

  uint32_t n = offset[H];
  uint32_t draws = n - H;
  if (record > B) record = B;
  uint32_t rec_eff = (record > 0 && index != NULL && draws > 0) ? record : 0u;

  int use_thr = prefer_thread_kernel(B, n, H);
  id<MTLComputePipelineState> pipe =
      use_thr ? (rec_eff > 0 ? g_pipe_rw_thr_rec : g_pipe_rw_thr)
              : (rec_eff > 0 ? g_pipe_rw_sg_rec : g_pipe_rw_sg);

  uint32_t cfg[7] = {H, start, k0, k1, draws, rec_eff, B};
  size_t idx_bytes =
      rec_eff > 0 ? (size_t)rec_eff * (size_t)draws * sizeof(uint32_t) : sizeof(uint32_t);

  @autoreleasepool {
    MTLResourceOptions opts = MTLResourceStorageModeShared;
    id<MTLBuffer> buf_y = [g_device newBufferWithBytes:ytilde
                                                length:(NSUInteger)n * sizeof(float)
                                               options:opts];
    id<MTLBuffer> buf_offset = [g_device newBufferWithBytes:offset
                                                     length:((NSUInteger)H + 1u) * sizeof(uint32_t)
                                                    options:opts];
    id<MTLBuffer> buf_scale = [g_device newBufferWithBytes:scale
                                                    length:(NSUInteger)H * sizeof(float)
                                                   options:opts];
    id<MTLBuffer> buf_cfg = [g_device newBufferWithBytes:cfg length:sizeof(cfg) options:opts];
    id<MTLBuffer> buf_out = [g_device newBufferWithLength:(NSUInteger)B * sizeof(float)
                                                  options:opts];
    id<MTLBuffer> buf_index = [g_device newBufferWithLength:(NSUInteger)idx_bytes options:opts];
    id<MTLBuffer> buf_thr = build_threshold_buffer(offset, H);
    if (!buf_y || !buf_offset || !buf_scale || !buf_cfg || !buf_out || !buf_index || !buf_thr) {
      return GB_ERR_ALLOC;
    }

    id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
    if (!cmd || !enc) return GB_ERR_RUNTIME;

    [enc setComputePipelineState:pipe];
    [enc setBuffer:buf_y offset:0 atIndex:0];
    [enc setBuffer:buf_offset offset:0 atIndex:1];
    [enc setBuffer:buf_scale offset:0 atIndex:2];
    [enc setBuffer:buf_cfg offset:0 atIndex:3];
    [enc setBuffer:buf_out offset:0 atIndex:4];
    [enc setBuffer:buf_index offset:0 atIndex:5];
    [enc setBuffer:buf_thr offset:0 atIndex:6];

    uint32_t grid_groups = use_thr ? ((B + threads_per_group - 1u) / threads_per_group)
                                   : ((B + sg_per_tg - 1u) / sg_per_tg);
    MTLSize grid = MTLSizeMake((NSUInteger)grid_groups, 1, 1);
    MTLSize tg = MTLSizeMake((NSUInteger)threads_per_group, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    [cmd commit];
    [cmd waitUntilCompleted];
    clock_gettime(CLOCK_MONOTONIC, &t1);

    if ([cmd status] != MTLCommandBufferStatusCompleted) return GB_ERR_RUNTIME;
    if (elapsed_ms) *elapsed_ms = command_elapsed_ms(cmd, &t0, &t1);

    memcpy(out, [buf_out contents], (size_t)B * sizeof(float));
    if (rec_eff > 0) memcpy(index, [buf_index contents], idx_bytes);
  }
  return GB_OK;
}

struct gb_metal_rao_wu_handle {
  CFTypeRef buf_y;
  CFTypeRef buf_offset;
  CFTypeRef buf_scale;
  CFTypeRef buf_cfg;
  CFTypeRef buf_out;
  CFTypeRef buf_index;
  CFTypeRef buf_thr;
  uint32_t B;
  uint32_t threads_per_group;
  uint32_t grid_groups;
  int use_thr;
};

gb_status_t gb_metal_rao_wu_create(const float* ytilde, const uint32_t* offset, const float* scale,
                                   uint32_t H, uint32_t B, uint32_t start, uint32_t k0, uint32_t k1,
                                   uint32_t threads_per_group,
                                   gb_metal_rao_wu_handle_t** handle_out) {
  if (!handle_out) return GB_ERR_INVALID_ARG;
  *handle_out = NULL;
  if (!gb_metal_available()) return GB_ERR_NO_DEVICE;

  uint32_t sg_per_tg = 0;
  gb_status_t st = validate_rao_wu_metal(ytilde, offset, scale, H, B, g_pipe_rw_sg,
                                         &threads_per_group, &sg_per_tg);
  if (st != GB_OK) return st;

  gb_metal_rao_wu_handle_t* h =
      (gb_metal_rao_wu_handle_t*)calloc(1, sizeof(gb_metal_rao_wu_handle_t));
  if (!h) return GB_ERR_ALLOC;

  uint32_t n = offset[H];
  uint32_t draws = n - H;
  uint32_t cfg[7] = {H, start, k0, k1, draws, 0u, B};
  int use_thr = prefer_thread_kernel(B, n, H);

  @autoreleasepool {
    MTLResourceOptions opts = MTLResourceStorageModeShared;
    id<MTLBuffer> buf_y = [g_device newBufferWithBytes:ytilde
                                                length:(NSUInteger)n * sizeof(float)
                                               options:opts];
    id<MTLBuffer> buf_offset = [g_device newBufferWithBytes:offset
                                                     length:((NSUInteger)H + 1u) * sizeof(uint32_t)
                                                    options:opts];
    id<MTLBuffer> buf_scale = [g_device newBufferWithBytes:scale
                                                    length:(NSUInteger)H * sizeof(float)
                                                   options:opts];
    id<MTLBuffer> buf_cfg = [g_device newBufferWithBytes:cfg length:sizeof(cfg) options:opts];
    id<MTLBuffer> buf_out = [g_device newBufferWithLength:(NSUInteger)B * sizeof(float)
                                                  options:opts];
    id<MTLBuffer> buf_index = [g_device newBufferWithLength:sizeof(uint32_t) options:opts];
    id<MTLBuffer> buf_thr = build_threshold_buffer(offset, H);
    if (!buf_y || !buf_offset || !buf_scale || !buf_cfg || !buf_out || !buf_index || !buf_thr) {
      free(h);
      return GB_ERR_ALLOC;
    }

    h->buf_y = CFBridgingRetain(buf_y);
    h->buf_offset = CFBridgingRetain(buf_offset);
    h->buf_scale = CFBridgingRetain(buf_scale);
    h->buf_cfg = CFBridgingRetain(buf_cfg);
    h->buf_out = CFBridgingRetain(buf_out);
    h->buf_index = CFBridgingRetain(buf_index);
    h->buf_thr = CFBridgingRetain(buf_thr);
    h->B = B;
    h->threads_per_group = threads_per_group;
    h->use_thr = use_thr;
    h->grid_groups = use_thr ? ((B + threads_per_group - 1u) / threads_per_group)
                             : ((B + sg_per_tg - 1u) / sg_per_tg);
  }

  *handle_out = h;
  return GB_OK;
}

gb_status_t gb_metal_rao_wu_run(gb_metal_rao_wu_handle_t* h, float* out_host, double* elapsed_ms) {
  if (!h) return GB_ERR_INVALID_ARG;
  if (!gb_metal_available()) return GB_ERR_NO_DEVICE;

  @autoreleasepool {
    id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
    if (!cmd || !enc) return GB_ERR_RUNTIME;

    [enc setComputePipelineState:(h->use_thr ? g_pipe_rw_thr : g_pipe_rw_sg)];
    [enc setBuffer:(__bridge id<MTLBuffer>)h->buf_y offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)h->buf_offset offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)h->buf_scale offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)h->buf_cfg offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)h->buf_out offset:0 atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)h->buf_index offset:0 atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)h->buf_thr offset:0 atIndex:6];

    MTLSize grid = MTLSizeMake((NSUInteger)h->grid_groups, 1, 1);
    MTLSize tg = MTLSizeMake((NSUInteger)h->threads_per_group, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    [cmd commit];
    [cmd waitUntilCompleted];
    clock_gettime(CLOCK_MONOTONIC, &t1);

    if ([cmd status] != MTLCommandBufferStatusCompleted) return GB_ERR_RUNTIME;
    if (elapsed_ms) *elapsed_ms = command_elapsed_ms(cmd, &t0, &t1);

    if (out_host) {
      id<MTLBuffer> buf_out = (__bridge id<MTLBuffer>)h->buf_out;
      memcpy(out_host, [buf_out contents], (size_t)h->B * sizeof(float));
    }
  }
  return GB_OK;
}

void gb_metal_rao_wu_destroy(gb_metal_rao_wu_handle_t* h) {
  if (!h) return;
  if (h->buf_y) CFRelease(h->buf_y);
  if (h->buf_offset) CFRelease(h->buf_offset);
  if (h->buf_scale) CFRelease(h->buf_scale);
  if (h->buf_cfg) CFRelease(h->buf_cfg);
  if (h->buf_out) CFRelease(h->buf_out);
  if (h->buf_index) CFRelease(h->buf_index);
  if (h->buf_thr) CFRelease(h->buf_thr);
  free(h);
}

gb_status_t gb_metal_implicit_gemm(const float* phi, uint32_t n, uint32_t k, uint32_t B,
                                   uint64_t seed, const gb_gemm_opts_t* opts, double* out,
                                   double* elapsed_ms) {
  if (!phi || !out || n == 0 || k == 0 || B == 0) return GB_ERR_INVALID_ARG;
  gb_gemm_opts_t o = opts ? *opts : gb_gemm_opts_default();
  if (o.scheme != GB_WEIGHT_POISSON && o.scheme != GB_WEIGHT_RADEMACHER) return GB_ERR_INVALID_ARG;
  if (o.accum != GB_ACCUM_FP64 && o.accum != GB_ACCUM_FP32 && o.accum != GB_ACCUM_COMPENSATED) {
    return GB_ERR_INVALID_ARG;
  }
  if (o.scheme == GB_WEIGHT_POISSON && o.bits != 16 && o.bits != 32) return GB_ERR_INVALID_ARG;
  if (o.rounds < 1 || o.row0 < 0 || o.col0 < 0 || (o.col0 % 128) != 0) return GB_ERR_INVALID_ARG;

  if (!gb_metal_available() || g_pipe_gemm_k8 == nil || g_pipe_gemm_k32 == nil) {
    return GB_ERR_NO_DEVICE;
  }

  if ((size_t)n > SIZE_MAX / (size_t)k || (size_t)B > SIZE_MAX / (size_t)k) return GB_ERR_ALLOC;
  size_t phi_elems = (size_t)n * (size_t)k;
  size_t out_elems = (size_t)B * (size_t)k;
  if (phi_elems > SIZE_MAX / sizeof(float) || out_elems > SIZE_MAX / (2u * sizeof(float))) {
    return GB_ERR_ALLOC;
  }

  uint32_t wpb = (o.scheme == GB_WEIGHT_RADEMACHER) ? 128u : (o.bits == 32 ? 4u : 8u);
  gb_metal_gemm_cfg_t cfg;
  cfg.n = n;
  cfg.k = k;
  cfg.B = B;
  cfg.k0 = (uint32_t)(seed & 0xFFFFFFFFu);
  cfg.k1 = (uint32_t)((seed >> 32) & 0xFFFFFFFFu);
  cfg.row0 = (uint32_t)((uint64_t)o.row0);
  cfg.q_offset = (uint32_t)((uint64_t)o.col0 / wpb);
  cfg.scheme = (o.scheme == GB_WEIGHT_RADEMACHER) ? 1u : 0u;
  cfg.bits = (uint32_t)o.bits;
  cfg.rounds = (uint32_t)o.rounds;
  cfg.use_comp = (o.accum == GB_ACCUM_FP32) ? 0u : 1u;
  cfg.pad = 0u;

  @autoreleasepool {
    MTLResourceOptions res_opts = MTLResourceStorageModeShared;
    id<MTLBuffer> buf_phi = [g_device newBufferWithBytes:phi
                                                  length:(NSUInteger)(phi_elems * sizeof(float))
                                                 options:res_opts];
    id<MTLBuffer> buf_out = [g_device newBufferWithLength:(NSUInteger)(out_elems * 2u * sizeof(float))
                                                  options:res_opts];
    if (!buf_phi || !buf_out) return GB_ERR_ALLOC;

    id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
    if (!cmd || !enc) return GB_ERR_RUNTIME;

    if (k <= 8u) {
      [enc setComputePipelineState:g_pipe_gemm_k8];
      [enc setBuffer:buf_phi offset:0 atIndex:0];
      [enc setBuffer:buf_out offset:0 atIndex:1];
      [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
      MTLSize grid = MTLSizeMake((NSUInteger)((B + 31u) / 32u), 1, 1);
      MTLSize tg = MTLSizeMake(128, 1, 1);
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    } else {
      [enc setComputePipelineState:g_pipe_gemm_k32];
      [enc setBuffer:buf_phi offset:0 atIndex:0];
      [enc setBuffer:buf_out offset:0 atIndex:1];
      [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
      MTLSize grid = MTLSizeMake((NSUInteger)((B + 31u) / 32u),
                                 (NSUInteger)((k + 31u) / 32u), 1);
      MTLSize tg = MTLSizeMake(128, 1, 1);
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }
    [enc endEncoding];

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    [cmd commit];
    [cmd waitUntilCompleted];
    clock_gettime(CLOCK_MONOTONIC, &t1);

    if ([cmd status] != MTLCommandBufferStatusCompleted) return GB_ERR_RUNTIME;
    if (elapsed_ms) *elapsed_ms = command_elapsed_ms(cmd, &t0, &t1);

    const float* pairs = (const float*)[buf_out contents];
    if (o.accumulate_into_out) {
      for (size_t i = 0; i < out_elems; ++i) {
        out[i] += (double)pairs[2u * i] + (double)pairs[2u * i + 1u];
      }
    } else {
      for (size_t i = 0; i < out_elems; ++i) {
        out[i] = (double)pairs[2u * i] + (double)pairs[2u * i + 1u];
      }
    }
  }
  return GB_OK;
}
