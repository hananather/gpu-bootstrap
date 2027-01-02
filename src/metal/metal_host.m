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
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLLibrary> g_gemm_lib = nil;
static id<MTLComputePipelineState> g_pipe_rw_thr = nil;
static id<MTLComputePipelineState> g_pipe_rw_thr_rec = nil;
static id<MTLComputePipelineState> g_pipe_rw_sub4 = nil;
static id<MTLComputePipelineState> g_pipe_rw_sub4_rec = nil;
static id<MTLComputePipelineState> g_pipe_rw_sg = nil;
static id<MTLComputePipelineState> g_pipe_rw_sg_rec = nil;
static id<MTLComputePipelineState> g_pipe_gemm_reduce = nil;
static id<MTLComputePipelineState> g_gemm_psos[4][32]; /* [0=k8,1=k32,2=k64,3=dot_k4][5-bit flags] */
static pthread_mutex_t g_pso_mu = PTHREAD_MUTEX_INITIALIZER;
static size_t g_page_size = 16384u;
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
  uint32_t n_chunk;
} gb_metal_gemm_cfg_t;

typedef struct {
  uint32_t out_elems;
  uint32_t n_splits;
  uint32_t use_comp;
  uint32_t pad;
} gb_metal_reduce_cfg_t;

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

/* Compile (once per specialization) a function_constant-specialized GEMM pipeline. */
static id<MTLComputePipelineState> get_gemm_pso(int kern_id, bool is_rad, bool bits32,
                                                bool use_comp, bool rounds10, bool aligned_k) {
  int bits_key = is_rad ? 0 : (bits32 ? 1 : 0);
  int key = (is_rad ? 1 : 0) | (bits_key << 1) | (use_comp ? 4 : 0) | (rounds10 ? 8 : 0) |
            (aligned_k ? 16 : 0);
  pthread_mutex_lock(&g_pso_mu);
  id<MTLComputePipelineState> pso = g_gemm_psos[kern_id][key];
  if (pso == nil && g_gemm_lib != nil) {
    static NSString* const kNames[4] = {
      @"implicit_gemm_mma_k8",
      @"implicit_gemm_mma_k32",
      @"implicit_gemm_mma_k64",
      @"implicit_gemm_dot_k4",
    };
    MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
    [cv setConstantValue:&is_rad type:MTLDataTypeBool atIndex:0];
    bool b32 = (bits_key != 0);
    [cv setConstantValue:&b32 type:MTLDataTypeBool atIndex:1];
    [cv setConstantValue:&use_comp type:MTLDataTypeBool atIndex:2];
    [cv setConstantValue:&rounds10 type:MTLDataTypeBool atIndex:3];
    [cv setConstantValue:&aligned_k type:MTLDataTypeBool atIndex:4];
    NSError* err = nil;
    id<MTLFunction> fn = [g_gemm_lib newFunctionWithName:kNames[kern_id]
                                          constantValues:cv
                                                   error:&err];
    if (fn) {
      err = nil;
      pso = [g_device newComputePipelineStateWithFunction:fn error:&err];
      g_gemm_psos[kern_id][key] = pso;
    }
  }
  pthread_mutex_unlock(&g_pso_mu);
  return pso;
}

/* Zero-copy unified-memory MTLBuffer when ptr and length are page-aligned; safe copy fallback. */
static id<MTLBuffer> make_readonly_buffer(const void* ptr, size_t bytes) {
  if (bytes >= g_page_size && (((uintptr_t)ptr) & (g_page_size - 1u)) == 0u &&
      (bytes & (g_page_size - 1u)) == 0u) {
    id<MTLBuffer> nocopy = [g_device newBufferWithBytesNoCopy:(void*)ptr
                                                       length:(NSUInteger)bytes
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
    if (nocopy) return nocopy;
  }
  return [g_device newBufferWithBytes:ptr
                               length:(NSUInteger)bytes
                              options:MTLResourceStorageModeShared];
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
      id<MTLComputePipelineState> pipe_rw_sub4 =
          compile_pipeline(dev, rw_lib, @"rao_wu_philox_sub4");
      id<MTLComputePipelineState> pipe_rw_sub4_rec =
          compile_pipeline(dev, rw_lib, @"rao_wu_philox_sub4_rec");
      id<MTLComputePipelineState> pipe_rw_sg =
          compile_pipeline(dev, rw_lib, @"rao_wu_philox_simdgroup");
      id<MTLComputePipelineState> pipe_rw_sg_rec =
          compile_pipeline(dev, rw_lib, @"rao_wu_philox_simdgroup_rec");
      if (!pipe_rw_thr || !pipe_rw_thr_rec || !pipe_rw_sub4 || !pipe_rw_sub4_rec ||
          !pipe_rw_sg || !pipe_rw_sg_rec) {
        return;
      }

      id<MTLCommandQueue> queue = [dev newCommandQueue];
      if (!queue) return;

      /* Compile implicit GEMM MMA shader with safe math to preserve Neumaier error terms. */
      id<MTLLibrary> gemm_lib = nil;
      id<MTLComputePipelineState> pipe_gemm_reduce = nil;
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
          gemm_lib = [dev newLibraryWithSource:gemm_src options:gemm_opts error:&err];
          if (gemm_lib) {
            pipe_gemm_reduce = compile_pipeline(dev, gemm_lib, @"implicit_gemm_reduce_splits");
          }
        }
      }

      /* Publish globals only after core pipelines and command queue succeed. */
      long ps = sysconf(_SC_PAGESIZE);
      g_page_size = (ps > 0) ? (size_t)ps : 16384u;
      g_device = dev;
      g_queue = queue;
      g_gemm_lib = gemm_lib;
      g_pipe_rw_thr = pipe_rw_thr;
      g_pipe_rw_thr_rec = pipe_rw_thr_rec;
      g_pipe_rw_sub4 = pipe_rw_sub4;
      g_pipe_rw_sub4_rec = pipe_rw_sub4_rec;
      g_pipe_rw_sg = pipe_rw_sg;
      g_pipe_rw_sg_rec = pipe_rw_sg_rec;
      g_pipe_gemm_reduce = pipe_gemm_reduce;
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
    /*
     * Our Rao-Wu kernels use zero threadgroup memory and zero barriers, so
     * 1 simdgroup per threadgroup gives finest scheduling granularity and
     * eliminates coarse wave-tail stalls across GPU cores.
     */
    tpg = simd_w;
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

/*
 * Choose lanes per replicate (1 = thread, 4 = sub4, 32 = simdgroup) to keep GPU
 * cores saturated (>= 256 simdgroups) while minimizing idle tail lanes per stratum.
 */
static uint32_t choose_rw_subw(uint32_t B, uint32_t n, uint32_t H, uint32_t simd_w) {
  uint32_t avg_nh = (H > 0u) ? (n / H) : n;
  if (B >= 8192u || (B >= 4096u && avg_nh < 64u)) return 1u;
  if ((simd_w % 4u) == 0u && (B >= 1024u || (B >= 256u && avg_nh < 512u))) return 4u;
  return 32u;
}

static id<MTLComputePipelineState> rw_pipeline_for(uint32_t sub_w, int rec) {
  if (sub_w == 1u) return rec ? g_pipe_rw_thr_rec : g_pipe_rw_thr;
  if (sub_w == 4u) return rec ? g_pipe_rw_sub4_rec : g_pipe_rw_sub4;
  return rec ? g_pipe_rw_sg_rec : g_pipe_rw_sg;
}

static uint32_t rw_grid_groups(uint32_t B, uint32_t sub_w, uint32_t tpg, uint32_t sg_per_tg,
                               uint32_t simd_w) {
  if (sub_w == 1u) return (B + tpg - 1u) / tpg;
  if (sub_w == 4u) {
    uint32_t subs_per_tg = sg_per_tg * (simd_w / 4u);
    return (B + subs_per_tg - 1u) / subs_per_tg;
  }
  return (B + sg_per_tg - 1u) / sg_per_tg;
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

  uint32_t simd_w = (uint32_t)[g_pipe_rw_sg threadExecutionWidth];
  uint32_t sub_w = choose_rw_subw(B, n, H, simd_w);
  id<MTLComputePipelineState> pipe = rw_pipeline_for(sub_w, rec_eff > 0);

  uint32_t cfg[7] = {H, start, k0, k1, draws, rec_eff, B};
  size_t idx_bytes =
      rec_eff > 0 ? (size_t)rec_eff * (size_t)draws * sizeof(uint32_t) : sizeof(uint32_t);

  @autoreleasepool {
    MTLResourceOptions opts = MTLResourceStorageModeShared;
    id<MTLBuffer> buf_y = make_readonly_buffer(ytilde, (size_t)n * sizeof(float));
    id<MTLBuffer> buf_out = [g_device newBufferWithLength:(NSUInteger)B * sizeof(float)
                                                  options:opts];
    id<MTLBuffer> buf_index =
        rec_eff > 0 ? [g_device newBufferWithLength:(NSUInteger)idx_bytes options:opts] : nil;

    size_t off_bytes = ((size_t)H + 1u) * sizeof(uint32_t);
    size_t sc_bytes = (size_t)H * sizeof(float);
    size_t thr_bytes = (size_t)H * sizeof(uint32_t);
    uint32_t thr_stack[256];
    uint32_t* thr_ptr = thr_stack;
    if (H > 256u) {
      thr_ptr = (uint32_t*)malloc(thr_bytes);
      if (!thr_ptr) return GB_ERR_ALLOC;
    }
    for (uint32_t h = 0; h < H; ++h) {
      uint32_t n_h = offset[h + 1] - offset[h];
      thr_ptr[h] = (0u - n_h) % n_h;
    }

    id<MTLBuffer> buf_offset =
        (off_bytes > 4096u) ? make_readonly_buffer(offset, off_bytes) : nil;
    id<MTLBuffer> buf_scale =
        (sc_bytes > 4096u) ? make_readonly_buffer(scale, sc_bytes) : nil;
    id<MTLBuffer> buf_thr =
        (thr_bytes > 4096u)
            ? [g_device newBufferWithBytes:thr_ptr length:(NSUInteger)thr_bytes options:opts]
            : nil;
    if (!buf_y || !buf_out || (rec_eff > 0 && !buf_index) || (off_bytes > 4096u && !buf_offset) ||
        (sc_bytes > 4096u && !buf_scale) || (thr_bytes > 4096u && !buf_thr)) {
      if (thr_ptr != thr_stack) free(thr_ptr);
      return GB_ERR_ALLOC;
    }

    id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
    if (!cmd || !enc) {
      if (thr_ptr != thr_stack) free(thr_ptr);
      return GB_ERR_RUNTIME;
    }

    [enc setComputePipelineState:pipe];
    [enc setBuffer:buf_y offset:0 atIndex:0];
    if (buf_offset) {
      [enc setBuffer:buf_offset offset:0 atIndex:1];
    } else {
      [enc setBytes:offset length:(NSUInteger)off_bytes atIndex:1];
    }
    if (buf_scale) {
      [enc setBuffer:buf_scale offset:0 atIndex:2];
    } else {
      [enc setBytes:scale length:(NSUInteger)sc_bytes atIndex:2];
    }
    [enc setBytes:cfg length:sizeof(cfg) atIndex:3];
    [enc setBuffer:buf_out offset:0 atIndex:4];
    [enc setBuffer:(buf_index ? buf_index : buf_out) offset:0 atIndex:5];
    if (buf_thr) {
      [enc setBuffer:buf_thr offset:0 atIndex:6];
    } else {
      [enc setBytes:thr_ptr length:(NSUInteger)thr_bytes atIndex:6];
    }
    if (thr_ptr != thr_stack) free(thr_ptr);

    uint32_t grid_groups = rw_grid_groups(B, sub_w, threads_per_group, sg_per_tg, simd_w);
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
  uint32_t sub_w;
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
  uint32_t simd_w = (uint32_t)[g_pipe_rw_sg threadExecutionWidth];
  uint32_t sub_w = choose_rw_subw(B, n, H, simd_w);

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
    h->sub_w = sub_w;
    h->grid_groups = rw_grid_groups(B, sub_w, threads_per_group, sg_per_tg, simd_w);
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

    [enc setComputePipelineState:rw_pipeline_for(h->sub_w, 0)];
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

  if (!gb_metal_available() || g_gemm_lib == nil || g_pipe_gemm_reduce == nil) {
    return GB_ERR_NO_DEVICE;
  }

  if ((size_t)n > SIZE_MAX / (size_t)k || (size_t)B > SIZE_MAX / (size_t)k) return GB_ERR_ALLOC;
  size_t phi_elems = (size_t)n * (size_t)k;
  size_t out_elems = (size_t)B * (size_t)k;
  if (phi_elems > SIZE_MAX / sizeof(float) || out_elems > SIZE_MAX / (2u * sizeof(float))) {
    return GB_ERR_ALLOC;
  }

  uint32_t wpb = (o.scheme == GB_WEIGHT_RADEMACHER) ? 128u : (o.bits == 32 ? 4u : 8u);

  /* Select kernel geometry, compile-time specialization, and Split-N factor. */
  int kern_id = 1;
  uint32_t gx = 1u, gy = 1u, bk = 32u, tg_threads = 128u;
  if (k <= 4u) {
    kern_id = 3;
    gx = (B + 31u) / 32u;
    gy = 1u;
    bk = 1u;
    tg_threads = 32u;
  } else if (k <= 8u) {
    kern_id = 0;
    gx = (B + 63u) / 64u;
    gy = 1u;
    bk = 8u;
  } else if (k >= 64u) {
    kern_id = 2;
    gx = (B + 63u) / 64u;
    gy = (k + 63u) / 64u;
    bk = 64u;
    tg_threads = 256u;
  } else {
    kern_id = 1;
    gx = (B + 63u) / 64u;
    gy = (k + 31u) / 32u;
    bk = 32u;
  }

  bool is_rad = (o.scheme == GB_WEIGHT_RADEMACHER);
  bool bits32 = (!is_rad && o.bits == 32);
  bool use_comp = (o.accum != GB_ACCUM_FP32);
  bool rounds10 = (o.rounds == 10);
  bool aligned_k = (kern_id == 3) ? (k == 1u) : ((k % bk) == 0u);

  id<MTLComputePipelineState> pipe =
      get_gemm_pso(kern_id, is_rad, bits32, use_comp, rounds10, aligned_k);
  if (!pipe) return GB_ERR_RUNTIME;

  uint32_t base_tgs = gx * gy;
  uint32_t target_tgs = (kern_id == 3) ? 1024u : ((kern_id == 2) ? 256u : 512u);
  uint32_t min_tgs = (kern_id == 3) ? 768u : ((kern_id == 2) ? 192u : 384u);
  uint32_t n_splits = 1u;
  uint32_t n_chunk = n;
  /* Saturate all GPU cores with physics-bounded Split-N (min 1024 rows/split, <= 32 MB partial). */
  if (base_tgs < min_tgs && n >= 4096u && out_elems > 0u && out_elems <= (size_t)4u * 1024u * 1024u) {
    uint32_t want = (target_tgs + base_tgs - 1u) / base_tgs;
    uint32_t max_by_n = n / 1024u;
    size_t max_by_mem = ((size_t)4u * 1024u * 1024u) / out_elems;
    if (want > max_by_n) want = max_by_n;
    if ((size_t)want > max_by_mem) want = (uint32_t)max_by_mem;
    if (want > 256u) want = 256u;
    if (want > 1u) {
      uint32_t chunk = ((n + want - 1u) / want + 127u) & ~127u;
      if (chunk >= 1024u && chunk < n) {
        uint32_t actual = (n + chunk - 1u) / chunk;
        if (actual > 1u && (size_t)actual * out_elems <= (size_t)4u * 1024u * 1024u) {
          n_splits = actual;
          n_chunk = chunk;
        }
      }
    }
  }

  gb_metal_gemm_cfg_t cfg;
  cfg.n = n;
  cfg.k = k;
  cfg.B = B;
  cfg.k0 = (uint32_t)(seed & 0xFFFFFFFFu);
  cfg.k1 = (uint32_t)((seed >> 32) & 0xFFFFFFFFu);
  cfg.row0 = (uint32_t)((uint64_t)o.row0);
  cfg.q_offset = (uint32_t)((uint64_t)o.col0 / wpb);
  cfg.scheme = is_rad ? 1u : 0u;
  cfg.bits = (uint32_t)o.bits;
  cfg.rounds = (uint32_t)o.rounds;
  cfg.use_comp = use_comp ? 1u : 0u;
  cfg.n_chunk = n_chunk;

  @autoreleasepool {
    MTLResourceOptions res_opts = MTLResourceStorageModeShared;
    id<MTLBuffer> buf_phi = make_readonly_buffer(phi, phi_elems * sizeof(float));
    id<MTLBuffer> buf_out = [g_device newBufferWithLength:(NSUInteger)(out_elems * 2u * sizeof(float))
                                                  options:res_opts];
    id<MTLBuffer> buf_partial =
        (n_splits > 1u)
            ? [g_device newBufferWithLength:(NSUInteger)((size_t)n_splits * out_elems * 2u * sizeof(float))
                                    options:MTLResourceStorageModePrivate]
            : buf_out;
    if (!buf_phi || !buf_out || !buf_partial) return GB_ERR_ALLOC;

    id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
    if (!cmd || !enc) return GB_ERR_RUNTIME;

    [enc setComputePipelineState:pipe];
    [enc setBuffer:buf_phi offset:0 atIndex:0];
    [enc setBuffer:buf_partial offset:0 atIndex:1];
    [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
    MTLSize grid = MTLSizeMake((NSUInteger)gx, (NSUInteger)gy, (NSUInteger)n_splits);
    MTLSize tg = MTLSizeMake((NSUInteger)tg_threads, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

    if (n_splits > 1u) {
      gb_metal_reduce_cfg_t rcfg = {(uint32_t)out_elems, n_splits, cfg.use_comp, 0u};
      [enc setComputePipelineState:g_pipe_gemm_reduce];
      [enc setBuffer:buf_partial offset:0 atIndex:0];
      [enc setBuffer:buf_out offset:0 atIndex:1];
      [enc setBytes:&rcfg length:sizeof(rcfg) atIndex:2];
      uint32_t rg = ((uint32_t)out_elems + 255u) / 256u;
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rg, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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
