/*
 * Native Apple Metal host runtime for the stratified Rao-Wu survey bootstrap.
 *
 * Compiles src/metal/rao_wu.metal directly through Apple's Metal framework and
 * executes on Apple Silicon unified memory with zero Python or PyTorch dependency.
 */

#if !__has_feature(objc_arc)
#error "metal_host.m must be compiled with ARC enabled (-fobjc-arc)"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gpu_bootstrap.h"

#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_pipeline = nil;
static char g_device_name[256] = {0};

static NSString* resolve_shader_path(void) {
  NSFileManager* fm = [NSFileManager defaultManager];

  const char* env_path = getenv("GPU_BOOTSTRAP_METAL_SHADER");
  if (env_path && env_path[0] != '\0') {
    NSString* p = [[NSString stringWithUTF8String:env_path] stringByResolvingSymlinksInPath];
    if ([fm fileExistsAtPath:p]) return p;
  }

  /* Search relative to this shared library / executable via dladdr (resolving symlinks). */
  Dl_info info;
  if (dladdr((const void*)gb_metal_available, &info) && info.dli_fname) {
    NSString* resolved = [[NSString stringWithUTF8String:info.dli_fname] stringByResolvingSymlinksInPath];
    NSString* bin_dir = [resolved stringByDeletingLastPathComponent];
    NSArray<NSString*>* candidates = @[
      [bin_dir stringByAppendingPathComponent:@"_native/metal/rao_wu.metal"],
      [bin_dir stringByAppendingPathComponent:@"src/metal/rao_wu.metal"],
      [bin_dir stringByAppendingPathComponent:@"../src/metal/rao_wu.metal"],
      [bin_dir stringByAppendingPathComponent:@"../../src/metal/rao_wu.metal"],
    ];
    for (NSString* cand in candidates) {
      NSString* std = [cand stringByStandardizingPath];
      if ([fm fileExistsAtPath:std]) return std;
    }
  }

#ifdef GPU_BOOTSTRAP_METAL_SHADER_PATH
  {
    NSString* compile_path = @GPU_BOOTSTRAP_METAL_SHADER_PATH;
    if ([fm fileExistsAtPath:compile_path]) return compile_path;
  }
#endif

  NSString* cwd_rel = @"src/metal/rao_wu.metal";
  if ([fm fileExistsAtPath:cwd_rel]) return cwd_rel;

  return nil;
}

static void init_metal_once(void) {
  static dispatch_once_t once_token;
  dispatch_once(&once_token, ^{
    @autoreleasepool {
      id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
      if (!dev) return;

      NSString* shader_path = resolve_shader_path();
      if (!shader_path) return;

      NSError* err = nil;
      NSString* source = [NSString stringWithContentsOfFile:shader_path
                                                   encoding:NSUTF8StringEncoding
                                                      error:&err];
      if (!source) return;

      /* Note: newLibraryWithSource may populate `err` with non-fatal warnings. */
      err = nil;
      id<MTLLibrary> library = [dev newLibraryWithSource:source options:nil error:&err];
      if (!library) return;

      id<MTLFunction> fn = [library newFunctionWithName:@"rao_wu_philox"];
      if (!fn) return;

      err = nil;
      id<MTLComputePipelineState> pipeline = [dev newComputePipelineStateWithFunction:fn error:&err];
      if (!pipeline) return;

      id<MTLCommandQueue> queue = [dev newCommandQueue];
      if (!queue) return;

      /* Publish globals only after every step has succeeded. */
      g_device = dev;
      g_pipeline = pipeline;
      g_queue = queue;
      const char* name = [[dev name] UTF8String];
      if (name) {
        strncpy(g_device_name, name, sizeof(g_device_name) - 1);
        g_device_name[sizeof(g_device_name) - 1] = '\0';
      }
    }
  });
}

int gb_metal_available(void) {
  init_metal_once();
  return (g_device != nil && g_pipeline != nil && g_queue != nil) ? 1 : 0;
}

const char* gb_metal_device_name(void) {
  init_metal_once();
  return g_device_name;
}

gb_status_t gb_metal_rao_wu(const float* ytilde, const uint32_t* offset, const float* scale,
                            uint32_t H, uint32_t B, uint32_t start, uint32_t k0, uint32_t k1,
                            uint32_t record, uint32_t threads_per_group, float* out,
                            uint32_t* index, double* elapsed_ms) {
  if (!ytilde || !offset || !scale || !out || H == 0 || B == 0) return GB_ERR_INVALID_ARG;
  if (offset[0] != 0) return GB_ERR_INVALID_ARG;
  for (uint32_t h = 0; h < H; ++h) {
    if (offset[h + 1] <= offset[h]) return GB_ERR_INVALID_ARG;
  }
  if (!gb_metal_available()) return GB_ERR_NO_DEVICE;

  uint32_t simd_w = (uint32_t)[g_pipeline threadExecutionWidth];
  uint32_t max_tpg = (uint32_t)[g_pipeline maxTotalThreadsPerThreadgroup];
  uint32_t max_groups = simd_w < 32u ? simd_w : 32u;
  uint32_t max_safe = max_groups * simd_w;
  if (max_safe > max_tpg) max_safe = (max_tpg / simd_w) * simd_w;
  if (max_safe == 0) return GB_ERR_RUNTIME;

  if (threads_per_group == 0) {
    threads_per_group = 256u <= max_safe ? 256u : max_safe;
  } else if (threads_per_group % simd_w != 0 || threads_per_group > max_safe) {
    return GB_ERR_INVALID_ARG;
  }

  uint32_t n = offset[H];
  uint32_t draws = n - H;
  if (record > B) record = B;
  uint32_t rec_eff = (record > 0 && index != NULL && draws > 0) ? record : 0u;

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
    if (!buf_y || !buf_offset || !buf_scale || !buf_cfg || !buf_out || !buf_index) {
      return GB_ERR_ALLOC;
    }

    id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
    if (!cmd || !enc) return GB_ERR_RUNTIME;

    [enc setComputePipelineState:g_pipeline];
    [enc setBuffer:buf_y offset:0 atIndex:0];
    [enc setBuffer:buf_offset offset:0 atIndex:1];
    [enc setBuffer:buf_scale offset:0 atIndex:2];
    [enc setBuffer:buf_cfg offset:0 atIndex:3];
    [enc setBuffer:buf_out offset:0 atIndex:4];
    [enc setBuffer:buf_index offset:0 atIndex:5];

    MTLSize grid_groups = MTLSizeMake((NSUInteger)B, 1, 1);
    MTLSize tg_size = MTLSizeMake((NSUInteger)threads_per_group, 1, 1);
    [enc dispatchThreadgroups:grid_groups threadsPerThreadgroup:tg_size];
    [enc endEncoding];

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    [cmd commit];
    [cmd waitUntilCompleted];
    clock_gettime(CLOCK_MONOTONIC, &t1);

    if ([cmd status] != MTLCommandBufferStatusCompleted) {
      return GB_ERR_RUNTIME;
    }

    if (elapsed_ms) {
      double gpu_dt = 0.0;
      if (@available(macOS 10.15, *)) {
        double gs = [cmd GPUStartTime];
        double ge = [cmd GPUEndTime];
        if (gs > 0.0 && ge > gs) gpu_dt = (ge - gs) * 1000.0;
      }
      if (gpu_dt > 0.0) {
        *elapsed_ms = gpu_dt;
      } else {
        *elapsed_ms = (double)(t1.tv_sec - t0.tv_sec) * 1000.0 +
                      (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
      }
    }

    memcpy(out, [buf_out contents], (size_t)B * sizeof(float));
    if (rec_eff > 0) {
      memcpy(index, [buf_index contents], idx_bytes);
    }
  }
  return GB_OK;
}
