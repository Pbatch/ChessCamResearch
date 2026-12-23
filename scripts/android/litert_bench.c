// Whole-model latency of a .tflite on Android with LiteRT's CompiledModel C API (XNNPACK CPU or OpenCL GPU).
// Built by build.sh and run on a phone by run.sh; results in docs/PROFILING.md (Native on the Pixel 7a).
// usage: bench MODEL cpu|gpu [threads=4] [runs=50] [warmup=10] [gpu_precision=fp16|fp32]
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"

#define CHECK(x)                                                        \
  do {                                                                  \
    LiteRtStatus s_ = (x);                                              \
    if (s_ != kLiteRtStatusOk) {                                        \
      fprintf(stderr, "FAILED (%d) at line %d: %s\n", s_, __LINE__, #x); \
      exit(1);                                                          \
    }                                                                   \
  } while (0)

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static int cmp(const void* a, const void* b) {
  double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

static void free_str(void* p) { free(p); }

static void add_opaque(LiteRtOptions opts, const char* id, const char* toml) {
  LiteRtOpaqueOptions o;
  CHECK(LiteRtCreateOpaqueOptions(id, strdup(toml), free_str, &o));
  CHECK(LiteRtAddOpaqueOptions(opts, o));
}

#define MAX_IO 8

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s MODEL cpu|gpu [threads] [runs] [warmup] [fp16|fp32]\n", argv[0]);
    return 2;
  }
  const char* path = argv[1];
  bool gpu = strcmp(argv[2], "gpu") == 0;
  int threads = argc > 3 ? atoi(argv[3]) : 4;
  int runs = argc > 4 ? atoi(argv[4]) : 50;
  int warmup = argc > 5 ? atoi(argv[5]) : 10;
  const char* prec = argc > 6 ? argv[6] : "fp16";

  LiteRtEnvironment env;
  CHECK(LiteRtCreateEnvironment(0, NULL, &env));
  LiteRtModel model;
  CHECK(LiteRtCreateModelFromFile(env, path, &model));

  LiteRtOptions opts;
  CHECK(LiteRtCreateOptions(&opts));
  char toml[128];
  if (gpu) {
    CHECK(LiteRtSetOptionsHardwareAccelerators(opts, kLiteRtHwAcceleratorGpu | kLiteRtHwAcceleratorCpu));
    snprintf(toml, sizeof toml, "precision = %d\n",
             strcmp(prec, "fp32") == 0 ? kLiteRtDelegatePrecisionFp32 : kLiteRtDelegatePrecisionFp16);
    add_opaque(opts, "gpu_options", toml);
  } else {
    CHECK(LiteRtSetOptionsHardwareAccelerators(opts, kLiteRtHwAcceleratorCpu));
  }
  // CPU options also apply to any ops that fall back from the GPU
  snprintf(toml, sizeof toml, "num_threads = %d\n", threads);
  add_opaque(opts, "xnnpack", toml);

  double t0 = now_ms();
  LiteRtCompiledModel cm;
  CHECK(LiteRtCreateCompiledModel(env, model, opts, &cm));
  double compile_ms = now_ms() - t0;

  LiteRtSignature sig;
  CHECK(LiteRtGetModelSignature(model, 0, &sig));
  LiteRtParamIndex nin, nout;
  CHECK(LiteRtGetNumSignatureInputs(sig, &nin));
  CHECK(LiteRtGetNumSignatureOutputs(sig, &nout));
  LiteRtTensorBuffer in[MAX_IO], out[MAX_IO];
  LiteRtRankedTensorType out_types[MAX_IO];

  srand(1234);
  for (LiteRtParamIndex i = 0; i < nin; i++) {
    LiteRtTensor t;
    LiteRtRankedTensorType ty;
    LiteRtTensorBufferRequirements req;
    CHECK(LiteRtGetSignatureInputTensorByIndex(sig, i, &t));
    CHECK(LiteRtGetRankedTensorType(t, &ty));
    CHECK(LiteRtGetCompiledModelInputBufferRequirements(cm, 0, i, &req));
    CHECK(LiteRtCreateManagedTensorBufferFromRequirements(env, &ty, req, &in[i]));
    size_t n;
    CHECK(LiteRtGetNumLayoutElements(&ty.layout, &n));
    void* p;
    CHECK(LiteRtLockTensorBuffer(in[i], &p, kLiteRtTensorBufferLockModeWrite));
    if (ty.element_type == kLiteRtElementTypeFloat32) {
      for (size_t k = 0; k < n; k++) ((float*)p)[k] = (float)rand() / (float)RAND_MAX;
    } else if (ty.element_type == kLiteRtElementTypeInt32) {
      for (size_t k = 0; k < n; k++) ((int32_t*)p)[k] = rand() % 256;
    } else {
      size_t bytes;
      CHECK(LiteRtGetTensorBufferPackedSize(in[i], &bytes));
      for (size_t k = 0; k < bytes; k++) ((uint8_t*)p)[k] = rand() % 256;
    }
    CHECK(LiteRtUnlockTensorBuffer(in[i]));
    printf("input %u: type %d dims", (unsigned)i, ty.element_type);
    for (unsigned d = 0; d < ty.layout.rank; d++) printf(" %d", ty.layout.dimensions[d]);
    printf("\n");
  }
  for (LiteRtParamIndex i = 0; i < nout; i++) {
    LiteRtTensor t;
    LiteRtTensorBufferRequirements req;
    CHECK(LiteRtGetSignatureOutputTensorByIndex(sig, i, &t));
    CHECK(LiteRtGetRankedTensorType(t, &out_types[i]));
    CHECK(LiteRtGetCompiledModelOutputBufferRequirements(cm, 0, i, &req));
    CHECK(LiteRtCreateManagedTensorBufferFromRequirements(env, &out_types[i], req, &out[i]));
  }

  bool full = false, full_noncpu = false;
  LiteRtCompiledModelIsFullyAccelerated(cm, &full);
  LiteRtCompiledModelIsNonCpuFullyAccelerated(cm, &full_noncpu);

  for (int r = 0; r < warmup; r++) CHECK(LiteRtRunCompiledModel(cm, 0, nin, in, nout, out));

  double* ts = malloc(sizeof(double) * runs);
  for (int r = 0; r < runs; r++) {
    double a = now_ms();
    CHECK(LiteRtRunCompiledModel(cm, 0, nin, in, nout, out));
    // Read the first output back to the host, as an app would
    void* p;
    CHECK(LiteRtLockTensorBuffer(out[0], &p, kLiteRtTensorBufferLockModeRead));
    CHECK(LiteRtUnlockTensorBuffer(out[0]));
    ts[r] = now_ms() - a;
  }
  qsort(ts, runs, sizeof(double), cmp);
  double sum = 0;
  for (int r = 0; r < runs; r++) sum += ts[r];

  // Sanity check: the first output is per-square softmax, so it should sum to the number of squares
  void* p;
  CHECK(LiteRtLockTensorBuffer(out[0], &p, kLiteRtTensorBufferLockModeRead));
  size_t n0;
  CHECK(LiteRtGetNumLayoutElements(&out_types[0].layout, &n0));
  double osum = 0;
  for (size_t k = 0; k < n0; k++) osum += ((float*)p)[k];
  CHECK(LiteRtUnlockTensorBuffer(out[0]));

  printf("model=%s accel=%s threads=%d prec=%s fully_accel=%d noncpu_fully_accel=%d\n", path, gpu ? "gpu" : "cpu",
         threads, gpu ? prec : "-", full, full_noncpu);
  printf("compile_ms=%.1f runs=%d median=%.2f mean=%.2f min=%.2f p90=%.2f max=%.2f out0_sum=%.3f\n", compile_ms, runs,
         ts[runs / 2], sum / runs, ts[0], ts[runs * 9 / 10], ts[runs - 1], osum);
  return 0;
}
