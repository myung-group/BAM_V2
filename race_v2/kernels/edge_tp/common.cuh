// race_v2.kernels.edge_tp: device helpers of the generated receiver-run (CSR) edge tensor-product kernels
// (moved from the 67_edgetp prototype; only what the adopted variants use), the device guard and the kernel that zeroes
// the dw / dsh rows of the edges in no segment, and the error codes of the C ABI launchers (rv2c_*).
// Vector type per lane: float4 (f32, 16 lanes = 64 channels = one edge, 2 edges per warp) or double2 (f64 instances,
// 32 lanes = one edge).  FP32 / FP64 CUDA-core arithmetic only (fmaf / fma, no fast math, no tensor cores).
// No dependency on XLA: the generated file compiles with -DRV2_NO_XLA_FFI (kernels + launchers only) for other bindings.
#pragma once
#include <cassert>          // declares the device __assert_fail of RV2_FAIL
#include <climits>
#include <cstdint>
#include <cuda_runtime.h>

#define RV2_FULL 0xffffffffu

// ---------------------------------------------------------------- float4
__device__ __forceinline__ float4 vzero4() { return make_float4(0.f, 0.f, 0.f, 0.f); }
__device__ __forceinline__ float4 vmul(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
__device__ __forceinline__ float4 vadd(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
// a += m * b
__device__ __forceinline__ void vfma(float4& a, float m, float4 b) {
  a.x = fmaf(m, b.x, a.x); a.y = fmaf(m, b.y, a.y); a.z = fmaf(m, b.z, a.z); a.w = fmaf(m, b.w, a.w); }
// a * b + c
__device__ __forceinline__ float4 vfmadd(float4 a, float4 b, float4 c) {
  return make_float4(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y), fmaf(a.z, b.z, c.z), fmaf(a.w, b.w, c.w)); }
__device__ __forceinline__ float vdot(float4 a, float4 b) { return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x))); }
__device__ __forceinline__ float4 vscale(float4 a, float s) { return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); }
__device__ __forceinline__ float4 vld(const float4* p) { return __ldg(p); }
__device__ __forceinline__ float4 vshfl(float4 v, int m) {
  return make_float4(__shfl_xor_sync(RV2_FULL, v.x, m), __shfl_xor_sync(RV2_FULL, v.y, m),
                     __shfl_xor_sync(RV2_FULL, v.z, m), __shfl_xor_sync(RV2_FULL, v.w, m)); }
// red.global.add.v4.f32 (sm_90): one vector reduction per float4
__device__ __forceinline__ void vred(float4* p, float4 v) { atomicAdd(p, v); }

// ---------------------------------------------------------------- double2 (f64 instances: gate / tests, speed irrelevant)
__device__ __forceinline__ double2 vzero2() { return make_double2(0.0, 0.0); }
__device__ __forceinline__ double2 vmul(double2 a, double2 b) { return make_double2(a.x * b.x, a.y * b.y); }
__device__ __forceinline__ double2 vadd(double2 a, double2 b) { return make_double2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ void vfma(double2& a, double m, double2 b) { a.x = fma(m, b.x, a.x); a.y = fma(m, b.y, a.y); }
__device__ __forceinline__ double2 vfmadd(double2 a, double2 b, double2 c) { return make_double2(fma(a.x, b.x, c.x), fma(a.y, b.y, c.y)); }
__device__ __forceinline__ double vdot(double2 a, double2 b) { return fma(a.y, b.y, a.x * b.x); }
__device__ __forceinline__ double2 vscale(double2 a, double s) { return make_double2(a.x * s, a.y * s); }
__device__ __forceinline__ double2 vld(const double2* p) { return __ldg(p); }
__device__ __forceinline__ double2 vshfl(double2 v, int m) {
  return make_double2(__shfl_xor_sync(RV2_FULL, v.x, m), __shfl_xor_sync(RV2_FULL, v.y, m)); }
__device__ __forceinline__ void vred(double2* p, double2 v) { atomicAdd(&p->x, v.x); atomicAdd(&p->y, v.y); }

// ---------------------------------------------------------------- misc
template <typename S> __device__ __forceinline__ S rv2_fma(S a, S b, S c);
template <> __device__ __forceinline__ float rv2_fma<float>(float a, float b, float c) { return fmaf(a, b, c); }
template <> __device__ __forceinline__ double rv2_fma<double>(double a, double b, double c) { return fma(a, b, c); }

__device__ __forceinline__ void load_sh16(float* sh, const float* p) {
  const float4* p4 = reinterpret_cast<const float4*>(p);
#pragma unroll
  for (int t = 0; t < 4; ++t) { const float4 v = __ldg(p4 + t); sh[4 * t] = v.x; sh[4 * t + 1] = v.y; sh[4 * t + 2] = v.z; sh[4 * t + 3] = v.w; }
}
__device__ __forceinline__ void load_sh16(double* sh, const double* p) {
  const double2* p2 = reinterpret_cast<const double2*>(p);
#pragma unroll
  for (int t = 0; t < 8; ++t) { const double2 v = __ldg(p2 + t); sh[2 * t] = v.x; sh[2 * t + 1] = v.y; }
}

// Reduce-scatter of 16 per-lane partial sums over the 16 lanes of a half-warp (xor 8, 4, 2, 1): afterwards lane q
// (q = lane & 15) holds the full sum of v[q].  15 shuffles.  Fixed order -> deterministic.
template <typename S> __device__ __forceinline__ S reduce_scatter16(S* v, int q) {
#pragma unroll
  for (int k = 0; k < 8; ++k) { const bool hi = q & 8; const S send = hi ? v[k] : v[k + 8]; const S keep = hi ? v[k + 8] : v[k];
    v[k] = keep + __shfl_xor_sync(RV2_FULL, send, 8); }
#pragma unroll
  for (int k = 0; k < 4; ++k) { const bool hi = q & 4; const S send = hi ? v[k] : v[k + 4]; const S keep = hi ? v[k + 4] : v[k];
    v[k] = keep + __shfl_xor_sync(RV2_FULL, send, 4); }
#pragma unroll
  for (int k = 0; k < 2; ++k) { const bool hi = q & 2; const S send = hi ? v[k] : v[k + 2]; const S keep = hi ? v[k + 2] : v[k];
    v[k] = keep + __shfl_xor_sync(RV2_FULL, send, 2); }
  { const bool hi = q & 1; const S send = hi ? v[0] : v[1]; const S keep = hi ? v[1] : v[0];
    v[0] = keep + __shfl_xor_sync(RV2_FULL, send, 1); }
  return v[0];
}

// Prefetch of one address (BAM_EDGE_TP_PREFETCH, impl_jax5 93 experiment): PTX prefetch.global.L1, or (RV2_PF_TOUCH) a
// discarded non-coherent float load (the address must be readable).
#if defined(RV2_PF_TOUCH)
__device__ __forceinline__ void rv2_pf(const void* p) { float d_; asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(d_) : "l"(p)); (void)d_; }
#elif defined(RV2_PF_PTX)
__device__ __forceinline__ void rv2_pf(const void* p) { asm volatile("prefetch.global.L1 [%0];" :: "l"(p)); }
#endif

#if defined(RV2_PF_L2)
__device__ __forceinline__ void rv2_pfl2(const void* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }
#endif

// TMA bulk reduction (impl_jax7, BAM_EDGE_TP_DXBULK): dst[0 .. bytes) += smem[0 .. bytes) (f32 add, sm_90; 16-byte aligned,
// bytes % 16 == 0), bulk-group completion tracked by the issuing thread.
__device__ __forceinline__ void rv2_fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void rv2_bulk_red_add(float* dst, const void* smem, unsigned bytes) {
  const unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" :: "l"(dst), "r"(sa), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
__device__ __forceinline__ void rv2_bulk_wait_read1() { asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory"); }
__device__ __forceinline__ void rv2_bulk_wait_all() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }

// Store-or-red (impl_jax7, bwd instances _r): counter flg[row * G + group]; the first edge stores then sets DONE (release),
// later edges wait for DONE (acquire) and add by vector red.
#define RV2_SOR_DONE (1 << 20)
__device__ __forceinline__ void rv2_wait_done(const int* f) {
  int v;
  for (;;) {
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");
    if (v & RV2_SOR_DONE) break;
    __nanosleep(64);
  }
}
__device__ __forceinline__ void rv2_set_done(int* f) {
  asm volatile("red.release.gpu.global.or.b32 [%0], %1;" :: "l"(f), "r"(RV2_SOR_DONE) : "memory");
}

// Named barrier for the warps of one path group (ids 1..15; 0 is __syncthreads).
__device__ __forceinline__ void group_bar(int id, int nthreads) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(nthreads) : "memory"); }

// ---------------------------------------------------------------- device guard
// A violated segment / index contract stops the kernel before any out-of-range access: __assert_fail prints
//   <file>:<line>: <kernel>: block: [b,0,0], thread: [t,0,0] Assertion `racev2 edge_tp guard: <what>` failed.
// to stderr (at the next host synchronization) and the launch fails with cudaErrorAssert ("device-side assert
// triggered"); as after any device trap the CUDA context is unusable afterwards (the process must restart).
// __trap() after it: the guard never returns.  Independent of NDEBUG (not assert()).
#define RV2_FAIL(what) do { __assert_fail("racev2 edge_tp guard: " what, __FILE__, __LINE__, __func__); __trap(); } while (0)

// ---------------------------------------------------------------- C ABI launcher return codes
// rv2c_* launchers (generated, one per kernel): 0 = launched; > 0 = the cudaError_t of a launch / memset; < 0 = an argument
// error found on the host (nothing launched).
#define RV2C_OK 0
#define RV2C_ESIZE (-1)      // a size < 0 or >= 2^31, or (no weight_index) n_w != E
#define RV2C_EALIGN (-2)     // a float array the kernels access as float4 / double2 is not 16-byte aligned
#define RV2C_ENULL (-3)      // a required pointer is null (an array with elements, weight_index of a _u kernel, dx of bwd)
static inline const char* rv2c_strerror(int code) {
  switch (code) {
    case RV2C_OK: return "ok";
    case RV2C_ESIZE: return "size < 0 or >= 2^31, or n_w != E without weight_index";
    case RV2C_EALIGN: return "a float array is not 16-byte aligned";
    case RV2C_ENULL: return "a required pointer is null";
    default: return code > 0 ? cudaGetErrorString(static_cast<cudaError_t>(code)) : "unknown racev2 edge_tp error";
  }
}
static inline bool rv2c_aligned16(const void* p, long long n_elem) {
  return n_elem == 0 || (reinterpret_cast<uintptr_t>(p) % 16u) == 0;
}
static inline bool rv2c_size_ok(long long n) { return n >= 0 && n < (long long)INT_MAX; }

namespace {   // internal linkage: no symbol of this kernel is exported (two libraries loaded RTLD_GLOBAL cannot clash)
// ---------------------------------------------------------------- unsegmented-edge kernel
// Zero the rows of the edges that are in no segment, in nrep arrays [E, row] (rep_stride elements apart; dw of the
// plain kernels, the dsh partials): (1) the padding edges e in [e_real, E) and (2) the real edges (e < e_real) at the
// positions perm[total .. E) after the segments, total = seg_start[n_seg-1] + seg_cnt[n_seg-1] -- real edges with a
// receiver outside [0, n_seg), which build_segments keys past every row (the main kernel checks that the segments tile
// perm[0, total) and hold real edges only).  The main kernel writes the rows of the segment edges, so with a permutation
// perm every row is written (no uninitialized output).  One warp per row (coalesced stores); perm entries of (2) that are
// padding edges are skipped (done by (1)); an entry outside [0, E) traps.  Reads e_real / the segments on the device.
template <typename S>
__global__ void __launch_bounds__(256) rv2_zero_unsegmented(S* __restrict__ p, const int* __restrict__ perm,
    const int* __restrict__ seg_start, const int* __restrict__ seg_cnt, int n_seg, const int* __restrict__ e_real,
    long long E, long long row, int nrep, long long rep_stride) {
  long long er = static_cast<long long>(__ldg(e_real));
  er = er < 0 ? 0 : (er > E ? E : er);
  long long tot = n_seg > 0 ? (long long)__ldg(seg_start + n_seg - 1) + __ldg(seg_cnt + n_seg - 1) : 0LL;
  tot = tot < 0 ? 0 : (tot > E ? E : tot);
  const long long n_pad = E - er, n_rows = n_pad + (E - tot);
  const int lane = threadIdx.x & 31;
  const long long nwarp = ((long long)gridDim.x * blockDim.x) >> 5;
  for (long long r = (blockIdx.x * (long long)blockDim.x + threadIdx.x) >> 5; r < n_rows; r += nwarp) {
    long long e = er + r;
    if (r >= n_pad) {
      const int pe = __ldg(perm + tot + (r - n_pad));        // same value in every lane: warp-uniform branches
      if ((unsigned long long)(unsigned)pe >= (unsigned long long)E)
        RV2_FAIL("perm[i] outside [0, E) after the segments (zeroing the rows of the unsegmented edges)");
      if (pe >= er) continue;                                  // a padding edge: zeroed by (1)
      e = pe;
    }
    for (int k = 0; k < nrep; ++k) {
      S* q = p + k * rep_stride + e * row;
      for (long long c = lane; c < row; c += 32) q[c] = S(0);
    }
  }
}
}  // namespace

namespace {
// ---------------------------------------------------------------- pair-rows-first kernel (impl_jax4 91, bwd instances _p)
// Zero the rows [0, P) of p [n_rows, row], P = *p_rows read on the device (clamped to [0, n_rows]): the shared radial
// rows that are accumulated by vector red (rows with two segment edges) and the rows no segment edge writes; the rows
// [P, n_rows) (exactly one segment edge each) are written by a plain store of the main kernel.  One warp per row.
template <typename S>
__global__ void __launch_bounds__(256) rv2_zero_first_rows(S* __restrict__ p, const int* __restrict__ p_rows,
    long long n_rows, long long row) {
  long long P = static_cast<long long>(__ldg(p_rows));
  P = P < 0 ? 0 : (P > n_rows ? n_rows : P);
  const int lane = threadIdx.x & 31;
  const long long nwarp = ((long long)gridDim.x * blockDim.x) >> 5;
  for (long long r = (blockIdx.x * (long long)blockDim.x + threadIdx.x) >> 5; r < P; r += nwarp) {
    S* q = p + r * row;
    for (long long c = lane; c < row; c += 32) q[c] = S(0);
  }
}
}  // namespace

namespace {
// ---------------------------------------------------------------- store-or-red: rows no segment edge wrote (impl_jax7)
// p [n_rows, row]: for every row r and path group g < G with flg[r * G + g] == 0, the w segments (C columns each) of the
// group's bit mask m.g are zeroed (the _r backward wrote / added every other (row, group) part).  One warp per row.
template <typename S>
__global__ void __launch_bounds__(256) rv2_zero_unflagged(S* __restrict__ p, const int* __restrict__ flg, long long n_rows,
    long long row, int G, int4 m, int C) {
  const int lane = threadIdx.x & 31;
  const long long nwarp = ((long long)gridDim.x * blockDim.x) >> 5;
  for (long long r = (blockIdx.x * (long long)blockDim.x + threadIdx.x) >> 5; r < n_rows; r += nwarp) {
    for (int g = 0; g < G; ++g) {
      if (__ldg(flg + r * G + g) != 0) continue;
      const unsigned mk = (unsigned)(g == 0 ? m.x : g == 1 ? m.y : g == 2 ? m.z : m.w);
      S* q = p + r * row;
      for (int sgm = 0; sgm < 31; ++sgm)
        if ((mk >> sgm) & 1u)
          for (int c = lane; c < C; c += 32) q[(long long)sgm * C + c] = S(0);
    }
  }
}
}  // namespace

// grid of rv2_zero_unsegmented (one warp per row, at most 2 E rows; sized for the worst case, the kernel reads the
// actual counts on the device)
static inline unsigned rv2_rows_grid(long long E) {
  long long n = (2 * E + 7) / 8;
  return (unsigned)(n < 1 ? 1 : (n > 2048 ? 2048 : n));
}
