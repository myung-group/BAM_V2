// race_v2.kernels.radial_mlp (impl_jax3, 90_*): two pieces of the RACE v2 radial MLP for inference (first derivatives):
//
// (b) fused hidden MLP (BAM_RADIAL_HIDDEN=fused): the hidden part of the radial MLP of one layer,
//       z_0 = x W_0 [U, H],  a_l = silu(z_l),  z_l = a_{l-1} W_l (l = 1 .. L-1),  output a_{L-1}  (H = 64, no bias)
//     in ONE kernel per row tile (the activations stay in shared memory, the weights are loaded once per persistent block),
//     the pre-activations z_l are written for the backward.  The backward kernel reads g = d a_{L-1} and the z_l and
//     returns dx = (((g * silu'(z_{L-1})) W_{L-1}^T * silu'(z_{L-2})) ... ) W_0^T, again in one kernel per row tile.
//     silu exactly as XLA's jax.nn.silu: s = 1 / (1 + exp(-z)), a = z * s; backward g * s + (z * g) * (s * (1 - s)).
//     FP32 / FP64 CUDA-core FMA only (no tensor cores, no fast math); the K sums run k = 0, 1, ... (one FMA chain per output).
// (c) radial last-layer input gradient with a FIXED cuBLASLt algorithm (BAM_RADIAL_DX=lt):  dx[M, K] = dy[M, N] W[K, N]^T
//     (row-major), the algorithm (id, tile, stages, split-k, reduction, swizzle, custom) given as attributes; id < 0 =
//     cuBLASLt heuristic #0.  CUBLAS_COMPUTE_32F (no TF32) / 64F.
//
// Handlers: racev2_rmlp_fwd_{f32,f64}, racev2_rmlp_bwd_{f32,f64} (v1), racev2_rmlp_fwd2_* / bwd2_* (v2: next-tile x and z_{l-1}
// loads issued before the computation that precedes their use, K0 <= 32), racev2_ltdx_{f32,f64}.  C ABI launchers rmlpc_* (v1).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <cuda_runtime.h>
#include <cublasLt.h>

#define RMLP_H 64
#define RMLP_TPB 256
#define RMLP_RG 16          // row groups: thread t -> column group t % 16 (4 columns), row group t / 16
#define RMLP_LMAX 4

enum { RMLPC_OK = 0, RMLPC_EARG = -1, RMLPC_ECUDA = 1, RMLPC_ECUBLAS = 2 };

template <typename T> struct alignas(4 * sizeof(T)) V4 { T x, y, z, w; };

template <typename T> __device__ __forceinline__ T fma_(T a, T b, T c);
template <> __device__ __forceinline__ float fma_<float>(float a, float b, float c) { return fmaf(a, b, c); }
template <> __device__ __forceinline__ double fma_<double>(double a, double b, double c) { return fma(a, b, c); }
__device__ __forceinline__ float exp_(float x) { return expf(x); }
__device__ __forceinline__ double exp_(double x) { return exp(x); }

template <typename T> __device__ __forceinline__ V4<T> ld4(const T* p) { return *reinterpret_cast<const V4<T>*>(p); }
template <typename T> __device__ __forceinline__ void st4(T* p, V4<T> v) { *reinterpret_cast<V4<T>*>(p) = v; }
template <typename T> __device__ __forceinline__ T comp(const V4<T>& v, int i) {
  return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w)); }

// silu as XLA lowers jax.nn.silu (x * (1 / (1 + exp(-x))))
template <typename T> __device__ __forceinline__ T sig_(T z) { return T(1) / (T(1) + exp_(-z)); }
template <typename T> __device__ __forceinline__ T silu_(T z) { return z * sig_(z); }
// d silu: g * s + (z * g) * (s * (1 - s))   (the XLA expression of the jvp transpose, same order)
template <typename T> __device__ __forceinline__ T dsilu_(T z, T g) { T s = sig_(z); return g * s + (z * g) * (s * (T(1) - s)); }

// acc[i][j] = sum_k A[row_i][k] W[k][4 cg + j], rows row_i = rg + i * RMLP_RG of the tile; A row-major (lda), W [K][H]
template <typename T, int RPT>
__device__ __forceinline__ void tile_gemm(const T* __restrict__ A, int lda, const T* __restrict__ W, int K, int rg, int cg,
                                          T acc[RPT][4]) {
#pragma unroll
  for (int i = 0; i < RPT; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = T(0); }
  for (int k = 0; k < K; k += 4) {
    V4<T> a[RPT];
#pragma unroll
    for (int i = 0; i < RPT; ++i) a[i] = ld4(A + (rg + i * RMLP_RG) * lda + k);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      V4<T> w = ld4(W + (k + kk) * RMLP_H + 4 * cg);
#pragma unroll
      for (int i = 0; i < RPT; ++i) {
        T av = comp(a[i], kk);
        acc[i][0] = fma_(av, w.x, acc[i][0]);
        acc[i][1] = fma_(av, w.y, acc[i][1]);
        acc[i][2] = fma_(av, w.z, acc[i][2]);
        acc[i][3] = fma_(av, w.w, acc[i][3]);
      }
    }
  }
}

template <typename T> struct Cfg;
template <> struct Cfg<float> { static constexpr int RPT = 8; };     // BM = 128 rows per tile
template <> struct Cfg<double> { static constexpr int RPT = 4; };    // BM = 64

template <typename T> __host__ __device__ constexpr int bm() { return RMLP_RG * Cfg<T>::RPT; }
__host__ __device__ constexpr int lda_h() { return RMLP_H + 4; }
template <typename T> size_t smem_bytes(int K0, int L) {
  int ld = (K0 > lda_h() ? K0 : lda_h());
  return sizeof(T) * ((size_t)K0 * RMLP_H + (size_t)(L - 1) * RMLP_H * RMLP_H + 2 * (size_t)bm<T>() * ld);
}

// forward: x [U, K0], W0 [K0, H], Wh [L-1, H, H] -> a [U, H] (= a_{L-1}), z [L, U, H]
template <typename T, bool PF>
__global__ void __launch_bounds__(RMLP_TPB) rmlp_fwd_kernel(const T* __restrict__ x, const T* __restrict__ W0,
                                                            const T* __restrict__ Wh, int U, int K0, int L,
                                                            T* __restrict__ aout, T* __restrict__ zout) {
  constexpr int RPT = Cfg<T>::RPT, BM = bm<T>(), LDA = lda_h();
  extern __shared__ __align__(32) unsigned char smem_raw[];
  T* sW0 = reinterpret_cast<T*>(smem_raw);
  T* sWh = sW0 + K0 * RMLP_H;
  const int ldb = (K0 > LDA ? K0 : LDA);
  T* buf0 = sWh + (L - 1) * RMLP_H * RMLP_H;
  T* buf1 = buf0 + BM * ldb;
  const int tid = threadIdx.x, cg = tid % 16, rg = tid / 16;
  for (int i = tid; i < K0 * RMLP_H; i += RMLP_TPB) sW0[i] = W0[i];
  for (int i = tid; i < (L - 1) * RMLP_H * RMLP_H; i += RMLP_TPB) sWh[i] = Wh[i];
  const int n_tiles = (U + BM - 1) / BM;
  const int K4 = K0 / 4;
  // PF (v2): the x tile of the NEXT tile is loaded into registers while this tile computes (XPF slots >= BM * K4 / 256,
  // K0 <= 32)
  constexpr int XPF = PF ? (BM * 8 + RMLP_TPB - 1) / RMLP_TPB : 1;
  V4<T> xp[XPF];
  auto load_x = [&](int t) {
#pragma unroll
    for (int q = 0; q < XPF; ++q) {
      const int p = tid + q * RMLP_TPB;
      const int r = p / K4, c4 = p % K4, gr = t * BM + r;
      if (p < BM * K4 && t < n_tiles && gr < U) xp[q] = ld4(x + (size_t)gr * K0 + 4 * c4);
      else { xp[q].x = xp[q].y = xp[q].z = xp[q].w = T(0); }
    }
  };
  if constexpr (PF) load_x(blockIdx.x);
  for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
    const int row0 = tile * BM;
    __syncthreads();                                         // weights loaded / previous tile done with buf0
    if constexpr (PF) {
#pragma unroll
      for (int q = 0; q < XPF; ++q) {
        const int p = tid + q * RMLP_TPB;
        if (p < BM * K4) st4(buf0 + (p / K4) * K0 + 4 * (p % K4), xp[q]);   // x tile: row stride K0
      }
    } else {
      for (int p = tid; p < BM * K4; p += RMLP_TPB) {
        const int r = p / K4, c4 = p % K4, gr = row0 + r;
        V4<T> v;
        if (gr < U) v = ld4(x + (size_t)gr * K0 + 4 * c4); else { v.x = v.y = v.z = v.w = T(0); }
        st4(buf0 + r * K0 + 4 * c4, v);                      // x tile: row stride K0
      }
    }
    __syncthreads();
    if constexpr (PF) load_x(tile + gridDim.x);
    const T* in = buf0;
    int ldin = K0, K = K0;
    const T* W = sW0;
    for (int l = 0; l < L; ++l) {
      T acc[RPT][4];
      tile_gemm<T, RPT>(in, ldin, W, K, rg, cg, acc);
      T* out = (in == buf0) ? buf1 : buf0;
      const bool last = (l == L - 1);
#pragma unroll
      for (int i = 0; i < RPT; ++i) {
        const int r = rg + i * RMLP_RG, gr = row0 + r;
        V4<T> z, a;
        z.x = acc[i][0]; z.y = acc[i][1]; z.z = acc[i][2]; z.w = acc[i][3];
        a.x = silu_(z.x); a.y = silu_(z.y); a.z = silu_(z.z); a.w = silu_(z.w);
        if (gr < U) {
          st4(zout + ((size_t)l * U + gr) * RMLP_H + 4 * cg, z);
          if (last) st4(aout + (size_t)gr * RMLP_H + 4 * cg, a);
        }
        if (!last) st4(out + r * LDA + 4 * cg, a);
      }
      if (!last) {
        __syncthreads();
        in = out; ldin = LDA; K = RMLP_H; W = sWh + l * RMLP_H * RMLP_H;
      }
    }
  }
}

// backward: g [U, H] (cotangent of a_{L-1}), z [L, U, H], W0 [K0, H], Wh [L-1, H, H] -> dx [U, K0]
template <typename T, bool PF>
__global__ void __launch_bounds__(RMLP_TPB) rmlp_bwd_kernel(const T* __restrict__ g, const T* __restrict__ z,
                                                            const T* __restrict__ W0, const T* __restrict__ Wh,
                                                            int U, int K0, int L, T* __restrict__ dx) {
  constexpr int RPT = Cfg<T>::RPT, BM = bm<T>(), LDA = lda_h();
  extern __shared__ __align__(32) unsigned char smem_raw[];
  T* sW0t = reinterpret_cast<T*>(smem_raw);                  // [H][K0]: sW0t[j][k] = W0[k][j]
  T* sWht = sW0t + K0 * RMLP_H;                              // [L-1][H][H]: sWht[l][j][k] = Wh[l][k][j]
  const int ldb = (K0 > LDA ? K0 : LDA);
  T* buf0 = sWht + (L - 1) * RMLP_H * RMLP_H;
  T* buf1 = buf0 + BM * ldb;
  const int tid = threadIdx.x, cg = tid % 16, rg = tid / 16;
  for (int i = tid; i < K0 * RMLP_H; i += RMLP_TPB) { const int k = i / RMLP_H, j = i % RMLP_H; sW0t[j * K0 + k] = W0[i]; }
  for (int i = tid; i < (L - 1) * RMLP_H * RMLP_H; i += RMLP_TPB) {
    const int l = i / (RMLP_H * RMLP_H), rem = i % (RMLP_H * RMLP_H), k = rem / RMLP_H, j = rem % RMLP_H;
    sWht[l * RMLP_H * RMLP_H + j * RMLP_H + k] = Wh[i];
  }
  const int n_tiles = (U + BM - 1) / BM;
  const int NCG = K0 / 4;                                    // last GEMM: 4 rows x 4 columns per thread
  constexpr int RG2 = BM / 4;
  for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
    const int row0 = tile * BM;
    __syncthreads();
    // dz_{L-1} = dsilu(z_{L-1}, g) -> buf0
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
      const int r = rg + i * RMLP_RG, gr = row0 + r;
      V4<T> d;
      if (gr < U) {
        const V4<T> gg = ld4(g + (size_t)gr * RMLP_H + 4 * cg);
        const V4<T> zz = ld4(z + ((size_t)(L - 1) * U + gr) * RMLP_H + 4 * cg);
        d.x = dsilu_(zz.x, gg.x); d.y = dsilu_(zz.y, gg.y); d.z = dsilu_(zz.z, gg.z); d.w = dsilu_(zz.w, gg.w);
      } else { d.x = d.y = d.z = d.w = T(0); }
      st4(buf0 + r * LDA + 4 * cg, d);
    }
    __syncthreads();
    T* in = buf0;
    for (int l = L - 1; l >= 1; --l) {
      V4<T> zp[PF ? RPT : 1];                                // PF (v2): z_{l-1} loads issued before the GEMM
      if constexpr (PF) {
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
          const int gr = row0 + rg + i * RMLP_RG;
          if (gr < U) zp[i] = ld4(z + ((size_t)(l - 1) * U + gr) * RMLP_H + 4 * cg);
          else { zp[i].x = zp[i].y = zp[i].z = zp[i].w = T(0); }
        }
      }
      T acc[RPT][4];                                         // d a_{l-1} = dz_l Wh[l-1]^T
      tile_gemm<T, RPT>(in, LDA, sWht + (l - 1) * RMLP_H * RMLP_H, RMLP_H, rg, cg, acc);
      T* out = (in == buf0) ? buf1 : buf0;
#pragma unroll
      for (int i = 0; i < RPT; ++i) {
        const int r = rg + i * RMLP_RG, gr = row0 + r;
        V4<T> d;
        if (gr < U) {
          V4<T> zz;
          if constexpr (PF) zz = zp[PF ? i : 0];
          else zz = ld4(z + ((size_t)(l - 1) * U + gr) * RMLP_H + 4 * cg);
          d.x = dsilu_(zz.x, acc[i][0]); d.y = dsilu_(zz.y, acc[i][1]); d.z = dsilu_(zz.z, acc[i][2]); d.w = dsilu_(zz.w, acc[i][3]);
        } else { d.x = d.y = d.z = d.w = T(0); }
        st4(out + r * LDA + 4 * cg, d);
      }
      __syncthreads();
      in = out;
    }
    // dx = dz_0 W0^T: [BM, H] x [H, K0]; thread -> rows rg2 + i * RG2 (i < 4), columns 4 cg2 .. 4 cg2 + 3
    for (int p = tid; p < RG2 * NCG; p += RMLP_TPB) {
      const int rg2 = p / NCG, cg2 = p % NCG;
      T acc[4][4];
#pragma unroll
      for (int i = 0; i < 4; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = T(0); }
      for (int k = 0; k < RMLP_H; k += 4) {
        V4<T> a[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = ld4(in + (rg2 + i * RG2) * LDA + k);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const V4<T> w = ld4(sW0t + (k + kk) * K0 + 4 * cg2);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const T av = comp(a[i], kk);
            acc[i][0] = fma_(av, w.x, acc[i][0]); acc[i][1] = fma_(av, w.y, acc[i][1]);
            acc[i][2] = fma_(av, w.z, acc[i][2]); acc[i][3] = fma_(av, w.w, acc[i][3]);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int gr = row0 + rg2 + i * RG2;
        if (gr < U) {
          V4<T> o; o.x = acc[i][0]; o.y = acc[i][1]; o.z = acc[i][2]; o.w = acc[i][3];
          st4(dx + (size_t)gr * K0 + 4 * cg2, o);
        }
      }
    }
  }
}

// ---------------------------------------------------------------- launchers
static const char* g_rmlp_err = "";
extern "C" const char* rmlpc_strerror(int rc) {
  switch (rc) {
    case RMLPC_OK: return "ok";
    case RMLPC_EARG: return "invalid arguments (K0 % 4 != 0, K0 > 64 (v2: > 32), L not in 1..4, or misaligned pointers)";
    case RMLPC_ECUDA: return g_rmlp_err;
    case RMLPC_ECUBLAS: return g_rmlp_err;
  }
  return "?";
}

struct LaunchInfo { int grid_per_sm = 0; int n_sm = 0; size_t smem = 0; };

template <typename T, bool PF>
static int rmlp_prepare(bool bwd, int K0, int L, LaunchInfo& li) {
  // per (kernel, K0, L): the dynamic shared memory attribute + the occupancy (persistent grid); host-only CUDA calls, made
  // in relaxed capture mode so that a first call inside a stream capture (XLA command buffer) is legal
  static std::mutex mu;
  static std::map<std::tuple<int, int, int, int>, LaunchInfo> cache;
  int dev = 0;
  cudaGetDevice(&dev);
  auto key = std::make_tuple(dev, (int)bwd + 2 * (int)PF, K0, L);
  std::lock_guard<std::mutex> lk(mu);
  auto it = cache.find(key);
  if (it != cache.end()) { li = it->second; return RMLPC_OK; }
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  cudaThreadExchangeStreamCaptureMode(&mode);
  LaunchInfo n;
  n.smem = smem_bytes<T>(K0, L);
  const void* fn = bwd ? (const void*)rmlp_bwd_kernel<T, PF> : (const void*)rmlp_fwd_kernel<T, PF>;
  cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)n.smem);
  if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n.grid_per_sm, fn, RMLP_TPB, n.smem);
  if (e == cudaSuccess) e = cudaDeviceGetAttribute(&n.n_sm, cudaDevAttrMultiProcessorCount, dev);
  cudaThreadExchangeStreamCaptureMode(&mode);
  if (e != cudaSuccess || n.grid_per_sm < 1) {
    g_rmlp_err = (e != cudaSuccess) ? cudaGetErrorString(e) : "no block fits on an SM";
    return RMLPC_ECUDA;
  }
  cache[key] = n;
  li = n;
  return RMLPC_OK;
}

template <typename T> static bool alv(const void* p) { return (reinterpret_cast<uintptr_t>(p) % sizeof(V4<T>)) == 0; }

template <typename T, bool PF>
static int rmlp_fwd(cudaStream_t st, const T* x, const T* W0, const T* Wh, int U, int K0, int L, T* a, T* z) {
  if (K0 % 4 || K0 < 4 || K0 > (PF ? 32 : 64) || L < 1 || L > RMLP_LMAX || U < 0) return RMLPC_EARG;
  if (U == 0) return RMLPC_OK;
  if (!alv<T>(x) || !alv<T>(W0) || !alv<T>(a) || !alv<T>(z) || (L > 1 && !alv<T>(Wh))) return RMLPC_EARG;
  LaunchInfo li;
  int rc = rmlp_prepare<T, PF>(false, K0, L, li);
  if (rc) return rc;
  const int n_tiles = (U + bm<T>() - 1) / bm<T>();
  int grid = li.grid_per_sm * li.n_sm;
  if (grid > n_tiles) grid = n_tiles;
  rmlp_fwd_kernel<T, PF><<<grid, RMLP_TPB, li.smem, st>>>(x, W0, Wh, U, K0, L, a, z);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) { g_rmlp_err = cudaGetErrorString(e); return RMLPC_ECUDA; }
  return RMLPC_OK;
}

template <typename T, bool PF>
static int rmlp_bwd(cudaStream_t st, const T* g, const T* z, const T* W0, const T* Wh, int U, int K0, int L, T* dx) {
  if (K0 % 4 || K0 < 4 || K0 > (PF ? 32 : 64) || L < 1 || L > RMLP_LMAX || U < 0) return RMLPC_EARG;
  if (U == 0) return RMLPC_OK;
  if (!alv<T>(g) || !alv<T>(z) || !alv<T>(W0) || !alv<T>(dx) || (L > 1 && !alv<T>(Wh))) return RMLPC_EARG;
  LaunchInfo li;
  int rc = rmlp_prepare<T, PF>(true, K0, L, li);
  if (rc) return rc;
  const int n_tiles = (U + bm<T>() - 1) / bm<T>();
  int grid = li.grid_per_sm * li.n_sm;
  if (grid > n_tiles) grid = n_tiles;
  rmlp_bwd_kernel<T, PF><<<grid, RMLP_TPB, li.smem, st>>>(g, z, W0, Wh, U, K0, L, dx);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) { g_rmlp_err = cudaGetErrorString(e); return RMLPC_ECUDA; }
  return RMLPC_OK;
}

extern "C" int rmlpc_fwd_f32(cudaStream_t st, const float* x, const float* W0, const float* Wh, int U, int K0, int L, float* a, float* z) {
  return rmlp_fwd<float, false>(st, x, W0, Wh, U, K0, L, a, z); }
extern "C" int rmlpc_fwd_f64(cudaStream_t st, const double* x, const double* W0, const double* Wh, int U, int K0, int L, double* a, double* z) {
  return rmlp_fwd<double, false>(st, x, W0, Wh, U, K0, L, a, z); }
extern "C" int rmlpc_bwd_f32(cudaStream_t st, const float* g, const float* z, const float* W0, const float* Wh, int U, int K0, int L, float* dx) {
  return rmlp_bwd<float, false>(st, g, z, W0, Wh, U, K0, L, dx); }
extern "C" int rmlpc_bwd_f64(cudaStream_t st, const double* g, const double* z, const double* W0, const double* Wh, int U, int K0, int L, double* dx) {
  return rmlp_bwd<double, false>(st, g, z, W0, Wh, U, K0, L, dx); }

// C ABI launchers of the v2 kernels (impl_torch 92: the torch ops call them by ctypes; K0 <= 32)
extern "C" int rmlpc_fwd2_f32(cudaStream_t st, const float* x, const float* W0, const float* Wh, int U, int K0, int L, float* a, float* z) {
  return rmlp_fwd<float, true>(st, x, W0, Wh, U, K0, L, a, z); }
extern "C" int rmlpc_fwd2_f64(cudaStream_t st, const double* x, const double* W0, const double* Wh, int U, int K0, int L, double* a, double* z) {
  return rmlp_fwd<double, true>(st, x, W0, Wh, U, K0, L, a, z); }
extern "C" int rmlpc_bwd2_f32(cudaStream_t st, const float* g, const float* z, const float* W0, const float* Wh, int U, int K0, int L, float* dx) {
  return rmlp_bwd<float, true>(st, g, z, W0, Wh, U, K0, L, dx); }
extern "C" int rmlpc_bwd2_f64(cudaStream_t st, const double* g, const double* z, const double* W0, const double* Wh, int U, int K0, int L, double* dx) {
  return rmlp_bwd<double, true>(st, g, z, W0, Wh, U, K0, L, dx); }
// 1: the cuBLASLt plan of the last ltdx call on this device used the heuristic algorithm (the fixed one was rejected or id < 0)
static int g_lt_last_heuristic = -1;
extern "C" int rmlpc_ltdx_last_heuristic(void) { return g_lt_last_heuristic; }

// ---------------------------------------------------------------- (c) cuBLASLt dx = dy W^T with a fixed algorithm
struct LtAlgo { int id = -1, tile = 0, stages = 0, splitk = 1, reduction = 0, swizzle = 0, custom = 0; };

struct LtPlan {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  cublasLtMatmulAlgo_t algo;
  size_t ws = 0;
  int heuristic = 0;            // 1: the heuristic #0 algorithm was used
};

static std::mutex g_lt_mu;
static cublasLtHandle_t g_lt_handle[16] = {nullptr};
static void* g_lt_ws[16] = {nullptr};
static size_t g_lt_ws_size[16] = {0};
static std::map<std::tuple<int, int, int64_t, int64_t, int64_t, int, int, int, int, int, int, int>, LtPlan> g_lt_plans;
static char g_lt_msg[512];

static int lt_fail(const char* what, int st) {
  std::snprintf(g_lt_msg, sizeof(g_lt_msg), "cuBLASLt %s: status %d", what, st);
  g_rmlp_err = g_lt_msg;
  return RMLPC_ECUBLAS;
}

// row-major dx[M, K] = dy[M, N] W[K, N]^T  ==  column-major dx^T (K x M) = op_T(W^T: N x K, ld N) * dy^T (N x M, ld N)
static int lt_plan(int dev, bool f64, int64_t M, int64_t N, int64_t K, const LtAlgo& al, LtPlan*& out) {
  auto key = std::make_tuple(dev, (int)f64, M, N, K, al.id, al.tile, al.stages, al.splitk, al.reduction, al.swizzle, al.custom);
  auto it = g_lt_plans.find(key);
  if (it != g_lt_plans.end()) { out = &it->second; return RMLPC_OK; }
  cublasStatus_t s;
  if (!g_lt_handle[dev]) {
    s = cublasLtCreate(&g_lt_handle[dev]);
    if (s != CUBLAS_STATUS_SUCCESS) return lt_fail("create", s);
  }
  cublasLtHandle_t h = g_lt_handle[dev];
  const cudaDataType_t dt = f64 ? CUDA_R_64F : CUDA_R_32F;
  const cublasComputeType_t ct = f64 ? CUBLAS_COMPUTE_64F : CUBLAS_COMPUTE_32F;
  LtPlan p;
  s = cublasLtMatmulDescCreate(&p.desc, ct, dt);
  if (s) return lt_fail("desc", s);
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  if ((s = cublasLtMatrixLayoutCreate(&p.la, dt, N, K, N))) return lt_fail("layout a", s);
  if ((s = cublasLtMatrixLayoutCreate(&p.lb, dt, N, M, N))) return lt_fail("layout b", s);
  if ((s = cublasLtMatrixLayoutCreate(&p.lc, dt, K, M, K))) return lt_fail("layout c", s);
  bool have = false;
  if (al.id >= 0) {
    s = cublasLtMatmulAlgoInit(h, ct, dt, dt, dt, dt, dt, al.id, &p.algo);
    if (s == CUBLAS_STATUS_SUCCESS) {
      int32_t v;
      v = al.tile;      cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &v, sizeof(v));
      v = al.stages;    cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &v, sizeof(v));
      v = al.splitk;    cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &v, sizeof(v));
      uint32_t u;
      u = (uint32_t)al.reduction; cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &u, sizeof(u));
      u = (uint32_t)al.swizzle;   cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &u, sizeof(u));
      u = (uint32_t)al.custom;    cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &u, sizeof(u));
      cublasLtMatmulHeuristicResult_t res;
      std::memset(&res, 0, sizeof(res));
      s = cublasLtMatmulAlgoCheck(h, p.desc, p.la, p.lb, p.lc, p.lc, &p.algo, &res);
      if (s == CUBLAS_STATUS_SUCCESS) { have = true; p.ws = res.workspaceSize; }
      else std::fprintf(stderr, "racev2 ltdx: algorithm id %d tile %d stages %d rejected for M %lld N %lld K %lld (status %d): "
                        "heuristic #0 instead\n", al.id, al.tile, al.stages, (long long)M, (long long)N, (long long)K, (int)s);
    }
  }
  if (!have) {
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    uint64_t wsmax = 32ull << 20;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsmax, sizeof(wsmax));
    cublasLtMatmulHeuristicResult_t res[1];
    int nret = 0;
    s = cublasLtMatmulAlgoGetHeuristic(h, p.desc, p.la, p.lb, p.lc, p.lc, pref, 1, res, &nret);
    cublasLtMatmulPreferenceDestroy(pref);
    if (s || nret < 1) return lt_fail("heuristic", s ? s : -1);
    p.algo = res[0].algo;
    p.ws = res[0].workspaceSize;
    p.heuristic = 1;
  }
  if (p.ws > g_lt_ws_size[dev]) {
    if (g_lt_ws[dev]) cudaFree(g_lt_ws[dev]);
    g_lt_ws[dev] = nullptr;
    if (cudaMalloc(&g_lt_ws[dev], p.ws) != cudaSuccess) { g_rmlp_err = "cudaMalloc of the cuBLASLt workspace failed"; return RMLPC_ECUDA; }
    g_lt_ws_size[dev] = p.ws;
  }
  out = &(g_lt_plans[key] = p);
  return RMLPC_OK;
}

static int ltdx(cudaStream_t st, bool f64, const void* dy, const void* W, int64_t M, int64_t N, int64_t K, const LtAlgo& al, void* dx) {
  if (M == 0) return RMLPC_OK;
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev < 0 || dev >= 16) return RMLPC_EARG;
  LtPlan* p = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_lt_mu);
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaThreadExchangeStreamCaptureMode(&mode);
    int rc = lt_plan(dev, f64, M, N, K, al, p);
    cudaThreadExchangeStreamCaptureMode(&mode);
    if (rc) return rc;
  }
  g_lt_last_heuristic = p->heuristic;
  float a32 = 1.f, b32 = 0.f;
  double a64 = 1.0, b64 = 0.0;
  const void* alpha = f64 ? (const void*)&a64 : (const void*)&a32;
  const void* beta = f64 ? (const void*)&b64 : (const void*)&b32;
  cublasStatus_t s = cublasLtMatmul(g_lt_handle[dev], p->desc, alpha, W, p->la, dy, p->lb, beta, dx, p->lc, dx, p->lc, &p->algo,
                                    p->ws ? g_lt_ws[dev] : nullptr, p->ws, st);
  if (s != CUBLAS_STATUS_SUCCESS) return lt_fail("matmul", s);
  return RMLPC_OK;
}

extern "C" int rmlpc_ltdx_f32(cudaStream_t st, const float* dy, const float* W, int64_t M, int64_t N, int64_t K, const int* algo7, float* dx) {
  LtAlgo a; if (algo7) { a.id = algo7[0]; a.tile = algo7[1]; a.stages = algo7[2]; a.splitk = algo7[3]; a.reduction = algo7[4]; a.swizzle = algo7[5]; a.custom = algo7[6]; }
  return ltdx(st, false, dy, W, M, N, K, a, dx); }
extern "C" int rmlpc_ltdx_f64(cudaStream_t st, const double* dy, const double* W, int64_t M, int64_t N, int64_t K, const int* algo7, double* dx) {
  LtAlgo a; if (algo7) { a.id = algo7[0]; a.tile = algo7[1]; a.stages = algo7[2]; a.splitk = algo7[3]; a.reduction = algo7[4]; a.swizzle = algo7[5]; a.custom = algo7[6]; }
  return ltdx(st, true, dy, W, M, N, K, a, dx); }

// ---------------------------------------------------------------- (d) hand-written SIMT GEMMs of the last radial layer
// (impl_jax7, BAM_RADIAL_LAST=sg / BAM_RADIAL_DX=sg / BAM_EDGE_TP_U_BWD=mixedg; sgemm.cuh): FP32 / FP64 FMA in k order,
// no tensor cores.  sgf: C[M, N] = A[M, 64] B[64, N] (N % 64 == 0; f64: % 32).  sgdx: C[Mo, 64] = A'[Mo, K] Bt[K, 64]
// (K % 16 == 0), A'[u] = A[u], or with rows r1 / r2: A[r1[u]] + (r2[u] >= 0 ? A[r2[u]] : 0) (r1[u] < 0: zero row,
// r2[u] < -1: trap = more than two rows, the caller's contract).
#include "sgemm.cuh"

template <typename T> struct SgCfg;     // thread tiles, threads / CTA and min CTAs / SM (dx: plain, gathered)
template <> struct SgCfg<float> { static constexpr int FTM = 8, FTN = 8, DTM = 8, DNT = 256, DMB = 2, GNT = 128, GMB = 3; };
template <> struct SgCfg<double> { static constexpr int FTM = 4, FTN = 4, DTM = 4, DNT = 256, DMB = 1, GNT = 256, GMB = 1; };

template <typename T>
static int sg_prepare(const void* fn, size_t smem) {
  // the dynamic shared memory attribute, once per (kernel, device); host-only calls in relaxed capture mode
  static std::mutex mu;
  static std::map<std::pair<const void*, int>, int> done;
  int dev = 0;
  cudaGetDevice(&dev);
  std::lock_guard<std::mutex> lk(mu);
  auto k = std::make_pair(fn, dev);
  if (done.count(k)) return RMLPC_OK;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  cudaThreadExchangeStreamCaptureMode(&mode);
  cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaThreadExchangeStreamCaptureMode(&mode);
  if (e != cudaSuccess) { g_rmlp_err = cudaGetErrorString(e); return RMLPC_ECUDA; }
  done[k] = 1;
  return RMLPC_OK;
}

template <typename T>
static int sgf(cudaStream_t st, const T* A, const T* B, int64_t M, int64_t N, T* C) {
  constexpr int TM = SgCfg<T>::FTM, TN = SgCfg<T>::FTN, BM = 32 * TM, BN = 8 * TN;
  if (M < 0 || N < BN || N % BN || N >= (1ll << 30) || M >= (1ll << 40)) return RMLPC_EARG;
  if (M == 0) return RMLPC_OK;
  if (!alv<T>(A) || !alv<T>(B) || !alv<T>(C)) return RMLPC_EARG;
  auto fn = sg::fwd64_kernel<T, TM, TN, 2>;
  const size_t smem = sg::fwd64_smem<T, TM, TN, 2>();
  int rc = sg_prepare<T>((const void*)fn, smem);
  if (rc) return rc;
  fn<<<(unsigned)((M + BM - 1) / BM), 256, smem, st>>>(A, B, C, (long long)M, (int)N, 0);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) { g_rmlp_err = cudaGetErrorString(e); return RMLPC_ECUDA; }
  return RMLPC_OK;
}

template <typename T>
static int sgdx(cudaStream_t st, const T* A, const T* Bt, int64_t Mo, int64_t K, const int* r1, const int* r2, T* C) {
  using CF = SgCfg<T>;
  constexpr int TM = CF::DTM;
  if (Mo < 0 || K < 16 || K % 16 || K >= (1ll << 30) || (r1 == nullptr) != (r2 == nullptr)) return RMLPC_EARG;
  if (Mo == 0) return RMLPC_OK;
  if (r1 == nullptr && Mo >= (1ll << 31)) return RMLPC_EARG;
  if (!alv<T>(A) || !alv<T>(Bt) || !alv<T>(C)) return RMLPC_EARG;
  cudaError_t e;
  if (r1) {
    constexpr int BM = (CF::GNT / 8) * TM;
    auto fn = sg::dx64v2_kernel<T, TM, 8, true, CF::GMB, CF::GNT>;
    const size_t smem = sg::dx64v2_smem<T, TM, CF::GNT>();
    int rc = sg_prepare<T>((const void*)fn, smem);
    if (rc) return rc;
    fn<<<(unsigned)((Mo + BM - 1) / BM), CF::GNT, smem, st>>>(A, Bt, C, (long long)Mo, (int)K, r1, r2);
  } else {
    constexpr int BM = (CF::DNT / 8) * TM;
    auto fn = sg::dx64v2_kernel<T, TM, 8, false, CF::DMB, CF::DNT>;
    const size_t smem = sg::dx64v2_smem<T, TM, CF::DNT>();
    int rc = sg_prepare<T>((const void*)fn, smem);
    if (rc) return rc;
    fn<<<(unsigned)((Mo + BM - 1) / BM), CF::DNT, smem, st>>>(A, Bt, C, (long long)Mo, (int)K, nullptr, nullptr);
  }
  e = cudaGetLastError();
  if (e != cudaSuccess) { g_rmlp_err = cudaGetErrorString(e); return RMLPC_ECUDA; }
  return RMLPC_OK;
}

extern "C" int rmlpc_sgf_f32(cudaStream_t st, const float* A, const float* B, int64_t M, int64_t N, float* C) {
  return sgf<float>(st, A, B, M, N, C); }
extern "C" int rmlpc_sgf_f64(cudaStream_t st, const double* A, const double* B, int64_t M, int64_t N, double* C) {
  return sgf<double>(st, A, B, M, N, C); }
extern "C" int rmlpc_sgdx_f32(cudaStream_t st, const float* A, const float* Bt, int64_t Mo, int64_t K, const int* r1,
                              const int* r2, float* C) {
  return sgdx<float>(st, A, Bt, Mo, K, r1, r2, C); }
extern "C" int rmlpc_sgdx_f64(cudaStream_t st, const double* A, const double* Bt, int64_t Mo, int64_t K, const int* r1,
                              const int* r2, double* C) {
  return sgdx<double>(st, A, Bt, Mo, K, r1, r2, C); }

// ---------------------------------------------------------------- XLA FFI handlers
#ifndef RV2_NO_XLA_FFI
#include "xla/ffi/api/ffi.h"
namespace ffi = xla::ffi;

#define RQ(cond, msg) do { if (!(cond)) return ffi::Error::InvalidArgument(std::string("racev2 radial_mlp ") + __func__ + ": " + (msg)); } while (0)

static ffi::Error status(int rc, const char* who) {
  if (rc == RMLPC_OK) return ffi::Error::Success();
  if (rc > 0) return ffi::Error::Internal(std::string("racev2 radial_mlp ") + who + ": " + rmlpc_strerror(rc));
  return ffi::Error::InvalidArgument(std::string("racev2 radial_mlp ") + who + ": " + rmlpc_strerror(rc));
}

template <ffi::DataType DT, typename T, bool PF>
static ffi::Error fwd_impl(cudaStream_t st, ffi::Buffer<DT> x, ffi::Buffer<DT> W0, ffi::Buffer<DT> Wh,
                           ffi::ResultBuffer<DT> a, ffi::ResultBuffer<DT> z, const char* who) {
  RQ(x.dimensions().size() == 2, "x must be [U, K0]");
  const int64_t U = x.dimensions()[0], K0 = x.dimensions()[1];
  RQ(W0.dimensions().size() == 2 && W0.dimensions()[0] == K0 && W0.dimensions()[1] == RMLP_H, "W0 must be [K0, 64]");
  RQ(Wh.dimensions().size() == 3 && Wh.dimensions()[1] == RMLP_H && Wh.dimensions()[2] == RMLP_H, "Wh must be [L-1, 64, 64]");
  const int64_t L = Wh.dimensions()[0] + 1;
  RQ(a->dimensions().size() == 2 && a->dimensions()[0] == U && a->dimensions()[1] == RMLP_H, "a must be [U, 64]");
  RQ(z->dimensions().size() == 3 && z->dimensions()[0] == L && z->dimensions()[1] == U && z->dimensions()[2] == RMLP_H, "z must be [L, U, 64]");
  RQ(U < (1ll << 30), "U beyond the int32 range");
  return status(rmlp_fwd<T, PF>(st, x.typed_data(), W0.typed_data(), Wh.typed_data(), (int)U, (int)K0, (int)L,
                            a->typed_data(), z->typed_data()), who);
}

template <ffi::DataType DT, typename T, bool PF>
static ffi::Error bwd_impl(cudaStream_t st, ffi::Buffer<DT> g, ffi::Buffer<DT> z, ffi::Buffer<DT> W0, ffi::Buffer<DT> Wh,
                           ffi::ResultBuffer<DT> dx, const char* who) {
  RQ(g.dimensions().size() == 2 && g.dimensions()[1] == RMLP_H, "g must be [U, 64]");
  const int64_t U = g.dimensions()[0];
  RQ(W0.dimensions().size() == 2 && W0.dimensions()[1] == RMLP_H, "W0 must be [K0, 64]");
  const int64_t K0 = W0.dimensions()[0];
  RQ(Wh.dimensions().size() == 3 && Wh.dimensions()[1] == RMLP_H && Wh.dimensions()[2] == RMLP_H, "Wh must be [L-1, 64, 64]");
  const int64_t L = Wh.dimensions()[0] + 1;
  RQ(z.dimensions().size() == 3 && z.dimensions()[0] == L && z.dimensions()[1] == U && z.dimensions()[2] == RMLP_H, "z must be [L, U, 64]");
  RQ(dx->dimensions().size() == 2 && dx->dimensions()[0] == U && dx->dimensions()[1] == K0, "dx must be [U, K0]");
  RQ(U < (1ll << 30), "U beyond the int32 range");
  return status(rmlp_bwd<T, PF>(st, g.typed_data(), z.typed_data(), W0.typed_data(), Wh.typed_data(), (int)U, (int)K0, (int)L,
                            dx->typed_data()), who);
}

template <ffi::DataType DT>
static ffi::Error ltdx_impl(cudaStream_t st, ffi::Buffer<DT> dy, ffi::Buffer<DT> W, int32_t id, int32_t tile, int32_t stages,
                            int32_t splitk, int32_t reduction, int32_t swizzle, int32_t custom, ffi::ResultBuffer<DT> dx,
                            const char* who) {
  RQ(dy.dimensions().size() == 2 && W.dimensions().size() == 2, "dy [M, N], W [K, N]");
  const int64_t M = dy.dimensions()[0], N = dy.dimensions()[1], K = W.dimensions()[0];
  RQ(W.dimensions()[1] == N, "W must be [K, N] with the N of dy");
  RQ(dx->dimensions().size() == 2 && dx->dimensions()[0] == M && dx->dimensions()[1] == K, "dx must be [M, K]");
  LtAlgo a; a.id = id; a.tile = tile; a.stages = stages; a.splitk = splitk; a.reduction = reduction; a.swizzle = swizzle; a.custom = custom;
  return status(ltdx(st, DT == ffi::DataType::F64, dy.typed_data(), W.typed_data(), M, N, K, a, dx->typed_data()), who);
}

static ffi::Error racev2_rmlp_fwd_f32_impl(cudaStream_t st, ffi::Buffer<ffi::F32> x, ffi::Buffer<ffi::F32> W0, ffi::Buffer<ffi::F32> Wh,
                                           ffi::ResultBuffer<ffi::F32> a, ffi::ResultBuffer<ffi::F32> z) {
  return fwd_impl<ffi::F32, float, false>(st, x, W0, Wh, a, z, "racev2_rmlp_fwd_f32"); }
static ffi::Error racev2_rmlp_fwd_f64_impl(cudaStream_t st, ffi::Buffer<ffi::F64> x, ffi::Buffer<ffi::F64> W0, ffi::Buffer<ffi::F64> Wh,
                                           ffi::ResultBuffer<ffi::F64> a, ffi::ResultBuffer<ffi::F64> z) {
  return fwd_impl<ffi::F64, double, false>(st, x, W0, Wh, a, z, "racev2_rmlp_fwd_f64"); }
static ffi::Error racev2_rmlp_bwd_f32_impl(cudaStream_t st, ffi::Buffer<ffi::F32> g, ffi::Buffer<ffi::F32> z, ffi::Buffer<ffi::F32> W0,
                                           ffi::Buffer<ffi::F32> Wh, ffi::ResultBuffer<ffi::F32> dx) {
  return bwd_impl<ffi::F32, float, false>(st, g, z, W0, Wh, dx, "racev2_rmlp_bwd_f32"); }
static ffi::Error racev2_rmlp_bwd_f64_impl(cudaStream_t st, ffi::Buffer<ffi::F64> g, ffi::Buffer<ffi::F64> z, ffi::Buffer<ffi::F64> W0,
                                           ffi::Buffer<ffi::F64> Wh, ffi::ResultBuffer<ffi::F64> dx) {
  return bwd_impl<ffi::F64, double, false>(st, g, z, W0, Wh, dx, "racev2_rmlp_bwd_f64"); }
static ffi::Error racev2_rmlp_fwd2_f32_impl(cudaStream_t st, ffi::Buffer<ffi::F32> x, ffi::Buffer<ffi::F32> W0, ffi::Buffer<ffi::F32> Wh,
                                           ffi::ResultBuffer<ffi::F32> a, ffi::ResultBuffer<ffi::F32> z) {
  return fwd_impl<ffi::F32, float, true>(st, x, W0, Wh, a, z, "racev2_rmlp_fwd2_f32"); }
static ffi::Error racev2_rmlp_fwd2_f64_impl(cudaStream_t st, ffi::Buffer<ffi::F64> x, ffi::Buffer<ffi::F64> W0, ffi::Buffer<ffi::F64> Wh,
                                           ffi::ResultBuffer<ffi::F64> a, ffi::ResultBuffer<ffi::F64> z) {
  return fwd_impl<ffi::F64, double, true>(st, x, W0, Wh, a, z, "racev2_rmlp_fwd2_f64"); }
static ffi::Error racev2_rmlp_bwd2_f32_impl(cudaStream_t st, ffi::Buffer<ffi::F32> g, ffi::Buffer<ffi::F32> z, ffi::Buffer<ffi::F32> W0,
                                           ffi::Buffer<ffi::F32> Wh, ffi::ResultBuffer<ffi::F32> dx) {
  return bwd_impl<ffi::F32, float, true>(st, g, z, W0, Wh, dx, "racev2_rmlp_bwd2_f32"); }
static ffi::Error racev2_rmlp_bwd2_f64_impl(cudaStream_t st, ffi::Buffer<ffi::F64> g, ffi::Buffer<ffi::F64> z, ffi::Buffer<ffi::F64> W0,
                                           ffi::Buffer<ffi::F64> Wh, ffi::ResultBuffer<ffi::F64> dx) {
  return bwd_impl<ffi::F64, double, true>(st, g, z, W0, Wh, dx, "racev2_rmlp_bwd2_f64"); }
static ffi::Error racev2_ltdx_f32_impl(cudaStream_t st, ffi::Buffer<ffi::F32> dy, ffi::Buffer<ffi::F32> W, int32_t id, int32_t tile,
                                       int32_t stages, int32_t splitk, int32_t reduction, int32_t swizzle, int32_t custom,
                                       ffi::ResultBuffer<ffi::F32> dx) {
  return ltdx_impl<ffi::F32>(st, dy, W, id, tile, stages, splitk, reduction, swizzle, custom, dx, "racev2_ltdx_f32"); }
static ffi::Error racev2_ltdx_f64_impl(cudaStream_t st, ffi::Buffer<ffi::F64> dy, ffi::Buffer<ffi::F64> W, int32_t id, int32_t tile,
                                       int32_t stages, int32_t splitk, int32_t reduction, int32_t swizzle, int32_t custom,
                                       ffi::ResultBuffer<ffi::F64> dx) {
  return ltdx_impl<ffi::F64>(st, dy, W, id, tile, stages, splitk, reduction, swizzle, custom, dx, "racev2_ltdx_f64"); }

template <ffi::DataType DT, typename T>
static ffi::Error sgf_impl(cudaStream_t st, ffi::Buffer<DT> A, ffi::Buffer<DT> B, ffi::ResultBuffer<DT> C, const char* who) {
  RQ(A.dimensions().size() == 2 && A.dimensions()[1] == RMLP_H, "A must be [M, 64]");
  RQ(B.dimensions().size() == 2 && B.dimensions()[0] == RMLP_H, "B must be [64, N]");
  const int64_t M = A.dimensions()[0], N = B.dimensions()[1];
  RQ(C->dimensions().size() == 2 && C->dimensions()[0] == M && C->dimensions()[1] == N, "C must be [M, N]");
  return status(sgf<T>(st, A.typed_data(), B.typed_data(), M, N, C->typed_data()), who);
}
template <ffi::DataType DT, typename T>
static ffi::Error sgdx_impl(cudaStream_t st, ffi::Buffer<DT> A, ffi::Buffer<DT> Bt, const int* r1, const int* r2, int64_t Mo,
                            ffi::ResultBuffer<DT> C, const char* who) {
  RQ(A.dimensions().size() == 2, "A must be [rows, K]");
  const int64_t K = A.dimensions()[1];
  RQ(Bt.dimensions().size() == 2 && Bt.dimensions()[0] == K && Bt.dimensions()[1] == RMLP_H, "Bt must be [K, 64]");
  RQ(C->dimensions().size() == 2 && C->dimensions()[0] == Mo && C->dimensions()[1] == RMLP_H, "C must be [Mo, 64]");
  RQ(A.dimensions()[0] < (1ll << 31), "rows of A beyond the int32 range");
  if (!r1) RQ(A.dimensions()[0] == Mo, "without row indices C has the rows of A");
  return status(sgdx<T>(st, A.typed_data(), Bt.typed_data(), Mo, K, r1, r2, C->typed_data()), who);
}
#define SG_DEF(DT, T, S)                                                                                                     \
  static ffi::Error racev2_sgf_##S##_impl(cudaStream_t st, ffi::Buffer<DT> A, ffi::Buffer<DT> B, ffi::ResultBuffer<DT> C) {  \
    return sgf_impl<DT, T>(st, A, B, C, "racev2_sgf_" #S); }                                                                \
  static ffi::Error racev2_sgdx_##S##_impl(cudaStream_t st, ffi::Buffer<DT> A, ffi::Buffer<DT> Bt, ffi::ResultBuffer<DT> C) { \
    return sgdx_impl<DT, T>(st, A, Bt, nullptr, nullptr, A.dimensions().size() == 2 ? A.dimensions()[0] : 0, C,             \
                            "racev2_sgdx_" #S); }                                                                           \
  static ffi::Error racev2_sgdxg_##S##_impl(cudaStream_t st, ffi::Buffer<DT> A, ffi::Buffer<DT> Bt,                          \
                                            ffi::Buffer<ffi::S32> r1, ffi::Buffer<ffi::S32> r2, ffi::ResultBuffer<DT> C) {   \
    if (r1.element_count() != r2.element_count())                                                                             \
      return ffi::Error::InvalidArgument("racev2_sgdxg_" #S ": r1 / r2 lengths differ");                                    \
    return sgdx_impl<DT, T>(st, A, Bt, r1.typed_data(), r2.typed_data(), (int64_t)r1.element_count(), C, "racev2_sgdxg_" #S); }
SG_DEF(ffi::F32, float, f32)
SG_DEF(ffi::F64, double, f64)
#define SG_BIND2(DT) ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<ffi::Buffer<DT>>().Arg<ffi::Buffer<DT>>().Ret<ffi::Buffer<DT>>()
#define SG_BIND4(DT) ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<ffi::Buffer<DT>>().Arg<ffi::Buffer<DT>>() \
    .Arg<ffi::Buffer<ffi::S32>>().Arg<ffi::Buffer<ffi::S32>>().Ret<ffi::Buffer<DT>>()
// the dynamic-smem attribute is set at the first call (relaxed capture mode): command-buffer compatible like the MLP kernels
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_sgf_f32, racev2_sgf_f32_impl, SG_BIND2(ffi::F32), {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_sgf_f64, racev2_sgf_f64_impl, SG_BIND2(ffi::F64), {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_sgdx_f32, racev2_sgdx_f32_impl, SG_BIND2(ffi::F32), {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_sgdx_f64, racev2_sgdx_f64_impl, SG_BIND2(ffi::F64), {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_sgdxg_f32, racev2_sgdxg_f32_impl, SG_BIND4(ffi::F32), {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_sgdxg_f64, racev2_sgdxg_f64_impl, SG_BIND4(ffi::F64), {ffi::Traits::kCmdBufferCompatible});

#define RMLP_FWD_BIND(DT) ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>() \
    .Arg<ffi::Buffer<DT>>().Arg<ffi::Buffer<DT>>().Arg<ffi::Buffer<DT>>().Ret<ffi::Buffer<DT>>().Ret<ffi::Buffer<DT>>()
#define RMLP_BWD_BIND(DT) ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>() \
    .Arg<ffi::Buffer<DT>>().Arg<ffi::Buffer<DT>>().Arg<ffi::Buffer<DT>>().Arg<ffi::Buffer<DT>>().Ret<ffi::Buffer<DT>>()
#define LTDX_BIND(DT) ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<ffi::Buffer<DT>>().Arg<ffi::Buffer<DT>>() \
    .Attr<int32_t>("algo_id").Attr<int32_t>("tile").Attr<int32_t>("stages").Attr<int32_t>("splitk").Attr<int32_t>("reduction") \
    .Attr<int32_t>("swizzle").Attr<int32_t>("custom").Ret<ffi::Buffer<DT>>()

// the fused MLP kernels are plain launches (command-buffer compatible); the cuBLASLt op creates its plan on first use
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_rmlp_fwd_f32, racev2_rmlp_fwd_f32_impl, RMLP_FWD_BIND(ffi::F32), {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_rmlp_fwd_f64, racev2_rmlp_fwd_f64_impl, RMLP_FWD_BIND(ffi::F64), {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_rmlp_bwd_f32, racev2_rmlp_bwd_f32_impl, RMLP_BWD_BIND(ffi::F32), {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_rmlp_bwd_f64, racev2_rmlp_bwd_f64_impl, RMLP_BWD_BIND(ffi::F64), {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_rmlp_fwd2_f32, racev2_rmlp_fwd2_f32_impl, RMLP_FWD_BIND(ffi::F32), {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_rmlp_fwd2_f64, racev2_rmlp_fwd2_f64_impl, RMLP_FWD_BIND(ffi::F64), {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_rmlp_bwd2_f32, racev2_rmlp_bwd2_f32_impl, RMLP_BWD_BIND(ffi::F32), {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_rmlp_bwd2_f64, racev2_rmlp_bwd2_f64_impl, RMLP_BWD_BIND(ffi::F64), {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_ltdx_f32, racev2_ltdx_f32_impl, LTDX_BIND(ffi::F32));
XLA_FFI_DEFINE_HANDLER_SYMBOL(racev2_ltdx_f64, racev2_ltdx_f64_impl, LTDX_BIND(ffi::F64));
#endif
