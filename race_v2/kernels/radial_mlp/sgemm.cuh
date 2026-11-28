// impl_jax7: hand-written FP32 / FP64 SIMT GEMMs for the radial MLP's last layer (no tensor cores, no TF32, plain FMA in
// k order; rounding-level differences to cuBLAS only from the summation order).
//   fwd:  C[M, N] = A[M, 64] B[64, N]            (A = h, B = W_last [64, N], N % 64 == 0)
//   dx:   C[Mo, 64] = A'[Mo, K] Bt[K, 64]        (A = dw [rows, K], Bt = W_last^T [K, 64], K % 16 == 0)
//         A'[u] = A[r1[u]] + (r2[u] >= 0 ? A[r2[u]] : 0)  when r1 != nullptr (gather + pair sum), else A'[u] = A[u]
#pragma once
#ifndef FWD_UNROLL
#define FWD_UNROLL 16
#endif
namespace sg { constexpr int kFwdUnroll = FWD_UNROLL; }
#include <cuda_runtime.h>
#include <stdint.h>

namespace sg {

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool pred) {
  unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

template <typename T> struct V4;
template <> struct V4<float> { typedef float4 t; };
template <> struct V4<double> { typedef double2 t; };   // 16 bytes

// ------------------------------------------------------------------------------------------------ forward, K = 64
// CTA: BM = 32 * TM rows of A kept in smem (k-major, transposed on staging), loops over all N / BN column tiles (B tiles
// double-buffered by cp.async).  256 threads = 8 warps; thread (mt, nt): mt = warp * 4 + lane / 8 (0..31), nt = lane % 8;
// rows mt * 4 + i and BM/2 + mt * 4 + i (i < TM/2), cols nt * 4 + j and BN/2 + nt * 4 + j (j < TN/2).
// f32: TM = TN = 8, BM = 256, BN = 64;  f64: TM = TN = 4 (BM = 128, BN = 32).
template <typename T, int TM, int TN, int MINB, int NT = 256>
__global__ void __launch_bounds__(NT, MINB) fwd64_kernel(const T* __restrict__ A, const T* __restrict__ B, T* __restrict__ C,
                                                         long long M, int N, int stream_store) {
  constexpr int K = 64, BM = (NT / 8) * TM, BN = 8 * TN, LDA = BM + 16 / sizeof(T), VN = 16 / sizeof(T);
  extern __shared__ __align__(16) unsigned char smem_raw[];
  T* As = reinterpret_cast<T*>(smem_raw);                      // [K][LDA]
  T* Bs = As + K * LDA;                                         // [2][K][BN]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int mt = warp * 4 + (lane >> 3), nt = lane & 7;
  const long long m0 = (long long)blockIdx.x * BM;
  const int ntiles = N / BN;
  auto loadB = [&](int t, int buf) {
    T* dst = Bs + buf * K * BN;
    const T* src = B + (size_t)t * BN;
    for (int c = tid; c < K * BN / VN; c += NT) {
      const int k = c / (BN / VN), n = (c % (BN / VN)) * VN;
      cp_async16(dst + k * BN + n, src + (size_t)k * N + n, true);
    }
    cp_commit();
  };
  loadB(0, 0);
  // stage A transposed: thread -> row (tid % 32 + 32 * r), 16-byte chunk kk; As[kk*VN + v][row]
  {
    typedef typename V4<T>::t VT;
    for (int r = warp; r < BM / 32 * (K / VN); r += NT / 32) {
      const int rowblk = r / (K / VN), kk = r % (K / VN);
      const int row = rowblk * 32 + lane;
      const long long gm = m0 + row;
      VT v;
      if (gm < M) v = __ldg(reinterpret_cast<const VT*>(A + gm * K) + kk);
      else memset(&v, 0, sizeof(v));
      const T* pv = reinterpret_cast<const T*>(&v);
#pragma unroll
      for (int q = 0; q < VN; ++q) As[(kk * VN + q) * LDA + row] = pv[q];
    }
  }
  for (int t = 0; t < ntiles; ++t) {
    if (t + 1 < ntiles) { loadB(t + 1, (t + 1) & 1); cp_wait<1>(); } else { cp_wait<0>(); }
    __syncthreads();
    const T* Bt = Bs + (t & 1) * K * BN;
    T acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) acc[i][j] = T(0);
#pragma unroll kFwdUnroll
    for (int k = 0; k < K; ++k) {
      T a[TM], b[TN];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int i = 0; i < TM / 2; i += VN) {
          typename V4<T>::t v = *reinterpret_cast<const typename V4<T>::t*>(As + k * LDA + h * (BM / 2) + mt * (TM / 2) + i);
          const T* pv = reinterpret_cast<const T*>(&v);
#pragma unroll
          for (int q = 0; q < VN; ++q) a[h * (TM / 2) + i + q] = pv[q];
        }
#pragma unroll
        for (int j = 0; j < TN / 2; j += VN) {
          typename V4<T>::t v = *reinterpret_cast<const typename V4<T>::t*>(Bt + k * BN + h * (BN / 2) + nt * (TN / 2) + j);
          const T* pv = reinterpret_cast<const T*>(&v);
#pragma unroll
          for (int q = 0; q < VN; ++q) b[h * (TN / 2) + j + q] = pv[q];
        }
      }
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = fma(a[i], b[j], acc[i][j]);
    }
    // store (stream_store == 2: timing experiment, only the first column tile is stored)
    if (stream_store != 2 || t == 0)
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      const int row = (i < TM / 2 ? 0 : BM / 2) + mt * (TM / 2) + (i % (TM / 2));
      const long long gm = m0 + row;
      if (gm < M) {
        T* crow = C + gm * N + (size_t)t * BN;
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int j = 0; j < TN / 2; j += VN) {
            typename V4<T>::t v;
            T* pv = reinterpret_cast<T*>(&v);
#pragma unroll
            for (int q = 0; q < VN; ++q) pv[q] = acc[i][h * (TN / 2) + j + q];
            typename V4<T>::t* dst = reinterpret_cast<typename V4<T>::t*>(crow + h * (BN / 2) + nt * (TN / 2) + j);
            if (stream_store) __stcs(dst, v); else *dst = v;
          }
      }
    }
    __syncthreads();                                    // every warp done with Bs[t & 1] before it is refilled
  }
}

// ------------------------------------------------------------------------------------------------ dx, N = 64
// CTA: BM = 32 * TM output rows, all 64 columns; K in BK = 16 chunks through an S-stage cp.async pipeline.
// thread (mt, nt) as fwd; rows mt + 32 * i (i < TM), cols nt * (TN/2) + j and 32 + nt * (TN/2) + j.
// GATHER: row u of A' = A[r1[u]] (+ A[r2[u]] when r2[u] >= 0): the second row lands in a second smem buffer and is
// added by the thread that copied it (before the barrier of the stage).
template <typename T, int TM, int TN, int S, bool GATHER, int MINB>
__global__ void __launch_bounds__(256, MINB) dx64_kernel(const T* __restrict__ A, const T* __restrict__ Bt, T* __restrict__ C,
                                                         long long Mo, int K, const int* __restrict__ r1,
                                                         const int* __restrict__ r2) {
  constexpr int BK = 16, BM = 32 * TM, BN = 8 * TN, VN = 16 / sizeof(T), LDA = BK + VN;   // row stride (elements)
  static_assert(BN == 64, "dx: 64 output columns (TN = 8)");
  extern __shared__ __align__(16) unsigned char smem_raw[];
  T* As = reinterpret_cast<T*>(smem_raw);                       // [S][BM][LDA]
  T* Bs = As + S * BM * LDA;                                     // [S][BK][BN]
  T* As2 = Bs + S * BK * BN;                                     // [S][BM][LDA] (GATHER)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int mt = warp * 4 + (lane >> 3), nt = lane & 7;
  const long long m0 = (long long)blockIdx.x * BM;
  const int nk = K / BK;
  // copy assignment: A chunk c (BM * BK / VN of them) -> row c / (BK/VN), 16-byte piece c % (BK/VN)
  constexpr int CPR = BK / VN, NCA = BM * CPR / 256;           // chunks per row, chunks per thread
  long long src1[NCA], src2[NCA];
#pragma unroll
  for (int c = 0; c < NCA; ++c) {
    const int ci = tid + 256 * c, row = ci / CPR;
    const long long u = m0 + row;
    long long a = -1, b = -1;
    if (u < Mo) {
      if (GATHER) { a = __ldg(r1 + u); b = __ldg(r2 + u); } else a = u;
    }
    src1[c] = a; src2[c] = b;
  }
  auto load = [&](int kc, int s) {
    T* da = As + s * BM * LDA;
#pragma unroll
    for (int c = 0; c < NCA; ++c) {
      const int ci = tid + 256 * c, row = ci / CPR, piece = ci % CPR;
      const long long a = src1[c];
      cp_async16(da + row * LDA + piece * VN, A + (a < 0 ? 0 : a) * K + kc * BK + piece * VN, a >= 0);
      if (GATHER) {
        const long long b = src2[c];
        cp_async16(As2 + s * BM * LDA + row * LDA + piece * VN, A + (b < 0 ? 0 : b) * K + kc * BK + piece * VN, b >= 0);
      }
    }
    T* db = Bs + s * BK * BN;
    for (int c = tid; c < BK * BN / VN; c += 256) {
      const int k = c / (BN / VN), n = (c % (BN / VN)) * VN;
      cp_async16(db + k * BN + n, Bt + (size_t)(kc * BK + k) * BN + n, true);
    }
  };
#pragma unroll
  for (int s = 0; s < S - 1; ++s) {
    if (s < nk) load(s, s);
    cp_commit();
  }
  T acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = T(0);
  for (int kc = 0; kc < nk; ++kc) {
    cp_wait<S - 2>();
    const int s = kc % S;
    if (GATHER) {        // add the second rows this thread copied (its own cp.async are complete)
#pragma unroll
      for (int c = 0; c < NCA; ++c) {
        if (src2[c] >= 0) {
          const int ci = tid + 256 * c, row = ci / CPR, piece = ci % CPR;
          typedef typename V4<T>::t VT;
          VT* p = reinterpret_cast<VT*>(As + s * BM * LDA + row * LDA + piece * VN);
          const VT q = *reinterpret_cast<const VT*>(As2 + s * BM * LDA + row * LDA + piece * VN);
          VT v = *p;
          T* pv = reinterpret_cast<T*>(&v);
          const T* pq = reinterpret_cast<const T*>(&q);
#pragma unroll
          for (int z = 0; z < VN; ++z) pv[z] += pq[z];
          *p = v;
        }
      }
    }
    __syncthreads();                       // stage s visible to all; stage (kc - 1) % S free for the refill below
    {
      const int kn = kc + S - 1;
      if (kn < nk) load(kn, kn % S);
      cp_commit();
    }
    const T* as = As + s * BM * LDA;
    const T* bs = Bs + s * BK * BN;
#pragma unroll
    for (int k = 0; k < BK; k += 2) {
      T a[TM][2], b[2][TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) {
        if (sizeof(T) == 4) {
          const float2 v = *reinterpret_cast<const float2*>(as + (mt + 32 * i) * LDA + k);
          a[i][0] = (T)v.x; a[i][1] = (T)v.y;
        } else {
          const typename V4<T>::t v = *reinterpret_cast<const typename V4<T>::t*>(as + (mt + 32 * i) * LDA + k);
          const T* pv = reinterpret_cast<const T*>(&v);
          a[i][0] = pv[0]; a[i][1] = pv[1];
        }
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int j = 0; j < TN / 2; j += VN) {
            const typename V4<T>::t v = *reinterpret_cast<const typename V4<T>::t*>(bs + (k + kk) * BN + h * (BN / 2) + nt * (TN / 2) + j);
            const T* pv = reinterpret_cast<const T*>(&v);
#pragma unroll
            for (int q = 0; q < VN; ++q) b[kk][h * (TN / 2) + j + q] = pv[q];
          }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk)
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
          for (int j = 0; j < TN; ++j) acc[i][j] = fma(a[i][kk], b[kk][j], acc[i][j]);
    }
  }
  cp_wait<0>();
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const long long u = m0 + mt + 32 * i;
    if (u < Mo) {
      T* crow = C + u * BN;
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < TN / 2; j += VN) {
          typename V4<T>::t v;
          T* pv = reinterpret_cast<T*>(&v);
#pragma unroll
          for (int q = 0; q < VN; ++q) pv[q] = acc[i][h * (TN / 2) + j + q];
          *reinterpret_cast<typename V4<T>::t*>(crow + h * (BN / 2) + nt * (TN / 2) + j) = v;
        }
    }
  }
}


// ------------------------------------------------------------------------------------------------ dx v2 (register-staged)
// As fwd64 but over K in BK = 16 chunks: the A chunk of the NEXT step is loaded into registers (LDG.128, the two rows of a
// pair summed there when GATHER) while the current one is multiplied, then stored k-major (transposed) into the other smem
// buffer; the Bt chunk travels by cp.async.  Thread tile TM x TN with rows h * BM/2 + mt * TM/2 + i, cols as fwd64.
template <typename T, int TM, int TN, bool GATHER, int MINB, int NT = 256>
__global__ void __launch_bounds__(NT, MINB) dx64v2_kernel(const T* __restrict__ A, const T* __restrict__ Bt, T* __restrict__ C,
                                                          long long Mo, int K, const int* __restrict__ r1,
                                                          const int* __restrict__ r2) {
  constexpr int BK = 16, BM = (NT / 8) * TM, BN = 8 * TN, VN = 16 / sizeof(T), LDA = BM + VN;
  constexpr int PPR = BK / VN, NPT = BM * PPR / NT, RSTEP = NT / PPR;     // pieces per row, per thread; row step
  static_assert(BN == 64, "dx: 64 output columns");
  typedef typename V4<T>::t VT;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  T (*As)[BK][LDA] = reinterpret_cast<T (*)[BK][LDA]>(smem_raw);                      // [2][BK][LDA]
  T (*Bs)[BK][BN] = reinterpret_cast<T (*)[BK][BN]>(smem_raw + 2 * BK * LDA * sizeof(T));  // [2][BK][BN]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int mt = warp * 4 + (lane >> 3), nt = lane & 7;
  const long long m0 = (long long)blockIdx.x * BM;
  const int nk = K / BK, piece = tid % PPR, row0 = tid / PPR;
  int ra[NPT], rb[NPT];
#pragma unroll
  for (int j = 0; j < NPT; ++j) {
    const long long u = m0 + row0 + RSTEP * j;
    int a = -1, b = -1;
    if (u < Mo) {
      if (GATHER) {
        a = __ldg(r1 + u); b = __ldg(r2 + u);
        if (b < -1) __trap();                       // more than two rows (caller's contract)
      } else a = (int)u;
    }
    ra[j] = a; rb[j] = b;
  }
  // staging registers: the loads of the next chunk stay in flight during the multiply; the pair sum happens at the store
  VT st[NPT], st2[GATHER ? NPT : 1];
  auto ldA = [&](int kc) {
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
      VT v; memset(&v, 0, sizeof(v));
      if (ra[j] >= 0) v = __ldg(reinterpret_cast<const VT*>(A + (size_t)ra[j] * K + kc * BK) + piece);
      st[j] = v;
      if (GATHER) {
        VT w; memset(&w, 0, sizeof(w));
        if (rb[j] >= 0) w = __ldg(reinterpret_cast<const VT*>(A + (size_t)rb[j] * K + kc * BK) + piece);
        st2[j] = w;
      }
    }
  };
  auto stA = [&](int buf) {
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
      T* pv = reinterpret_cast<T*>(&st[j]);
      if (GATHER) {
        const T* pw = reinterpret_cast<const T*>(&st2[j]);
#pragma unroll
        for (int z = 0; z < VN; ++z) pv[z] += pw[z];
      }
#pragma unroll
      for (int z = 0; z < VN; ++z) As[buf][piece * VN + z][row0 + RSTEP * j] = pv[z];
    }
  };
  auto ldB = [&](int kc, int buf) {
    for (int c = tid; c < BK * BN / VN; c += NT) {
      const int k = c / (BN / VN), n = (c % (BN / VN)) * VN;
      cp_async16(&Bs[buf][k][n], Bt + (size_t)(kc * BK + k) * BN + n, true);
    }
    cp_commit();
  };
  ldB(0, 0);
  ldA(0);
  stA(0);
  cp_wait<0>();
  __syncthreads();
  T acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = T(0);
  for (int kc = 0; kc < nk; ++kc) {
    const int buf = kc & 1;
    const bool more = kc + 1 < nk;
    if (more) { ldB(kc + 1, buf ^ 1); ldA(kc + 1); }
#pragma unroll
    for (int k = 0; k < BK; ++k) {
      T a[TM], b[TN];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int i = 0; i < TM / 2; i += VN) {
          VT v = *reinterpret_cast<const VT*>(&As[buf][k][h * (BM / 2) + mt * (TM / 2) + i]);
          const T* pv = reinterpret_cast<const T*>(&v);
#pragma unroll
          for (int q = 0; q < VN; ++q) a[h * (TM / 2) + i + q] = pv[q];
        }
#pragma unroll
        for (int j = 0; j < TN / 2; j += VN) {
          VT v = *reinterpret_cast<const VT*>(&Bs[buf][k][h * (BN / 2) + nt * (TN / 2) + j]);
          const T* pv = reinterpret_cast<const T*>(&v);
#pragma unroll
          for (int q = 0; q < VN; ++q) b[h * (TN / 2) + j + q] = pv[q];
        }
      }
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = fma(a[i], b[j], acc[i][j]);
    }
    if (more) { stA(buf ^ 1); cp_wait<0>(); }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = (i < TM / 2 ? 0 : BM / 2) + mt * (TM / 2) + (i % (TM / 2));
    const long long u = m0 + row;
    if (u < Mo) {
      T* crow = C + u * BN;
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < TN / 2; j += VN) {
          VT v;
          T* pv = reinterpret_cast<T*>(&v);
#pragma unroll
          for (int q = 0; q < VN; ++q) pv[q] = acc[i][h * (TN / 2) + j + q];
          *reinterpret_cast<VT*>(crow + h * (BN / 2) + nt * (TN / 2) + j) = v;
        }
    }
  }
}

template <typename T, int TM, int TN, int MINB, int NT = 256>
inline size_t fwd64_smem() { return (size_t)(64 * ((NT / 8) * TM + 16 / sizeof(T)) + 2 * 64 * 8 * TN) * sizeof(T); }
template <typename T, int TM, int NT = 256>
inline size_t dx64v2_smem() { return (size_t)(2 * 16 * ((NT / 8) * TM + 16 / sizeof(T)) + 2 * 16 * 64) * sizeof(T); }
template <typename T, int TM, int TN, int S, bool G>
inline size_t dx64_smem() {
  const int BM = 32 * TM, LDA = 16 + 16 / sizeof(T), BN = 8 * TN;
  return (size_t)(S * BM * LDA * (G ? 2 : 1) + S * 16 * BN) * sizeof(T);
}

}  // namespace sg
