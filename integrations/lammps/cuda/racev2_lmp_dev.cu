// Device kernels of pair_style race (see racev2_lmp_dev.h).  Kernels follow DeepScaleMD src/PjrtDeviceIo.cu.
#include "racev2_lmp_dev.h"

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace racev2_lmp {
namespace {

constexpr int kThreads = 256;
constexpr double kPairTol = 1e-6;   // A, as PjrtEdgePairs

void check(cudaError_t s, const char* what) {
  if (s != cudaSuccess) throw std::runtime_error(std::string("pair race (device): ") + what + ": " + cudaGetErrorString(s));
}
unsigned blocks(size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

template <class T>
void ensure(T*& p, size_t& cap, size_t need) {
  if (need <= cap && p) return;
  const size_t g = std::max(need, cap + cap / 2);
  if (p) check(cudaFree(p), "free");
  p = nullptr;
  check(cudaMalloc(&p, std::max<size_t>(g, 1) * sizeof(T)), "malloc");
  cap = g;
}

// r^2 exactly as the host loop of pair_race.cpp (no FMA contraction: compiled with -fmad=false)
__global__ void cand_kernel(const int* ci, const int* cj, const double* x, size_t n, double cutsq, int* flag) {
  const size_t p = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= n) return;
  const int i = ci[p], j = cj[p];
  const double dx = x[3 * (size_t)j] - x[3 * (size_t)i], dy = x[3 * (size_t)j + 1] - x[3 * (size_t)i + 1],
               dz = x[3 * (size_t)j + 2] - x[3 * (size_t)i + 2];
  flag[p] = (dx * dx + dy * dy + dz * dz < cutsq) ? 1 : 0;
}

__global__ void iota_kernel(int* a, size_t n) {
  const size_t p = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p < n) a[p] = static_cast<int>(p);
}

__global__ void edge_kernel(const int* sel, const int* ci, const int* cj, const int* node_of, const double* x, size_t ne, int* rc,
                            int* sd, double* rv) {
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= ne) return;
  const int p = sel[k], i = ci[p], j = cj[p];
  rc[k] = node_of[i];
  sd[k] = node_of[j];
  rv[3 * k + 0] = x[3 * (size_t)j] - x[3 * (size_t)i];
  rv[3 * k + 1] = x[3 * (size_t)j + 1] - x[3 * (size_t)i + 1];
  rv[3 * k + 2] = x[3 * (size_t)j + 2] - x[3 * (size_t)i + 2];
}

// cellpair-like key: (cell of the centre, slot of the neighbour's cell relative to it, centre)
__global__ void order_key_kernel(const int* sel, const int* ci, const int* cj, const double* x, size_t ne, double lx, double ly,
                                 double lz, double px, double py, double pz, int nx, int ny, int nz, unsigned long long nnodes,
                                 const int* rc, unsigned long long* key, int* idx) {
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= ne) return;
  const int p = sel[k], i = ci[p], j = cj[p];
  const double lo[3] = {lx, ly, lz}, pr[3] = {px, py, pz};
  const int nc[3] = {nx, ny, nz};
  int c[3], o[3];
  for (int d = 0; d < 3; ++d) {
    const int a = static_cast<int>(floor((x[3 * (size_t)i + d] - lo[d]) / pr[d] * nc[d]));
    const int b = static_cast<int>(floor((x[3 * (size_t)j + d] - lo[d]) / pr[d] * nc[d]));
    int off = b - a;
    off = off < -1 ? -1 : (off > 1 ? 1 : off);
    o[d] = off + 1;
    c[d] = ((a % nc[d]) + nc[d]) % nc[d];
  }
  const unsigned long long cell = (static_cast<unsigned long long>(c[0]) * ny + c[1]) * nz + c[2];
  const unsigned long long slot = o[0] * 9 + o[1] * 3 + o[2];
  key[k] = (cell * 27ull + slot) * nnodes + static_cast<unsigned long long>(rc[k]);
  idx[k] = static_cast<int>(k);
}

__global__ void gather_kernel(const int* perm, size_t ne, const int* rc, const int* sd, const double* rv, int* rc2, int* sd2,
                              double* rv2) {
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= ne) return;
  const int q = perm[k];
  rc2[k] = rc[q];
  sd2[k] = sd[q];
  rv2[3 * k] = rv[3 * (size_t)q];
  rv2[3 * k + 1] = rv[3 * (size_t)q + 1];
  rv2[3 * k + 2] = rv[3 * (size_t)q + 2];
}

// ---- shared radial rows (PjrtEdgePairs of dsMD, on the compact edge arrays)
__global__ void pair_key_kernel(const int* species, const int* rc, const int* sd, size_t n, size_t ne, unsigned long long sentinel,
                                unsigned long long* key, int* edge) {
  const size_t e = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= ne) return;
  edge[e] = static_cast<int>(e);
  const int r = rc[e], s = sd[e];
  unsigned long long k = sentinel;
  if (r >= 0 && s >= 0 && (size_t)r < n && (size_t)s < n && species[r] == species[s]) {
    const unsigned long long lo = r < s ? r : s, hi = r < s ? s : r;
    k = lo * static_cast<unsigned long long>(n) + hi;
  }
  key[e] = k;
}

__device__ bool is_reverse(const int* rc, const int* sd, const double* rv, int e, int r, int s, const double* v, int c) {
  if (c == e || rc[c] != s || sd[c] != r) return false;
  const double* w = rv + 3 * (size_t)c;
  return fabs(v[0] + w[0]) <= kPairTol && fabs(v[1] + w[1]) <= kPairTol && fabs(v[2] + w[2]) <= kPairTol;
}

__global__ void pair_match_kernel(const unsigned long long* key, const int* edge, const int* rc, const int* sd, const double* rv,
                                  size_t ne, unsigned long long sentinel, int* partner) {
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= ne) return;
  const unsigned long long kk = key[k];
  const int e = edge[k];
  int found = -1;
  if (kk != sentinel) {
    const int r = rc[e], s = sd[e];
    const double* v = rv + 3 * (size_t)e;
    for (size_t q = k; q-- > 0 && key[q] == kk;)
      if (is_reverse(rc, sd, rv, e, r, s, v, edge[q])) { found = edge[q]; break; }
    for (size_t q = k + 1; found < 0 && q < ne && key[q] == kk; ++q)
      if (is_reverse(rc, sd, rv, e, r, s, v, edge[q])) { found = edge[q]; break; }
  }
  partner[e] = found;
}

__global__ void pair_rep_kernel(const int* partner, size_t ne, int* rep) {
  const size_t e = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= ne) return;
  const int p = partner[e];
  rep[e] = (p < 0 || partner[p] != static_cast<int>(e) || static_cast<int>(e) < p) ? 1 : 0;
}

__global__ void pair_count_kernel(const int* rep, const int* row, size_t ne, long long* count) {
  *count = static_cast<long long>(row[ne - 1]) + rep[ne - 1];
}

__global__ void rows_fill_kernel(const int* partner, const int* rep, const int* row, size_t ne, size_t u, size_t e_pad, size_t u_pad,
                                 int* uidx, int* urep) {
  const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t < e_pad) {
    if (t < ne) {
      if (rep[t]) {
        uidx[t] = row[t];
        urep[row[t]] = static_cast<int>(t);
      } else {
        uidx[t] = row[partner[t]];
      }
    } else {
      const size_t spare = u_pad > u ? u_pad - u : 0;
      uidx[t] = static_cast<int>(spare ? u + (t - ne) % spare : (t - ne) % u_pad);
    }
  }
  if (t >= u && t < u_pad) {
    const size_t spare = e_pad > ne ? e_pad - ne : 0;
    urep[t] = static_cast<int>(spare ? ne + (t - u) % spare : (t - u) % e_pad);
  }
}

// ---- model inputs
__global__ void species_kernel(const int* sp_nodes, size_t n, size_t n_pad, int* species) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_pad) return;
  species[i] = sp_nodes[i < n ? i : 0];   // padding rows: the species of atom 0 (species-present linears)
}

template <typename Real>
__global__ void input_edge_kernel(const int* rc, const int* sd, const double* rv, size_t n, size_t n_pad, size_t ne, size_t e_pad,
                                  int* receivers, int* senders, Real* rvec) {
  const size_t e = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= e_pad) return;
  if (e >= ne) {   // padding edge: self-loop with r = 0 on the padding rows in turn
    const size_t spare = n_pad > n ? n_pad - n : 1;
    const int row = static_cast<int>(n + (e - ne) % spare);
    receivers[e] = row;
    senders[e] = row;
    rvec[3 * e] = Real(0);
    rvec[3 * e + 1] = Real(0);
    rvec[3 * e + 2] = Real(0);
    return;
  }
  receivers[e] = rc[e];
  senders[e] = sd[e];
  rvec[3 * e] = static_cast<Real>(rv[3 * e]);
  rvec[3 * e + 1] = static_cast<Real>(rv[3 * e + 1]);
  rvec[3 * e + 2] = static_cast<Real>(rv[3 * e + 2]);
}

// ---- forces and virial (xx yy zz xy xz yz, the sign convention of the host loop of pair_race.cpp)
template <typename Real>
__global__ void scatter_kernel(const Real* dEdr, const double* rv, const int* rc, const int* sd, size_t ne, double scale, double* f,
                               double* virial) {
  __shared__ double w[6][kThreads];
  const size_t e = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double v[6] = {0, 0, 0, 0, 0, 0};
  if (e < ne) {
    const double g0 = scale * static_cast<double>(dEdr[3 * e]), g1 = scale * static_cast<double>(dEdr[3 * e + 1]),
                 g2 = scale * static_cast<double>(dEdr[3 * e + 2]);
    const int i = rc[e], j = sd[e];
    atomicAdd(&f[3 * (size_t)i], g0); atomicAdd(&f[3 * (size_t)i + 1], g1); atomicAdd(&f[3 * (size_t)i + 2], g2);
    atomicAdd(&f[3 * (size_t)j], -g0); atomicAdd(&f[3 * (size_t)j + 1], -g1); atomicAdd(&f[3 * (size_t)j + 2], -g2);
    const double* r = rv + 3 * e;
    v[0] = -r[0] * g0; v[1] = -r[1] * g1; v[2] = -r[2] * g2;
    v[3] = -r[0] * g1; v[4] = -r[0] * g2; v[5] = -r[1] * g2;
  }
  const int t = threadIdx.x;
  for (int a = 0; a < 6; ++a) w[a][t] = v[a];
  __syncthreads();
  for (int s = kThreads / 2; s > 0; s >>= 1) {
    if (t < s)
      for (int a = 0; a < 6; ++a) w[a][t] += w[a][t + s];
    __syncthreads();
  }
  if (t == 0)
    for (int a = 0; a < 6; ++a) atomicAdd(&virial[a], w[a][0]);
}

template <typename Real>
__global__ void to_double_kernel(const Real* a, size_t n, double* b) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) b[i] = static_cast<double>(a[i]);
}

// ---- GPU neighbour search (build_candidates): cell list over all local + ghost atoms
struct Grid {
  double lo[3], inv[3];   // cell index = floor((x - lo) * inv), clamped
  int n[3];
};
__device__ inline int cell_of(const Grid& g, const double* xa, int c[3]) {
  for (int d = 0; d < 3; ++d) {
    int k = static_cast<int>(floor((xa[d] - g.lo[d]) * g.inv[d]));
    c[d] = k < 0 ? 0 : (k >= g.n[d] ? g.n[d] - 1 : k);
  }
  return (c[0] * g.n[1] + c[1]) * g.n[2] + c[2];
}
__global__ void cell_id_kernel(const double* x, size_t nall, Grid g, unsigned* cid, int* idx) {
  const size_t a = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (a >= nall) return;
  int c[3];
  cid[a] = static_cast<unsigned>(cell_of(g, x + 3 * a, c));
  idx[a] = static_cast<int>(a);
}
__global__ void cell_range_kernel(const unsigned* cid_sorted, size_t nall, int* cstart, int* cend) {
  const size_t p = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= nall) return;
  const unsigned c = cid_sorted[p];
  if (p == 0 || cid_sorted[p - 1] != c) cstart[c] = static_cast<int>(p);
  if (p + 1 == nall || cid_sorted[p + 1] != c) cend[c] = static_cast<int>(p + 1);
}
// pass 0: count per centre; pass 1: write (ci, cj) at the centre's offset.  r^2 as LAMMPS npair_bin (<=, no FMA)
template <int kWrite>
__global__ void neigh_kernel(const double* x, size_t ncentres, Grid g, const int* sidx, const int* cstart, const int* cend,
                             double cutnsq, int* count, const int* offset, int* ci, int* cj) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= ncentres) return;
  const double xi = x[3 * i], yi = x[3 * i + 1], zi = x[3 * i + 2];
  int c[3];
  cell_of(g, x + 3 * i, c);
  int n = 0;
  const int base = kWrite ? offset[i] : 0;
  for (int ox = -1; ox <= 1; ++ox) {
    const int cx = c[0] + ox;
    if (cx < 0 || cx >= g.n[0]) continue;
    for (int oy = -1; oy <= 1; ++oy) {
      const int cy = c[1] + oy;
      if (cy < 0 || cy >= g.n[1]) continue;
      for (int oz = -1; oz <= 1; ++oz) {
        const int cz = c[2] + oz;
        if (cz < 0 || cz >= g.n[2]) continue;
        const int cell = (cx * g.n[1] + cy) * g.n[2] + cz;
        for (int p = cstart[cell]; p < cend[cell]; ++p) {
          const int j = sidx[p];
          if (j == static_cast<int>(i)) continue;
          const double dx = x[3 * (size_t)j] - xi, dy = x[3 * (size_t)j + 1] - yi, dz = x[3 * (size_t)j + 2] - zi;
          if (dx * dx + dy * dy + dz * dz <= cutnsq) {
            if (kWrite) {
              ci[base + n] = static_cast<int>(i);
              cj[base + n] = j;
            }
            ++n;
          }
        }
      }
    }
  }
  if (!kWrite) count[i] = n;
}
__global__ void total_kernel(const int* count, int* offset, size_t n, long long* total) {
  *total = static_cast<long long>(offset[n - 1]) + count[n - 1];
  offset[n] = offset[n - 1] + count[n - 1];   // end offset of the last centre (segmented sort)
}

}  // namespace

struct DeviceGraph::Impl {
  cudaStream_t s = nullptr;
  int *ci = nullptr, *cj = nullptr, *iota = nullptr, *flag = nullptr, *sel = nullptr, *node_of = nullptr, *spn = nullptr;
  size_t c_ci = 0, c_cj = 0, c_iota = 0, c_flag = 0, c_sel = 0, c_node = 0, c_spn = 0;
  double* x = nullptr; size_t c_x = 0;
  int *rc = nullptr, *sd = nullptr, *rc2 = nullptr, *sd2 = nullptr; size_t c_rc = 0, c_sd = 0, c_rc2 = 0, c_sd2 = 0;
  double *rv = nullptr, *rv2 = nullptr; size_t c_rv = 0, c_rv2 = 0;
  unsigned long long *key = nullptr, *key2 = nullptr; size_t c_key = 0, c_key2 = 0;
  int *idx = nullptr, *idx2 = nullptr, *partner = nullptr, *rep = nullptr, *row = nullptr;
  size_t c_idx = 0, c_idx2 = 0, c_partner = 0, c_rep = 0, c_row = 0;
  unsigned char* tmp = nullptr; size_t c_tmp = 0;
  double *f = nullptr, *vir = nullptr, *ea = nullptr; size_t c_f = 0, c_ea = 0;
  long long* d_count = nullptr; long long* h_count = nullptr;   // pinned
  int* d_nsel = nullptr;
  size_t n_cand = 0;
  int64_t u = 0;
  // GPU neighbour search
  unsigned *cid = nullptr, *cid2 = nullptr; size_t c_cid = 0, c_cid2 = 0;
  int *aidx = nullptr, *aidx2 = nullptr, *cstart = nullptr, *cend = nullptr, *cnt = nullptr, *off = nullptr;
  size_t c_aidx = 0, c_aidx2 = 0, c_cstart = 0, c_cend = 0, c_cnt = 0, c_off = 0;
};

DeviceGraph::DeviceGraph() : p_(new Impl) {
  // as dsMD DSMD_CUDA_POOL_KEEP (default 1): release threshold of the default CUDA memory pool = max, so that memory freed
  // with cudaFreeAsync (custom kernels / cuEquivariance inside the XLA program) stays in the pool.  RACEV2_LMP_POOL_KEEP=0: off
  if (const char* pk = std::getenv("RACEV2_LMP_POOL_KEEP"); !(pk && pk[0] == '0')) {
    int dev = 0, ok = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&ok, cudaDevAttrMemoryPoolsSupported, dev) == cudaSuccess && ok) {
      uint64_t thr = UINT64_MAX;
      cudaMemPool_t pool = nullptr, cur = nullptr;
      if (cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess) cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thr);
      if (cudaDeviceGetMemPool(&cur, dev) == cudaSuccess && cur != pool) cudaMemPoolSetAttribute(cur, cudaMemPoolAttrReleaseThreshold, &thr);
    }
    (void) cudaGetLastError();
  }
  check(cudaStreamCreateWithFlags(&p_->s, cudaStreamNonBlocking), "stream");
  check(cudaMalloc(&p_->d_count, sizeof(long long)), "malloc");
  check(cudaMalloc(&p_->d_nsel, sizeof(int)), "malloc");
  check(cudaMalloc(&p_->vir, 6 * sizeof(double)), "malloc");
  check(cudaMallocHost(&p_->h_count, 2 * sizeof(long long)), "malloc host");
}

DeviceGraph::~DeviceGraph() {
  Impl& q = *p_;
  for (void* a : {(void*) q.ci, (void*) q.cj, (void*) q.iota, (void*) q.flag, (void*) q.sel, (void*) q.node_of, (void*) q.spn,
                  (void*) q.x, (void*) q.rc, (void*) q.sd, (void*) q.rc2, (void*) q.sd2, (void*) q.rv, (void*) q.rv2, (void*) q.key,
                  (void*) q.key2, (void*) q.idx, (void*) q.idx2, (void*) q.partner, (void*) q.rep, (void*) q.row, (void*) q.tmp,
                  (void*) q.f, (void*) q.vir, (void*) q.ea, (void*) q.d_count, (void*) q.d_nsel, (void*) q.cid, (void*) q.cid2,
                  (void*) q.aidx, (void*) q.aidx2, (void*) q.cstart, (void*) q.cend, (void*) q.cnt, (void*) q.off})
    if (a) cudaFree(a);
  if (q.h_count) cudaFreeHost(q.h_count);
  if (q.s) cudaStreamDestroy(q.s);
  delete p_;
}

void DeviceGraph::set_candidates(const int* ci, const int* cj, size_t n_cand, const int* node_of, size_t nall, const int* species,
                                 size_t nnodes) {
  Impl& q = *p_;
  ensure(q.ci, q.c_ci, n_cand);
  ensure(q.cj, q.c_cj, n_cand);
  ensure(q.iota, q.c_iota, n_cand);
  ensure(q.flag, q.c_flag, n_cand);
  ensure(q.sel, q.c_sel, n_cand);
  ensure(q.node_of, q.c_node, nall);
  ensure(q.spn, q.c_spn, nnodes);
  check(cudaMemcpyAsync(q.ci, ci, n_cand * sizeof(int), cudaMemcpyHostToDevice, q.s), "upload candidates");
  check(cudaMemcpyAsync(q.cj, cj, n_cand * sizeof(int), cudaMemcpyHostToDevice, q.s), "upload candidates");
  check(cudaMemcpyAsync(q.node_of, node_of, nall * sizeof(int), cudaMemcpyHostToDevice, q.s), "upload node map");
  check(cudaMemcpyAsync(q.spn, species, nnodes * sizeof(int), cudaMemcpyHostToDevice, q.s), "upload species");
  if (n_cand) iota_kernel<<<blocks(n_cand), kThreads, 0, q.s>>>(q.iota, n_cand);
  check(cudaGetLastError(), "iota");
  check(cudaStreamSynchronize(q.s), "sync candidates");   // host arrays may change after return
  q.n_cand = n_cand;
  nn_ = nnodes;
}

size_t DeviceGraph::build_candidates(const double* x, size_t nall, size_t ncentres, double cutn, const int* node_of,
                                     const int* species, size_t nnodes) {
  Impl& q = *p_;
  ensure(q.node_of, q.c_node, nall);
  ensure(q.spn, q.c_spn, nnodes);
  check(cudaMemcpyAsync(q.node_of, node_of, nall * sizeof(int), cudaMemcpyHostToDevice, q.s), "upload node map");
  check(cudaMemcpyAsync(q.spn, species, nnodes * sizeof(int), cudaMemcpyHostToDevice, q.s), "upload species");
  nn_ = nnodes;
  q.n_cand = 0;
  if (nall == 0 || ncentres == 0) { check(cudaStreamSynchronize(q.s), "sync"); return 0; }
  // grid over the bounding box of local + ghost atoms, cell edge >= cutn (host: O(nall))
  Grid g;
  double lo[3] = {x[0], x[1], x[2]}, hi[3] = {x[0], x[1], x[2]};
  for (size_t a = 1; a < nall; ++a)
    for (int d = 0; d < 3; ++d) { lo[d] = std::min(lo[d], x[3 * a + d]); hi[d] = std::max(hi[d], x[3 * a + d]); }
  size_t ncell = 1;
  for (int d = 0; d < 3; ++d) {
    const double ext = hi[d] - lo[d];
    g.n[d] = std::max(1, std::min(1024, static_cast<int>(ext / cutn)));
    const double size = std::max(ext / g.n[d], cutn);   // >= cutn: the 27 cells around a centre's cell hold all its neighbours
    g.lo[d] = lo[d];
    g.inv[d] = 1.0 / size;
    ncell *= static_cast<size_t>(g.n[d]);
  }
  ensure(q.x, q.c_x, 3 * nall);
  check(cudaMemcpyAsync(q.x, x, 3 * nall * sizeof(double), cudaMemcpyHostToDevice, q.s), "upload x");
  ensure(q.cid, q.c_cid, nall); ensure(q.cid2, q.c_cid2, nall);
  ensure(q.aidx, q.c_aidx, nall); ensure(q.aidx2, q.c_aidx2, nall);
  ensure(q.cstart, q.c_cstart, ncell); ensure(q.cend, q.c_cend, ncell);
  ensure(q.cnt, q.c_cnt, ncentres); ensure(q.off, q.c_off, ncentres + 1);
  cell_id_kernel<<<blocks(nall), kThreads, 0, q.s>>>(q.x, nall, g, q.cid, q.aidx);
  int end_bit = 1;
  while (end_bit < 32 && (static_cast<unsigned long long>(ncell) >> end_bit) != 0ull) ++end_bit;
  size_t sb = 0, scb = 0;
  check(cub::DeviceRadixSort::SortPairs(nullptr, sb, q.cid, q.cid2, q.aidx, q.aidx2, (int) nall, 0, end_bit, q.s), "size sort");
  check(cub::DeviceScan::ExclusiveSum(nullptr, scb, q.cnt, q.off, (int) ncentres, q.s), "size scan");
  ensure(q.tmp, q.c_tmp, std::max(sb, scb));
  sb = q.c_tmp;
  check(cub::DeviceRadixSort::SortPairs(q.tmp, sb, q.cid, q.cid2, q.aidx, q.aidx2, (int) nall, 0, end_bit, q.s), "cell sort");
  check(cudaMemsetAsync(q.cstart, 0, ncell * sizeof(int), q.s), "clear cells");
  check(cudaMemsetAsync(q.cend, 0, ncell * sizeof(int), q.s), "clear cells");
  cell_range_kernel<<<blocks(nall), kThreads, 0, q.s>>>(q.cid2, nall, q.cstart, q.cend);
  const double cutnsq = cutn * cutn;
  neigh_kernel<0><<<blocks(ncentres), kThreads, 0, q.s>>>(q.x, ncentres, g, q.aidx2, q.cstart, q.cend, cutnsq, q.cnt, nullptr,
                                                          nullptr, nullptr);
  scb = q.c_tmp;
  check(cub::DeviceScan::ExclusiveSum(q.tmp, scb, q.cnt, q.off, (int) ncentres, q.s), "candidate offsets");
  total_kernel<<<1, 1, 0, q.s>>>(q.cnt, q.off, ncentres, q.d_count);
  check(cudaGetLastError(), "neighbour kernels");
  check(cudaMemcpyAsync(q.h_count, q.d_count, sizeof(long long), cudaMemcpyDeviceToHost, q.s), "copy candidate count");
  check(cudaStreamSynchronize(q.s), "sync count");
  const size_t n_cand = static_cast<size_t>(*q.h_count);
  if (n_cand > static_cast<size_t>(INT32_MAX)) throw std::runtime_error("pair race (device): too many candidate pairs");
  ensure(q.ci, q.c_ci, n_cand);
  ensure(q.cj, q.c_cj, n_cand);
  ensure(q.iota, q.c_iota, n_cand);
  ensure(q.flag, q.c_flag, n_cand);
  ensure(q.sel, q.c_sel, n_cand);
  if (n_cand) {
    neigh_kernel<1><<<blocks(ncentres), kThreads, 0, q.s>>>(q.x, ncentres, g, q.aidx2, q.cstart, q.cend, cutnsq, nullptr, q.off,
                                                            q.ci, q.cj);
    iota_kernel<<<blocks(n_cand), kThreads, 0, q.s>>>(q.iota, n_cand);
    // neighbours of each centre in ascending atom index (default; LAMMPS keeps atoms spatially sorted, so this is close to
    // spatial order: measured 0.7-0.9 ms/step less model time at w4000 than the cell-stencil order).
    // RACEV2_LMP_NEIGH_SORTJ=0: cell-stencil order
    static const bool sortj = [] { const char* v = std::getenv("RACEV2_LMP_NEIGH_SORTJ"); return !(v && v[0] == '0'); }();
    if (sortj) {
      ensure(q.sel, q.c_sel, n_cand);
      size_t b = 0;
      check(cub::DeviceSegmentedSort::SortKeys(nullptr, b, q.cj, q.sel, (int) n_cand, (int) ncentres, q.off, q.off + 1, q.s),
            "size segmented sort");
      ensure(q.tmp, q.c_tmp, b);
      b = q.c_tmp;
      check(cub::DeviceSegmentedSort::SortKeys(q.tmp, b, q.cj, q.sel, (int) n_cand, (int) ncentres, q.off, q.off + 1, q.s),
            "segmented sort");
      std::swap(q.cj, q.sel); std::swap(q.c_cj, q.c_sel);
    }
  }
  check(cudaGetLastError(), "candidate kernels");
  check(cudaStreamSynchronize(q.s), "sync candidates");
  q.n_cand = n_cand;
  return n_cand;
}

const int* DeviceGraph::candidates_i() const { return p_->ci; }
const int* DeviceGraph::candidates_j() const { return p_->cj; }
size_t DeviceGraph::n_candidates() const { return p_->n_cand; }

size_t DeviceGraph::select_edges(const double* x, size_t nall, double cutsq, int order, const double* boxlo, const double* prd,
                                 double cell) {
  Impl& q = *p_;
  ensure(q.x, q.c_x, 3 * nall);
  check(cudaMemcpyAsync(q.x, x, 3 * nall * sizeof(double), cudaMemcpyHostToDevice, q.s), "upload x");
  ne_ = 0;
  if (q.n_cand == 0) return 0;
  cand_kernel<<<blocks(q.n_cand), kThreads, 0, q.s>>>(q.ci, q.cj, q.x, q.n_cand, cutsq, q.flag);
  size_t bytes = 0;
  check(cub::DeviceSelect::Flagged(nullptr, bytes, q.iota, q.flag, q.sel, q.d_nsel, (int) q.n_cand, q.s), "size select");
  ensure(q.tmp, q.c_tmp, bytes);
  bytes = q.c_tmp;
  check(cub::DeviceSelect::Flagged(q.tmp, bytes, q.iota, q.flag, q.sel, q.d_nsel, (int) q.n_cand, q.s), "select edges");
  check(cudaMemcpyAsync(q.h_count, q.d_nsel, sizeof(int), cudaMemcpyDeviceToHost, q.s), "copy edge count");
  check(cudaStreamSynchronize(q.s), "sync select");
  const size_t ne = static_cast<size_t>(*reinterpret_cast<int*>(q.h_count));
  ensure(q.rc, q.c_rc, ne);
  ensure(q.sd, q.c_sd, ne);
  ensure(q.rv, q.c_rv, 3 * ne);
  if (ne) edge_kernel<<<blocks(ne), kThreads, 0, q.s>>>(q.sel, q.ci, q.cj, q.node_of, q.x, ne, q.rc, q.sd, q.rv);
  check(cudaGetLastError(), "edge kernel");
  if (order == 1 && ne) {
    int nc[3];
    for (int d = 0; d < 3; ++d) nc[d] = std::max(1, static_cast<int>(prd[d] / cell));
    ensure(q.key, q.c_key, ne);
    ensure(q.key2, q.c_key2, ne);
    ensure(q.idx, q.c_idx, ne);
    ensure(q.idx2, q.c_idx2, ne);
    ensure(q.rc2, q.c_rc2, ne);
    ensure(q.sd2, q.c_sd2, ne);
    ensure(q.rv2, q.c_rv2, 3 * ne);
    order_key_kernel<<<blocks(ne), kThreads, 0, q.s>>>(q.sel, q.ci, q.cj, q.x, ne, boxlo[0], boxlo[1], boxlo[2], prd[0], prd[1],
                                                        prd[2], nc[0], nc[1], nc[2], nn_, q.rc, q.key, q.idx);
    const unsigned long long maxkey = (static_cast<unsigned long long>(nc[0]) * nc[1] * nc[2] * 27ull) * nn_;
    int end_bit = 1;
    while (end_bit < 64 && (maxkey >> end_bit) != 0ull) ++end_bit;
    size_t sb = 0;
    check(cub::DeviceRadixSort::SortPairs(nullptr, sb, q.key, q.key2, q.idx, q.idx2, (int) ne, 0, end_bit, q.s), "size sort");
    ensure(q.tmp, q.c_tmp, sb);
    sb = q.c_tmp;
    check(cub::DeviceRadixSort::SortPairs(q.tmp, sb, q.key, q.key2, q.idx, q.idx2, (int) ne, 0, end_bit, q.s), "order sort");
    gather_kernel<<<blocks(ne), kThreads, 0, q.s>>>(q.idx2, ne, q.rc, q.sd, q.rv, q.rc2, q.sd2, q.rv2);
    check(cudaGetLastError(), "gather");
    std::swap(q.rc, q.rc2); std::swap(q.c_rc, q.c_rc2);
    std::swap(q.sd, q.sd2); std::swap(q.c_sd, q.c_sd2);
    std::swap(q.rv, q.rv2); std::swap(q.c_rv, q.c_rv2);
  }
  ne_ = ne;
  return ne;
}

int64_t DeviceGraph::pair(bool pairing) {
  Impl& q = *p_;
  const size_t ne = ne_, n = nn_;
  q.u = 0;
  if (ne == 0) return 0;
  ensure(q.partner, q.c_partner, ne);
  ensure(q.rep, q.c_rep, ne);
  ensure(q.row, q.c_row, ne);
  size_t scan_bytes = 0;
  check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, q.rep, q.row, (int) ne, q.s), "size scan");
  if (pairing) {
    ensure(q.key, q.c_key, ne);
    ensure(q.key2, q.c_key2, ne);
    ensure(q.idx, q.c_idx, ne);
    ensure(q.idx2, q.c_idx2, ne);
    const unsigned long long sentinel = static_cast<unsigned long long>(n) * n;
    int end_bit = 1;
    while (end_bit < 64 && (sentinel >> end_bit) != 0ull) ++end_bit;
    size_t sb = 0;
    check(cub::DeviceRadixSort::SortPairs(nullptr, sb, q.key, q.key2, q.idx, q.idx2, (int) ne, 0, end_bit, q.s), "size sort");
    ensure(q.tmp, q.c_tmp, std::max(sb, scan_bytes));
    pair_key_kernel<<<blocks(ne), kThreads, 0, q.s>>>(q.spn, q.rc, q.sd, n, ne, sentinel, q.key, q.idx);
    sb = q.c_tmp;
    check(cub::DeviceRadixSort::SortPairs(q.tmp, sb, q.key, q.key2, q.idx, q.idx2, (int) ne, 0, end_bit, q.s), "pair sort");
    pair_match_kernel<<<blocks(ne), kThreads, 0, q.s>>>(q.key2, q.idx2, q.rc, q.sd, q.rv, ne, sentinel, q.partner);
    check(cudaGetLastError(), "pairing");
  } else {
    ensure(q.tmp, q.c_tmp, scan_bytes);
    check(cudaMemsetAsync(q.partner, 0xff, ne * sizeof(int), q.s), "clear partners");
  }
  pair_rep_kernel<<<blocks(ne), kThreads, 0, q.s>>>(q.partner, ne, q.rep);
  size_t b2 = q.c_tmp;
  check(cub::DeviceScan::ExclusiveSum(q.tmp, b2, q.rep, q.row, (int) ne, q.s), "number rows");
  pair_count_kernel<<<1, 1, 0, q.s>>>(q.rep, q.row, ne, q.d_count);
  check(cudaGetLastError(), "row kernels");
  check(cudaMemcpyAsync(q.h_count, q.d_count, sizeof(long long), cudaMemcpyDeviceToHost, q.s), "copy rows");
  check(cudaStreamSynchronize(q.s), "sync pairing");
  q.u = static_cast<int64_t>(*q.h_count);
  return q.u;
}

void DeviceGraph::fill_inputs(int* species, int* receivers, int* senders, void* rvec, int* uidx, int* urep, size_t n_pad,
                              size_t e_pad, size_t u_pad, bool f32) {
  Impl& q = *p_;
  const size_t n = nn_, ne = ne_;
  species_kernel<<<blocks(n_pad), kThreads, 0, q.s>>>(q.spn, n, n_pad, species);
  if (f32)
    input_edge_kernel<float><<<blocks(e_pad), kThreads, 0, q.s>>>(q.rc, q.sd, q.rv, n, n_pad, ne, e_pad, receivers, senders,
                                                                    static_cast<float*>(rvec));
  else
    input_edge_kernel<double><<<blocks(e_pad), kThreads, 0, q.s>>>(q.rc, q.sd, q.rv, n, n_pad, ne, e_pad, receivers, senders,
                                                                     static_cast<double*>(rvec));
  if (u_pad > 0) {
    if (static_cast<size_t>(q.u) > u_pad || ne > e_pad) throw std::runtime_error("pair race (device): rows do not fit the bucket");
    rows_fill_kernel<<<blocks(std::max(e_pad, u_pad)), kThreads, 0, q.s>>>(q.partner, q.rep, q.row, ne, (size_t) q.u, e_pad, u_pad,
                                                                             uidx, urep);
  }
  check(cudaGetLastError(), "input kernels");
  check(cudaStreamSynchronize(q.s), "sync inputs");   // the model runs on its own stream
}

void DeviceGraph::forces(const void* dEdr, bool f32, double scale, double* f_host, double* virial6) {
  Impl& q = *p_;
  const size_t n = nn_, ne = ne_;
  ensure(q.f, q.c_f, 3 * n);
  check(cudaMemsetAsync(q.f, 0, 3 * n * sizeof(double), q.s), "zero f");
  check(cudaMemsetAsync(q.vir, 0, 6 * sizeof(double), q.s), "zero virial");
  if (ne) {
    if (f32)
      scatter_kernel<float><<<blocks(ne), kThreads, 0, q.s>>>(static_cast<const float*>(dEdr), q.rv, q.rc, q.sd, ne, scale, q.f, q.vir);
    else
      scatter_kernel<double><<<blocks(ne), kThreads, 0, q.s>>>(static_cast<const double*>(dEdr), q.rv, q.rc, q.sd, ne, scale, q.f,
                                                                q.vir);
  }
  check(cudaGetLastError(), "force kernel");
  check(cudaMemcpyAsync(f_host, q.f, 3 * n * sizeof(double), cudaMemcpyDeviceToHost, q.s), "copy forces");
  check(cudaMemcpyAsync(virial6, q.vir, 6 * sizeof(double), cudaMemcpyDeviceToHost, q.s), "copy virial");
  check(cudaStreamSynchronize(q.s), "sync forces");
}

void DeviceGraph::atom_energies(const void* e_atom, bool f32, double* host, size_t n) {
  Impl& q = *p_;
  if (!n) return;
  if (f32) {
    ensure(q.ea, q.c_ea, n);
    to_double_kernel<float><<<blocks(n), kThreads, 0, q.s>>>(static_cast<const float*>(e_atom), n, q.ea);
    check(cudaMemcpyAsync(host, q.ea, n * sizeof(double), cudaMemcpyDeviceToHost, q.s), "copy e_atom");
  } else {
    check(cudaMemcpyAsync(host, e_atom, n * sizeof(double), cudaMemcpyDeviceToHost, q.s), "copy e_atom");
  }
  check(cudaStreamSynchronize(q.s), "sync e_atom");
}

}  // namespace racev2_lmp
