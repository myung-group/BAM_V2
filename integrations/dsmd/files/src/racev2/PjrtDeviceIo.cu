#include "PjrtDeviceIo.h"

#include <cub/cub.cuh>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace {

constexpr int kThreads = 256;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("PjrtBackend (device kernels): ") + what + ": " + cudaGetErrorString(status));
    }
}

unsigned blocks(size_t count) { return static_cast<unsigned>((count + kThreads - 1) / kThreads); }

__global__ void species_kernel(const int* type, const int* type_to_species, int n_types, size_t n, size_t n_pad, int* species) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_pad) return;
    // padding rows: the species of atom 0, so that the padding adds no species to the ones present (an export with
    // species-present linears, BAM_INDEXED_MAX_PRESENT, is sized for the elements of the system)
    const int t = type[i < n ? i : 0];
    species[i] = (t >= 0 && t < n_types) ? type_to_species[t] : 0;   // the types are checked on the host when the energy is asked for
}

template <typename Real>
__global__ void edge_kernel(const double* x, const double* y, const double* z, const int64_t* edge_index, const double* shift,
                            size_t n, size_t n_pad, size_t n_edges, size_t e_pad, int* receivers, int* senders, Real* rvec) {
    const size_t e = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= e_pad) return;
    if (e >= n_edges) {
        // padding edge: a self-loop with r = 0 on one of the padding rows n..n_pad-1, in turn (r = 0 edges carry no message and
        // the padding rows are masked out, so any padding row is exact). All of them on row n made the atomics of the edge
        // kernels (forward scatter onto the receiver, backward scatter onto the sender) pile up on that one row.
        const size_t spare = n_pad > n ? n_pad - n : 1;   // the bucket has n < n_pad
        const int row = static_cast<int>(n + (e - n_edges) % spare);
        receivers[e] = row;
        senders[e] = row;
        rvec[3 * e + 0] = Real(0);
        rvec[3 * e + 1] = Real(0);
        rvec[3 * e + 2] = Real(0);
        return;
    }
    const int64_t r = edge_index[e], s = edge_index[n_edges + e];
    receivers[e] = static_cast<int>(r);
    senders[e] = static_cast<int>(s);
    double dx = x[s] - x[r], dy = y[s] - y[r], dz = z[s] - z[r];
    if (shift) {
        dx += shift[3 * e + 0];
        dy += shift[3 * e + 1];
        dz += shift[3 * e + 2];
    }
    rvec[3 * e + 0] = static_cast<Real>(dx);
    rvec[3 * e + 1] = static_cast<Real>(dy);
    rvec[3 * e + 2] = static_cast<Real>(dz);
}

template <typename Real>
__global__ void scatter_kernel(const Real* dEdr, const Real* rvec, const int* receivers, const int* senders, size_t n_edges,
                               double scale, double* fx, double* fy, double* fz, double* virial) {
    __shared__ double w[3][kThreads];
    const size_t e = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double wx = 0.0, wy = 0.0, wz = 0.0;
    if (e < n_edges) {
        const double gx = scale * static_cast<double>(dEdr[3 * e + 0]), gy = scale * static_cast<double>(dEdr[3 * e + 1]),
                     gz = scale * static_cast<double>(dEdr[3 * e + 2]);
        const int r = receivers[e], s = senders[e];
        atomicAdd(&fx[r], gx); atomicAdd(&fy[r], gy); atomicAdd(&fz[r], gz);
        atomicAdd(&fx[s], -gx); atomicAdd(&fy[s], -gy); atomicAdd(&fz[s], -gz);
        wx = -static_cast<double>(rvec[3 * e + 0]) * gx;
        wy = -static_cast<double>(rvec[3 * e + 1]) * gy;
        wz = -static_cast<double>(rvec[3 * e + 2]) * gz;
    }
    const int t = threadIdx.x;
    w[0][t] = wx; w[1][t] = wy; w[2][t] = wz;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (t < stride) {
            w[0][t] += w[0][t + stride];
            w[1][t] += w[1][t + stride];
            w[2][t] += w[2][t + stride];
        }
        __syncthreads();
    }
    if (t == 0) {
        atomicAdd(&virial[0], w[0][0]);
        atomicAdd(&virial[1], w[1][0]);
        atomicAdd(&virial[2], w[2][0]);
    }
}

template <typename Real>
__global__ void atom_energy_kernel(const Real* e_atom, const int* species, const double* e0, size_t n, size_t n_owned,
                                   bool zero_ghosts, double scale, double* atom_energy) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double e = (zero_ghosts && i >= n_owned) ? 0.0 : static_cast<double>(e_atom[i]);
    atom_energy[i] = scale * e + e0[species[i]];
}

// ---- shared radial rows (PjrtEdgePairs)

constexpr double kPairTol = 1e-6;   // A: the vector of a partner is -v up to rounding; the images of one pair differ by lattice vectors

__device__ int species_of(const int* type, const int* type_to_species, int n_types, int64_t i) {
    const int t = type[i];
    return (t >= 0 && t < n_types) ? type_to_species[t] : -1;
}

// the vector of edge e as edge_kernel computes it
__device__ void edge_vector(const double* x, const double* y, const double* z, const int64_t* edge_index, const double* shift,
                            size_t n_edges, int e, double v[3]) {
    const int64_t r = edge_index[e], s = edge_index[n_edges + e];
    v[0] = x[s] - x[r];
    v[1] = y[s] - y[r];
    v[2] = z[s] - z[r];
    if (shift) {
        v[0] += shift[3 * static_cast<size_t>(e) + 0];
        v[1] += shift[3 * static_cast<size_t>(e) + 1];
        v[2] += shift[3 * static_cast<size_t>(e) + 2];
    }
}

// key = min(r, s) * n + max(r, s) for an edge of one species, else the sentinel n * n (sorted last, never paired)
__global__ void pair_key_kernel(const int* type, const int* type_to_species, int n_types, const int64_t* edge_index, size_t n,
                                size_t n_edges, unsigned long long sentinel, unsigned long long* key, int* edge) {
    const size_t e = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= n_edges) return;
    edge[e] = static_cast<int>(e);
    const int64_t r = edge_index[e], s = edge_index[n_edges + e];
    unsigned long long k = sentinel;
    if (r >= 0 && s >= 0 && static_cast<size_t>(r) < n && static_cast<size_t>(s) < n) {
        const int a = species_of(type, type_to_species, n_types, r), b = species_of(type, type_to_species, n_types, s);
        if (a >= 0 && a == b) {
            const unsigned long long lo = static_cast<unsigned long long>(r < s ? r : s);
            const unsigned long long hi = static_cast<unsigned long long>(r < s ? s : r);
            k = lo * static_cast<unsigned long long>(n) + hi;
        }
    }
    key[e] = k;
}

// c is the reverse of e = (r, s, v): receiver s, sender r, vector -v within kPairTol
__device__ bool is_reverse(const double* x, const double* y, const double* z, const int64_t* edge_index, const double* shift,
                           size_t n_edges, int e, int64_t r, int64_t s, const double v[3], int c) {
    if (c == e || edge_index[c] != s || edge_index[n_edges + c] != r) return false;
    double w[3];
    edge_vector(x, y, z, edge_index, shift, n_edges, c, w);
    return fabs(v[0] + w[0]) <= kPairTol && fabs(v[1] + w[1]) <= kPairTol && fabs(v[2] + w[2]) <= kPairTol;
}

// sorted position k: the partner of its edge among the edges of the same key (nearest first), or -1
__global__ void pair_match_kernel(const unsigned long long* key, const int* edge, const double* x, const double* y, const double* z,
                                  const int64_t* edge_index, const double* shift, size_t n_edges, unsigned long long sentinel,
                                  int* partner) {
    const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= n_edges) return;
    const unsigned long long kk = key[k];
    const int e = edge[k];
    int found = -1;
    if (kk != sentinel) {
        const int64_t r = edge_index[e], s = edge_index[n_edges + e];
        double v[3];
        edge_vector(x, y, z, edge_index, shift, n_edges, e, v);
        for (size_t q = k; q-- > 0 && key[q] == kk;) {
            if (is_reverse(x, y, z, edge_index, shift, n_edges, e, r, s, v, edge[q])) { found = edge[q]; break; }
        }
        for (size_t q = k + 1; found < 0 && q < n_edges && key[q] == kk; ++q) {
            if (is_reverse(x, y, z, edge_index, shift, n_edges, e, r, s, v, edge[q])) { found = edge[q]; break; }
        }
    }
    partner[e] = found;
}

// rep[e] = 1: e has a row of its own (no mutual partner, or the first edge of its pair)
__global__ void pair_rep_kernel(const int* partner, size_t n_edges, int* rep) {
    const size_t e = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= n_edges) return;
    const int p = partner[e];
    rep[e] = (p < 0 || partner[p] != static_cast<int>(e) || static_cast<int>(e) < p) ? 1 : 0;
}

__global__ void pair_count_kernel(const int* rep, const int* row, size_t n_edges, long long* count) {
    *count = static_cast<long long>(row[n_edges - 1]) + rep[n_edges - 1];
}

__global__ void rows_fill_kernel(const int* partner, const int* rep, const int* row, size_t n_edges, size_t u, size_t e_pad,
                                 size_t u_pad, int* uidx, int* urep) {
    const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t < e_pad) {
        if (t < n_edges) {
            if (rep[t]) {
                uidx[t] = row[t];
                urep[row[t]] = static_cast<int>(t);
            } else {
                uidx[t] = row[partner[t]];
            }
        } else {
            // padding edge (r = 0: no message, and zero gradients): one of the padding rows in turn, or of all rows when none is left
            const size_t spare = u_pad > u ? u_pad - u : 0;
            uidx[t] = static_cast<int>(spare ? u + (t - n_edges) % spare : (t - n_edges) % u_pad);
        }
    }
    if (t >= u && t < u_pad) {
        // padding row: read by padding edges only; its radial input is a padding edge in turn (or any edge when none is left)
        const size_t spare = e_pad > n_edges ? e_pad - n_edges : 0;
        urep[t] = static_cast<int>(spare ? n_edges + (t - u) % spare : (t - u) % e_pad);
    }
}

}  // namespace

template <class T>
void PjrtEdgePairs::ensure(T*& ptr, size_t& capacity, size_t needed) {
    if (needed <= capacity) return;
    const size_t grown = std::max(needed, capacity + capacity / 2);
    check(cudaFree(ptr), "free a pairing buffer");   // synchronizes the device, only when a buffer grows
    ptr = nullptr;
    check(cudaMalloc(&ptr, grown * sizeof(T)), "allocate a pairing buffer");
    capacity = grown;
}

PjrtEdgePairs::~PjrtEdgePairs() {
    cudaFree(d_key_);
    cudaFree(d_key_sorted_);
    cudaFree(d_edge_);
    cudaFree(d_edge_sorted_);
    cudaFree(d_partner_);
    cudaFree(d_rep_);
    cudaFree(d_row_);
    cudaFree(d_temp_);
    cudaFree(d_count_);
    if (h_count_) cudaFreeHost(h_count_);
}

int64_t PjrtEdgePairs::pair(const double* x, const double* y, const double* z, const int* type, const int64_t* edge_index,
                            const double* shift, const int* d_type_to_species, int n_types, size_t n, size_t n_edges, bool pairing,
                            cudaStream_t stream) {
    n_edges_ = n_edges;
    u_ = 0;
    if (n_edges == 0) return 0;
    if (n_edges > 0x7fffffffull) throw std::runtime_error("PjrtBackend: more than 2^31 edges for the shared radial rows");
    if (!d_count_) {
        check(cudaMalloc(&d_count_, sizeof(long long)), "allocate the row count");
        check(cudaMallocHost(&h_count_, sizeof(long long)), "allocate the pinned row count");
    }
    ensure(d_partner_, cap_partner_, n_edges);
    ensure(d_rep_, cap_rep_, n_edges);
    ensure(d_row_, cap_row_, n_edges);
    const int items = static_cast<int>(n_edges);
    size_t scan_bytes = 0;
    check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, d_rep_, d_row_, items, stream), "size the row scan");
    if (pairing) {
        ensure(d_key_, cap_key_, n_edges);
        ensure(d_key_sorted_, cap_key_sorted_, n_edges);
        ensure(d_edge_, cap_edge_, n_edges);
        ensure(d_edge_sorted_, cap_edge_sorted_, n_edges);
        const unsigned long long sentinel = static_cast<unsigned long long>(n) * static_cast<unsigned long long>(n);
        int end_bit = 1;
        while (end_bit < 64 && (sentinel >> end_bit) != 0ull) ++end_bit;
        size_t sort_bytes = 0;
        check(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, d_key_, d_key_sorted_, d_edge_, d_edge_sorted_, items, 0, end_bit,
                                              stream), "size the edge sort");
        ensure(d_temp_, cap_temp_, std::max(sort_bytes, scan_bytes));
        pair_key_kernel<<<blocks(n_edges), kThreads, 0, stream>>>(type, d_type_to_species, n_types, edge_index, n, n_edges, sentinel,
                                                                  d_key_, d_edge_);
        check(cudaGetLastError(), "launch the pairing keys");
        size_t bytes = cap_temp_;
        check(cub::DeviceRadixSort::SortPairs(d_temp_, bytes, d_key_, d_key_sorted_, d_edge_, d_edge_sorted_, items, 0, end_bit,
                                              stream), "sort the edges by pair");
        pair_match_kernel<<<blocks(n_edges), kThreads, 0, stream>>>(d_key_sorted_, d_edge_sorted_, x, y, z, edge_index, shift, n_edges,
                                                                    sentinel, d_partner_);
        check(cudaGetLastError(), "launch the pairing");
    } else {
        ensure(d_temp_, cap_temp_, scan_bytes);
        check(cudaMemsetAsync(d_partner_, 0xff, n_edges * sizeof(int), stream), "clear the partners");   // -1: no partner
    }
    pair_rep_kernel<<<blocks(n_edges), kThreads, 0, stream>>>(d_partner_, n_edges, d_rep_);
    size_t bytes = cap_temp_;
    check(cub::DeviceScan::ExclusiveSum(d_temp_, bytes, d_rep_, d_row_, items, stream), "number the rows");
    pair_count_kernel<<<1, 1, 0, stream>>>(d_rep_, d_row_, n_edges, d_count_);
    check(cudaGetLastError(), "launch the row kernels");
    check(cudaMemcpyAsync(h_count_, d_count_, sizeof(long long), cudaMemcpyDeviceToHost, stream), "copy the row count");
    check(cudaStreamSynchronize(stream), "synchronize the pairing");
    u_ = static_cast<int64_t>(*h_count_);
    return u_;
}

void PjrtEdgePairs::fill(int* uidx, int* urep, size_t e_pad, size_t u_pad, cudaStream_t stream) const {
    if (n_edges_ > e_pad || static_cast<size_t>(u_) > u_pad || u_pad == 0 || e_pad == 0) {
        throw std::runtime_error("PjrtBackend: the shared radial rows do not fit the bucket (" + std::to_string(n_edges_) + " edges, " +
                                 std::to_string(u_) + " rows; bucket " + std::to_string(e_pad) + " / " + std::to_string(u_pad) + ")");
    }
    const size_t threads = std::max(e_pad, u_pad);
    rows_fill_kernel<<<blocks(threads), kThreads, 0, stream>>>(d_partner_, d_rep_, d_row_, n_edges_, static_cast<size_t>(u_), e_pad,
                                                              u_pad, uidx, urep);
    check(cudaGetLastError(), "launch the row fill");
}

void pjrt_fill_inputs(const double* x, const double* y, const double* z, const int* type, const int64_t* edge_index,
                      const double* shift, const int* d_type_to_species, int n_types, size_t n, size_t n_edges, size_t n_pad,
                      size_t e_pad, int* species, int* receivers, int* senders, void* rvec, bool f32, cudaStream_t stream) {
    species_kernel<<<blocks(n_pad), kThreads, 0, stream>>>(type, d_type_to_species, n_types, n, n_pad, species);
    if (f32) {
        edge_kernel<float><<<blocks(e_pad), kThreads, 0, stream>>>(x, y, z, edge_index, shift, n, n_pad, n_edges, e_pad, receivers,
                                                                   senders, static_cast<float*>(rvec));
    } else {
        edge_kernel<double><<<blocks(e_pad), kThreads, 0, stream>>>(x, y, z, edge_index, shift, n, n_pad, n_edges, e_pad, receivers,
                                                                    senders, static_cast<double*>(rvec));
    }
    check(cudaGetLastError(), "launch the input kernels");
}

void pjrt_scatter_forces(const void* dEdr, const void* rvec, const int* receivers, const int* senders, size_t n_edges,
                         double scale, double* fx, double* fy, double* fz, double* d_virial, bool f32, cudaStream_t stream) {
    check(cudaMemsetAsync(d_virial, 0, 3 * sizeof(double), stream), "zero the virial");
    if (n_edges == 0) return;
    if (f32) {
        scatter_kernel<float><<<blocks(n_edges), kThreads, 0, stream>>>(static_cast<const float*>(dEdr),
                                                                        static_cast<const float*>(rvec), receivers, senders,
                                                                        n_edges, scale, fx, fy, fz, d_virial);
    } else {
        scatter_kernel<double><<<blocks(n_edges), kThreads, 0, stream>>>(static_cast<const double*>(dEdr),
                                                                         static_cast<const double*>(rvec), receivers, senders,
                                                                         n_edges, scale, fx, fy, fz, d_virial);
    }
    check(cudaGetLastError(), "launch the force kernel");
}

void pjrt_atom_energies(const void* e_atom, const int* species, const double* d_e0, size_t n, size_t n_owned, bool zero_ghosts,
                        double scale, double* atom_energy, bool f32, cudaStream_t stream) {
    if (n == 0) return;
    if (f32) {
        atom_energy_kernel<float><<<blocks(n), kThreads, 0, stream>>>(static_cast<const float*>(e_atom), species, d_e0, n,
                                                                      n_owned, zero_ghosts, scale, atom_energy);
    } else {
        atom_energy_kernel<double><<<blocks(n), kThreads, 0, stream>>>(static_cast<const double*>(e_atom), species, d_e0, n,
                                                                       n_owned, zero_ghosts, scale, atom_energy);
    }
    check(cudaGetLastError(), "launch the atom-energy kernel");
}
