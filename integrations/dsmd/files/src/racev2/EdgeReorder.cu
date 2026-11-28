#include "EdgeReorder.cuh"

#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>

#define REORDER_CHECK(call)                                                                                              \
    do {                                                                                                                 \
        cudaError_t reorder_err_ = (call);                                                                               \
        if (reorder_err_ != cudaSuccess) {                                                                               \
            throw std::runtime_error(std::string("racev2::EdgeReorder: ") + #call + ": " + cudaGetErrorString(reorder_err_)); \
        }                                                                                                                \
    } while (0)

namespace racev2 {

EdgeOrderSpec parse_edge_order(const std::string& text) {
    EdgeOrderSpec spec;
    if (text == "center") return spec;
    if (text == "cellpair") {
        spec.order = EdgeOrder::CellPair;
        return spec;
    }
    if (text.size() > 2 && text.size() <= 6 && text.compare(0, 2, "il") == 0 &&
        text.find_first_not_of("0123456789", 2) == std::string::npos) {
        const int b = std::atoi(text.c_str() + 2);
        if (b >= 1 && b <= 1024) {
            spec.order = EdgeOrder::Interleave;
            spec.block = b;
            return spec;
        }
    }
    throw std::invalid_argument("DSMD_EDGE_ORDER '" + text + "': expected center, cellpair or il<B> with B in 1..1024 (e.g. il128)");
}

std::string edge_order_name(const EdgeOrderSpec& spec) {
    switch (spec.order) {
        case EdgeOrder::CellPair: return "cellpair";
        case EdgeOrder::Interleave: return "il" + std::to_string(spec.block);
        default: return "center";
    }
}

namespace {

constexpr int kThreads = 256;
inline unsigned blocks_for(int64_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

// ---- kInterleave
__global__ void segment_flags_kernel(int64_t n_edges, const int64_t* center, int32_t* flag) {
    const int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (e < n_edges) flag[e] = (e == 0 || center[e] != center[e - 1]) ? 1 : 0;
}

// start[g] = the first edge of segment g (seg = inclusive scan of the flags: segment g + 1 from its first edge on);
// start[count] = n_edges
__global__ void segment_starts_kernel(int64_t n_edges, const int32_t* flag, const int32_t* seg, int64_t* start, long long* count) {
    const int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (e >= n_edges) return;
    if (flag[e]) start[seg[e] - 1] = e;
    if (e == n_edges - 1) {
        *count = seg[e];
        start[seg[e]] = n_edges;
    }
}

// One thread block per block of `block` consecutive centers (blockDim.x = block rounded up to whole warps); the same
// arithmetic as the in-core EdgeBuilder kInterleave kernel: the k-th edge of a center goes after all edges of rank < k of the
// block and after the k-th edges of the centers before it.
__global__ void interleave_kernel(const long long* count_ptr, int block, const int64_t* start, int64_t n_edges,
                                  const int64_t* edges_in, const double* shift_in, int64_t* edges_out, double* shift_out) {
    __shared__ int warp_total[32];
    __shared__ unsigned long long block_max;
    const long long centers = *count_ptr;
    const long long g0 = static_cast<long long>(blockIdx.x) * block;
    if (g0 >= centers) return;   // the whole block
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, warps = (blockDim.x + 31) >> 5;
    const long long g = g0 + t;
    const bool valid = t < block && g < centers;
    const int64_t src0 = valid ? start[g] : 0;
    const int64_t count = valid ? start[g + 1] - src0 : 0;
    const int64_t base = start[g0];
    if (t == 0) block_max = 0;
    __syncthreads();
    if (count > 0) atomicMax(&block_max, static_cast<unsigned long long>(count));
    __syncthreads();
    const long long kmax = static_cast<long long>(block_max);
    int64_t before = 0;
    for (long long k = 0; k < kmax; ++k) {
        const bool active = count > k;
        const unsigned ballot = __ballot_sync(0xffffffffu, active);
        if (lane == 0) warp_total[warp] = __popc(ballot);
        __syncthreads();
        int prefix = __popc(ballot & ((1u << lane) - 1u)), total = 0;
        for (int w = 0; w < warps; ++w) {
            const int v = warp_total[w];
            if (w < warp) prefix += v;
            total += v;
        }
        if (active) {
            const int64_t dst = base + before + prefix, src = src0 + k;
            edges_out[dst] = edges_in[src];
            edges_out[n_edges + dst] = edges_in[n_edges + src];
            if (shift_in) {
                shift_out[3 * dst] = shift_in[3 * src];
                shift_out[3 * dst + 1] = shift_in[3 * src + 1];
                shift_out[3 * dst + 2] = shift_in[3 * src + 2];
            }
        }
        before += total;
        __syncthreads();
    }
}

// ---- kCellPair
struct Grid {
    double lo[3];
    double inv_size[3];
    int dims[3];
};

// EdgeBuilder's rule: cells at least `cutoff` wide, at most max(64, 2 n) of them, over the bounding box
__global__ void grid_kernel(const double* bounds, double cutoff, long long max_cells, Grid* grid) {
    Grid g;
    double extent[3];
    for (int d = 0; d < 3; ++d) {
        g.lo[d] = bounds[d];
        extent[d] = fmax(bounds[3 + d] - bounds[d], cutoff);
    }
    double size = cutoff;
    for (;;) {
        long long cells = 1;
        for (int d = 0; d < 3; ++d) {
            g.dims[d] = max(1, static_cast<int>(floor(extent[d] / size)));
            cells *= g.dims[d];
        }
        if (cells <= max_cells) break;
        size *= 1.26;
    }
    for (int d = 0; d < 3; ++d) g.inv_size[d] = g.dims[d] / extent[d];
    *grid = g;
}

__global__ void cellpair_keys_kernel(int64_t n_edges, const int64_t* edges, const double* shift, const double* x, const double* y,
                                     const double* z, const Grid* grid_ptr, uint32_t* key, int32_t* perm) {
    const int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (e >= n_edges) return;
    const Grid g = *grid_ptr;
    const int64_t i = edges[e], j = edges[n_edges + e];
    const double pi[3] = {x[i], y[i], z[i]};
    double pj[3] = {x[j], y[j], z[j]};
    if (shift) {
        pj[0] += shift[3 * e];
        pj[1] += shift[3 * e + 1];
        pj[2] += shift[3 * e + 2];
    }
    uint32_t cell = 0, slot = 0, stride = 1, sstride = 1;
    for (int d = 0; d < 3; ++d) {
        const double ci = floor((pi[d] - g.lo[d]) * g.inv_size[d]);
        const double cj = floor((pj[d] - g.lo[d]) * g.inv_size[d]);
        const int c = min(max(static_cast<int>(ci), 0), g.dims[d] - 1);
        const int delta = min(max(static_cast<int>(cj - ci), -1), 1);
        cell += stride * static_cast<uint32_t>(c);
        stride *= static_cast<uint32_t>(g.dims[d]);
        slot += sstride * static_cast<uint32_t>(delta + 1);
        sstride *= 3;
    }
    // slot = (dz + 1) * 9 + (dy + 1) * 3 + (dx + 1), as EdgeBuilder's neighbor-cell scan
    key[e] = cell * 27u + slot;
    perm[e] = static_cast<int32_t>(e);
}

__global__ void gather_edges_kernel(int64_t n_edges, const int32_t* perm, const int64_t* edges_in, const double* shift_in,
                                    int64_t* edges_out, double* shift_out) {
    const int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (e >= n_edges) return;
    const int64_t s = perm[e];
    edges_out[e] = edges_in[s];
    edges_out[n_edges + e] = edges_in[n_edges + s];
    if (shift_in) {
        shift_out[3 * e] = shift_in[3 * s];
        shift_out[3 * e + 1] = shift_in[3 * s + 1];
        shift_out[3 * e + 2] = shift_in[3 * s + 2];
    }
}

}  // namespace

template <class T>
void EdgeReorder::ensure(T*& ptr, size_t& capacity, size_t needed) {
    if (needed <= capacity && ptr) return;
    if (ptr) REORDER_CHECK(cudaFree(ptr));
    ptr = nullptr;
    const size_t cap = std::max<size_t>(needed + needed / 8, 1);   // some headroom: the edge count changes every step
    REORDER_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), cap * sizeof(T)));
    capacity = cap;
}

EdgeReorder::~EdgeReorder() {
    cudaFree(d_edges_);
    cudaFree(d_shift_);
    cudaFree(d_seg_);
    cudaFree(d_start_);
    cudaFree(d_key_);
    cudaFree(d_key_sorted_);
    cudaFree(d_perm_);
    cudaFree(d_perm_sorted_);
    cudaFree(d_bounds_);
    cudaFree(d_grid_);
    cudaFree(d_count_);
    cudaFree(d_temp_);
}

void EdgeReorder::reorder(const EdgeOrderSpec& spec, const int64_t* edge_index, const double* shift, const double* x,
                          const double* y, const double* z, int64_t n, int64_t n_edges, double cutoff, cudaStream_t stream) {
    if (n_edges <= 0) return;
    if (n_edges >= std::numeric_limits<int32_t>::max() || n >= std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("racev2::EdgeReorder: edge or atom count out of range");
    }
    const size_t ue = static_cast<size_t>(n_edges);
    const int ne = static_cast<int>(n_edges);
    ensure(d_edges_, cap_edges_, 2 * ue);
    if (shift) ensure(d_shift_, cap_shift_, 3 * ue);
    double* shift_out = shift ? d_shift_ : nullptr;

    if (spec.order == EdgeOrder::Interleave) {
        if (spec.block < 1 || spec.block > 1024) throw std::invalid_argument("racev2::EdgeReorder: interleave block must be 1 .. 1024");
        ensure(d_perm_, cap_perm_, ue);   // the segment flags
        ensure(d_seg_, cap_seg_, ue);
        ensure(d_start_, cap_start_, ue + 1);
        if (!d_count_) REORDER_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_count_), sizeof(long long)));
        size_t bytes = 0;
        cub::DeviceScan::InclusiveSum(nullptr, bytes, d_perm_, d_seg_, ne, stream);
        ensure(d_temp_, cap_temp_, bytes);
        segment_flags_kernel<<<blocks_for(n_edges), kThreads, 0, stream>>>(n_edges, edge_index, d_perm_);
        REORDER_CHECK(cub::DeviceScan::InclusiveSum(d_temp_, bytes, d_perm_, d_seg_, ne, stream));
        segment_starts_kernel<<<blocks_for(n_edges), kThreads, 0, stream>>>(n_edges, d_perm_, d_seg_, d_start_, d_count_);
        // at most min(n, n_edges) centers: the blocks past the real count return at once (no host synchronization)
        const int64_t max_centers = std::max<int64_t>(1, std::min<int64_t>(n > 0 ? n : n_edges, n_edges));
        const unsigned grid_blocks = static_cast<unsigned>((max_centers + spec.block - 1) / spec.block);
        const unsigned threads = static_cast<unsigned>((spec.block + 31) / 32 * 32);
        interleave_kernel<<<grid_blocks, threads, 0, stream>>>(d_count_, spec.block, d_start_, n_edges, edge_index, shift, d_edges_,
                                                               shift_out);
        REORDER_CHECK(cudaGetLastError());
        return;
    }
    if (spec.order != EdgeOrder::CellPair) throw std::invalid_argument("racev2::EdgeReorder: nothing to do for the center order");
    if (n <= 0 || !x || !y || !z) throw std::invalid_argument("racev2::EdgeReorder: cellpair needs the positions");
    if (!(cutoff > 0.0)) throw std::invalid_argument("racev2::EdgeReorder: cellpair needs a positive cutoff");
    if (!d_bounds_) REORDER_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_bounds_), 6 * sizeof(double)));
    if (!d_grid_) REORDER_CHECK(cudaMalloc(&d_grid_, sizeof(Grid)));
    ensure(d_key_, cap_key_, ue);
    ensure(d_key_sorted_, cap_key_sorted_, ue);
    ensure(d_perm_, cap_perm_, ue);
    ensure(d_perm_sorted_, cap_perm_sorted_, ue);
    const long long max_cells = std::max<long long>(64, 2 * static_cast<long long>(n));
    int end_bit = 1;
    while ((1ULL << end_bit) < static_cast<unsigned long long>(27 * max_cells)) ++end_bit;
    if (end_bit > 32) throw std::invalid_argument("racev2::EdgeReorder: too many atoms for 32-bit cell-pair keys");
    size_t red_bytes = 0, sort_bytes = 0;
    size_t max_bytes = 0;
    cub::DeviceReduce::Min(nullptr, red_bytes, x, d_bounds_, static_cast<int>(n), stream);
    cub::DeviceReduce::Max(nullptr, max_bytes, x, d_bounds_, static_cast<int>(n), stream);
    red_bytes = std::max(red_bytes, max_bytes);
    cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, d_key_, d_key_sorted_, d_perm_, d_perm_sorted_, ne, 0, end_bit, stream);
    ensure(d_temp_, cap_temp_, std::max(red_bytes, sort_bytes));
    const double* axes[3] = {x, y, z};
    for (int d = 0; d < 3; ++d) {
        size_t b = red_bytes;
        REORDER_CHECK(cub::DeviceReduce::Min(d_temp_, b, axes[d], d_bounds_ + d, static_cast<int>(n), stream));
        b = red_bytes;
        REORDER_CHECK(cub::DeviceReduce::Max(d_temp_, b, axes[d], d_bounds_ + 3 + d, static_cast<int>(n), stream));
    }
    grid_kernel<<<1, 1, 0, stream>>>(d_bounds_, cutoff, max_cells, static_cast<Grid*>(d_grid_));
    cellpair_keys_kernel<<<blocks_for(n_edges), kThreads, 0, stream>>>(n_edges, edge_index, shift, x, y, z,
                                                                        static_cast<const Grid*>(d_grid_), d_key_, d_perm_);
    REORDER_CHECK(cub::DeviceRadixSort::SortPairs(d_temp_, sort_bytes, d_key_, d_key_sorted_, d_perm_, d_perm_sorted_, ne, 0,
                                                  end_bit, stream));   // stable: the given order inside a (cell, neighbor cell)
    gather_edges_kernel<<<blocks_for(n_edges), kThreads, 0, stream>>>(n_edges, d_perm_sorted_, edge_index, shift, d_edges_,
                                                                       shift_out);
    REORDER_CHECK(cudaGetLastError());
}

}  // namespace racev2
