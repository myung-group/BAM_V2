#ifndef RACEV2_EDGE_REORDER_CUH
#define RACEV2_EDGE_REORDER_CUH

// Reorders the MD's edge list on the device before a model sees it (RACE v2 addition, used by EdgeOrderBackend). The MD's
// EdgeBuilder writes the edges grouped by center (row 0 of edge_index), centers in its cell order, inside a center by neighbor
// cell. The same edges with the same shifts are permuted into:
//   kCellPair    by (cell of the center, neighbor cell among the 27 around it), keeping the given order inside: the edges of
//                one pair of cells are consecutive (as in the cell-pair loops of vesin). The cells are a grid of this class
//                (cells at least one cutoff wide over the bounding box of the atoms, at most about two atoms per cell, the
//                rule of EdgeBuilder's grid), computed on the device every call; a stable radix sort of (cell, neighbor cell).
//   kInterleave  blocks of `block` consecutive centers (in the given order); inside a block the first edge of every center,
//                then the second one of every center, ... (round robin). Needs no geometry: this is exactly the order the
//                in-core EdgeBuilder version (DSMD_EDGE_ORDER=il<B>) produced.
// Only the order changes, with it the order in which a model adds up its messages (floating-point rounding). Everything runs
// on `stream` without a host synchronization; the result stays valid until the next reorder().

#include <cstddef>
#include <cstdint>
#include <string>

#include <cuda_runtime.h>

namespace racev2 {

enum class EdgeOrder { Center = 0, CellPair = 1, Interleave = 2 };

struct EdgeOrderSpec {
    EdgeOrder order = EdgeOrder::Center;
    int block = 0;   // Interleave: centers per block, 1 .. 1024
};

// "center" | "cellpair" | "il<B>" (e.g. il128). Throws std::invalid_argument otherwise.
EdgeOrderSpec parse_edge_order(const std::string& text);
std::string edge_order_name(const EdgeOrderSpec& spec);

class EdgeReorder {
public:
    EdgeReorder() = default;
    ~EdgeReorder();
    EdgeReorder(const EdgeReorder&) = delete;
    EdgeReorder& operator=(const EdgeReorder&) = delete;

    // edge_index int64 [2 * n_edges] (row 0 = centers, grouped), shift double [n_edges, 3] or nullptr, positions of the n atoms
    // the edges refer to (kCellPair only; the neighbor of edge e sits at x[row 1] + shift[e]). Writes the reordered lists into
    // this object's buffers (edge_index(), edge_shift()).
    void reorder(const EdgeOrderSpec& spec, const int64_t* edge_index, const double* shift, const double* x, const double* y,
                 const double* z, int64_t n, int64_t n_edges, double cutoff, cudaStream_t stream);
    const int64_t* edge_index() const { return d_edges_; }
    const double* edge_shift() const { return d_shift_; }

private:
    template <class T>
    void ensure(T*& ptr, size_t& capacity, size_t needed);
    int64_t* d_edges_ = nullptr;     size_t cap_edges_ = 0;
    double* d_shift_ = nullptr;      size_t cap_shift_ = 0;
    // kInterleave: segment flags / ids, the first edge of every segment, the segment count
    int32_t* d_seg_ = nullptr;       size_t cap_seg_ = 0;
    int64_t* d_start_ = nullptr;     size_t cap_start_ = 0;
    // kCellPair: keys and edge ids (in, sorted), bounding box + grid
    uint32_t* d_key_ = nullptr;      size_t cap_key_ = 0;
    uint32_t* d_key_sorted_ = nullptr; size_t cap_key_sorted_ = 0;
    int32_t* d_perm_ = nullptr;      size_t cap_perm_ = 0;
    int32_t* d_perm_sorted_ = nullptr; size_t cap_perm_sorted_ = 0;
    double* d_bounds_ = nullptr;     // [6]: lo x y z, hi x y z
    void* d_grid_ = nullptr;         // device Grid
    long long* d_count_ = nullptr;   // segment count
    unsigned char* d_temp_ = nullptr; size_t cap_temp_ = 0;
};

}  // namespace racev2

#endif  // RACEV2_EDGE_REORDER_CUH
