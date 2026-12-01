#ifndef MLIP_PJRT_DEVICE_IO_H
#define MLIP_PJRT_DEVICE_IO_H

// Device kernels of the PJRT backend: the model inputs are written straight into the model's device arrays from the MD's
// device arrays, and the forces are added to the MD's force arrays from the model's dE/dr on the device (nothing goes through
// host memory). `f32`: the model arrays are float (float32 export), else double.

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

// species[i] = type_to_species[type[i]] (i < n); the padding rows up to n_pad take the species of atom 0.
// Edge e < n_edges: receivers[e] = edge_index[e], senders[e] = edge_index[n_edges + e],
// rvec[e] = x[sender] - x[receiver] + shift[e]; padding edges up to e_pad: self-loops with rvec = 0 on the padding rows,
// receivers = senders = n + (e - n_edges) % (n_pad - n) (spread over the rows n..n_pad-1, not all on row n).
void pjrt_fill_inputs(const double* x, const double* y, const double* z, const int* type, const int64_t* edge_index,
                      const double* shift, const int* d_type_to_species, int n_types, size_t n, size_t n_edges, size_t n_pad,
                      size_t e_pad, int* species, int* receivers, int* senders, void* rvec, bool f32, cudaStream_t stream);

// F_receiver += scale * g_e, F_sender -= scale * g_e; d_virial[a] = -sum_e rvec_ea * scale * g_ea (3 doubles, overwritten).
void pjrt_scatter_forces(const void* dEdr, const void* rvec, const int* receivers, const int* senders, size_t n_edges,
                         double scale, double* fx, double* fy, double* fz, double* d_virial, bool f32, cudaStream_t stream);

// atom_energy[i] = scale * e_atom[i] + d_e0[species[i]] for i < n; rows n_owned..n-1 take e_atom = 0 when `zero_ghosts`.
void pjrt_atom_energies(const void* e_atom, const int* species, const double* d_e0, size_t n, size_t n_owned, bool zero_ghosts,
                        double scale, double* atom_energy, bool f32, cudaStream_t stream);

// Shared radial-weight rows (an export whose buckets have u_pad > 0: race_v2.export.lammps --buckets n_pad:e_pad:k_pad:u_pad).
// The radial weights of an edge depend on |r| and the ordered species pair only, so an edge e = (receiver i, sender j, vector r)
// and its reverse e' = (receiver j, sender i, vector -r) of ONE species have the same radial input: the model computes the
// weights once per row (one row per pair, one per unpaired edge) and every edge reads the row of its own. The two extra inputs
// of such a bucket: uidx[e_pad] = the row of every edge, urep[u_pad] = the edge whose radial input a row takes.
//   pair(): edge e < n_edges has receiver r = edge_index[e], sender s = edge_index[n_edges + e] and vector
// v = x[s] - x[r] + shift[e]; when r and s have the same species, its partner is the edge with receiver s, sender r and a vector
// within 1e-6 A of -v in every component. The edges are sorted by the key (min(r, s), max(r, s)) and matched inside each run of
// equal keys, so periodic images (the reverse of (i, j, S) is (j, i, -S)) and an atom's own images ((i, i, S) with (i, i, -S))
// pair correctly; an edge whose reverse is not in the list (a receiver of another rank, a pruned edge) keeps a row of its own.
// The images of one pair differ by lattice vectors, far more than 1e-6 A, so a partner is unique; a pairing that is not
// mutual is dropped. Rows follow the edge order: the first edge of a pair represents it, row[e] = representatives before e.
//   Exact: the two edges of a row have the same species pair and the same |r| up to the rounding of the positions; the atom
// forces F_i += g, F_j -= g and the virial are the same whichever edge of a pair carries the radial part of the gradient.
//   fill(): uidx of the padding edges (r = 0: no message) spreads over the padding rows u..u_pad-1 (over all rows when u = u_pad),
// and the padding rows take padding edges in turn as representatives (read by padding edges only).
class PjrtEdgePairs {
public:
    PjrtEdgePairs() = default;
    ~PjrtEdgePairs();
    PjrtEdgePairs(const PjrtEdgePairs&) = delete;
    PjrtEdgePairs& operator=(const PjrtEdgePairs&) = delete;

    // Pairs the n_edges edges over the n atoms (MD types d_type, model species d_type_to_species[type]); `pairing` false: every
    // edge a row of its own. Returns the number of rows u (one copy to the host: synchronizes `stream`).
    int64_t pair(const double* x, const double* y, const double* z, const int* type, const int64_t* edge_index, const double* shift,
                 const int* d_type_to_species, int n_types, size_t n, size_t n_edges, bool pairing, cudaStream_t stream);
    // uidx[e_pad], urep[u_pad] (device int32 arrays of the bucket) from the last pair(); needs n_edges <= e_pad, u <= u_pad.
    void fill(int* uidx, int* urep, size_t e_pad, size_t u_pad, cudaStream_t stream) const;
    int64_t rows() const { return u_; }

private:
    template <class T>
    void ensure(T*& ptr, size_t& capacity, size_t needed);
    unsigned long long* d_key_ = nullptr;        size_t cap_key_ = 0;
    unsigned long long* d_key_sorted_ = nullptr; size_t cap_key_sorted_ = 0;
    int* d_edge_ = nullptr;                      size_t cap_edge_ = 0;
    int* d_edge_sorted_ = nullptr;               size_t cap_edge_sorted_ = 0;
    int* d_partner_ = nullptr;                   size_t cap_partner_ = 0;
    int* d_rep_ = nullptr;                       size_t cap_rep_ = 0;
    int* d_row_ = nullptr;                       size_t cap_row_ = 0;
    unsigned char* d_temp_ = nullptr;            size_t cap_temp_ = 0;
    long long* d_count_ = nullptr;
    long long* h_count_ = nullptr;               // pinned
    size_t n_edges_ = 0;
    int64_t u_ = 0;
};

#endif // MLIP_PJRT_DEVICE_IO_H
