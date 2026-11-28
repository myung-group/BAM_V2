// Device-side graph inputs / force outputs of pair_style race (LAMMPS, owner and ghost modes).  Built as a separate CUDA
// shared library (librv2lmpdev.so, nvcc) so that the LAMMPS build itself needs no CUDA language support; the pair style
// only sees this plain C++ interface.  Ported from DeepScaleMD src/PjrtDeviceIo.cu (pjrt_fill_inputs, PjrtEdgePairs,
// pjrt_scatter_forces): same padding rules, same shared radial row pairing (key sort + match within 1e-6 A), same row
// numbering (rows in edge order, the first edge of a pair represents it).
//
// Per neighbour-list build (host -> device once): the candidate pairs of the LAMMPS full list (centre i, neighbour j as
// LAMMPS indices), node_of[j] (LAMMPS index -> model node: identity, or the owned image in owner mode) and the species of
// the model nodes.  Per step: the positions x[nall][3] (one copy), edges = candidates with r^2 < cutoff^2 in candidate
// order (stream compaction), rvec = x_j - x_i in double, pairing, model inputs written in place, and after the model the
// forces F_i += g, F_j -= g (scaled) and the 6 virial sums, copied back to the host (one array of nnodes x 3 doubles).
#pragma once

#include <cstddef>
#include <cstdint>

namespace racev2_lmp {

class DeviceGraph {
 public:
  DeviceGraph();
  ~DeviceGraph();
  DeviceGraph(const DeviceGraph&) = delete;
  DeviceGraph& operator=(const DeviceGraph&) = delete;

  // after a neighbour-list build
  void set_candidates(const int* ci, const int* cj, size_t n_cand, const int* node_of, size_t nall, const int* species,
                      size_t nnodes);
  // every step: uploads x (nall x 3, AoS), selects the edges; returns their number. order: 0 = candidate (LAMMPS
  // centre-major) order, 1 = cellpair-like (cell of the centre, neighbour-cell slot, centre, neighbour) with cell edge
  // >= `cell` (box lo / extent for the grid; stable sort on the device)
  // GPU neighbour search (RACEV2_LMP_GPU_NEIGH, owner mode): candidates = all (i < ncentres, j < nall, j != i) with
  // |x_j - x_i|^2 <= cutnsq (cutoff + skin, as the LAMMPS full list), from a cell list over all local + ghost atoms (cell edge
  // >= cutn).  Order: centre-major, ascending j per centre (RACEV2_LMP_NEIGH_SORTJ=0: 27 cells in (dx, dy, dz) order, ascending j in a cell).  Replaces
  // set_candidates (same node map / species upload); x = nall x 3 (AoS) at the build step.  Returns the candidate count.
  size_t build_candidates(const double* x, size_t nall, size_t ncentres, double cutn, const int* node_of, const int* species,
                          size_t nnodes);
  size_t select_edges(const double* x, size_t nall, double cutsq, int order, const double* boxlo, const double* prd,
                      double cell);
  // shared radial rows of the selected edges (pairing false: one row per edge); returns the number of rows
  int64_t pair(bool pairing);
  // writes the padded model inputs (device pointers of the model's arrays); uidx / urep only when u_pad > 0
  void fill_inputs(int* species, int* receivers, int* senders, void* rvec, int* uidx, int* urep, size_t n_pad, size_t e_pad,
                   size_t u_pad, bool f32);
  // forces of the model nodes (host array nnodes x 3, overwritten) and virial (xx yy zz xy xz yz, overwritten);
  // g = scale * dE/drvec, r = rvec (double)
  void forces(const void* dEdr, bool f32, double scale, double* f_host, double* virial6);
  // e_atom (n values) to the host as double
  void atom_energies(const void* e_atom, bool f32, double* host, size_t n);
  // device pointers of the current candidate pairs (centre, neighbour as LAMMPS indices) and their number; valid until the next
  // build (used by pair_style racev2/torch, which copies them into torch tensors)
  const int* candidates_i() const;
  const int* candidates_j() const;
  size_t n_candidates() const;
  size_t n_edges() const { return ne_; }
  size_t n_nodes() const { return nn_; }

 private:
  struct Impl;
  Impl* p_;
  size_t ne_ = 0, nn_ = 0;
};

}  // namespace racev2_lmp
