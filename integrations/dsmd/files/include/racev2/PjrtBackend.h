#ifndef MLIP_PJRT_BACKEND_H
#define MLIP_PJRT_BACKEND_H

// mlip_backend: pjrt -- a JAX model exported as StableHLO, run in C++ through the PJRT C API of the CUDA plugin that ships
// with jaxlib (no Python while the MD runs). The runtime is the one BAM_V2 wrote for LAMMPS (third_party/racev2), so the model
// folder is what `python -m race_v2.export.lammps` writes for a RACE v2 checkpoint: one compiled function per padded size
// bucket (n_pad atoms, e_pad edges),
//     (species, receivers, senders, rvec, n_real, e_real, n_local) -> (e_local, e_atom, dE_local / d rvec).
// The MD gives the atoms of this rank and the edge list with periodic images as edge shifts (uses_edge_shifts()); the forces
// are F_i += g_e, F_j -= g_e for the receiver i and the sender j of edge e, the virial diagonal is W_aa = -sum_e r_ea g_ea.
// Several ranks: ghost atoms n_layers cutoffs deep, or one cutoff deep with layer exchange (exchanges_layers()).
//
// The environment variable DSMD_PJRT_PLUGIN is the path of xla_cuda_plugin.so (site-packages/jax_plugins/xla_cuda12). The
// CUDA libraries of that Python environment (site-packages/nvidia/*/lib) must be the first ones on LD_LIBRARY_PATH: the
// cuEquivariance kernels of the model need the cuBLAS they were built with.
//
// On the device (the default with a GPU calculator) nothing goes through host memory: kernels write the model inputs into the
// model's device arrays and add the forces from its dE/dr (PjrtDeviceIo.h). DSMD_PJRT_DEVICE_IO=0, a CPU calculator and the
// staged layer exchange stage the arrays through host memory every call (positions, edge list and shifts down, forces up).
//
// Shared radial rows: an export whose buckets have u_pad > 0 (race_v2.export.lammps --buckets n_pad:e_pad:k_pad:u_pad) takes two
// more inputs, uidx[e_pad] and urep[u_pad]: the edges i <- j and j <- i of one species share one row of radial weights. Every
// call pairs the edges again (the edge list is rebuilt every step): on the device with PjrtEdgePairs (PjrtDeviceIo.h), on the
// host with racev2::pair_edge_rows; the bucket must then also fit the number of rows. RACEV2_PAIR_EDGES=0: every edge a row of
// its own (a test switch; needs u_pad >= the edges).

#include "MLIPBackend.h"

#include <memory>
#include <vector>

namespace racev2 { class Model; }
class PjrtEdgePairs;

class PjrtBackend : public MLIPBackend {
public:
    explicit PjrtBackend(const MLIPConfig& cfg);
    ~PjrtBackend() override;

    void compute(const MLIPInputs& in, MLIPOutputs& out) override;
    double cutoff() const override;
    double ghost_cutoff() const override;
    bool uses_edge_shifts() const override { return true; }
    bool gives_virial_diagonal() const override { return true; }
    int edge_receiver_row() const override { return 0; }   // the vector of edge e is x[row 1] - x[row 0] + shift: row 0 is the receiver
    // The edge order (cell pairs by default, DSMD_EDGE_ORDER overrides) is set up by the wrapper around this backend
    // (racev2/EdgeOrderBackend.h, created in racev2/BackendHooks.cpp): compute() gets the edges already reordered.
    // Layer exchange: on when the export has the per-layer functions (race_v2.export.lammps --staged-buckets), unless
    // DSMD_PJRT_LAYER_EXCHANGE=0. The ghosts are then one cutoff deep and the node features h_i go through the MD's halo
    // exchange between the layers (forward), their cotangents back to the owners in the backward pass (reverse).
    bool exchanges_layers() const override { return layer_exchange_; }

private:
    double compute_staged(const MLIPInputs& in, size_t n, size_t n_owned, size_t n_edges);
    void halo(const MLIPInputs& in, std::vector<double>& h, int width, size_t n, size_t n_owned, bool reverse);
    void halo_device(const MLIPInputs& in, void* data, int width, int elem_bytes, size_t n, size_t n_owned, bool reverse);
    void compute_device(const MLIPInputs& in, MLIPOutputs& out, size_t n, size_t n_owned, size_t n_edges);
    void note_rows(int64_t rows, size_t n_edges);   // shared radial rows of one call (timing; first call printed)
    bool device_io_ = true;                   // DSMD_PJRT_DEVICE_IO
    PjrtEdgePairs* pairs_ = nullptr;          // device pairing of the edges (exports with shared radial rows), owned
    double t_pair_ = 0.0;                     // DSMD_PJRT_TIMING: pairing (device: up to the row count on the host)
    double rows_sum_ = 0.0, edges_sum_ = 0.0;
    bool rows_reported_ = false;
    int* d_type_to_species_ = nullptr;        // device tables of the device path
    double* d_e0_ = nullptr;
    double* d_virial_ = nullptr;
    bool halo_on_host_ = false;
    bool halo_ffi_ = false;                   // the export calls dsmd_halo_forward / reverse itself (PjrtHaloFfi.h)
    bool layer_exchange_ = false;
    double t_halo_ = 0.0;
    void* d_halo_ = nullptr;                  // device scratch of the halo exchange
    size_t d_halo_bytes_ = 0;
    std::vector<double> h_cur_, h_next_;
    std::unique_ptr<racev2::Model> model_;
    std::vector<int> type_to_species_;        // MD type id -> index in the model's element list
    std::vector<double> e0_md_;               // per species E0 in kcal/mol
    bool verbose_ = false;
    double t_in_ = 0.0, t_model_ = 0.0, t_out_ = 0.0;   // DSMD_PJRT_TIMING
    long n_calls_ = 0;
    // host staging
    std::vector<double> x_, y_, z_, shift_, rvec_, fx_, fy_, fz_, e_atom_, dEdr_;
    std::vector<int> type_, species_, receivers_, senders_;
    std::vector<int64_t> edge_index_;
};

#endif // MLIP_PJRT_BACKEND_H
