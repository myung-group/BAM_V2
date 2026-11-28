// RACEv2 C++ runtime: runs a model exported by bam_omat24/export_lammps.py (StableHLO, float64) on one GPU through
// the PJRT C API of the CUDA plugin that ships with jaxlib (jax_plugins/xla_cuda12/xla_cuda_plugin.so).
// No Python, no JAX at run time.  Step 2 of docs/RACEv2_lammps_export_plan_2026-11-06.md.
//
// Model function (per padded bucket n_pad atoms / e_pad edges):
//   (species[n_pad] i32, receivers[e_pad] i32, senders[e_pad] i32, rvec[e_pad*3] f64, n_real i32, e_real i32,
//    n_local i32) -> (e_local f64, e_atom[n_pad] f64, dE_local/drvec[e_pad*3] f64)
// e_local sums the atomic energies of nodes 0..n_local-1 (atoms owned by this MPI rank; ghosts follow).
// receivers = centre atom i, senders = neighbour j (owned index), rvec = x_j(image) - x_i.  Energies exclude the
// per-species E0 (see atom_energy0()).  Forces: F_i += g, F_j -= g; virial W = -sum r (x) g.
//
// Shared radial rows (bucket with u_pad > 0, export --buckets n_pad:e_pad:k_pad:u_pad): two more inputs after n_local,
//   uidx[e_pad] i32 = the row of every edge, urep[u_pad] i32 = the edge whose radial input every row takes.
// The edges i <- j and j <- i of ONE species have the same radial input and share a row (pair_edge_rows below); the bucket
// must fit the number of rows (u <= u_pad).  dE/drvec then assigns the radial part of a pair's gradient to the first edge of
// the pair: the atom forces and the virial are those of the unshared model.
#pragma once

#include <cstdint>
#include <utility>
#include <string>
#include <vector>

struct PJRT_Api;
struct PJRT_Client;
struct PJRT_Device;
struct PJRT_LoadedExecutable;
struct PJRT_Buffer;

namespace racev2 {

// Shared radial rows of e edges (receivers rc, senders sd, vectors rvec[3e], species of the n nodes): the partner of edge k is
// the edge with receiver sd[k], sender rc[k] and a vector within 1e-6 A of -rvec[k] (every component) when the two nodes have
// the same species (periodic images: the reverse of (i, j, S) is (j, i, -S); an atom's own images (i, i, S) / (i, i, -S) pair
// too); an edge without one keeps a row of its own. Rows in edge order, the first edge of a pair represents it. Fills
// uidx[e] (the row of every edge) and urep[u] (the representative of every row) and returns u. `pairing` false: u = e,
// uidx = urep = 0..e-1. The same rows as the device pairing of dsMD (PjrtDeviceIo.h PjrtEdgePairs).
int pair_edge_rows(int n, int e, const int* species, const int* rc, const int* sd, const double* rvec, bool pairing,
                   std::vector<int>& uidx, std::vector<int>& urep);
// Padded inputs of a bucket (e_pad >= e, u_pad >= u = urep.size()): padding edges spread over the padding rows (over all rows
// when there are none), padding rows take padding edges in turn as their radial input.
void pad_edge_rows(const std::vector<int>& uidx, const std::vector<int>& urep, int e, int e_pad, int u_pad, std::vector<int>& uidx_pad,
                   std::vector<int>& urep_pad);

struct Bucket {
  int n_pad = 0, e_pad = 0;
  int k_pad = 0;   // halo-exchange export: node-wise work on the first k_pad rows (needs n_local <= k_pad); 0 = all rows
  int u_pad = 0;   // shared radial rows: inputs uidx[e_pad], urep[u_pad] (needs rows <= u_pad); 0 = one row per edge, no inputs
  std::string file;
  PJRT_LoadedExecutable* exe = nullptr;  // compiled on first use
};

// Per-layer functions of one bucket for the halo-exchange mode (export_lammps.py --staged-buckets).
struct StagedBucket {
  int n_pad = 0, e_pad = 0, k_pad = 0;   // k_pad: owned-row bucket (node-wise work on k_pad rows), = n_pad if absent
  std::string stem;
  PJRT_LoadedExecutable *prelude = nullptr, *prelude_vjp = nullptr;
  std::vector<PJRT_LoadedExecutable*> layer, layer_vjp;   // compiled on first use
  std::vector<PJRT_LoadedExecutable*> layer_fwdres, layer_bwdres;   // saved-residual variant
};

class Model {
 public:
  // plugin_so: path of xla_cuda_plugin.so; export_dir: directory with racev2_lammps_meta.txt, compile_options.pb
  // and the .mlirbc files; device: index among the addressable GPUs.
  Model(const std::string& plugin_so, const std::string& export_dir, int device = 0, bool verbose = true);
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  // Species are indices into atomic_numbers() (sorted Z).  Returns e_local (without E0) of nodes < n_local;
  // e_atom has n entries, dEdr has 3*e entries.  Picks the smallest bucket with n < n_pad, e <= e_pad and pads.
  // An export with shared radial rows: the edges are paired first (pair_edge_rows; the bucket must fit the rows too).
  double compute(int n, int e, int n_local, const int* species, const int* receivers, const int* senders,
                 const double* rvec, std::vector<double>& e_atom, std::vector<double>& dEdr);

  // Same, with caller-supplied padded arrays of exactly one bucket size (used by the tests); a bucket with shared radial
  // rows (u_pad > 0) also takes uidx[e_pad], urep[u_pad].
  double compute_padded(int n_pad, int e_pad, int n, int e, int n_local, const int* species, const int* receivers,
                        const int* senders, const double* rvec, std::vector<double>& e_atom_pad,
                        std::vector<double>& dEdr_pad, int u_pad = 0, const int* uidx = nullptr, const int* urep = nullptr);

  // True when some bucket takes shared radial rows (u_pad > 0): the caller pairs the edges (rows u) before device_inputs.
  bool has_shared_rows() const { return shared_rows_; }
  // RACEV2_PAIR_EDGES=0: no pairing, every edge a row of its own (a test switch; the bucket needs u_pad >= e)
  bool pair_edges() const { return pair_edges_; }
  int last_rows() const { return last_rows_; }   // rows of the last compute() (shared radial rows), 0 without

  // ---- device-resident inputs and outputs (no host staging): device_inputs() gives the device pointers of the padded input
  // arrays of the bucket that fits (species[n_pad] i32, receivers[e_pad] i32, senders[e_pad] i32, rvec[e_pad*3] of
  // staged_elem_bytes() bytes); the caller fills ALL n_pad / e_pad entries (padding rows: the species of atom 0; padding
  // edges: rvec 0, receivers = senders = a padding row, spread over n..n_pad-1) with its own kernels, then device_execute()
  // runs the model and gives the device pointers of e_atom[n_pad] and dE/drvec[e_pad*3] (same element type), valid until the
  // next device_execute().  Returns e_local.
  // u: the rows of the shared radial weights (has_shared_rows()); a bucket with u_pad > 0 also has uidx[e_pad] and
  // urep[u_pad] (i32), which the caller fills as well (PjrtEdgePairs::fill in dsMD).
  struct DeviceArrays {
    int n_pad = 0, e_pad = 0, u_pad = 0;
    void *species = nullptr, *receivers = nullptr, *senders = nullptr, *rvec = nullptr;
    void *uidx = nullptr, *urep = nullptr;
  };
  DeviceArrays device_inputs(int n, int e, int n_local, int u = 0);
  double device_execute(int n, int e, int n_local, void** e_atom, void** dEdr, int u = 0);

  // ---- staged (per-layer halo exchange) evaluation, one call sequence per force evaluation:
  //   staged_begin -> staged_prelude -> [forward comm h_0] -> for i: staged_layer(i) -> [forward comm h_{i+1}]
  //   -> for i = L-1..0: staged_layer_vjp(i) -> [reverse comm of ct_h_i, ghost rows zeroed] -> staged_finish
  // Node rows: 0..n_local-1 owned, n_local..n-1 ghosts (copies of atoms owned elsewhere or periodic images),
  // edges only for owned receivers.  Host feature arrays have staged_n_pad() rows of staged_dims()[i] values.
  // The export has the halo exchange inside the program (BAM_HALO_FFI=1: custom calls dsmd_halo_forward / dsmd_halo_reverse):
  // the caller registers the two handlers with register_ffi() before the first compute().
  // 0, or the largest number of different species one call may contain (export with BAM_INDEXED_LINEAR=present: the
  // species-indexed linears use the weights of the species present only and are WRONG with more)
  int max_species() const { return max_species_; }
  bool has_halo_ffi() const { return halo_ffi_; }
  void register_ffi(const char* target, void* xla_ffi_handler);
  // Custom edge tensor-product kernels (BAM_V2 race_v2.kernels.edge_tp; export with BAM_EDGE_TP=csr): the metadata names the
  // kernel libraries the export copied next to the .mlirbc files ("edge_tp csr", one "edge_tp_lib <file> <target>..." line per
  // library). The constructor dlopens them from the export directory (RTLD_LOCAL) and registers every target as an XLA FFI
  // handler for CUDA, before anything is compiled; a missing library or target is an error. Exports without these lines: off.
  // Staged (signature 3) csr exports are refused for now (only the plain bucket functions are wired).
  bool edge_tp_csr() const { return edge_tp_csr_; }
  int edge_tp_targets() const { return edge_tp_n_targets_; }
  bool has_staged() const { return !staged_.empty(); }
  const std::vector<int>& staged_dims() const { return st_dims_; }
  int staged_dim_a() const { return st_dim_a_; }
  bool staged_chebyshev() const { return st_cheb_; }
  // saved-residual mode: the forward keeps the VJP residuals of every layer on the device and the backward uses them
  // (no recomputation; more memory).  On when the export has them (--staged-residuals) unless
  // RACEV2_STAGED_RESIDUALS=0.
  bool staged_residuals() const { return st_res_; }
  void staged_begin(int n, int e, int n_local, const int* species, const int* receivers, const int* senders,
                    const double* rvec);
  int staged_n_pad() const;
  double staged_prelude(std::vector<double>& h0);
  // h_prev: the layer input after forward communication (kept on the device for the backward pass)
  double staged_layer(int i, const double* h_prev, std::vector<double>& h_new);
  // ct_h_new: cotangent of the layer output (after reverse communication); returns the cotangent of the layer
  // input (including the Chebyshev contribution of layer i+1, accumulated on the device), to be reverse
  // communicated.  The cotangents of the atomic basis and of rvec are accumulated on the device.
  void staged_layer_vjp(int i, const double* ct_h_new, std::vector<double>& ct_h_prev);
  // seconds spent in executions, uploads and downloads since construction (RACEV2_TIMING=1 prints them at exit)
  double t_exec = 0.0, t_up = 0.0, t_down = 0.0;
  long n_exec = 0;
  // dE_local/drvec of the e real edges (3*e values); releases the device buffers of this evaluation
  void staged_finish(std::vector<double>& dEdr);

  // ---- staged, device-resident variant (dsMD halo exchange on device memory): the feature arrays never leave the
  // device.  Same call sequence with the *_dev functions; between the calls the caller exchanges the rows IN PLACE
  // through the device pointers: staged_n_pad() rows of staged_dims()[i] values of staged_elem_bytes() bytes each
  // (float for a float32 export).  Forward: ghost rows of h_i := owners' rows.  Backward: ghost rows of the
  // cotangent added to the owners' rows, then zeroed.  staged_finish() ends the evaluation as before.
  int staged_elem_bytes() const { return f32_ ? 4 : 8; }
  double staged_prelude_dev();          // -> h_0 at staged_h_ptr(0)
  double staged_layer_dev(int i);       // h_i (exchanged) -> h_{i+1} at staged_h_ptr(i + 1)
  void* staged_h_ptr(int i);
  void staged_layer_vjp_dev(int i);     // cotangent of h_{i+1} (zero for the last layer) -> that of h_i at staged_ct_ptr()
  void* staged_ct_ptr();

  double cutoff() const { return cutoff_; }
  int n_layers() const { return n_layers_; }
  const std::vector<int>& atomic_numbers() const { return z_; }
  const std::vector<double>& atom_energy0() const { return e0_; }
  bool float32() const { return f32_; }
  int api_major() const { return api_major_; }
  int api_minor() const { return api_minor_; }

 private:
  Bucket& bucket_for(int n, int e, int n_local, int u);
  void compile(Bucket& b);
  void setup_cue(const std::string& kernels, const std::string& lib, const std::string& dep);
  struct EdgeTpLib {               // metadata line "edge_tp_lib <file> <target>..."
    std::string file;
    std::vector<std::string> targets;
  };
  void setup_edge_tp(const std::string& method, const std::vector<EdgeTpLib>& libs);
  void register_ffi_quiet(const char* target, void* xla_ffi_handler);   // register_ffi without the verbose line
  PJRT_LoadedExecutable* compile_file(const std::string& file);
  PJRT_Buffer* upload(const void* data, int type, const std::vector<int64_t>& dims);
  PJRT_Buffer* upload_f(const double* data, const std::vector<int64_t>& dims);   // f64 or converted to f32
  void download_f(PJRT_Buffer* b, double* dst, size_t count);
  std::vector<PJRT_Buffer*> run(PJRT_LoadedExecutable* exe, const std::vector<PJRT_Buffer*>& args, int n_out);
  void staged_release();

  const PJRT_Api* api_ = nullptr;
  void* dl_ = nullptr;
  PJRT_Client* client_ = nullptr;
  PJRT_Device* device_ = nullptr;
  std::string dir_, compile_options_;
  std::vector<Bucket> buckets_;
  std::vector<int> z_;
  std::vector<double> e0_;
  double cutoff_ = 0.0;
  int n_layers_ = 0, api_major_ = -1, api_minor_ = -1;
  bool verbose_ = true;
  bool halo_ffi_ = false;
  bool edge_tp_csr_ = false;   // edge_tp kernel libraries loaded and their FFI targets registered
  int edge_tp_n_targets_ = 0;
  bool shared_rows_ = false, pair_edges_ = true;
  int last_rows_ = 0;
  int max_species_ = 0;
  bool f32_ = false;   // model exported in float32: rvec converted on input, outputs converted to double
  // staged
  std::vector<StagedBucket> staged_;
  std::vector<int> st_dims_;
  int st_dim_a_ = 1;
  bool st_cheb_ = false;
  StagedBucket* sb_ = nullptr;
  int st_e_ = 0;
  std::vector<PJRT_Buffer*> st_graph_, st_hs_;
  PJRT_Buffer *st_a_ = nullptr, *st_dummy_ = nullptr;
  PJRT_Buffer *st_cta_ = nullptr, *st_ctrv_ = nullptr, *st_ctadd_ = nullptr;   // device accumulators
  PJRT_Buffer* st_ct_ = nullptr;        // device-resident cotangent of the current layer input (staged *_dev)
  void* device_ptr(PJRT_Buffer* b);
  std::vector<std::pair<std::pair<int64_t, int64_t>, PJRT_Buffer*>> zeros_;   // cached zero arrays (immutable)
  bool st_res_ = false;
  std::vector<int> st_res_counts_;
  std::vector<std::vector<PJRT_Buffer*>> st_resbuf_;
  PJRT_Buffer* zeros(int64_t rows, int64_t cols);
  bool timing_ = false;
  // device-resident I/O
  Bucket* dio_bucket_ = nullptr;
  PJRT_Buffer* dio_in_[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};   // species receivers senders rvec [uidx urep]
  PJRT_Buffer* dio_out_[2] = {nullptr, nullptr};
};

}  // namespace racev2
