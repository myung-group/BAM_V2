/* -*- c++ -*- ----------------------------------------------------------
   pair_style race: RACEv2 machine-learning potential (JAX-trained, exported to StableHLO by
   python -m race_v2.export.lammps of BAM_V2) evaluated on GPUs through the PJRT C API (racev2_pjrt.h).

     pair_style race <xla_cuda_plugin.so> <export_dir> [gpu auto|<index>] [mode auto|owner|ghost]
     pair_coeff * * <element of type 1> <element of type 2> ...

   modes
     owner : one MPI rank; the graph has the owned atoms only, every ghost neighbour is mapped to its owned image
             (periodic graph as in training).  Fastest.
     ghost : any number of ranks / GPUs / nodes; the graph has owned + ghost atoms, the ghost cutoff is raised to
             n_layers * cutoff + skin so the owned atoms see their full receptive field; the energy is the sum over
             the owned atoms, forces on ghosts are sent back to their owners by LAMMPS (newton pair on).
     halo  : any number of ranks; per-layer halo exchange (needs an export with --staged-buckets).  The graph has
             owned + ghost atoms with the normal ghost cutoff (cutoff + skin) and edges for owned centres only; the
             node features are exchanged with forward communication after every layer and their cotangents with
             reverse communication in the backward pass.  Memory and work per rank scale with the owned atoms
             instead of the (n_layers x cutoff) ghost shell of mode ghost.
     auto  : owner for one rank; halo for several ranks when the export has staged functions, ghost otherwise.
   gpu auto: device = node-local rank (SLURM_LOCALID / OMPI_COMM_WORLD_LOCAL_RANK / MPI_LOCALRANKID / PMI_LOCAL_RANK)
             modulo the visible GPUs; with one visible GPU per rank (recommended) it is 0.
   device  : RACEV2_LMP_DEVICE=0 switches the owner / ghost modes back to host-side graph arrays (compute() of the
             runtime); default: edges selected, paired (shared radial rows) and written into the model arrays on the GPU,
             forces scattered on the GPU (racev2_lmp_dev.cu).  RACEV2_LMP_EDGE_ORDER=center|cellpair.
   neighbours: RACEV2_LMP_GPU_NEIGH=1 (default; owner mode with device I/O): at every reneighbouring the candidate pairs
             (cutoff + skin) are found on the GPU from a cell list over the local + ghost atoms, and the pair style requests no
             LAMMPS neighbour list.  RACEV2_LMP_GPU_NEIGH=0: the LAMMPS full list (CPU) as before.
   units   : metal (eV, A) or real (kcal/mol, A; energies, forces and virial scaled by 1 eV = 23.060547830619 kcal/mol,
             CODATA 2018; RACEV2_EV_TO_KCAL=<value> or -DRACEV2_EV_TO_KCAL_DEFAULT=<value> choose another constant, e.g.
             23.0605 as dsMD and pair_style racev2/torch).
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(race,PairRACE);
// clang-format on
#else

#ifndef LMP_PAIR_RACE_H
#define LMP_PAIR_RACE_H

#include "pair.h"
#include "race_async.h"

#include <chrono>
#include <exception>
#include <thread>

#include <memory>
#include <string>
#include <vector>

namespace racev2 {
class Model;
}
namespace racev2_lmp {
class DeviceGraph;
}

namespace LAMMPS_NS {

class PairRACE : public Pair, public RaceAsync {
 public:
  PairRACE(class LAMMPS *);
  ~PairRACE() override;
  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;
  void race_finish() override;
  int pack_forward_comm(int, int *, double *, int, int *) override;
  void unpack_forward_comm(int, int, double *) override;
  int pack_reverse_comm(int, int, double *) override;
  void unpack_reverse_comm(int, int *, double *) override;

 protected:
  void allocate();
  int local_rank() const;
  void compute_halo(int eflag, int vflag);
  void compute_device(int eflag, int vflag);   // owner / ghost mode with device-side graph I/O (racev2_lmp_dev.h)
  void comm_rows(std::vector<double> &a, int dim, bool forward);

  std::unique_ptr<racev2::Model> model;
  std::string plugin_so, export_dir;
  int gpu_index;              // -1 = auto
  int mode;                   // 0 auto, 1 owner, 2 ghost, 3 halo
  bool ghost_mode;            // resolved in init_style
  bool halo_mode;             // resolved in init_style
  double cutoff, cutoffsq, energy_unit;
  std::vector<int> type2species;    // LAMMPS type (1-based) -> model species index, -1 = unmapped
  std::vector<double> species_e0;   // per-species reference energy added to the model energy (eV)
  // work arrays
  std::vector<int> species, receivers, senders;
  std::vector<double> rvec, e_atom, dEdr;
  // halo mode: node features h_0..h_L and their cotangents (rows = LAMMPS atom index), comm target
  std::vector<std::vector<double>> hs, cts;
  double t_comm = 0.0;
  // device-side graph I/O (RACEV2_LMP_DEVICE, default 1): candidates uploaded per neighbour-list build, x per step
  bool dev_io = true;
  int edge_order = 0;                // RACEV2_LMP_EDGE_ORDER: 0 center (LAMMPS list order), 1 cellpair
  bool gpu_neigh = false;            // RACEV2_LMP_GPU_NEIGH (default 1, owner mode + device I/O): candidates from a GPU cell list,
                                     // no LAMMPS neighbour list requested (LAMMPS still rebuilds ghosts every reneighbouring)
  std::unique_ptr<racev2_lmp::DeviceGraph> dev;
  bigint dev_built_step = -1;
  std::vector<int> cand_i, cand_j, node_of;
  std::vector<double> fbuf;
  bool timing = false;
  long n_calls = 0, n_builds = 0;
  double t_build = 0, t_select = 0, t_pair = 0, t_fill = 0, t_model = 0, t_force = 0, t_total = 0;
  // asynchronous evaluation (fix race/sync; RACEV2_LMP_ASYNC=0 switches it off)
  bool async_env = true, pending = false;
  std::thread worker;
  std::exception_ptr async_err;
  int async_nnodes = 0;
  long n_async = 0;
  std::chrono::steady_clock::time_point async_t0, async_t5;
  double async_t14[4] = {0, 0, 0, 0};
  double *comm_ptr = nullptr;
  int comm_dim = 0;
};

}    // namespace LAMMPS_NS

#endif
#endif
