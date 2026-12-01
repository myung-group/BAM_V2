/* -*- c++ -*- ----------------------------------------------------------
   pair_style racev2/torch: RACE v2 (race_v2_torch, torch.compile + custom CUDA ops) through embedded Python.
   Calls the same entry point dsMD's embedded Python uses (mlip_convert.pytorch_runner: load(folder, device) -> run(...)),
   via the helper module lmp_racev2 (PYTHONPATH). Added file only; needs PKG_PYTHON (Python::Python link + headers).
------------------------------------------------------------------------- */
#ifdef PAIR_CLASS
// clang-format off
PairStyle(racev2/torch,PairRACEv2Torch);
// clang-format on
#else

#ifndef LMP_PAIR_RACEV2_TORCH_H
#define LMP_PAIR_RACEV2_TORCH_H

#include "pair.h"
#include "race_async.h"
#include <memory>
namespace racev2_lmp {
class DeviceGraph;
}
#include <string>
#include <vector>
#include <cstdint>

namespace LAMMPS_NS {

class PairRACEv2Torch : public Pair, public RaceAsync {
 public:
  PairRACEv2Torch(class LAMMPS *);
  ~PairRACEv2Torch() override;
  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;
  void race_finish() override;

 protected:
  void allocate();
  void start_model();
  void send_graph();
  void send_atoms();      // GPU neighbor search (LMP_RACEV2_GPU_NEIGH=1, default): atoms only, no LAMMPS list

  std::string model_folder, edge_order, extra;
  double cutoff, energy_unit;    // energy_unit: eV -> LAMMPS energy unit
  int device_index;
  std::vector<int> type2z;
  void *runner;            // PyObject* of lmp_racev2.Runner
  bool started, need_graph, gpu_neigh;
  bool async_env = true, pending = false;
  bool direct = true;          // LMP_RACEV2_DIRECT (default 1): PyTorchModel.run called from C++ (as dsMD), not from the helper
  void *run_method = nullptr;  // PyObject* bound method PyTorchModel.run   // fix race/sync; LMP_RACEV2_ASYNC=0 switches it off
  long n_async = 0;
  std::vector<int32_t> owner;
  bool cuda_neigh = true;   // LMP_RACEV2_GPU_NEIGH=1: CUDA cell list of librv2lmpdev (as pair race); =py: torch-op cell list
  std::unique_ptr<racev2_lmp::DeviceGraph> dev;
  std::vector<int8_t> img;
  std::vector<int32_t> pi, pj, zloc;
  std::vector<int8_t> us;
  double t_graph;          // host time spent building the pair arrays (s)
  long n_graph;
};

}    // namespace LAMMPS_NS

#endif
#endif
