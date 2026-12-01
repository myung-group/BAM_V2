/* ----------------------------------------------------------------------
   pair_style racev2/torch <model_folder> [order il128|center] [device N]
   pair_coeff * * <Z of type 1> <Z of type 2> ...

   1 MPI rank (periodic images as edge shifts, as dsMD's 1-rank path). Each neighbor rebuild: the full neighbor list
   (cutoff + skin, ghosts mapped to their owner atom with an integer image shift) and the atomic numbers go to the GPU once.
   Each step: the local positions go to the GPU, lmp_racev2 selects the edges within the model cutoff, orders them (il128 as
   DSMD_EDGE_ORDER=il128) and calls mlip_convert.pytorch_runner.PyTorchModel.run -- the same call dsMD makes -- and the forces
   come back to the host. Units real (kcal/mol, 1 eV = 23.0605 kcal/mol as dsMD; RACEV2_EV_TO_KCAL=<value> or
   -DRACEV2_EV_TO_KCAL_DEFAULT=<value> choose another constant, e.g. CODATA 23.060547830619 as pair_style race) or metal (eV).
   The helper module lmp_racev2 (python/ of the BAM_V2 kit) and the dsMD converter mlip_convert (MLIP_tools of a dsMD tree with the
   RACE v2 kit installed) and race_v2_torch must be on PYTHONPATH.
   LMP_RACEV2_GPU_NEIGH=1 (default): no LAMMPS neighbor list is requested; at each reneighboring the local + ghost positions, the
   owner of each atom and its integer image go to the GPU (O(atoms), not O(pairs)) and lmp_racev2 finds the candidate pairs
   (cutoff + skin) with the CUDA cell list of librv2lmpdev (pair race's), =py: torch-op cell list; 0: the LAMMPS full list.
   LMP_RACEV2_DIRECT=1 (default): lmp_racev2.prepare() builds the inputs, PyTorchModel.run is called from here (C++), as dsMD's
   PyTorchModelRunner.cpp does, and lmp_racev2.after() takes the outputs. With a Python helper frame below run() (=0, the first
   version) the same call took 7-10 ms longer at LPSC 3,328 (cause not identified).
   fix race/sync (optional): asynchronous force download on steps without energy / virial (fix_race_sync.h).
------------------------------------------------------------------------- */
#include <Python.h>

#include "pair_racev2_torch.h"
#include "racev2_lmp_dev.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "update.h"
#include "utils.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>

using namespace LAMMPS_NS;

namespace {
struct Gil {
  PyGILState_STATE s;
  Gil() : s(PyGILState_Ensure()) {}
  ~Gil() { PyGILState_Release(s); }
};
std::string py_error()
{
  if (!PyErr_Occurred()) return "unknown Python error";
  PyErr_Print();
  return "Python error (traceback above)";
}
#ifndef RACEV2_EV_TO_KCAL_DEFAULT
#define RACEV2_EV_TO_KCAL_DEFAULT 23.0605    // dsMD LibTorchBackend / PjrtBackend
#endif
double ev_to_kcal_mol()
{
  const char *s = std::getenv("RACEV2_EV_TO_KCAL");
  if (s && *s) {
    char *end = nullptr;
    const double v = std::strtod(s, &end);
    if (end != s && v > 0.0) return v;
  }
  return RACEV2_EV_TO_KCAL_DEFAULT;
}
PyThreadState *saved_main = nullptr;    // main thread state given up after Py_InitializeEx (restored in ~Pair)
PyObject *mv(void *p, Py_ssize_t bytes, bool write)
{
  static char dummy[8];
  return PyMemoryView_FromMemory(bytes ? (char *) p : dummy, bytes, write ? PyBUF_WRITE : PyBUF_READ);
}
}    // namespace

PairRACEv2Torch::PairRACEv2Torch(LAMMPS *lmp) : Pair(lmp)
{
  single_enable = 0;
  restartinfo = 0;
  one_coeff = 1;
  manybody_flag = 1;
  no_virial_fdotr_compute = 1;
  cutoff = 0.0;
  energy_unit = RACEV2_EV_TO_KCAL_DEFAULT;
  device_index = 0;
  edge_order = "il128";
  runner = nullptr;
  started = false;
  need_graph = true;
  const char *gn = std::getenv("LMP_RACEV2_GPU_NEIGH");
  gpu_neigh = !(gn && gn[0] == '0');
  cuda_neigh = gpu_neigh && !(gn && strcmp(gn, "py") == 0);
  const char *dr = std::getenv("LMP_RACEV2_DIRECT");
  direct = !(dr && dr[0] == '0');
  const char *as = std::getenv("LMP_RACEV2_ASYNC");
  async_env = !(as && as[0] == '0');
  t_graph = 0.0;
  n_graph = 0;
  if (!Py_IsInitialized()) {
    Py_InitializeEx(0);
    saved_main = PyEval_SaveThread();    // as dsMD: the GIL is taken per call
  }
}

PairRACEv2Torch::~PairRACEv2Torch()
{
  if (comm->me == 0 && n_graph)
    utils::logmesg(lmp, "racev2/torch: {} neighbor-list -> pair-array builds, {:.3f} s host time, {} asynchronous steps\n",
                   n_graph, t_graph, n_async);
  // the runner is not released: freeing CUDA tensors / inductor workers during process exit crashed (exit 139);
  // it only prints its counters here
  if (runner && Py_IsInitialized()) {
    Gil g;
    PyObject *r = PyObject_CallMethod((PyObject *) runner, "report", nullptr);
    if (r) Py_DECREF(r); else PyErr_Clear();
  }
  // give the GIL back to the main thread: LAMMPS main() (PKG_PYTHON) calls Py_FinalizeEx, which needs it (exit 139 otherwise)
  if (saved_main) {
    PyEval_RestoreThread(saved_main);
    saved_main = nullptr;
  }
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
  }
}

void PairRACEv2Torch::allocate()
{
  allocated = 1;
  int n = atom->ntypes + 1;
  memory->create(setflag, n, n, "pair:setflag");
  memory->create(cutsq, n, n, "pair:cutsq");
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) setflag[i][j] = 0;
}

void PairRACEv2Torch::settings(int narg, char **arg)
{
  if (narg < 1) error->all(FLERR, "pair_style racev2/torch <model_folder> [order il128|center] [device N]");
  model_folder = arg[0];
  for (int i = 1; i + 1 < narg; i += 2) {
    if (strcmp(arg[i], "order") == 0) edge_order = arg[i + 1];
    else if (strcmp(arg[i], "device") == 0) device_index = utils::inumeric(FLERR, arg[i + 1], false, lmp);
    else error->all(FLERR, "pair_style racev2/torch: unknown keyword {}", arg[i]);
  }
}

void PairRACEv2Torch::coeff(int narg, char **arg)
{
  if (!allocated) allocate();
  int ntypes = atom->ntypes;
  if (narg != 2 + ntypes) error->all(FLERR, "pair_coeff * * <Z per type> ({} types)", ntypes);
  if (strcmp(arg[0], "*") != 0 || strcmp(arg[1], "*") != 0) error->all(FLERR, "pair_coeff must be * *");
  type2z.assign(ntypes + 1, 0);
  for (int t = 1; t <= ntypes; t++) type2z[t] = utils::inumeric(FLERR, arg[1 + t], false, lmp);
  for (int i = 1; i <= ntypes; i++)
    for (int j = i; j <= ntypes; j++) setflag[i][j] = 1;
  if (strcmp(update->unit_style, "metal") == 0) energy_unit = 1.0;
  else if (strcmp(update->unit_style, "real") == 0) energy_unit = ev_to_kcal_mol();
  else error->all(FLERR, "pair racev2/torch supports units real and metal");
  start_model();
}

void PairRACEv2Torch::start_model()
{
  if (started) return;
  Gil g;
  PyObject *mod = PyImport_ImportModule("lmp_racev2");
  if (!mod)
    error->one(FLERR, "racev2/torch: cannot import lmp_racev2 (PYTHONPATH needs <kit>/python, <dsMD>/MLIP_tools and "
                      "<BAM_V2>/race_v2_torch): {}", py_error());
  PyObject *cls = PyObject_GetAttrString(mod, "Runner");
  Py_DECREF(mod);
  if (!cls) error->one(FLERR, "racev2/torch: lmp_racev2.Runner missing: {}", py_error());
  PyObject *r = PyObject_CallFunction(cls, "sisd", model_folder.c_str(), device_index, edge_order.c_str(), energy_unit);
  Py_DECREF(cls);
  if (!r) error->one(FLERR, "racev2/torch: building the model failed: {}", py_error());
  PyObject *c = PyObject_GetAttrString(r, "cutoff");
  cutoff = PyFloat_AsDouble(c);
  Py_XDECREF(c);
  runner = r;
  started = true;
  if (direct) {
    PyObject *m = PyObject_CallMethod(r, "model_run", nullptr);
    if (!m) error->one(FLERR, "racev2/torch: model_run failed: {}", py_error());
    run_method = m;
  }
  if (comm->me == 0)
    utils::logmesg(lmp, "racev2/torch: model {} cutoff {} A, edge order {}, device {}, units {} (1 eV = {:.12g})\n", model_folder,
                   cutoff, edge_order, device_index, update->unit_style, energy_unit);
}

void PairRACEv2Torch::init_style()
{
  if (comm->nprocs != 1) error->all(FLERR, "pair racev2/torch: 1 MPI rank only (edge shifts, no layer exchange)");
  if (atom->map_style == Atom::MAP_NONE) error->all(FLERR, "pair racev2/torch needs atom_modify map array");
  if (force->newton_pair == 0) error->all(FLERR, "pair racev2/torch needs newton pair on");
  race_sync_fix = false;   // set again by fix race/sync::init (Modify is initialised after Force)
  // GPU neighbors: no list; LAMMPS still reneighbors (exchange, borders, sort) and keeps ghosts out to cutoff + skin
  if (!gpu_neigh) neighbor->add_request(this, NeighConst::REQ_FULL);
  if (comm->me == 0)
    utils::logmesg(lmp, "racev2/torch: neighbors {}\n", !gpu_neigh ? "LAMMPS full list" : cuda_neigh ? "GPU cell list, CUDA (no LAMMPS list)"
                                                                         : "GPU cell list, torch ops (no LAMMPS list)");
}

double PairRACEv2Torch::init_one(int, int)
{
  return cutoff;
}

// full neighbor list (cutoff + skin) -> owner-mapped pairs + integer image shifts + atomic numbers, sent to the GPU
void PairRACEv2Torch::send_graph()
{
  auto t0 = std::chrono::steady_clock::now();
  double **x = atom->x;
  tagint *tag = atom->tag;
  int *type = atom->type;
  int nlocal = atom->nlocal;
  int inum = list->inum;
  int *ilist = list->ilist, *numneigh = list->numneigh, **firstneigh = list->firstneigh;
  if (inum != nlocal) error->one(FLERR, "racev2/torch: neighbor list has {} centers, {} local atoms", inum, nlocal);
  const double *hi = domain->h_inv;
  long np = 0;
  for (int ii = 0; ii < inum; ii++) np += numneigh[ilist[ii]];
  pi.resize(np);
  pj.resize(np);
  us.resize(3 * np);
  zloc.resize(nlocal);
  for (int i = 0; i < nlocal; i++) zloc[i] = type2z[type[i]];
  long k = 0;
  // centers in local-index order (LAMMPS sorts atoms spatially: like dsMD's cell order of centers)
  for (int i = 0; i < nlocal; i++) {
    int *jl = firstneigh[i];
    int jn = numneigh[i];
    for (int jj = 0; jj < jn; jj++) {
      int j = jl[jj] & NEIGHMASK;
      int o = j < nlocal ? j : atom->map(tag[j]);
      if (o < 0 || o >= nlocal) error->one(FLERR, "racev2/torch: ghost {} has no local owner", j);
      double dx = x[j][0] - x[o][0], dy = x[j][1] - x[o][1], dz = x[j][2] - x[o][2];
      pi[k] = i;
      pj[k] = o;
      us[3 * k + 0] = (int8_t) std::lround(hi[0] * dx + hi[5] * dy + hi[4] * dz);
      us[3 * k + 1] = (int8_t) std::lround(hi[1] * dy + hi[3] * dz);
      us[3 * k + 2] = (int8_t) std::lround(hi[2] * dz);
      k++;
    }
  }
  const double *h = domain->h;
  Gil g;
  PyObject *a1 = mv(pi.data(), np * 4, false), *a2 = mv(pj.data(), np * 4, false), *a3 = mv(us.data(), np * 3, false),
           *a4 = mv(zloc.data(), (Py_ssize_t) nlocal * 4, false);
  PyObject *r = PyObject_CallMethod((PyObject *) runner, "set_graph", "OOOOli(dddddd)", a1, a2, a3, a4, np, nlocal, h[0], h[1],
                                    h[2], h[3], h[4], h[5]);
  Py_DECREF(a1);
  Py_DECREF(a2);
  Py_DECREF(a3);
  Py_DECREF(a4);
  if (!r) error->one(FLERR, "racev2/torch: set_graph failed: {}", py_error());
  Py_DECREF(r);
  t_graph += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  n_graph++;
}

// local + ghost atoms -> owner index + integer image (one per atom) + atomic numbers; the GPU builds the candidate pairs
void PairRACEv2Torch::send_atoms()
{
  auto t0 = std::chrono::steady_clock::now();
  double **x = atom->x;
  tagint *tag = atom->tag;
  int *type = atom->type;
  const int nlocal = atom->nlocal, nall = nlocal + atom->nghost;
  const double *hi = domain->h_inv;
  owner.resize(nall);
  img.assign(3 * (size_t) nall, 0);
  zloc.resize(nlocal);
  for (int i = 0; i < nlocal; i++) {
    zloc[i] = type2z[type[i]];
    owner[i] = i;
  }
  for (int j = nlocal; j < nall; j++) {
    const int o = atom->map(tag[j]);
    if (o < 0 || o >= nlocal) error->one(FLERR, "racev2/torch: ghost {} has no local owner", j);
    owner[j] = o;
    const double dx = x[j][0] - x[o][0], dy = x[j][1] - x[o][1], dz = x[j][2] - x[o][2];
    img[3 * (size_t) j + 0] = (int8_t) std::lround(hi[0] * dx + hi[5] * dy + hi[4] * dz);
    img[3 * (size_t) j + 1] = (int8_t) std::lround(hi[1] * dy + hi[3] * dz);
    img[3 * (size_t) j + 2] = (int8_t) std::lround(hi[2] * dz);
  }
  const double *h = domain->h;
  const double cutn = cutoff + neighbor->skin;
  // candidate pairs with the CUDA cell list of pair race (same order rule as the torch-op version in lmp_racev2.set_atoms)
  unsigned long long pci = 0, pcj = 0, ncand = 0;
  if (cuda_neigh) {
    try {
      if (!dev) dev = std::make_unique<racev2_lmp::DeviceGraph>();
      ncand = dev->build_candidates(&x[0][0], nall, nlocal, cutn, owner.data(), zloc.data(), nlocal);
    } catch (std::exception &ex) {
      error->one(FLERR, "racev2/torch: {}", ex.what());
    }
    pci = (unsigned long long) dev->candidates_i();
    pcj = (unsigned long long) dev->candidates_j();
  }
  Gil g;
  PyObject *a1 = mv(x[0], (Py_ssize_t) nall * 3 * sizeof(double), false), *a2 = mv(owner.data(), (Py_ssize_t) nall * 4, false),
           *a3 = mv(img.data(), (Py_ssize_t) nall * 3, false), *a4 = mv(zloc.data(), (Py_ssize_t) nlocal * 4, false);
  PyObject *r = PyObject_CallMethod((PyObject *) runner, "set_atoms", "OOOOii(dddddd)d(iKKK)", a1, a2, a3, a4, nall, nlocal, h[0],
                                    h[1], h[2], h[3], h[4], h[5], cutn, cuda_neigh ? 1 : 0, pci, pcj, ncand);
  Py_DECREF(a1);
  Py_DECREF(a2);
  Py_DECREF(a3);
  Py_DECREF(a4);
  if (!r) error->one(FLERR, "racev2/torch: set_atoms failed: {}", py_error());
  Py_DECREF(r);
  t_graph += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  n_graph++;
}

void PairRACEv2Torch::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag);
  if (eflag_atom || vflag_atom) error->all(FLERR, "pair racev2/torch: no per-atom energy / virial");
  if (neighbor->ago == 0 || need_graph) {
    if (gpu_neigh) send_atoms();
    else send_graph();
    need_graph = false;
  }
  race_finish();
  int nlocal = atom->nlocal;
  Gil g;
  const bool async = async_env && race_sync_fix && !eflag_global && !vflag_global && !update->setupflag && update->whichflag == 1;
  if (direct) {
    // helper prepares the inputs (capsules); the model is called here, from C++, with no helper frame on the Python stack
    const int need_d = (eflag_global || vflag_global) ? 1 : 0;
    PyObject *xa = mv(atom->x[0], (Py_ssize_t) nlocal * 3 * sizeof(double), false);
    PyObject *caps = PyObject_CallMethod((PyObject *) runner, "prepare", "Oi", xa, nlocal);
    Py_DECREF(xa);
    if (!caps || !PyTuple_Check(caps)) error->one(FLERR, "racev2/torch: prepare failed: {}", py_error());
    const Py_ssize_t nc = PyTuple_GET_SIZE(caps);
    PyObject *args = PyTuple_New(nc + 1);
    for (Py_ssize_t k = 0; k < nc; ++k) {
      PyObject *it = PyTuple_GET_ITEM(caps, k);
      Py_INCREF(it);
      PyTuple_SET_ITEM(args, k, it);
    }
    PyTuple_SET_ITEM(args, nc, PyLong_FromLong(nlocal));
    Py_DECREF(caps);
    PyObject *out = PyObject_CallObject((PyObject *) run_method, args);
    Py_DECREF(args);
    if (!out) error->one(FLERR, "racev2/torch: PyTorchModel.run failed: {}", py_error());
    PyObject *fa = mv(atom->f[0], (Py_ssize_t) nlocal * 3 * sizeof(double), true);
    PyObject *r = PyObject_CallMethod((PyObject *) runner, "after", "OOiii", out, fa, nlocal, need_d, async ? 1 : 0);
    Py_DECREF(fa);
    Py_DECREF(out);
    if (!r) error->one(FLERR, "racev2/torch: after failed: {}", py_error());
    if (async) {
      pending = true;
      n_async++;
    } else if (need_d) {
      double e, w0, w1, w2;
      if (!PyArg_ParseTuple(r, "dddd", &e, &w0, &w1, &w2)) error->one(FLERR, "racev2/torch: bad result {}", py_error());
      if (eflag_global) eng_vdwl += e;
      if (vflag_global) { virial[0] += w0; virial[1] += w1; virial[2] += w2; }
    }
    Py_DECREF(r);
    return;
  }
  if (async) {   // queued only; fix race/sync adds the forces after the post_force fixes defined before it
    PyObject *xa = mv(atom->x[0], (Py_ssize_t) nlocal * 3 * sizeof(double), false);
    PyObject *r = PyObject_CallMethod((PyObject *) runner, "launch", "Oi", xa, nlocal);
    Py_DECREF(xa);
    if (!r) error->one(FLERR, "racev2/torch: launch failed: {}", py_error());
    Py_DECREF(r);
    pending = true;
    n_async++;
    return;
  }
  PyObject *xm = mv(atom->x[0], (Py_ssize_t) nlocal * 3 * sizeof(double), false);
  PyObject *fm = mv(atom->f[0], (Py_ssize_t) nlocal * 3 * sizeof(double), true);
  int need = (eflag_global || vflag_global) ? 1 : 0;
  PyObject *r = PyObject_CallMethod((PyObject *) runner, "compute", "OOii", xm, fm, nlocal, need);
  Py_DECREF(xm);
  Py_DECREF(fm);
  if (!r) error->one(FLERR, "racev2/torch: compute failed: {}", py_error());
  if (need) {
    double e, w0, w1, w2;
    if (!PyArg_ParseTuple(r, "dddd", &e, &w0, &w1, &w2)) error->one(FLERR, "racev2/torch: bad result {}", py_error());
    if (eflag_global) eng_vdwl += e;
    if (vflag_global) {
      virial[0] += w0;
      virial[1] += w1;
      virial[2] += w2;
    }
  }
  Py_DECREF(r);
}

void PairRACEv2Torch::race_finish()
{
  if (!pending) return;
  pending = false;
  const int nlocal = atom->nlocal;
  Gil g;
  PyObject *fm = mv(atom->f[0], (Py_ssize_t) nlocal * 3 * sizeof(double), true);
  PyObject *r = PyObject_CallMethod((PyObject *) runner, "finish", "Oi", fm, nlocal);
  Py_DECREF(fm);
  if (!r) error->one(FLERR, "racev2/torch: finish failed: {}", py_error());
  Py_DECREF(r);
}
