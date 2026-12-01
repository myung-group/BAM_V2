// clang-format off
/* ----------------------------------------------------------------------
   pair_style race (see pair_race.h)
------------------------------------------------------------------------- */

#include "pair_race.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "update.h"

#include "domain.h"
#include "racev2_lmp_dev.h"
#include "racev2_pjrt.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <cmath>
#include <cstdlib>
#include <cstring>

using namespace LAMMPS_NS;

namespace {
const char *kElements[] = {"X",  "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al",
                           "Si", "P",  "S",  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co",
                           "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb",
                           "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs",
                           "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm",
                           "Yb", "Lu", "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi",
                           "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",  "Np", "Pu", "Am", "Cm", "Bk",
                           "Cf", "Es", "Fm", "Md", "No", "Lr"};
int atomic_number(const char *sym)
{
  for (int z = 1; z < (int) (sizeof(kElements) / sizeof(kElements[0])); ++z)
    if (strcmp(sym, kElements[z]) == 0) return z;
  return -1;
}
// 1 eV in kcal/mol for units real. Default CODATA 2018; dsMD and pair_style racev2/torch use 23.0605 (relative difference
// 2.07e-6 in energies, forces and virial). Choose at compile time with -DRACEV2_EV_TO_KCAL_DEFAULT=<value>, or at run time with
// the environment variable RACEV2_EV_TO_KCAL=<value> (read in init_style).
#ifndef RACEV2_EV_TO_KCAL_DEFAULT
#define RACEV2_EV_TO_KCAL_DEFAULT 23.060547830619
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
}    // namespace

/* ---------------------------------------------------------------------- */

PairRACE::PairRACE(LAMMPS *lmp) :
    Pair(lmp), gpu_index(-1), mode(0), ghost_mode(false), halo_mode(false), cutoff(0.0), cutoffsq(0.0), energy_unit(1.0)
{
  single_enable = 0;
  restartinfo = 0;
  one_coeff = 1;
  manybody_flag = 1;
  no_virial_fdotr_compute = 1;    // virial accumulated explicitly from the edge vectors
}

PairRACE::~PairRACE()
{
  if (pending) {
    worker.join();
    pending = false;
  }
  if (timing && n_calls > 1 && comm->me == 0)
    utils::logmesg(lmp, "pair_style race device timing over {} calls after the first (ms/call): build candidates {:.3f} ({} builds), "
                        "select edges {:.3f}, pairing {:.3f}, fill inputs {:.3f}, model {:.3f}, forces {:.3f}, total {:.3f}\n",
                   n_calls - 1, 1e3 * t_build / (n_calls - 1), n_builds, 1e3 * t_select / (n_calls - 1), 1e3 * t_pair / (n_calls - 1),
                   1e3 * t_fill / (n_calls - 1), 1e3 * t_model / (n_calls - 1), 1e3 * t_force / (n_calls - 1), 1e3 * t_total / (n_calls - 1));
  if (timing && comm->me == 0) utils::logmesg(lmp, "pair_style race: {} asynchronous evaluations (fix race/sync)\n", n_async);
  if (model && halo_mode && std::getenv("RACEV2_TIMING"))
    utils::logmesg(lmp, "pair_style race halo timing (rank {}): executions {:.3f} s ({}), uploads {:.3f} s, "
                        "downloads {:.3f} s, MPI comm {:.3f} s\n", comm->me, model->t_exec, model->n_exec,
                   model->t_up, model->t_down, t_comm);
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
    memory->destroy(cutghost);
  }
}

void PairRACE::allocate()
{
  allocated = 1;
  int n = atom->ntypes + 1;
  memory->create(setflag, n, n, "pair:setflag");
  memory->create(cutsq, n, n, "pair:cutsq");
  memory->create(cutghost, n, n, "pair:cutghost");
  for (int i = 1; i < n; i++)
    for (int j = i; j < n; j++) setflag[i][j] = 0;
}

int PairRACE::local_rank() const
{
  for (const char *v : {"SLURM_LOCALID", "OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID", "PMI_LOCAL_RANK"}) {
    const char *s = std::getenv(v);
    if (s && *s) return std::atoi(s);
  }
  return 0;
}

/* ---------------------------------------------------------------------- */

void PairRACE::settings(int narg, char **arg)
{
  if (narg < 2)
    error->all(FLERR, "Illegal pair_style race command: pair_style race <plugin.so> <export_dir> "
                      "[gpu auto|<index>] [mode auto|owner|ghost|halo]");
  plugin_so = arg[0];
  export_dir = arg[1];
  int iarg = 2;
  while (iarg < narg) {
    if (strcmp(arg[iarg], "gpu") == 0 && iarg + 1 < narg) {
      gpu_index = (strcmp(arg[iarg + 1], "auto") == 0) ? -1 : utils::inumeric(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "mode") == 0 && iarg + 1 < narg) {
      if (strcmp(arg[iarg + 1], "auto") == 0) mode = 0;
      else if (strcmp(arg[iarg + 1], "owner") == 0) mode = 1;
      else if (strcmp(arg[iarg + 1], "ghost") == 0) mode = 2;
      else if (strcmp(arg[iarg + 1], "halo") == 0) mode = 3;
      else error->all(FLERR, "pair_style race: mode must be auto, owner, ghost or halo");
      iarg += 2;
    } else if (iarg == 2 && narg == 3) {    // backward compatible: third positional argument = gpu index
      gpu_index = utils::inumeric(FLERR, arg[iarg], false, lmp);
      iarg += 1;
    } else {
      error->all(FLERR, "pair_style race: unknown keyword {}", arg[iarg]);
    }
  }
}

void PairRACE::coeff(int narg, char **arg)
{
  if (!allocated) allocate();
  if (narg != 2 + atom->ntypes)
    error->all(FLERR, "pair_coeff * * needs one element symbol per atom type for pair_style race");
  if (strcmp(arg[0], "*") != 0 || strcmp(arg[1], "*") != 0)
    error->all(FLERR, "pair_style race requires pair_coeff * *");

  if (!model) {
    int dev = gpu_index;
    if (dev < 0) dev = local_rank();    // modulo the visible GPUs inside Model (index check)
    try {
      // with auto: try the local rank, fall back to 0 when only one GPU is visible to this rank
      try {
        model = std::make_unique<racev2::Model>(plugin_so, export_dir, dev, comm->me == 0);
      } catch (std::exception &) {
        if (gpu_index >= 0 || dev == 0) throw;
        model = std::make_unique<racev2::Model>(plugin_so, export_dir, 0, comm->me == 0);
      }
    } catch (std::exception &ex) {
      error->one(FLERR, ex.what());
    }
  }
  cutoff = model->cutoff();
  cutoffsq = cutoff * cutoff;
  const auto &zs = model->atomic_numbers();
  species_e0 = model->atom_energy0();
  type2species.assign(atom->ntypes + 1, -1);
  for (int t = 1; t <= atom->ntypes; ++t) {
    const char *sym = arg[1 + t];
    if (strcmp(sym, "NULL") == 0) continue;
    int z = atomic_number(sym);
    int s = -1;
    for (int k = 0; k < (int) zs.size(); ++k)
      if (zs[k] == z) s = k;
    if (s < 0) error->all(FLERR, "pair_style race: element {} is not in the model", sym);
    type2species[t] = s;
  }
  for (int i = 1; i <= atom->ntypes; i++)
    for (int j = i; j <= atom->ntypes; j++)
      setflag[i][j] = (type2species[i] >= 0 && type2species[j] >= 0) ? 1 : 0;
}

void PairRACE::init_style()
{
  if (atom->map_style == Atom::MAP_NONE)
    error->all(FLERR, "pair_style race requires an atom map (atom_modify map yes)");
  if (force->newton_pair == 0) error->all(FLERR, "pair_style race requires newton pair on");
  if (strcmp(update->unit_style, "metal") == 0) energy_unit = 1.0;
  else if (strcmp(update->unit_style, "real") == 0) {
    energy_unit = ev_to_kcal_mol();
    if (comm->me == 0) utils::logmesg(lmp, "pair_style race: units real, 1 eV = {:.12g} kcal/mol\n", energy_unit);
  }
  else error->all(FLERR, "pair_style race supports metal and real units");

  halo_mode = (mode == 3) || (mode == 0 && comm->nprocs > 1 && model->has_staged());
  ghost_mode = (mode == 2) || (mode == 0 && comm->nprocs > 1 && !model->has_staged());
  if (mode == 1 && comm->nprocs > 1)
    error->all(FLERR, "pair_style race mode owner needs one MPI rank; use mode halo, ghost or auto");
  if (halo_mode && !model->has_staged())
    error->all(FLERR, "pair_style race mode halo: the export has no staged functions (export with --staged-buckets)");
  if (comm->me == 0)
    utils::logmesg(lmp, "pair_style race: mode {}{}\n", halo_mode ? "halo" : ghost_mode ? "ghost" : "owner",
                   halo_mode ? (model->staged_residuals() ? " (saved residuals)" : " (recompute in backward)") : "");
  {
    const char *dv = std::getenv("RACEV2_LMP_DEVICE");
    dev_io = !(dv && dv[0] == '0') && !halo_mode;
    const char *eo = std::getenv("RACEV2_LMP_EDGE_ORDER");
    edge_order = (eo && strcmp(eo, "cellpair") == 0) ? 1 : 0;
    if (edge_order == 1 && domain->triclinic) edge_order = 0;
    const char *tm = std::getenv("RACEV2_TIMING");
    timing = tm && tm[0] == '1';
    const char *as = std::getenv("RACEV2_LMP_ASYNC");
    async_env = !(as && as[0] == '0');
    race_sync_fix = false;   // set again by fix race/sync::init (Modify is initialised after Force)
    const char *gn = std::getenv("RACEV2_LMP_GPU_NEIGH");
    gpu_neigh = dev_io && !ghost_mode && !(gn && gn[0] == '0');
    if (dev_io && !dev) dev = std::make_unique<racev2_lmp::DeviceGraph>();
    dev_built_step = -1;
    if (comm->me == 0)
      utils::logmesg(lmp, "pair_style race: graph I/O {}, edge order {}{}, neighbours {}\n", dev_io ? "device" : "host",
                     edge_order ? "cellpair" : "center", model->has_shared_rows() ? ", shared radial rows" : "",
                     gpu_neigh ? "GPU cell list (no LAMMPS list)" : "LAMMPS full list");
  }
  comm_forward = comm_reverse = 0;
  if (halo_mode) {
    for (int d : model->staged_dims()) comm_forward = std::max(comm_forward, d);
    comm_reverse = comm_forward;
  }

  if (ghost_mode) {
    // every owned atom needs its full receptive field: n_layers message-passing steps of `cutoff`
    const double need = model->n_layers() * cutoff + neighbor->skin;
    if (comm->cutghostuser < need) {
      comm->cutghostuser = need;
      if (comm->me == 0)
        utils::logmesg(lmp, "pair_style race (ghost mode): ghost cutoff set to {:.3f} A "
                            "({} layers x {:.3f} A + skin)\n", need, model->n_layers(), cutoff);
    }
    ghostneigh = 1;
    neighbor->add_request(this, NeighConst::REQ_FULL | NeighConst::REQ_GHOST);
  } else {
    ghostneigh = 0;
    // GPU neighbours: no list; LAMMPS still reneighbours (exchange, borders, atom sort) on the neighbor / neigh_modify schedule
    // and keeps ghosts out to cutoff + skin (Neighbor::cutneighmax from the pair cutoff)
    if (!gpu_neigh) neighbor->add_request(this, NeighConst::REQ_FULL);
  }
}

double PairRACE::init_one(int i, int j)
{
  if (ghostneigh) {
    cutghost[i][j] = cutoff;
    cutghost[j][i] = cutoff;
  }
  return cutoff;
}

/* ---------------------------------------------------------------------- */

void PairRACE::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag);
  if (vflag_atom) error->all(FLERR, "pair_style race does not compute per-atom virials");
  if (halo_mode) {
    compute_halo(eflag, vflag);
    return;
  }
  if (dev_io) {
    compute_device(eflag, vflag);
    return;
  }

  double **x = atom->x;
  double **f = atom->f;
  int *type = atom->type;
  tagint *tag = atom->tag;
  const int nlocal = atom->nlocal;
  const int nall = nlocal + atom->nghost;
  const int nnodes = ghost_mode ? nall : nlocal;

  species.resize(nnodes);
  for (int i = 0; i < nnodes; ++i) {
    species[i] = type2species[type[i]];
    if (species[i] < 0) error->one(FLERR, "pair_style race: atom of an unmapped type");
  }
  receivers.clear();
  senders.clear();
  rvec.clear();
  // owner mode: neighbour lists of the owned atoms, ghosts mapped to their owned image (one rank, periodic)
  // ghost mode: neighbour lists of owned and ghost atoms (REQ_GHOST), ghosts stay separate nodes
  const int ncentres = ghost_mode ? list->inum + list->gnum : list->inum;
  int *ilist = list->ilist;
  int *numneigh = list->numneigh;
  int **firstneigh = list->firstneigh;
  for (int ii = 0; ii < ncentres; ++ii) {
    const int i = ilist[ii];
    const int *jlist = firstneigh[i];
    for (int jj = 0; jj < numneigh[i]; ++jj) {
      const int j = jlist[jj] & NEIGHMASK;
      const double dx = x[j][0] - x[i][0], dy = x[j][1] - x[i][1], dz = x[j][2] - x[i][2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 >= cutoffsq) continue;
      int jn = j;
      if (!ghost_mode && j >= nlocal) {
        jn = atom->map(tag[j]);
        if (jn < 0 || jn >= nlocal) error->one(FLERR, "pair_style race: ghost atom without an owned image");
      }
      receivers.push_back(i);
      senders.push_back(jn);
      rvec.push_back(dx);
      rvec.push_back(dy);
      rvec.push_back(dz);
    }
  }
  const int ne = (int) receivers.size();

  double elocal = 0.0;
  try {
    elocal = model->compute(nnodes, ne, nlocal, species.data(), receivers.data(), senders.data(), rvec.data(),
                            e_atom, dEdr);
  } catch (std::exception &ex) {
    error->one(FLERR, ex.what());
  }

  // ---- forces (F_i += g, F_j -= g, g = dE_local/dr_ij, r_ij = x_j - x_i) and virial W = -sum r (x) g.
  // In ghost mode forces land on ghosts too and LAMMPS sums them into the owners (reverse communication).
  const double u = energy_unit;
  double v[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int q = 0; q < ne; ++q) {
    const double g0 = u * dEdr[3 * q], g1 = u * dEdr[3 * q + 1], g2 = u * dEdr[3 * q + 2];
    const double *r = &rvec[3 * q];
    const int i = receivers[q], j = senders[q];
    f[i][0] += g0; f[i][1] += g1; f[i][2] += g2;
    f[j][0] -= g0; f[j][1] -= g1; f[j][2] -= g2;
    v[0] -= r[0] * g0; v[1] -= r[1] * g1; v[2] -= r[2] * g2;
    v[3] -= r[0] * g1; v[4] -= r[0] * g2; v[5] -= r[1] * g2;
  }

  if (eflag_global) {
    double e0 = 0.0;
    for (int i = 0; i < nlocal; ++i) e0 += species_e0[species[i]];
    eng_vdwl += u * (elocal + e0);
  }
  if (eflag_atom)
    for (int i = 0; i < nlocal; ++i) eatom[i] += u * (e_atom[i] + species_e0[species[i]]);
  if (vflag_global)
    for (int k = 0; k < 6; ++k) virial[k] += v[k];
}

/* ----------------------------------------------------------------------
   halo mode: per-layer functions with forward / reverse communication of the node features
------------------------------------------------------------------------- */

void PairRACE::comm_rows(std::vector<double> &a, int dim, bool forward)
{
  comm_ptr = a.data();
  comm_dim = dim;
  if (forward) comm->forward_comm(this, dim);
  else comm->reverse_comm(this, dim);
  comm_ptr = nullptr;
}

void PairRACE::compute_halo(int /*eflag*/, int /*vflag*/)
{
  if (eflag_atom) error->all(FLERR, "pair_style race mode halo does not compute per-atom energies");
  double **x = atom->x;
  double **f = atom->f;
  int *type = atom->type;
  const int nlocal = atom->nlocal;
  const int nall = nlocal + atom->nghost;

  species.resize(nall);
  for (int i = 0; i < nall; ++i) {
    species[i] = type2species[type[i]];
    if (species[i] < 0) error->one(FLERR, "pair_style race: atom of an unmapped type");
  }
  receivers.clear();
  senders.clear();
  rvec.clear();
  const int inum = list->inum;
  int *ilist = list->ilist;
  int *numneigh = list->numneigh;
  int **firstneigh = list->firstneigh;
  for (int ii = 0; ii < inum; ++ii) {
    const int i = ilist[ii];
    const int *jlist = firstneigh[i];
    for (int jj = 0; jj < numneigh[i]; ++jj) {
      const int j = jlist[jj] & NEIGHMASK;
      const double dx = x[j][0] - x[i][0], dy = x[j][1] - x[i][1], dz = x[j][2] - x[i][2];
      if (dx * dx + dy * dy + dz * dz >= cutoffsq) continue;
      receivers.push_back(i);
      senders.push_back(j);
      rvec.push_back(dx);
      rvec.push_back(dy);
      rvec.push_back(dz);
    }
  }
  const int ne = (int) receivers.size();
  const int L = model->n_layers();
  const auto &dims = model->staged_dims();
  double elocal = 0.0;
  try {
    model->staged_begin(nall, ne, nlocal, species.data(), receivers.data(), senders.data(), rvec.data());
    const size_t np = model->staged_n_pad();
    hs.resize(L + 1);
    // forward: h_0, then every layer output; ghost rows are refreshed from their owners before they are used
    elocal = model->staged_prelude(hs[0]);
    auto tc = std::chrono::steady_clock::now();
    comm_rows(hs[0], dims[0], true);
    t_comm += std::chrono::duration<double>(std::chrono::steady_clock::now() - tc).count();
    for (int i = 0; i < L; ++i) {
      elocal += model->staged_layer(i, hs[i].data(), hs[i + 1]);
      tc = std::chrono::steady_clock::now();
      if (i + 1 < L) comm_rows(hs[i + 1], dims[i + 1], true);   // h_L is not an input of any layer
      t_comm += std::chrono::duration<double>(std::chrono::steady_clock::now() - tc).count();
    }
    // backward: cotangents of h_i; the ghost-row cotangents belong to the owners (reverse comm), then zeroed
    cts.resize(L + 1);
    cts[L].assign(np * dims[L], 0.0);      // the energy does not depend on h_L
    for (int i = L - 1; i >= 0; --i) {
      model->staged_layer_vjp(i, cts[i + 1].data(), cts[i]);   // includes the Chebyshev term of layer i+1
      if (i > 0) {    // h_0 depends on the species only: its cotangent is not needed
        const auto tc = std::chrono::steady_clock::now();
        comm_rows(cts[i], dims[i], false);
        std::fill(cts[i].begin() + (size_t) nlocal * dims[i], cts[i].end(), 0.0);
        t_comm += std::chrono::duration<double>(std::chrono::steady_clock::now() - tc).count();
      }
    }
    model->staged_finish(dEdr);
  } catch (std::exception &ex) {
    error->one(FLERR, ex.what());
  }

  const double u = energy_unit;
  double v[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int q = 0; q < ne; ++q) {
    const double g0 = u * dEdr[3 * q], g1 = u * dEdr[3 * q + 1], g2 = u * dEdr[3 * q + 2];
    const double *r = &rvec[3 * q];
    const int i = receivers[q], j = senders[q];
    f[i][0] += g0; f[i][1] += g1; f[i][2] += g2;
    f[j][0] -= g0; f[j][1] -= g1; f[j][2] -= g2;
    v[0] -= r[0] * g0; v[1] -= r[1] * g1; v[2] -= r[2] * g2;
    v[3] -= r[0] * g1; v[4] -= r[0] * g2; v[5] -= r[1] * g2;
  }
  if (eflag_global) {
    double e0 = 0.0;
    for (int i = 0; i < nlocal; ++i) e0 += species_e0[species[i]];
    eng_vdwl += u * (elocal + e0);
  }
  if (vflag_global)
    for (int k = 0; k < 6; ++k) virial[k] += v[k];
}

int PairRACE::pack_forward_comm(int n, int *list, double *buf, int /*pbc_flag*/, int * /*pbc*/)
{
  // features are translation invariant: periodic images get the owner's row unchanged
  int m = 0;
  for (int k = 0; k < n; ++k) {
    const double *row = comm_ptr + (size_t) list[k] * comm_dim;
    for (int c = 0; c < comm_dim; ++c) buf[m++] = row[c];
  }
  return m;
}

void PairRACE::unpack_forward_comm(int n, int first, double *buf)
{
  int m = 0;
  for (int i = first; i < first + n; ++i) {
    double *row = comm_ptr + (size_t) i * comm_dim;
    for (int c = 0; c < comm_dim; ++c) row[c] = buf[m++];
  }
}

int PairRACE::pack_reverse_comm(int n, int first, double *buf)
{
  int m = 0;
  for (int i = first; i < first + n; ++i) {
    const double *row = comm_ptr + (size_t) i * comm_dim;
    for (int c = 0; c < comm_dim; ++c) buf[m++] = row[c];
  }
  return m;
}

void PairRACE::unpack_reverse_comm(int n, int *list, double *buf)
{
  int m = 0;
  for (int k = 0; k < n; ++k) {
    double *row = comm_ptr + (size_t) list[k] * comm_dim;
    for (int c = 0; c < comm_dim; ++c) row[c] += buf[m++];
  }
}

/* ----------------------------------------------------------------------
   owner / ghost mode with the graph on the device: the candidate pairs of the neighbour list go to the GPU once per
   list build; every step only x goes up and the forces of the nodes (+ 6 virial sums, energy) come back.
------------------------------------------------------------------------- */

void PairRACE::race_finish()
{
  if (!pending) return;
  worker.join();
  pending = false;
  if (async_err) {
    try {
      std::rethrow_exception(async_err);
    } catch (std::exception &ex) {
      error->one(FLERR, ex.what());
    }
  }
  double **f = atom->f;
  for (int i = 0; i < async_nnodes; ++i) {
    f[i][0] += fbuf[3 * i];
    f[i][1] += fbuf[3 * i + 1];
    f[i][2] += fbuf[3 * i + 2];
  }
  if (timing) {
    using Clock = std::chrono::steady_clock;
    auto sec = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    const auto t6 = Clock::now();
    if (n_calls++ > 0) {   // wall time from compute() to here includes the overlapped post_force fixes
      t_build += async_t14[0]; t_select += async_t14[1]; t_pair += async_t14[2]; t_fill += async_t14[3];
      const double up = async_t14[0] + async_t14[1] + async_t14[2] + async_t14[3];
      t_model += sec(async_t0, async_t5) - up; t_force += sec(async_t5, t6); t_total += sec(async_t0, t6);
    }
  }
}

void PairRACE::compute_device(int /*eflag*/, int /*vflag*/)
{
  using Clock = std::chrono::steady_clock;
  auto sec = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
  race_finish();   // a pending evaluation is never left behind (normally fix race/sync has finished it)
  const auto t0 = Clock::now();
  double **x = atom->x;
  double **f = atom->f;
  int *type = atom->type;
  tagint *tag = atom->tag;
  const int nlocal = atom->nlocal;
  const int nall = nlocal + atom->nghost;
  const int nnodes = ghost_mode ? nall : nlocal;

  // ---- after a neighbour-list build: species, node map, candidate pairs (centre, neighbour) in list order
  if (neighbor->ago == 0 || dev_built_step < 0 || neighbor->lastcall != dev_built_step) {
    species.resize(nnodes);
    for (int i = 0; i < nnodes; ++i) {
      species[i] = type2species[type[i]];
      if (species[i] < 0) error->one(FLERR, "pair_style race: atom of an unmapped type");
    }
    node_of.resize(nall);
    for (int j = 0; j < nall; ++j) {
      if (ghost_mode || j < nlocal) { node_of[j] = j; continue; }
      const int jn = atom->map(tag[j]);
      node_of[j] = (jn >= 0 && jn < nlocal) ? jn : -1;   // checked below for the neighbours that are used
    }
    if (gpu_neigh) {
      try {
        dev->build_candidates(&x[0][0], nall, nlocal, cutoff + neighbor->skin, node_of.data(), species.data(), nnodes);
      } catch (std::exception &ex) {
        error->one(FLERR, ex.what());
      }
      // every neighbour of a centre is a node; a ghost without an owned image would get node -1: checked on the host (O(nall))
      for (int j = nlocal; j < nall; ++j)
        if (node_of[j] < 0) error->one(FLERR, "pair_style race: ghost atom without an owned image");
    } else {
    cand_i.clear();
    cand_j.clear();
    const int ncentres = ghost_mode ? list->inum + list->gnum : list->inum;
    for (int ii = 0; ii < ncentres; ++ii) {
      const int i = list->ilist[ii];
      const int *jlist = list->firstneigh[i];
      for (int jj = 0; jj < list->numneigh[i]; ++jj) {
        const int j = jlist[jj] & NEIGHMASK;
        if (node_of[j] < 0) error->one(FLERR, "pair_style race: ghost atom without an owned image");
        cand_i.push_back(i);
        cand_j.push_back(j);
      }
    }
    try {
      dev->set_candidates(cand_i.data(), cand_j.data(), cand_i.size(), node_of.data(), nall, species.data(), nnodes);
    } catch (std::exception &ex) {
      error->one(FLERR, ex.what());
    }
    }
    dev_built_step = neighbor->lastcall;
    ++n_builds;
  }
  const auto t1 = Clock::now();

  double elocal = 0.0, v[6] = {0, 0, 0, 0, 0, 0};
  Clock::time_point t2, t3, t4, t5;
  try {
    const int ne = (int) dev->select_edges(&x[0][0], nall, cutoffsq, edge_order, domain->boxlo, domain->prd, cutoff);
    t2 = Clock::now();
    int rows = 0;
    if (model->has_shared_rows()) rows = (int) dev->pair(model->pair_edges());
    t3 = Clock::now();
    const racev2::Model::DeviceArrays d = model->device_inputs(nnodes, ne, nlocal, rows);
    dev->fill_inputs((int *) d.species, (int *) d.receivers, (int *) d.senders, d.rvec, (int *) d.uidx, (int *) d.urep,
                     d.n_pad, d.e_pad, d.u_pad, model->float32());
    t4 = Clock::now();
    void *d_e_atom = nullptr, *d_dEdr = nullptr;
    // async (fix race/sync, steps without energy / virial / per-atom tallies, not in setup): execute + force download in a
    // worker thread; compute() returns and the post_force fixes before race/sync run meanwhile; race_finish() joins and adds f
    const bool async = async_env && race_sync_fix && !ghost_mode && !eflag_global && !vflag_global && !eflag_atom && !update->setupflag &&
        update->whichflag == 1;
    if (async) {
      fbuf.resize(3 * (size_t) nnodes);
      async_err = nullptr;
      async_t0 = t0;
      async_t14[0] = sec(t0, t1); async_t14[1] = sec(t1, t2); async_t14[2] = sec(t2, t3); async_t14[3] = sec(t3, t4);
      async_nnodes = nnodes;
      worker = std::thread([this, nnodes, ne, nlocal, rows]() {
        try {
          void *ea = nullptr, *g = nullptr;
          model->device_execute(nnodes, ne, nlocal, &ea, &g, rows);
          async_t5 = std::chrono::steady_clock::now();
          double vv[6];
          dev->forces(g, model->float32(), energy_unit, fbuf.data(), vv);
        } catch (...) {
          async_err = std::current_exception();
        }
      });
      pending = true;
      ++n_async;
      return;
    }
    elocal = model->device_execute(nnodes, ne, nlocal, &d_e_atom, &d_dEdr, rows);
    t5 = Clock::now();
    fbuf.resize(3 * (size_t) nnodes);
    dev->forces(d_dEdr, model->float32(), energy_unit, fbuf.data(), v);
    if (eflag_atom) {
      e_atom.resize(nnodes);
      dev->atom_energies(d_e_atom, model->float32(), e_atom.data(), nnodes);
    }
  } catch (std::exception &ex) {
    error->one(FLERR, ex.what());
  }
  for (int i = 0; i < nnodes; ++i) {
    f[i][0] += fbuf[3 * i];
    f[i][1] += fbuf[3 * i + 1];
    f[i][2] += fbuf[3 * i + 2];
  }
  const double u = energy_unit;
  if (eflag_global) {
    double e0 = 0.0;
    for (int i = 0; i < nlocal; ++i) e0 += species_e0[species[i]];
    eng_vdwl += u * (elocal + e0);
  }
  if (eflag_atom)
    for (int i = 0; i < nlocal; ++i) eatom[i] += u * (e_atom[i] + species_e0[species[i]]);
  if (vflag_global)
    for (int k = 0; k < 6; ++k) virial[k] += v[k];
  if (timing) {
    const auto t6 = Clock::now();
    if (n_calls++ > 0) {   // the first call compiles the bucket: left out
      t_build += sec(t0, t1); t_select += sec(t1, t2); t_pair += sec(t2, t3); t_fill += sec(t3, t4);
      t_model += sec(t4, t5); t_force += sec(t5, t6); t_total += sec(t0, t6);
    }
  }
}
