// RACEv2 C++ runtime over the PJRT C API (see racev2_pjrt.h).
#include "racev2_pjrt.h"

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "third_party/pjrt_c_api.h"
#include "third_party/pjrt_c_api_ffi_extension.h"

namespace racev2 {
namespace {

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("racev2: cannot open " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// Padding edges e..e_pad-1: self-loops with r = 0 spread over the padding rows n..n_pad-1 in turn (as PjrtDeviceIo.cu). They carry
// no message and the padding rows are masked, so any padding row is exact; all on row n piled the kernels' atomics on one row.
void spread_padding_edges(std::vector<int>& rc, std::vector<int>& sd, int n, int n_pad, int e) {
  const int spare = n_pad > n ? n_pad - n : 1;   // the buckets have n < n_pad
  for (size_t k = static_cast<size_t>(e); k < rc.size(); ++k) {
    const int row = n + static_cast<int>((k - static_cast<size_t>(e)) % static_cast<size_t>(spare));
    rc[k] = row;
    sd[k] = row;
  }
}

void check(const PJRT_Api* api, PJRT_Error* err, const char* what) {
  if (!err) return;
  PJRT_Error_Message_Args m;
  std::memset(&m, 0, sizeof(m));
  m.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
  m.error = err;
  api->PJRT_Error_Message(&m);
  std::string msg(m.message, m.message_size);
  PJRT_Error_Destroy_Args d;
  std::memset(&d, 0, sizeof(d));
  d.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
  d.error = err;
  api->PJRT_Error_Destroy(&d);
  throw std::runtime_error(std::string("racev2: ") + what + ": " + msg);
}

void await_and_destroy(const PJRT_Api* api, PJRT_Event* ev, const char* what) {
  if (!ev) return;
  PJRT_Event_Await_Args a;
  std::memset(&a, 0, sizeof(a));
  a.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
  a.event = ev;
  PJRT_Error* err = api->PJRT_Event_Await(&a);
  PJRT_Event_Destroy_Args d;
  std::memset(&d, 0, sizeof(d));
  d.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
  d.event = ev;
  api->PJRT_Event_Destroy(&d);
  check(api, err, what);
}

void destroy_buffer(const PJRT_Api* api, PJRT_Buffer* b) {
  if (!b) return;
  PJRT_Buffer_Destroy_Args d;
  std::memset(&d, 0, sizeof(d));
  d.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE;
  d.buffer = b;
  api->PJRT_Buffer_Destroy(&d);
}

}  // namespace

int pair_edge_rows(int n, int e, const int* species, const int* rc, const int* sd, const double* rvec, bool pairing,
                   std::vector<int>& uidx, std::vector<int>& urep) {
  constexpr double kTol = 1e-6;   // A, as PjrtEdgePairs: a reverse edge has -v up to rounding, images differ by lattice vectors
  std::vector<int> partner(static_cast<size_t>(std::max(e, 0)), -1);
  if (pairing && e > 0) {
    std::vector<std::pair<uint64_t, int>> keys;   // (min * n + max, edge) of the edges of one species
    keys.reserve(static_cast<size_t>(e));
    for (int k = 0; k < e; ++k) {
      const int r = rc[k], s = sd[k];
      if (r < 0 || s < 0 || r >= n || s >= n || species[r] != species[s]) continue;
      keys.push_back({static_cast<uint64_t>(std::min(r, s)) * static_cast<uint64_t>(n) + static_cast<uint64_t>(std::max(r, s)), k});
    }
    std::sort(keys.begin(), keys.end());
    for (size_t a = 0; a < keys.size();) {
      size_t b = a;
      while (b < keys.size() && keys[b].first == keys[a].first) ++b;
      for (size_t p = a; p < b; ++p) {
        const int ep = keys[p].second;
        for (size_t q = a; q < b; ++q) {
          const int eq = keys[q].second;
          if (eq == ep || rc[eq] != sd[ep] || sd[eq] != rc[ep]) continue;
          const double* v = rvec + 3 * static_cast<size_t>(ep);
          const double* w = rvec + 3 * static_cast<size_t>(eq);
          if (std::fabs(v[0] + w[0]) <= kTol && std::fabs(v[1] + w[1]) <= kTol && std::fabs(v[2] + w[2]) <= kTol) {
            partner[ep] = eq;
            break;
          }
        }
      }
      a = b;
    }
  }
  uidx.assign(static_cast<size_t>(std::max(e, 0)), 0);
  urep.clear();
  std::vector<int> row(static_cast<size_t>(std::max(e, 0)), -1);
  for (int k = 0; k < e; ++k) {
    const int p = partner[k];
    const bool rep = p < 0 || partner[p] != k || k < p;   // a row of its own, or the first edge of a (mutual) pair
    if (rep) {
      row[k] = static_cast<int>(urep.size());
      urep.push_back(k);
      uidx[k] = row[k];
    } else {
      uidx[k] = row[p];   // p < k: numbered already
    }
  }
  return static_cast<int>(urep.size());
}

void pad_edge_rows(const std::vector<int>& uidx, const std::vector<int>& urep, int e, int e_pad, int u_pad, std::vector<int>& uidx_pad,
                   std::vector<int>& urep_pad) {
  const int u = static_cast<int>(urep.size());
  if (e > e_pad || u > u_pad || u_pad <= 0 || e_pad <= 0) throw std::runtime_error("racev2: the shared radial rows do not fit the bucket");
  uidx_pad.assign(static_cast<size_t>(e_pad), 0);
  urep_pad.assign(static_cast<size_t>(u_pad), 0);
  std::copy(uidx.begin(), uidx.begin() + e, uidx_pad.begin());
  std::copy(urep.begin(), urep.end(), urep_pad.begin());
  for (int k = e; k < e_pad; ++k) uidx_pad[k] = u_pad > u ? u + (k - e) % (u_pad - u) : (k - e) % u_pad;
  for (int k = u; k < u_pad; ++k) urep_pad[k] = e_pad > e ? e + (k - u) % (e_pad - e) : (k - u) % e_pad;
}

Model::Model(const std::string& plugin_so, const std::string& export_dir, int device, bool verbose)
    : dir_(export_dir), verbose_(verbose) {
  // ---- metadata
  std::istringstream meta(read_file(dir_ + "/racev2_lammps_meta.txt"));
  std::string line;
  int signature = 6, st_sig = 1;
  const char* tm = std::getenv("RACEV2_TIMING");
  timing_ = tm && tm[0] == '1';
  std::string cue_kernels, cue_lib, cue_dep;
  std::string edge_tp_method;          // "edge_tp csr" (BAM_EDGE_TP=csr export), empty otherwise
  std::vector<EdgeTpLib> edge_tp_libs; // "edge_tp_lib <file> <target>..."
  while (std::getline(meta, line)) {
    std::istringstream ls(line);
    std::string key;
    ls >> key;
    if (key == "cutoff") ls >> cutoff_;
    else if (key == "n_layers") ls >> n_layers_;
    else if (key == "atomic_numbers") { int z; while (ls >> z) z_.push_back(z); }
    else if (key == "e0") { double v; while (ls >> v) e0_.push_back(v); }
    else if (key == "bucket") {
      // bucket n_pad e_pad file [k_pad [u_pad]]
      Bucket b; ls >> b.n_pad >> b.e_pad >> b.file;
      if (ls >> b.k_pad) {
        if (b.k_pad >= b.n_pad) b.k_pad = 0;
        if (!(ls >> b.u_pad)) b.u_pad = 0;
      } else {
        b.k_pad = 0;
      }
      ls.clear();
      std::string extra;
      if ((ls >> extra) || b.u_pad < 0 || b.n_pad <= 0 || b.e_pad <= 0)
        throw std::runtime_error("racev2: bucket line '" + line + "' of " + dir_ + " is not 'bucket n_pad e_pad file [k_pad [u_pad]]': "
                                 "an export this runtime cannot run (newer inputs?)");
      if (b.u_pad > 0) shared_rows_ = true;
      buckets_.push_back(b);
    }
    else if (key == "signature") ls >> signature;
    else if (key == "dtype") { std::string d; ls >> d; f32_ = (d == "float32"); }
    else if (key == "halo_ffi") { int v = 0; ls >> v; halo_ffi_ = (v != 0); }
    else if (key == "max_species") { ls >> max_species_; }
    else if (key == "cue_kernels") ls >> cue_kernels;
    else if (key == "cue_lib") ls >> cue_lib;
    else if (key == "cue_dep") ls >> cue_dep;
    else if (key == "edge_tp") ls >> edge_tp_method;
    else if (key == "edge_tp_lib") {
      EdgeTpLib lb;
      ls >> lb.file;
      std::string t;
      while (ls >> t) lb.targets.push_back(t);
      edge_tp_libs.push_back(lb);
    }
    else if (key == "staged_dims") { int d; while (ls >> d) st_dims_.push_back(d); }
    else if (key == "staged_dim_a") ls >> st_dim_a_;
    else if (key == "staged_cheb") { int c; ls >> c; st_cheb_ = c != 0; }
    else if (key == "staged_signature") ls >> st_sig;
    else if (key == "staged_res_counts") { int c; while (ls >> c) st_res_counts_.push_back(c); }
    else if (key == "staged_bucket") {
      StagedBucket b;
      ls >> b.n_pad >> b.e_pad >> b.stem;
      if (!(ls >> b.k_pad)) b.k_pad = b.n_pad;
      staged_.push_back(b);
    }
  }
  // staged signature 2; 3 = 2 + the receiver segments of the edge_tp csr kernels (from the prelude into every other function)
  if (!staged_.empty() && st_sig < 2)
    throw std::runtime_error("racev2: " + dir_ + " has staged functions of an older signature; re-export it");
  if (!staged_.empty() && st_sig > 3)
    throw std::runtime_error("racev2: " + dir_ + " has staged functions of a newer signature (" + std::to_string(st_sig) +
                             ") than this runtime knows (2, 3)");
  // signature 3 (prelude also returns perm / seg_start / seg_cnt) is not wired into this runtime yet: refuse it clearly
  if (!staged_.empty() && (st_sig == 3 || edge_tp_method == "csr"))
    throw std::runtime_error("racev2: " + dir_ + ": staged functions with the edge_tp csr kernels (staged signature " +
                             std::to_string(st_sig) + ") are not supported by this runtime yet; export without --staged-buckets "
                             "or without BAM_EDGE_TP=csr");
  if (!staged_.empty() && (int) st_dims_.size() != n_layers_ + 1)
    throw std::runtime_error("racev2: staged_dims does not have n_layers + 1 entries in " + dir_);
  for (auto& b : staged_) {
    b.layer.assign(n_layers_, nullptr);
    b.layer_vjp.assign(n_layers_, nullptr);
    b.layer_fwdres.assign(n_layers_, nullptr);
    b.layer_bwdres.assign(n_layers_, nullptr);
  }
  {
    const char* rs = std::getenv("RACEV2_STAGED_RESIDUALS");
    st_res_ = (int) st_res_counts_.size() == n_layers_ && !(rs && rs[0] == '0');
  }
  std::sort(staged_.begin(), staged_.end(), [](const StagedBucket& a, const StagedBucket& b) {
    if (a.n_pad != b.n_pad) return a.n_pad < b.n_pad;
    if (a.k_pad != b.k_pad) return a.k_pad < b.k_pad;
    return a.e_pad < b.e_pad;
  });
  if (signature != 7)
    throw std::runtime_error("racev2: " + dir_ + " was exported with an older function signature (no n_local); "
                             "re-export it with bam_omat24/export_lammps.py");
  if (buckets_.empty() || z_.empty() || cutoff_ <= 0.0) throw std::runtime_error("racev2: bad metadata in " + dir_);
  std::sort(buckets_.begin(), buckets_.end(), [](const Bucket& a, const Bucket& b) {
    if (a.n_pad != b.n_pad) return a.n_pad < b.n_pad;
    if (a.e_pad != b.e_pad) return a.e_pad < b.e_pad;
    return a.u_pad < b.u_pad;
  });
  {
    const char* pe = std::getenv("RACEV2_PAIR_EDGES");
    pair_edges_ = !(pe && pe[0] == '0');
  }
  compile_options_ = read_file(dir_ + "/compile_options.pb");

  // ---- plugin
  dl_ = dlopen(plugin_so.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!dl_) throw std::runtime_error(std::string("racev2: dlopen failed: ") + dlerror());
  using GetApi = const PJRT_Api* (*)();
  auto get_api = reinterpret_cast<GetApi>(dlsym(dl_, "GetPjrtApi"));
  if (!get_api) throw std::runtime_error("racev2: GetPjrtApi not found in " + plugin_so);
  api_ = get_api();
  api_major_ = api_->pjrt_api_version.major_version;
  api_minor_ = api_->pjrt_api_version.minor_version;
  if (verbose_)
    std::fprintf(stderr, "racev2: PJRT plugin API %d.%d, header %d.%d\n", api_major_, api_minor_, PJRT_API_MAJOR,
                 PJRT_API_MINOR);
  if (api_major_ != PJRT_API_MAJOR) throw std::runtime_error("racev2: PJRT major version mismatch");

  PJRT_Plugin_Initialize_Args init;
  std::memset(&init, 0, sizeof(init));
  init.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE;
  check(api_, api_->PJRT_Plugin_Initialize(&init), "PJRT_Plugin_Initialize");

  // no up-front grab of 75 % of the GPU (several ranks may share a node; LAMMPS needs little device memory);
  // RACEV2_PREALLOCATE=1 restores the XLA default
  const char* pre = std::getenv("RACEV2_PREALLOCATE");
  PJRT_NamedValue opts[2];
  std::memset(opts, 0, sizeof(opts));
  size_t n_opts = 0;
  {
    PJRT_NamedValue& opt = opts[n_opts++];
    opt.struct_size = PJRT_NamedValue_STRUCT_SIZE;
    static const char kPre[] = "preallocate";
    opt.name = kPre;
    opt.name_size = sizeof(kPre) - 1;
    opt.type = PJRT_NamedValue_kBool;
    opt.bool_value = pre && pre[0] == '1';
    opt.value_size = 1;
  }
  // RACEV2_MEM_FRACTION=<f in (0,1]>: limit of the XLA BFC allocator as a fraction of the total GPU memory (PJRT GPU
  // create option "memory_fraction", the XLA_CLIENT_MEM_FRACTION of JAX). Unset: the option is not passed and the XLA
  // default 0.75 applies, with or without preallocation. The fraction is per rank: several ranks on one GPU add up
  // (2 ranks on 1 GPU: <= 0.45 each), and the memory outside XLA (CUDA context, cuBLAS workspace, the dsMD EdgeBuilder /
  // neighbour buffers from the default CUDA memory pool, kept by DSMD_CUDA_POOL_KEEP) must fit in the rest.
  if (const char* mf = std::getenv("RACEV2_MEM_FRACTION"); mf && *mf) {
    char* end = nullptr;
    const double f = std::strtod(mf, &end);
    while (end && (*end == ' ' || *end == '\t')) ++end;
    if (end == mf || (end && *end) || !std::isfinite(f) || f <= 0.0 || f > 1.0)
      throw std::runtime_error(std::string("racev2: RACEV2_MEM_FRACTION='") + mf +
                               "' is not a number in (0, 1] (fraction of the GPU memory for the XLA allocator, per rank)");
    PJRT_NamedValue& opt = opts[n_opts++];
    opt.struct_size = PJRT_NamedValue_STRUCT_SIZE;
    static const char kMf[] = "memory_fraction";
    opt.name = kMf;
    opt.name_size = sizeof(kMf) - 1;
    opt.type = PJRT_NamedValue_kFloat;
    opt.float_value = static_cast<float>(f);
    opt.value_size = 1;
    if (verbose_)
      std::fprintf(stderr, "racev2: XLA allocator memory_fraction %.3f (RACEV2_MEM_FRACTION), preallocate %d\n", f,
                   opts[0].bool_value ? 1 : 0);
  } else if (verbose_) {
    std::fprintf(stderr, "racev2: XLA allocator memory_fraction default (0.75; RACEV2_MEM_FRACTION unset), preallocate %d\n",
                 opts[0].bool_value ? 1 : 0);
  }
  PJRT_Client_Create_Args cc;
  std::memset(&cc, 0, sizeof(cc));
  cc.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  cc.create_options = opts;
  cc.num_options = n_opts;
  check(api_, api_->PJRT_Client_Create(&cc), "PJRT_Client_Create");
  client_ = cc.client;

  PJRT_Client_AddressableDevices_Args ad;
  std::memset(&ad, 0, sizeof(ad));
  ad.struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE;
  ad.client = client_;
  check(api_, api_->PJRT_Client_AddressableDevices(&ad), "PJRT_Client_AddressableDevices");
  if (device < 0 || static_cast<size_t>(device) >= ad.num_addressable_devices)
    throw std::runtime_error("racev2: device index out of range");
  device_ = ad.addressable_devices[device];
  if (!cue_kernels.empty()) setup_cue(cue_kernels, cue_lib, cue_dep);
  // the edge_tp kernels are registered here, before any bucket is compiled (on first use); exports without them: nothing
  if (!edge_tp_method.empty() || !edge_tp_libs.empty()) setup_edge_tp(edge_tp_method, edge_tp_libs);
  if (verbose_)
    std::fprintf(stderr, "racev2: %zu GPU(s), using %d; %zu buckets%s, cutoff %.3f A, %zu species\n",
                 ad.num_addressable_devices, device, buckets_.size(), shared_rows_ ? " (shared radial rows)" : "", cutoff_, z_.size());
}

Model::~Model() {
  if (!api_) return;
  if (timing_)
    std::fprintf(stderr, "racev2 timing: %ld executions %.3f s, uploads %.3f s, downloads %.3f s\n", n_exec, t_exec,
                 t_up, t_down);
  staged_release();
  for (auto*& p : dio_in_) { destroy_buffer(api_, p); p = nullptr; }
  for (auto*& p : dio_out_) { destroy_buffer(api_, p); p = nullptr; }
  dio_bucket_ = nullptr;
  for (auto& z : zeros_) destroy_buffer(api_, z.second);
  auto destroy_exe = [this](PJRT_LoadedExecutable* e) {
    if (!e) return;
    PJRT_LoadedExecutable_Destroy_Args d;
    std::memset(&d, 0, sizeof(d));
    d.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE;
    d.executable = e;
    api_->PJRT_LoadedExecutable_Destroy(&d);
  };
  for (auto& b : staged_) {
    destroy_exe(b.prelude);
    destroy_exe(b.prelude_vjp);
    for (auto* e : b.layer) destroy_exe(e);
    for (auto* e : b.layer_vjp) destroy_exe(e);
    for (auto* e : b.layer_fwdres) destroy_exe(e);
    for (auto* e : b.layer_bwdres) destroy_exe(e);
  }
  for (auto& b : buckets_) {
    if (b.exe) {
      PJRT_LoadedExecutable_Destroy_Args d;
      std::memset(&d, 0, sizeof(d));
      d.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE;
      d.executable = b.exe;
      api_->PJRT_LoadedExecutable_Destroy(&d);
    }
  }
  if (client_) {
    PJRT_Client_Destroy_Args d;
    std::memset(&d, 0, sizeof(d));
    d.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
    d.client = client_;
    api_->PJRT_Client_Destroy(&d);
  }
  // the plugin is not dlclose()d: CUDA / XLA keep global state alive until process exit
}

// cuequivariance kernels: the exported HLO calls the FFI target "uniform_1d_cuda" with kernel handles that the
// Python process created with compile_uniform_1d_ctypes at export time.  Recompile the recorded kernels in the same
// order (handles are assigned sequentially per process) and register the CUDA handler with the plugin.
void Model::setup_cue(const std::string& kernels, const std::string& lib, const std::string& dep) {
  if (!dlopen(dep.c_str(), RTLD_NOW | RTLD_GLOBAL))
    throw std::runtime_error(std::string("racev2: cannot load ") + dep + ": " + dlerror());
  void* h = dlopen(lib.c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (!h) throw std::runtime_error(std::string("racev2: cannot load ") + lib + ": " + dlerror());
  // the exact arity depends on the cuequivariance-ops version (34 integer-class arguments after the name in 0.13):
  // declare 40 and pass zeros for the unused ones (extra integer arguments are harmless in the AAPCS64 / SysV ABIs)
  using Compile = int64_t (*)(const char*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                              int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                              int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                              int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                              int64_t, int64_t, int64_t, int64_t, int64_t);
  auto compile_fn = reinterpret_cast<Compile>(dlsym(h, "compile_uniform_1d_ctypes"));
  void* handler = dlsym(h, "execute_uniform_1d_cuda_handler");
  if (!compile_fn || !handler) throw std::runtime_error("racev2: cue symbols not found in " + lib);

  std::istringstream in(read_file(dir_ + "/" + kernels));
  std::string line;
  int replayed = 0;
  bool have = static_cast<bool>(std::getline(in, line));
  while (have) {
    std::istringstream hl(line);
    std::string tok; int64_t handle_ref; int nargs; std::string name;
    hl >> tok >> handle_ref >> nargs >> name;
    if (tok != "call") throw std::runtime_error("racev2: bad cue_kernels file");
    std::vector<std::vector<int64_t>> arrays;
    arrays.reserve(64);
    std::vector<int64_t> args;
    while ((have = static_cast<bool>(std::getline(in, line))) && line.rfind("call ", 0) != 0) {
      std::istringstream ls(line);
      std::string kind; ls >> kind;
      if (kind == "s") { int64_t v; ls >> v; args.push_back(v); }
      else if (kind == "a") {
        int64_t n; ls >> n; arrays.emplace_back(n);
        for (int64_t q = 0; q < n; ++q) ls >> arrays.back()[q];
        args.push_back(reinterpret_cast<int64_t>(arrays.back().data()));
        args.push_back(n);
      }
    }
    if ((int) args.size() != nargs - 1 || args.size() > 40)
      throw std::runtime_error("racev2: cue_kernels entry does not match its argument count");
    args.resize(40, 0);
    const int64_t* a = args.data();
    int64_t got = compile_fn(name.c_str(), a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11],
                             a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19], a[20], a[21], a[22], a[23],
                             a[24], a[25], a[26], a[27], a[28], a[29], a[30], a[31], a[32], a[33], a[34], a[35],
                             a[36], a[37], a[38], a[39]);
    if (got != handle_ref) {
      std::ostringstream ss;
      ss << "racev2: cue kernel handle mismatch (" << got << " vs recorded " << handle_ref << ")";
      throw std::runtime_error(ss.str());
    }
    ++replayed;
  }

  const PJRT_Extension_Base* ext = api_->extension_start;
  while (ext && ext->type != PJRT_Extension_Type_FFI) ext = ext->next;
  if (!ext) throw std::runtime_error("racev2: the PJRT plugin has no FFI extension");
  const auto* ffi = reinterpret_cast<const PJRT_FFI_Extension*>(ext);
  static const char kTarget[] = "uniform_1d_cuda";
  static const char kPlatform[] = "CUDA";
  PJRT_FFI_Register_Handler_Args r;
  std::memset(&r, 0, sizeof(r));
  r.struct_size = PJRT_FFI_Register_Handler_Args_STRUCT_SIZE;
  r.target_name = kTarget;
  r.target_name_size = sizeof(kTarget) - 1;
  r.handler = handler;
  r.platform_name = kPlatform;
  r.platform_name_size = sizeof(kPlatform) - 1;
  check(api_, ffi->register_handler(&r), "PJRT FFI register uniform_1d_cuda");
  if (verbose_) std::fprintf(stderr, "racev2: cue kernels replayed (%d), FFI handler registered\n", replayed);
}

// Custom edge tensor-product kernels (BAM_V2 race_v2.kernels.edge_tp, export with BAM_EDGE_TP=csr): the exported HLO calls XLA FFI
// custom-call targets of kernel libraries that the export copied next to the .mlirbc files (metadata "edge_tp csr" and one line
// "edge_tp_lib <file> <target>..." per library; the target names are the exported XLA_FFI_Handler symbols). Every library is
// loaded from the export directory with RTLD_LOCAL (its symbols stay private; it links cudart statically) and never unloaded
// (the plugin keeps the handler pointers); every target is registered for CUDA with the plugin before any bucket is compiled.
void Model::setup_edge_tp(const std::string& method, const std::vector<EdgeTpLib>& libs) {
  if (method != "csr")
    throw std::runtime_error("racev2: " + dir_ + " asks for the edge tensor-product kernels '" + method +
                             "' (metadata line edge_tp); this runtime knows only 'csr'");
  if (libs.empty())
    throw std::runtime_error("racev2: " + dir_ + " was exported with BAM_EDGE_TP=csr but its metadata names no kernel library "
                             "(no edge_tp_lib line); re-export it");
  std::string names;
  for (const auto& lb : libs) {
    if (lb.file.empty() || lb.file.find('/') != std::string::npos)
      throw std::runtime_error("racev2: " + dir_ + ": edge_tp_lib '" + lb.file + "' is not a file name in the export directory");
    if (lb.targets.empty())
      throw std::runtime_error("racev2: " + dir_ + ": edge_tp_lib " + lb.file + " lists no FFI targets; re-export it");
    const std::string path = dir_ + "/" + lb.file;
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h)
      throw std::runtime_error("racev2: cannot load the edge tensor-product kernel library " + path + " (export with BAM_EDGE_TP=csr): " +
                               dlerror());
    for (const auto& t : lb.targets) {
      dlerror();
      void* handler = dlsym(h, t.c_str());
      if (!handler)
        throw std::runtime_error("racev2: the FFI target " + t + " named by the metadata of " + dir_ + " is missing from " + path +
                                 " (library and export do not match; re-export with BAM_EDGE_TP=csr)");
      register_ffi_quiet(t.c_str(), handler);
      ++edge_tp_n_targets_;
    }
    names += (names.empty() ? "" : ", ") + lb.file;
  }
  edge_tp_csr_ = true;
  if (verbose_)
    std::fprintf(stderr, "racev2: edge tensor-product kernels csr: %d FFI targets of %zu libraries registered (%s)\n",
                 edge_tp_n_targets_, libs.size(), names.c_str());
}

void Model::register_ffi(const char* target, void* xla_ffi_handler) {
  register_ffi_quiet(target, xla_ffi_handler);
  if (verbose_) std::fprintf(stderr, "racev2: FFI handler %s registered\n", target);
}

void Model::register_ffi_quiet(const char* target, void* xla_ffi_handler) {
  const PJRT_Extension_Base* ext = api_->extension_start;
  while (ext && ext->type != PJRT_Extension_Type_FFI) ext = ext->next;
  if (!ext) throw std::runtime_error("racev2: the PJRT plugin has no FFI extension");
  const auto* ffi = reinterpret_cast<const PJRT_FFI_Extension*>(ext);
  static const char kPlatform[] = "CUDA";
  PJRT_FFI_Register_Handler_Args r;
  std::memset(&r, 0, sizeof(r));
  r.struct_size = PJRT_FFI_Register_Handler_Args_STRUCT_SIZE;
  r.target_name = target;
  r.target_name_size = std::strlen(target);
  r.handler = xla_ffi_handler;
  r.platform_name = kPlatform;
  r.platform_name_size = sizeof(kPlatform) - 1;
  check(api_, ffi->register_handler(&r), (std::string("PJRT FFI register handler ") + target).c_str());
}

void Model::compile(Bucket& b) {
  b.exe = compile_file(b.file);
  if (verbose_) std::fprintf(stderr, "racev2: compiled bucket n_pad %d e_pad %d k_pad %d u_pad %d\n", b.n_pad, b.e_pad, b.k_pad ? b.k_pad : b.n_pad,
                             b.u_pad);
}

PJRT_LoadedExecutable* Model::compile_file(const std::string& file) {
  std::string code = read_file(dir_ + "/" + file);
  static const char kFormat[] = "mlir";
  PJRT_Program prog;
  std::memset(&prog, 0, sizeof(prog));
  prog.struct_size = PJRT_Program_STRUCT_SIZE;
  prog.code = code.data();
  prog.code_size = code.size();
  prog.format = kFormat;
  prog.format_size = sizeof(kFormat) - 1;
  PJRT_Client_Compile_Args ca;
  std::memset(&ca, 0, sizeof(ca));
  ca.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE;
  ca.client = client_;
  ca.program = &prog;
  ca.compile_options = compile_options_.data();
  ca.compile_options_size = compile_options_.size();
  check(api_, api_->PJRT_Client_Compile(&ca), ("PJRT_Client_Compile " + file).c_str());
  return ca.executable;
}

Bucket& Model::bucket_for(int n, int e, int n_local, int u) {
  for (auto& b : buckets_)
    if (n < b.n_pad && e <= b.e_pad && (b.k_pad == 0 || n_local <= b.k_pad) && (b.u_pad == 0 || u <= b.u_pad)) return b;
  std::ostringstream ss;
  ss << "racev2: no exported bucket fits " << n << " atoms (" << n_local << " owned) / " << e << " edges";
  if (shared_rows_) ss << " / " << u << " shared radial rows";
  ss << " (largest " << buckets_.back().n_pad << " / " << buckets_.back().e_pad;
  if (shared_rows_) ss << " / " << buckets_.back().u_pad;
  ss << "); export a larger bucket";
  throw std::runtime_error(ss.str());
}

double Model::compute(int n, int e, int n_local, const int* species, const int* receivers, const int* senders,
                      const double* rvec, std::vector<double>& e_atom, std::vector<double>& dEdr) {
  std::vector<int> uidx, urep, ui, ur;
  last_rows_ = shared_rows_ ? pair_edge_rows(n, e, species, receivers, senders, rvec, pair_edges_, uidx, urep) : 0;
  Bucket& b = bucket_for(n, e, n_local, last_rows_);
  if (b.u_pad > 0) pad_edge_rows(uidx, urep, e, b.e_pad, b.u_pad, ui, ur);
  std::vector<int> sp(b.n_pad, n > 0 ? species[0] : 0), rc(b.e_pad, n), sd(b.e_pad, n);   // padding rows: the species of atom 0
  std::vector<double> rv(3 * static_cast<size_t>(b.e_pad), 0.0);
  std::copy(species, species + n, sp.begin());
  std::copy(receivers, receivers + e, rc.begin());
  std::copy(senders, senders + e, sd.begin());
  spread_padding_edges(rc, sd, n, b.n_pad, e);
  std::copy(rvec, rvec + 3 * static_cast<size_t>(e), rv.begin());
  std::vector<double> ea, g;
  double et = compute_padded(b.n_pad, b.e_pad, n, e, n_local, sp.data(), rc.data(), sd.data(), rv.data(), ea, g, b.u_pad,
                             b.u_pad ? ui.data() : nullptr, b.u_pad ? ur.data() : nullptr);
  e_atom.assign(ea.begin(), ea.begin() + n);
  dEdr.assign(g.begin(), g.begin() + 3 * static_cast<size_t>(e));
  return et;
}

double Model::compute_padded(int n_pad, int e_pad, int n, int e, int n_local, const int* species, const int* receivers,
                             const int* senders, const double* rvec, std::vector<double>& e_atom_pad,
                             std::vector<double>& dEdr_pad, int u_pad, const int* uidx, const int* urep) {
  Bucket* bp = nullptr;
  for (auto& b : buckets_)
    if (b.n_pad == n_pad && b.e_pad == e_pad && b.u_pad == u_pad) bp = &b;
  if (!bp) throw std::runtime_error("racev2: no bucket of this exact size");
  if (u_pad > 0 && (!uidx || !urep))
    throw std::runtime_error("racev2: this bucket takes shared radial rows: uidx[e_pad] and urep[u_pad] are required");
  const bool fresh = !bp->exe;       // the first call of a bucket compiles: left out of the timing
  if (!bp->exe) compile(*bp);
  const auto tm0 = std::chrono::steady_clock::now();

  // ---- inputs -> device
  struct In {
    const void* data;
    PJRT_Buffer_Type type;
    std::vector<int64_t> dims;
  };
  const int32_t n32 = n, e32 = e, l32 = n_local;
  std::vector<float> rv32;
  if (f32_) rv32.assign(rvec, rvec + 3 * static_cast<size_t>(e_pad));
  const void* rv_data = f32_ ? static_cast<const void*>(rv32.data()) : static_cast<const void*>(rvec);
  const PJRT_Buffer_Type ftype = f32_ ? PJRT_Buffer_Type_F32 : PJRT_Buffer_Type_F64;
  std::vector<In> ins = {
      {species, PJRT_Buffer_Type_S32, {n_pad}},       {receivers, PJRT_Buffer_Type_S32, {e_pad}},
      {senders, PJRT_Buffer_Type_S32, {e_pad}},       {rv_data, ftype, {e_pad, 3}},
      {&n32, PJRT_Buffer_Type_S32, {}},               {&e32, PJRT_Buffer_Type_S32, {}},
      {&l32, PJRT_Buffer_Type_S32, {}}};
  if (u_pad > 0) {
    ins.push_back({uidx, PJRT_Buffer_Type_S32, {e_pad}});
    ins.push_back({urep, PJRT_Buffer_Type_S32, {u_pad}});
  }
  std::vector<PJRT_Buffer*> args(ins.size(), nullptr);
  for (size_t k = 0; k < ins.size(); ++k) {
    PJRT_Client_BufferFromHostBuffer_Args h;
    std::memset(&h, 0, sizeof(h));
    h.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
    h.client = client_;
    h.data = ins[k].data;
    h.type = ins[k].type;
    h.dims = ins[k].dims.data();
    h.num_dims = ins[k].dims.size();
    h.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
    h.device = device_;
    check(api_, api_->PJRT_Client_BufferFromHostBuffer(&h), "BufferFromHostBuffer");
    await_and_destroy(api_, h.done_with_host_buffer, "host->device transfer");
    args[k] = h.buffer;
  }

  const auto tm1 = std::chrono::steady_clock::now();
  // ---- execute
  PJRT_Buffer* outs[3] = {nullptr, nullptr, nullptr};
  PJRT_Buffer* const* arg_list[1] = {args.data()};
  PJRT_Buffer** out_list[1] = {outs};
  PJRT_Event* done[1] = {nullptr};
  PJRT_ExecuteOptions opts;
  std::memset(&opts, 0, sizeof(opts));
  opts.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;
  PJRT_LoadedExecutable_Execute_Args ex;
  std::memset(&ex, 0, sizeof(ex));
  ex.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
  ex.executable = bp->exe;
  ex.options = &opts;
  ex.argument_lists = arg_list;
  ex.num_devices = 1;
  ex.num_args = args.size();
  ex.output_lists = out_list;
  ex.device_complete_events = done;
  check(api_, api_->PJRT_LoadedExecutable_Execute(&ex), "Execute");
  await_and_destroy(api_, done[0], "execute");
  for (auto* a : args) destroy_buffer(api_, a);
  const auto tm2 = std::chrono::steady_clock::now();

  // ---- outputs -> host
  double et = 0.0;
  e_atom_pad.assign(n_pad, 0.0);
  dEdr_pad.assign(3 * static_cast<size_t>(e_pad), 0.0);
  float et32 = 0.0f;
  std::vector<float> ea32, g32;
  void* dst[3] = {&et, e_atom_pad.data(), dEdr_pad.data()};
  size_t sz[3] = {sizeof(double), sizeof(double) * n_pad, sizeof(double) * 3 * static_cast<size_t>(e_pad)};
  if (f32_) {
    ea32.assign(n_pad, 0.0f);
    g32.assign(3 * static_cast<size_t>(e_pad), 0.0f);
    dst[0] = &et32; dst[1] = ea32.data(); dst[2] = g32.data();
    sz[0] = sizeof(float); sz[1] = sizeof(float) * n_pad; sz[2] = sizeof(float) * 3 * static_cast<size_t>(e_pad);
  }
  for (int k = 0; k < 3; ++k) {
    PJRT_Buffer_ToHostBuffer_Args t;
    std::memset(&t, 0, sizeof(t));
    t.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
    t.src = outs[k];
    t.dst = dst[k];
    t.dst_size = sz[k];
    check(api_, api_->PJRT_Buffer_ToHostBuffer(&t), "ToHostBuffer");
    await_and_destroy(api_, t.event, "device->host transfer");
    destroy_buffer(api_, outs[k]);
  }
  if (f32_) {
    et = et32;
    std::copy(ea32.begin(), ea32.end(), e_atom_pad.begin());
    std::copy(g32.begin(), g32.end(), dEdr_pad.begin());
  }
  if (timing_ && !fresh) {
    const auto tm3 = std::chrono::steady_clock::now();
    t_up += std::chrono::duration<double>(tm1 - tm0).count();
    t_exec += std::chrono::duration<double>(tm2 - tm1).count();
    t_down += std::chrono::duration<double>(tm3 - tm2).count();
    ++n_exec;
  }
  return et;
}

// ----------------------------------------------------------------------------------------------- staged mode
using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

PJRT_Buffer* Model::upload(const void* data, int type, const std::vector<int64_t>& dims) {
  const auto t0 = Clock::now();
  PJRT_Client_BufferFromHostBuffer_Args h;
  std::memset(&h, 0, sizeof(h));
  h.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
  h.client = client_;
  h.data = data;
  h.type = static_cast<PJRT_Buffer_Type>(type);
  h.dims = dims.data();
  h.num_dims = dims.size();
  h.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
  h.device = device_;
  check(api_, api_->PJRT_Client_BufferFromHostBuffer(&h), "BufferFromHostBuffer");
  await_and_destroy(api_, h.done_with_host_buffer, "host->device transfer");
  if (timing_) {    // wait until the data is on the device, so that t_up is the real transfer time
    PJRT_Buffer_ReadyEvent_Args r;
    std::memset(&r, 0, sizeof(r));
    r.struct_size = PJRT_Buffer_ReadyEvent_Args_STRUCT_SIZE;
    r.buffer = h.buffer;
    check(api_, api_->PJRT_Buffer_ReadyEvent(&r), "Buffer_ReadyEvent");
    await_and_destroy(api_, r.event, "buffer ready");
  }
  t_up += secs(t0);
  return h.buffer;
}

PJRT_Buffer* Model::zeros(int64_t rows, int64_t cols) {
  for (auto& z : zeros_)
    if (z.first.first == rows && z.first.second == cols) return z.second;
  std::vector<double> v(static_cast<size_t>(rows) * cols, 0.0);
  PJRT_Buffer* b = upload_f(v.data(), {rows, cols});
  zeros_.push_back({{rows, cols}, b});
  return b;
}

PJRT_Buffer* Model::upload_f(const double* data, const std::vector<int64_t>& dims) {
  if (!f32_) return upload(data, PJRT_Buffer_Type_F64, dims);
  size_t n = 1;
  for (auto d : dims) n *= static_cast<size_t>(d);
  std::vector<float> v(data, data + n);
  return upload(v.data(), PJRT_Buffer_Type_F32, dims);   // synchronous: v may go out of scope afterwards
}

void Model::download_f(PJRT_Buffer* b, double* dst, size_t count) {
  const auto t0 = Clock::now();
  std::vector<float> v32;
  PJRT_Buffer_ToHostBuffer_Args t;
  std::memset(&t, 0, sizeof(t));
  t.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
  t.src = b;
  if (f32_) {
    v32.resize(count);
    t.dst = v32.data();
    t.dst_size = sizeof(float) * count;
  } else {
    t.dst = dst;
    t.dst_size = sizeof(double) * count;
  }
  check(api_, api_->PJRT_Buffer_ToHostBuffer(&t), "ToHostBuffer");
  await_and_destroy(api_, t.event, "device->host transfer");
  if (f32_) std::copy(v32.begin(), v32.end(), dst);
  t_down += secs(t0);
}

std::vector<PJRT_Buffer*> Model::run(PJRT_LoadedExecutable* exe, const std::vector<PJRT_Buffer*>& args, int n_out) {
  const auto t0 = Clock::now();
  std::vector<PJRT_Buffer*> outs(n_out, nullptr);
  PJRT_Buffer* const* arg_list[1] = {args.data()};
  PJRT_Buffer** out_list[1] = {outs.data()};
  PJRT_Event* done[1] = {nullptr};
  PJRT_ExecuteOptions opts;
  std::memset(&opts, 0, sizeof(opts));
  opts.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;
  PJRT_LoadedExecutable_Execute_Args ex;
  std::memset(&ex, 0, sizeof(ex));
  ex.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
  ex.executable = exe;
  ex.options = &opts;
  ex.argument_lists = arg_list;
  ex.num_devices = 1;
  ex.num_args = args.size();
  ex.output_lists = out_list;
  ex.device_complete_events = done;
  check(api_, api_->PJRT_LoadedExecutable_Execute(&ex), "Execute (staged)");
  await_and_destroy(api_, done[0], "execute (staged)");
  t_exec += secs(t0);
  ++n_exec;
  return outs;
}

// ---------------------------------------------------------------- device-resident inputs and outputs
Model::DeviceArrays Model::device_inputs(int n, int e, int n_local, int u) {
  Bucket& b = bucket_for(n, e, n_local, u);
  if (&b != dio_bucket_) {     // input arrays of this bucket: allocated once, written in place by the caller every call
    for (auto*& p : dio_in_) { destroy_buffer(api_, p); p = nullptr; }
    const double up0 = t_up;
    std::vector<int32_t> zi(std::max({b.n_pad, b.e_pad, b.u_pad}), 0);
    std::vector<double> zf(3 * static_cast<size_t>(b.e_pad), 0.0);
    dio_in_[0] = upload(zi.data(), PJRT_Buffer_Type_S32, {b.n_pad});
    dio_in_[1] = upload(zi.data(), PJRT_Buffer_Type_S32, {b.e_pad});
    dio_in_[2] = upload(zi.data(), PJRT_Buffer_Type_S32, {b.e_pad});
    dio_in_[3] = upload_f(zf.data(), {b.e_pad, 3});
    if (b.u_pad > 0) {
      dio_in_[4] = upload(zi.data(), PJRT_Buffer_Type_S32, {b.e_pad});   // uidx
      dio_in_[5] = upload(zi.data(), PJRT_Buffer_Type_S32, {b.u_pad});   // urep
    }
    // The caller writes into these arrays with its own kernels right away: wait until the uploads of the zeros are really
    // on the device. BufferFromHostBuffer only promises that the host array is no longer needed; without this wait the
    // pending copy could land AFTER the caller's kernel and overwrite one input array of the first call with zeros
    // (seen as a wrong first step in about 1 run in 15).
    for (PJRT_Buffer* buf : dio_in_) {
      if (!buf) continue;
      PJRT_Buffer_ReadyEvent_Args r;
      std::memset(&r, 0, sizeof(r));
      r.struct_size = PJRT_Buffer_ReadyEvent_Args_STRUCT_SIZE;
      r.buffer = buf;
      check(api_, api_->PJRT_Buffer_ReadyEvent(&r), "Buffer_ReadyEvent");
      await_and_destroy(api_, r.event, "buffer ready");
    }
    t_up = up0;                // set-up, not a per-step cost
    dio_bucket_ = &b;
  }
  DeviceArrays d;
  d.n_pad = b.n_pad;
  d.e_pad = b.e_pad;
  d.species = device_ptr(dio_in_[0]);
  d.receivers = device_ptr(dio_in_[1]);
  d.senders = device_ptr(dio_in_[2]);
  d.rvec = device_ptr(dio_in_[3]);
  if (b.u_pad > 0) {
    d.u_pad = b.u_pad;
    d.uidx = device_ptr(dio_in_[4]);
    d.urep = device_ptr(dio_in_[5]);
  }
  return d;
}

double Model::device_execute(int n, int e, int n_local, void** e_atom, void** dEdr, int u) {
  Bucket& b = bucket_for(n, e, n_local, u);
  if (&b != dio_bucket_) throw std::runtime_error("racev2: device_execute without device_inputs of the same sizes");
  for (auto*& p : dio_out_) { destroy_buffer(api_, p); p = nullptr; }
  const bool fresh = !b.exe;
  if (!b.exe) compile(b);
  const double exec0 = t_exec, up0 = t_up, down0 = t_down;
  const long n0 = n_exec;
  const int32_t n32 = n, e32 = e, l32 = n_local;
  std::vector<PJRT_Buffer*> args = {dio_in_[0], dio_in_[1], dio_in_[2], dio_in_[3],
                                    upload(&n32, PJRT_Buffer_Type_S32, {}), upload(&e32, PJRT_Buffer_Type_S32, {}),
                                    upload(&l32, PJRT_Buffer_Type_S32, {})};
  if (b.u_pad > 0) {         // shared radial rows: uidx, urep after n_local
    args.push_back(dio_in_[4]);
    args.push_back(dio_in_[5]);
  }
  auto outs = run(b.exe, args, 3);
  for (int k = 4; k < 7; ++k) destroy_buffer(api_, args[k]);
  double et = 0.0;
  download_f(outs[0], &et, 1);
  destroy_buffer(api_, outs[0]);
  dio_out_[0] = outs[1];
  dio_out_[1] = outs[2];
  *e_atom = device_ptr(outs[1]);
  *dEdr = device_ptr(outs[2]);
  if (fresh || !timing_) { t_exec = exec0; t_up = up0; t_down = down0; n_exec = n0; }   // as compute_padded: the compiling call is left out
  return et;
}

void Model::staged_release() {

  for (auto* b : st_graph_) destroy_buffer(api_, b);
  for (auto* b : st_hs_) destroy_buffer(api_, b);
  for (auto& v : st_resbuf_)
    for (auto* b : v) destroy_buffer(api_, b);
  st_resbuf_.clear();
  destroy_buffer(api_, st_a_);
  destroy_buffer(api_, st_cta_);
  destroy_buffer(api_, st_ctrv_);
  destroy_buffer(api_, st_ctadd_);
  destroy_buffer(api_, st_ct_);
  st_graph_.clear();
  st_hs_.clear();
  st_a_ = st_cta_ = st_ctrv_ = st_ctadd_ = st_ct_ = nullptr;
  sb_ = nullptr;
}

int Model::staged_n_pad() const { return sb_ ? sb_->n_pad : 0; }

void Model::staged_begin(int n, int e, int n_local, const int* species, const int* receivers, const int* senders,
                         const double* rvec) {
  staged_release();
  if (staged_.empty()) throw std::runtime_error("racev2: " + dir_ + " has no staged (halo exchange) functions; "
                                                "re-export with --staged-buckets");
  for (auto& b : staged_)
    if (n < b.n_pad && e <= b.e_pad && n_local <= b.k_pad) { sb_ = &b; break; }
  if (!sb_) {
    std::ostringstream ss;
    ss << "racev2: no staged bucket fits " << n << " atoms (" << n_local << " owned) / " << e << " edges (largest "
       << staged_.back().n_pad
       << " / " << staged_.back().e_pad << "); export a larger --staged-buckets entry";
    throw std::runtime_error(ss.str());
  }
  const int np = sb_->n_pad, ep = sb_->e_pad;
  std::vector<int> sp(np, 0), rc(ep, n), sd(ep, n);
  std::vector<double> rv(3 * static_cast<size_t>(ep), 0.0);
  std::copy(species, species + n, sp.begin());
  std::copy(receivers, receivers + e, rc.begin());
  std::copy(senders, senders + e, sd.begin());
  spread_padding_edges(rc, sd, n, np, e);
  std::copy(rvec, rvec + 3 * static_cast<size_t>(e), rv.begin());
  const int32_t n32 = n, e32 = e, l32 = n_local;
  st_graph_ = {upload(sp.data(), PJRT_Buffer_Type_S32, {np}), upload(rc.data(), PJRT_Buffer_Type_S32, {ep}),
               upload(sd.data(), PJRT_Buffer_Type_S32, {ep}), upload_f(rv.data(), {ep, 3}),
               upload(&n32, PJRT_Buffer_Type_S32, {}), upload(&e32, PJRT_Buffer_Type_S32, {}),
               upload(&l32, PJRT_Buffer_Type_S32, {})};
  st_dummy_ = zeros(np, 1);                 // cached, not released per evaluation
  st_hs_.assign(n_layers_ + 1, nullptr);
  st_resbuf_.assign(n_layers_, {});
  st_e_ = e;
  const std::string base = sb_->stem;
  if (!sb_->prelude) {
    sb_->prelude = compile_file(base + "_prelude.mlirbc");
    sb_->prelude_vjp = compile_file(base + "_prelude_vjp.mlirbc");
    for (int i = 0; i < n_layers_; ++i) {
      const std::string li = base + "_layer" + std::to_string(i);
      if (st_res_) {
        sb_->layer_fwdres[i] = compile_file(li + "_fwdres.mlirbc");
        sb_->layer_bwdres[i] = compile_file(li + "_bwdres.mlirbc");
      } else {
        sb_->layer[i] = compile_file(li + ".mlirbc");
        sb_->layer_vjp[i] = compile_file(li + "_vjp.mlirbc");
      }
    }
    if (verbose_) std::fprintf(stderr, "racev2: compiled staged bucket n_pad %d e_pad %d k_pad %d (%d functions%s) for "
                               "%d nodes (%d owned) / %d edges\n", np, ep, sb_->k_pad, 2 + 2 * n_layers_,
                               st_res_ ? ", saved residuals" : "", n, n_local, e);
  }
}

double Model::staged_prelude(std::vector<double>& h0) {
  const size_t np = sb_->n_pad;
  auto outs = run(sb_->prelude, st_graph_, 3);
  h0.resize(np * st_dims_[0]);
  download_f(outs[0], h0.data(), h0.size());
  double e = 0.0;
  download_f(outs[2], &e, 1);
  destroy_buffer(api_, outs[0]);
  destroy_buffer(api_, outs[2]);
  st_a_ = outs[1];                                   // atomic basis stays on the device
  return e;
}

double Model::staged_layer(int i, const double* h_prev, std::vector<double>& h_new) {
  const int64_t np = sb_->n_pad;
  destroy_buffer(api_, st_hs_[i]);
  st_hs_[i] = upload_f(h_prev, {np, st_dims_[i]});
  PJRT_Buffer* hpp = (st_cheb_ && i >= 2) ? st_hs_[i - 1] : st_dummy_;
  std::vector<PJRT_Buffer*> args = {st_hs_[i], hpp, st_a_};
  args.insert(args.end(), st_graph_.begin(), st_graph_.end());
  auto outs = st_res_ ? run(sb_->layer_fwdres[i], args, 2 + st_res_counts_[i]) : run(sb_->layer[i], args, 2);
  if (st_res_) st_resbuf_[i].assign(outs.begin() + 2, outs.end());   // released after the layer's backward
  h_new.resize(static_cast<size_t>(np) * st_dims_[i + 1]);
  download_f(outs[0], h_new.data(), h_new.size());
  double e = 0.0;
  download_f(outs[1], &e, 1);
  destroy_buffer(api_, outs[0]);
  destroy_buffer(api_, outs[1]);
  return e;
}

void Model::staged_layer_vjp(int i, const double* ct_h_new, std::vector<double>& ct_h_prev) {
  const int64_t np = sb_->n_pad, ep = sb_->e_pad;
  const bool use_pp = st_cheb_ && i >= 2;
  PJRT_Buffer* hpp = use_pp ? st_hs_[i - 1] : st_dummy_;
  PJRT_Buffer* ct = upload_f(ct_h_new, {np, st_dims_[i + 1]});
  PJRT_Buffer* add = st_ctadd_ ? st_ctadd_ : zeros(np, st_dims_[i]);
  PJRT_Buffer* cta = st_cta_ ? st_cta_ : zeros(np, st_dim_a_);
  PJRT_Buffer* ctrv = st_ctrv_ ? st_ctrv_ : zeros(ep, 3);
  std::vector<PJRT_Buffer*> args;
  if (st_res_) {
    args = st_resbuf_[i];
  } else {
    args = {st_hs_[i], hpp, st_a_};
    args.insert(args.end(), st_graph_.begin(), st_graph_.end());
  }
  args.insert(args.end(), {ct, add, cta, ctrv});
  auto outs = run(st_res_ ? sb_->layer_bwdres[i] : sb_->layer_vjp[i], args, 4);
  destroy_buffer(api_, ct);
  if (st_res_) {
    for (auto* b : st_resbuf_[i]) destroy_buffer(api_, b);
    st_resbuf_[i].clear();
  }
  destroy_buffer(api_, st_ctadd_);
  destroy_buffer(api_, st_cta_);
  destroy_buffer(api_, st_ctrv_);
  ct_h_prev.resize(static_cast<size_t>(np) * st_dims_[i]);
  download_f(outs[0], ct_h_prev.data(), ct_h_prev.size());
  destroy_buffer(api_, outs[0]);
  if (use_pp) st_ctadd_ = outs[1];          // cotangent of h_{i-1}: added in the vjp of layer i-1
  else { destroy_buffer(api_, outs[1]); st_ctadd_ = nullptr; }
  st_cta_ = outs[2];
  st_ctrv_ = outs[3];
}

// ---------------------------------------------------------------- device-resident staged variant
void* Model::device_ptr(PJRT_Buffer* b) {
  PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args a;
  std::memset(&a, 0, sizeof(a));
  a.struct_size = PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args_STRUCT_SIZE;
  a.buffer = b;
  check(api_, api_->PJRT_Buffer_OpaqueDeviceMemoryDataPointer(&a), "OpaqueDeviceMemoryDataPointer");
  return a.device_memory_ptr;
}

double Model::staged_prelude_dev() {
  auto outs = run(sb_->prelude, st_graph_, 3);
  destroy_buffer(api_, st_hs_[0]);
  st_hs_[0] = outs[0];                               // h_0 stays on the device
  double e = 0.0;
  download_f(outs[2], &e, 1);
  destroy_buffer(api_, outs[2]);
  st_a_ = outs[1];
  return e;
}

double Model::staged_layer_dev(int i) {
  PJRT_Buffer* hpp = (st_cheb_ && i >= 2) ? st_hs_[i - 1] : st_dummy_;
  std::vector<PJRT_Buffer*> args = {st_hs_[i], hpp, st_a_};
  args.insert(args.end(), st_graph_.begin(), st_graph_.end());
  auto outs = st_res_ ? run(sb_->layer_fwdres[i], args, 2 + st_res_counts_[i]) : run(sb_->layer[i], args, 2);
  if (st_res_) st_resbuf_[i].assign(outs.begin() + 2, outs.end());
  destroy_buffer(api_, st_hs_[i + 1]);
  st_hs_[i + 1] = outs[0];                           // h_{i+1} stays on the device
  double e = 0.0;
  download_f(outs[1], &e, 1);
  destroy_buffer(api_, outs[1]);
  return e;
}

void* Model::staged_h_ptr(int i) { return device_ptr(st_hs_[i]); }
void* Model::staged_ct_ptr() { return st_ct_ ? device_ptr(st_ct_) : nullptr; }

void Model::staged_layer_vjp_dev(int i) {
  const int64_t np = sb_->n_pad, ep = sb_->e_pad;
  const bool use_pp = st_cheb_ && i >= 2;
  PJRT_Buffer* hpp = use_pp ? st_hs_[i - 1] : st_dummy_;
  PJRT_Buffer* ct = st_ct_ ? st_ct_ : zeros(np, st_dims_[i + 1]);   // the last layer's output feeds nothing
  PJRT_Buffer* add = st_ctadd_ ? st_ctadd_ : zeros(np, st_dims_[i]);
  PJRT_Buffer* cta = st_cta_ ? st_cta_ : zeros(np, st_dim_a_);
  PJRT_Buffer* ctrv = st_ctrv_ ? st_ctrv_ : zeros(ep, 3);
  std::vector<PJRT_Buffer*> args;
  if (st_res_) {
    args = st_resbuf_[i];
  } else {
    args = {st_hs_[i], hpp, st_a_};
    args.insert(args.end(), st_graph_.begin(), st_graph_.end());
  }
  args.insert(args.end(), {ct, add, cta, ctrv});
  auto outs = run(st_res_ ? sb_->layer_bwdres[i] : sb_->layer_vjp[i], args, 4);
  if (st_res_) {
    for (auto* b : st_resbuf_[i]) destroy_buffer(api_, b);
    st_resbuf_[i].clear();
  }
  destroy_buffer(api_, st_ct_);
  destroy_buffer(api_, st_ctadd_);
  destroy_buffer(api_, st_cta_);
  destroy_buffer(api_, st_ctrv_);
  st_ct_ = outs[0];                                  // cotangent of h_i, to be reverse-exchanged in place
  if (use_pp) st_ctadd_ = outs[1];
  else { destroy_buffer(api_, outs[1]); st_ctadd_ = nullptr; }
  st_cta_ = outs[2];
  st_ctrv_ = outs[3];
}

void Model::staged_finish(std::vector<double>& dEdr) {
  const int64_t np = sb_->n_pad, ep = sb_->e_pad;
  std::vector<PJRT_Buffer*> args = st_graph_;
  args.push_back(st_cta_ ? st_cta_ : zeros(np, st_dim_a_));
  args.push_back(st_ctrv_ ? st_ctrv_ : zeros(ep, 3));
  auto outs = run(sb_->prelude_vjp, args, 1);
  std::vector<double> g(3 * static_cast<size_t>(ep));
  download_f(outs[0], g.data(), g.size());
  destroy_buffer(api_, outs[0]);
  dEdr.assign(g.begin(), g.begin() + 3 * static_cast<size_t>(st_e_));
  staged_release();
}

}  // namespace racev2
