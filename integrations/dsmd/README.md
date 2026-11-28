# RACE v2 in DeepScaleMD (dsMD): drop-in kit

This kit adds RACE v2 to a **stock DeepScaleMD source tree** with the final fast kernels, on two paths:

| path | dsMD input | model | what runs per MD step |
|---|---|---|---|
| JAX (PJRT) | `mlip_backend: pjrt` | a StableHLO export of the JAX model (`python -m race_v2.export.lammps`) | the compiled XLA executable through the PJRT C API of jaxlib's CUDA plugin, with the custom CUDA kernels of `race_v2/kernels` as XLA FFI targets; no Python |
| torch | `mlip_backend: pytorch` | a model folder of dsMD's converter (`mlip_convert racev2 --backend pytorch`) | `race_v2_torch` under `torch.compile` in dsMD's embedded Python, with the same kernels as torch custom ops |

Tested on DeepScaleMD upstream commit **8f22b59** (GH200, CUDA 12.8, HPC-X 2.21.2). Kernel knobs and the measured speed:
[docs/dsmd_speedup.md](../../docs/dsmd_speedup.md).

## What the kit changes in dsMD

Everything lives in added files; 15 lines change in 4 existing files (`dsmd_racev2.patch`, `patch -p1` / `git apply` format):

| existing file | change |
|---|---|
| `CMakeLists.txt` | `include(cmake/racev2.cmake)` after the LibTorch backend block |
| `src/MLIPBackendFactory.cpp` | `#include "racev2/BackendHooks.h"`; `racev2_hooks::validate()` (accepts `mlip_backend: pjrt`) and `racev2_hooks::create()` (builds the backend) under `#ifdef DSMD_WITH_RACEV2` |
| `MLIP_tools/mlip_convert/adapters/__init__.py` | import + `**RACEV2_BUILDERS` in the registry (converter arch `racev2`, `racev2_script`) |
| `MLIP_tools/mlip_python/adapters/__init__.py` | import + `**RACEV2_ADAPTERS` (ASE mode) |

Added files (`files/`, copied to the same paths; `third_party/racev2/` comes from `../common/pjrt`):

| file | content |
|---|---|
| `cmake/racev2.cmake` | option `ENABLE_PJRT`, the sources below, `DSMD_WITH_RACEV2` / `DSMD_WITH_PJRT` |
| `include/racev2/BackendHooks.h`, `src/racev2/BackendHooks.cpp` | `validate()`, `create()`: CUDA pool keep, TorchScript options, backend construction, edge-order wrapper |
| `include/racev2/EdgeOrderBackend.h`, `src/racev2/EdgeOrderBackend.cpp` | wrapper backend: edge reorder on the device before the model, `DSMD_MLIP_FORCE_DUMP`, `DSMD_MLIP_TIMING`; forwards every other virtual |
| `include/racev2/EdgeReorder.cuh`, `src/racev2/EdgeReorder.cu` | device edge orders `cellpair`, `il<B>` |
| `include/racev2/Pjrt*.h`, `src/racev2/Pjrt*.{cpp,cu}` | PJRT backend, device I/O + shared radial rows, halo exchange as XLA FFI |
| `src/racev2/TorchJitOptions.cpp` | `DSMD_JIT_OPTIMIZE=0` (TorchScript models) |
| `third_party/racev2/` | PJRT runtime `racev2_pjrt.{h,cpp}`, PJRT C API and XLA FFI headers |
| `MLIP_tools/mlip_convert/adapters/racev2.py`, `MLIP_tools/mlip_python/adapters/racev2.py` | converter / ASE adapters of `race_v2_torch` |
| `tools/racev2/force_dump_gid.py` | backend force dump -> `<gid> fx fy fz` files (f64 checks) |

## Prerequisites

- What stock dsMD needs for a CUDA build with LibTorch: CUDA (tested 12.8), CMake, an MPI with CUDA-aware UCX and
  `MPI_THREAD_MULTIPLE` (tested HPC-X 2.21.2, `ucx/mt`), dsDecompX, FFTW3, and a Python environment with PyTorch
  (tested torch 2.9.1+cu128, Python 3.11) whose libtorch dsMD links and whose interpreter it embeds.
- torch path, in that environment: `cuequivariance-torch` and `cuequivariance-ops-torch-cu12` (0.9.1, the last release
  that installs with torch 2.9), `triton` (ships with torch), `scipy` (only for `force_dump_gid.py`); BAM_V2's
  `race_v2_torch` on `PYTHONPATH` (`<BAM_V2>/race_v2_torch`).
- JAX path: a second environment with BAM_V2 installed (`pip install -e <BAM_V2>`; tested jax / jaxlib 0.12.0.1 with
  `jax-cuda12-plugin`, `cuequivariance-jax` 0.13). dsMD loads that jaxlib's `xla_cuda_plugin.so` at run time; nothing of
  JAX is linked.
- `nvcc` on the GPU node for the kernel libraries (built once, cached; tested `sm_90`).

## 1. Install into the dsMD source

```bash
git clone <DeepScaleMD repository> dsmd && git -C dsmd checkout 8f22b59      # or any copy of that tree
bash <BAM_V2>/integrations/dsmd/install.sh dsmd                               # --check: dry run
```

`install.sh` copies the added files, applies the patch and checks the result. Running it again does nothing. It refuses
(without writing anything) when the patch neither applies nor is already applied (another dsMD version, local edits in
the 4 files), and when an added file exists with other contents (`--force` replaces it). On another dsMD version: apply
the 15 lines of `dsmd_racev2.patch` by hand (each is commented), then run `install.sh` again for the files.

## 2. Build

The usual dsMD CUDA + LibTorch configuration plus `-DENABLE_PJRT=ON`:

```bash
TORCH_PY=<torch env>/bin/python
cmake -S dsmd -B dsmd/build -DCMAKE_BUILD_TYPE=Release -DBACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=90 -DTORCH_CUDA_ARCH_LIST=9.0 \
  -DDSDECOMPX_DIR=<dsDecompX install>/lib64/cmake/dsDecompX \
  -DENABLE_PYTHON=ON -DPython3_EXECUTABLE=$TORCH_PY -DENABLE_LIBTORCH=ON -DLIBTORCH_PYTHON=$TORCH_PY \
  -DENABLE_PJRT=ON \
  -DFFTW3_INCLUDE_DIR=<fftw>/include -DFFTW3_LIBRARY=<fftw>/lib/libfftw3.so -DFFTW3_OMP_LIBRARY=<fftw>/lib/libfftw3_omp.so
cmake --build dsmd/build -j 16        # -> dsmd/build/bin/dsMD
```

The configure step prints `RACE v2 backend hooks enabled` and `PJRT MLIP backend enabled`. Without `-DENABLE_PJRT=ON` the
torch path still works (`mlip_backend: pjrt` then stops with a message). `ENABLE_PJRT` needs `ENABLE_LIBTORCH=ON`.

## 3. Kernel libraries (once per machine, on a GPU node)

```bash
# JAX (bam_v2 env): the radial MLP library; the edge / node kernels are built at export time
python -m race_v2.kernels.radial_mlp.build
# torch (torch env, PYTHONPATH=<BAM_V2>/race_v2_torch)
python -m race_v2_torch.build_kernels
```

Caches: `BAM_EDGE_TP_CACHE` / `BAM_RADIAL_CACHE` (JAX, default `~/.cache/race_v2/edge_tp`) and `RACEV2_KERNELS_CACHE` (torch,
default `~/.cache/race_v2/torch_kernels`); point them at a scratch directory when the home file system is small. `NVCC` or
`CUDA_HOME` if nvcc is not on `PATH`. An export copies the libraries it uses into the export directory.

## 4. JAX path

**Bucket sizes.** The export is compiled for padded sizes `n_pad:e_pad:0:u_pad` (atoms, edges, owned atoms for halo
exports, shared radial rows). Get them from a structure of the system:

```bash
python <BAM_V2>/integrations/tools/racev2_buckets.py system.extxyz      # or a dsMD prefix <name> with <name>.xyz + <name>.box
# water 3,000 atoms -> BAM_INDEXED_MAX_PRESENT=2 ... --buckets 3061:436789:0:315881
```

**Export** (bam_v2 env, GPU node; one command per system size, several `--buckets` allowed):

```bash
E=$PWD/nx1r_w1000_f32
BAM_HALO_FFI=0 BAM_NODE_FAST=1 BAM_INDEXED_LINEAR=tiles BAM_INDEXED_MAX_PRESENT=2 BAM_EDGE_TP=csr \
XLA_FLAGS=--xla_gpu_per_fusion_autotune_cache_dir=$E/autotune_cache \
python -m race_v2.export.lammps nx1r.json --ckpt nx1r_ft_final.pkl --out $E --backend cue --dtype float32 \
  --matmul-precision highest --buckets 3061:436789:0:315881
```

- `--dtype float64` for accuracy checks, `float32` for production (TF32 off: `NVIDIA_TF32_OVERRIDE=0`).
- `XLA_FLAGS=...autotune_cache_dir` is stored as an **absolute path** in `compile_options.pb`. dsMD's XLA compile reads and
  fills that directory (GEMM autotuning results), so later runs start faster and use the tuned GEMMs. Moving / copying an
  export: `python integrations/tools/export_set_autotune_dir.py <new export dir>` (JAX env, `JAX_PLATFORMS=cpu`). The
  measured numbers used a cache made once with `--xla_gpu_exhaustive_tiling_search=true` added to `XLA_FLAGS`.
- The same export runs in LAMMPS (`pair_style race`, [../lammps/README.md](../lammps/README.md)).
- Multi-rank (halo, one cutoff of ghosts, per-layer exchange): `BAM_HALO_FFI=1` and per-rank buckets with `k_pad`; see
  [docs/dsmd_speedup.md](../../docs/dsmd_speedup.md).

**Run.**

```yaml
# input.yaml (excerpt)
force_calculation:
  mode: mlip
mlip_backend: pjrt
mlip_model: "/path/to/nx1r_w1000_f32"
```

```bash
SP=<bam_v2 env>/lib/python3.12/site-packages
export DSMD_PJRT_PLUGIN=$SP/jax_plugins/xla_cuda12/xla_cuda_plugin.so
export LD_LIBRARY_PATH=$(ls -d $SP/nvidia/*/lib | tr '\n' ':')$LD_LIBRARY_PATH      # the plugin's CUDA libraries first
export RACEV2_PREALLOCATE=1 NVIDIA_TF32_OVERRIDE=0
mpirun -np 1 -x LD_LIBRARY_PATH -x DSMD_PJRT_PLUGIN -x RACEV2_PREALLOCATE -x NVIDIA_TF32_OVERRIDE dsmd/build/bin/dsMD input.yaml
```

## 5. torch path

```bash
export PYTHONPATH=<BAM_V2>/race_v2_torch:<dsmd>/MLIP_tools          # torch env
python -m race_v2_torch.convert --ckpt nx1r_ft_final.pkl --out nx1r_ft_final.pt                       # JAX checkpoint -> torch (no JAX)
python -m mlip_convert racev2 --model nx1r_ft_final.pt --backend pytorch --accel cueq --dtype float32 --device cuda -o nx1r_torch_f32
#   --dtype float64 for checks; --layer-exchange for multi-rank layer exchange
```

```yaml
mlip_backend: pytorch
mlip_model: "/path/to/nx1r_torch_f32"
advanced:
  tf32: false
```

```bash
export RACEV2_TORCH_COMPILE=1 DSMD_EDGE_ORDER=il128 NVIDIA_TF32_OVERRIDE=0     # torch.compile path; il128 = the measured setting
export TORCHINDUCTOR_CACHE_DIR=<scratch>/inductor TRITON_CACHE_DIR=<scratch>/triton CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR=<scratch>/nvrtc
export RACEV2_KERNELS_CACHE=<the cache of step 3, if not the default>
mpirun -np 1 -x PYTHONPATH -x RACEV2_TORCH_COMPILE -x DSMD_EDGE_ORDER -x NVIDIA_TF32_OVERRIDE -x TORCHINDUCTOR_CACHE_DIR \
  -x TRITON_CACHE_DIR -x CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR -x RACEV2_KERNELS_CACHE dsmd/build/bin/dsMD input.yaml
```

The first run compiles (minutes); the caches make later runs start fast. Without `RACEV2_TORCH_COMPILE=1` the model runs
eagerly (much slower). The `torch.compile` knobs (`RACEV2_TORCH_*`) and their defaults are in
[docs/dsmd_speedup.md](../../docs/dsmd_speedup.md).

## 6. Environment knobs of the dsMD side

| variable | default | meaning |
|---|---|---|
| `DSMD_EDGE_ORDER` | `cellpair` for RACE v2 models (pjrt, or a folder with `model_family racev2`), else `center` | edge order the model sees, applied on the device by the wrapper backend: `center` (dsMD's), `cellpair`, `il<B>` (e.g. `il128`) |
| `DSMD_CUDA_POOL_KEEP` | `1` | keep freed memory in the default CUDA memory pool (release threshold max) |
| `RACEV2_PREALLOCATE` | off | `1`: XLA preallocates its GPU memory pool (faster; use it for one rank per GPU) |
| `RACEV2_MEM_FRACTION` | XLA default | fraction of the GPU for XLA (two ranks on one GPU: 0.45 each) |
| `DSMD_PJRT_PLUGIN` | (required for pjrt) | `xla_cuda_plugin.so` of the jaxlib that exported the model |
| `DSMD_PJRT_LAYER_EXCHANGE` | on when the export has staged functions | `0`: plain ghost path |
| `DSMD_PJRT_DEVICE_IO` | `1` | `0`: model inputs / outputs through host memory (debugging) |
| `DSMD_PJRT_TIMING`, `DSMD_MLIP_TIMING` | off | `1`: time split of the PJRT backend / of reorder + backend (synchronising) |
| `DSMD_MLIP_FORCE_DUMP=<prefix>` | off | positions + model forces of the first energy call -> `<prefix>.xyzf.rank<r>` |
| `DSMD_JIT_OPTIMIZE` | on | `0`: TorchScript graph executor without re-profiling (TorchScript models only) |

## 7. Float64 check (recommended after installing)

Run one step of the same configuration with a float64 JAX export and a float64 torch folder, dump the model forces and
compare (forces within 1e-8 kcal/mol/Å, energies within 1e-10 relative):

```bash
# input.yaml: total_steps: 1, thermostat: "none", output_freq: 1, mlip_backend / mlip_model as above (float64 model)
DSMD_MLIP_FORCE_DUMP=$PWD/forces RACEV2_PREALLOCATE=0 mpirun -np 1 ... dsMD input.yaml       # in run_jax/ and run_torch/
python dsmd/tools/racev2/force_dump_gid.py run_jax/forces run_jax/input.yaml                    # -> run_jax/forces.rank0
python dsmd/tools/racev2/force_dump_gid.py run_torch/forces run_torch/input.yaml
python <BAM_V2>/integrations/tools/compare_forces.py --tol-f 1e-8 --tol-e 1e-10 run_jax/forces run_torch/forces
```

`force_dump_gid.py` matches the dumped atoms to the run's step-0 trajectory by position (global ids) and adds ghost forces
to their owners; `compare_forces.py` exits 1 when a tolerance is exceeded. Measured with this kit on a fresh stock tree
(water 3,000 and LPSC 3,328 atoms, f64, 1 rank, against the JAX reference of the development tree): JAX max|dF| 2.0e-13 /
1.1e-13 kcal/mol/Å with |dE| = 0, torch.compile 5.6e-13 / 2.0e-13 with |dE| rel ≤ 5.9e-14.

Measured with this kit (fresh stock tree, GH200, f32, TF32 off, 1 rank, mean of 2 interleaved rounds, ms/step): water
12,000 atoms JAX 143.2, torch.compile 156.5; LPSC 17,836 atoms JAX 127.1, torch.compile 137.5 (exports and the torch
model folder made from this repository with the commands above). The f64 gates above also pass for torch layer exchange
and JAX halo on 2 ranks.

## 8. Known limits

- Tested on dsMD 8f22b59 only. `EdgeOrderBackend` wraps every backend and forwards each `MLIPBackend` virtual by hand: a
  virtual that a later dsMD adds to `include/MLIPBackend.h` must be forwarded in `include/racev2/EdgeOrderBackend.h` too,
  otherwise the base default is used silently for wrapped backends.
- The custom kernels are inference-only (first derivatives: forces, virial) and were tuned / tested on `sm_90` (GH200).
- Units: dsMD converts eV to kcal/mol with 23.0605. LAMMPS `pair_style race` uses CODATA 23.060547830619 by default
  (relative difference 2.07e-6); see [../lammps/README.md](../lammps/README.md).
- The JAX export is compiled for fixed buckets: a graph larger than every bucket stops the run with
  `racev2: no exported bucket fits ...`. The torch path has no buckets.
- 2-rank modes (JAX halo FFI, torch layer exchange) were gated on the development tree of this kit (same files); the kit
  verification itself ran 1 rank.
