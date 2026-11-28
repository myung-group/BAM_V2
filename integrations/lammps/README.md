# RACE v2 in LAMMPS: drop-in kit (JAX and torch pair styles)

Two pair styles for a **stock LAMMPS source tree**, both with the final fast kernels of `race_v2/kernels`:

| pair style | model | how it runs | ranks |
|---|---|---|---|
| `race` (JAX) | StableHLO export of the JAX model (`python -m race_v2.export.lammps`), the same export directory dsMD uses | C++ only: PJRT C API of jaxlib's CUDA plugin; neighbour search, edge selection and model inputs on the GPU (`cuda/racev2_lmp_dev.cu`) | 1 (`mode owner`); several with `mode halo` / `ghost` |
| `racev2/torch` | model folder of dsMD's converter (`mlip_convert racev2 --backend pytorch`) | embedded Python (PKG_PYTHON): the pair style calls the same entry point dsMD calls (`mlip_convert.pytorch_runner`, `race_v2_torch` under `torch.compile`) directly from C++; neighbour search on the GPU with the same CUDA helper | 1 |

Both pair styles (and the optional `fix race/sync`) are added files only: `install.sh` copies them into `<lammps>/src` and
no LAMMPS file is edited. Tested with LAMMPS **22 Jul 2025** (`stable_22Jul2025_update5`), both styles in one binary
(`race` needs `Comm::forward_comm(Pair *, int size)`, which 29 Aug 2024 lacks; `install.sh` checks it).

Neither pair style asks LAMMPS for a neighbour list in the default 1-rank mode: at every reneighbouring (LAMMPS still
decides when, `neigh_modify every 10 ...`, and still builds the ghost atoms with cutoff + skin) the local + ghost positions
go to the GPU once and `librv2lmpdev` finds the candidate pairs (cutoff + skin) with a cell list (count, scan, write;
ascending neighbour index per centre). Every step only the positions go to the GPU and the edges within the model cutoff
are selected there. The candidate set is the one the LAMMPS full list would give (same `r^2 <= (rc + skin)^2` test, built
with `-fmad=false`); only the edge order differs (summation order, i.e. rounding).

```
per reneighbouring                          per step
LAMMPS: exchange, borders, sort (no list)   host -> GPU: x (nall x 3)
host -> GPU: x, owner of each ghost         GPU: edges r < rc from the candidates (stream compaction), shared radial rows,
GPU: cell list -> candidates (rc + skin)         model inputs -> model (PJRT / torch.compile) -> forces, virial
                                            GPU -> host: forces of the owned atoms
```

## Files

| file | content |
|---|---|
| `install.sh` | copies the pair style files into `<lammps>/src` (`--jax`, `--torch`, default both; `--check`, `--force`, `--remove`) |
| `build.sh` | helper library (nvcc) + LAMMPS CMake build with the options below |
| `src/pair_race.{h,cpp}` | `pair_style race` (+ `../common/pjrt/`: PJRT runtime `racev2_pjrt.{h,cpp}`, `third_party/pjrt_c_api*.h`) |
| `src/pair_racev2_torch.{h,cpp}` | `pair_style racev2/torch` |
| `src/racev2_lmp_dev.h`, `cuda/racev2_lmp_dev.cu` | CUDA helper of both pair styles (GPU neighbour search, edge selection, shared radial rows, model inputs, force scatter), built as `librv2lmpdev.so` outside the LAMMPS build so that LAMMPS needs no CUDA language support |
| `src/fix_race_sync.{h,cpp}`, `src/race_async.h` | optional `fix race/sync` (section 4) |
| `python/lmp_racev2.py` | Python side of `racev2/torch` (model load, edge selection / order, forces) |
| `examples/in.racev2_jax`, `examples/in.racev2_torch` | NVT MD (`-var mode md`) or the forces of the initial configuration (`-var mode gate`) |
| `tools/dsmd2lammps.py` | dsMD system (`.xyz/.top/.box`) -> LAMMPS data file + element / atomic-number lists |
| `tools/lmp_dump2forces.py` | gate dump -> dsMD force-dump format for `../tools/compare_forces.py` |

## Prerequisites

- Both pair styles: CUDA toolkit (nvcc; tested 12.8, `sm_90`) for `librv2lmpdev.so`, an MPI C++ compiler (tested HPC-X
  2.21.2) or none, CMake.
- `pair_style race`: at run time the JAX environment that made the export (its `xla_cuda_plugin.so` and `nvidia/*/lib`).
- `pair_style racev2/torch`: the torch environment of the dsMD kit (torch 2.9.1+cu128, `cuequivariance-torch` 0.9.1,
  triton), and on `PYTHONPATH`: `integrations/lammps/python`, `<BAM_V2>/race_v2_torch`, and `MLIP_tools` of a dsMD tree
  **with the dsMD kit installed** (`bash ../dsmd/install.sh <dsmd>`; only its Python part is used, dsMD need not be built).
- Models: exactly as for dsMD ([../dsmd/README.md](../dsmd/README.md) sections 3-5: kernel libraries, JAX export with
  buckets from `../tools/racev2_buckets.py`, torch model folder).

## 1. Install and build

```bash
cp -r <lammps-22Jul2025> lammps          # or git clone -b stable_22Jul2025_update5 https://github.com/lammps/lammps.git
bash <BAM_V2>/integrations/lammps/install.sh lammps              # both styles; --jax / --torch for one
PYTHON=<torch env>/bin/python CUDA_ARCH=90 bash <BAM_V2>/integrations/lammps/build.sh lammps lammps/build-racev2
# -> lammps/build-racev2/lmp_racev2 (+ racev2/librv2lmpdev.so, found through the binary's rpath)
```

`install.sh` is safe to run again; it refuses a tree that is not LAMMPS or a version without the needed API, and files that
exist with other contents (e.g. the older `pair_style race` of BAM_V2's former `lammps/` directory: `--force` replaces them).
What `build.sh` does (for a custom build: other packages via `CMAKE_EXTRA="-D PKG_..."`, `OPENMP=1` adds the OPENMP package,
see section 5):

```bash
nvcc -O3 -std=c++17 -arch=sm_90 -fmad=false -Xcompiler -fPIC -shared -I integrations/lammps/src \
     -o $BUILD/racev2/librv2lmpdev.so integrations/lammps/cuda/racev2_lmp_dev.cu -lcudart          # both pair styles
cmake -S lammps/cmake -B $BUILD -D CMAKE_BUILD_TYPE=Release -D CMAKE_CXX_STANDARD=17 -D LAMMPS_MACHINE=racev2 \
  -D BUILD_OMP=on -D BUILD_MPI=on -D CMAKE_CXX_COMPILER=mpicxx -D CMAKE_C_COMPILER=mpicc \
  -D CMAKE_CXX_STANDARD_LIBRARIES="-L$BUILD/racev2 -lrv2lmpdev -L$CUDA_HOME/lib64 -lcudart -ldl" \
  -D CMAKE_EXE_LINKER_FLAGS="-Wl,-rpath,$BUILD/racev2 -Wl,-rpath,$CUDA_HOME/lib64" \
  -D PKG_PYTHON=on -D Python_EXECUTABLE=<torch env>/bin/python -D WITH_CURL=off                    # racev2/torch only
cmake --build $BUILD -j 16
```

`PKG_PYTHON` is needed because `pair_racev2_torch.cpp` includes `Python.h` and links libpython; a JAX-only build
(`install.sh --jax`) needs neither Python nor PKG_PYTHON. `WITH_CURL=off` avoids a link clash of the system libcurl with the
OpenSSL of a conda environment.

## 2. Run: pair_style race (JAX)

```
pair_style race <xla_cuda_plugin.so> <export dir> [gpu auto|<index>] [mode auto|owner|ghost|halo]
pair_coeff * * <element of type 1> <element of type 2> ...
```

```bash
SP=<bam_v2 env>/lib/python3.12/site-packages
export LD_LIBRARY_PATH=$(ls -d $SP/nvidia/*/lib | tr '\n' ':')$LD_LIBRARY_PATH     # the plugin's CUDA libraries first
export RACEV2_PREALLOCATE=1 NVIDIA_TF32_OVERRIDE=0
python integrations/lammps/tools/dsmd2lammps.py <dsmd system prefix> water.data        # or any LAMMPS data file
mpirun -np 1 -x LD_LIBRARY_PATH -x RACEV2_PREALLOCATE -x NVIDIA_TF32_OVERRIDE lmp_racev2 -in integrations/lammps/examples/in.racev2_jax \
  -var data water.data -var export <export dir> -var plugin $SP/jax_plugins/xla_cuda12/xla_cuda_plugin.so -var elems "H O" -var dt 0.5
```

- Requirements: `units real` or `metal`, `newton on`, `atom_modify map array|yes`, `neighbor <skin> bin` (the example: skin
  1 Å, rebuild every 10 steps, as dsMD; edges within the model cutoff are selected on the GPU every step).
- `mode owner` (1 rank): periodic graph of the owned atoms, fastest. Several ranks: `mode halo` (export with
  `--staged-buckets`: per-layer halo exchange through LAMMPS forward / reverse communication) or `mode ghost`.
- Environment: `RACEV2_PREALLOCATE=1` (XLA memory pool up front; one rank per GPU), `RACEV2_MEM_FRACTION`,
  `RACEV2_LMP_GPU_NEIGH` (default 1: GPU neighbour search in mode owner, no LAMMPS list; `0`: the LAMMPS full
  list; modes halo / ghost always use the LAMMPS list), `RACEV2_LMP_NEIGH_SORTJ` (default 1: candidates in ascending neighbour index per centre; `0`: cell
  stencil order, measured 0.5-0.8 ms/step slower at 12,000 atoms), `RACEV2_LMP_DEVICE=0` (graph arrays through the host,
  debugging), `RACEV2_LMP_EDGE_ORDER=center|cellpair` (default center = candidate order), `RACEV2_LMP_POOL_KEEP` (default 1),
  `RACEV2_TIMING=1` (time split), `RACEV2_EV_TO_KCAL` (units real, see below).

## 3. Run: pair_style racev2/torch

```
pair_style racev2/torch <model folder> [order il128|center] [device N]
pair_coeff * * <atomic number of type 1> <atomic number of type 2> ...
```

```bash
export PYTHONPATH=<BAM_V2>/integrations/lammps/python:<BAM_V2>/race_v2_torch:<dsmd>/MLIP_tools
export NVIDIA_TF32_OVERRIDE=0 TORCHINDUCTOR_CACHE_DIR=<scratch>/inductor TRITON_CACHE_DIR=<scratch>/triton \
       CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR=<scratch>/nvrtc RACEV2_KERNELS_CACHE=<the torch kernel cache of build_kernels>
mpirun -np 1 -x PYTHONPATH -x NVIDIA_TF32_OVERRIDE -x TORCHINDUCTOR_CACHE_DIR -x TRITON_CACHE_DIR -x CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR \
  -x RACEV2_KERNELS_CACHE lmp_racev2 -in integrations/lammps/examples/in.racev2_torch \
  -var data water.data -var model <model folder> -var z "1 8" -var dt 0.5
```

- 1 MPI rank (periodic images as edge shifts), `units real` or `metal`, `newton on`, `atom_modify map array`.
- `lmp_racev2.py` sets `RACEV2_TORCH_COMPILE=1` unless it is set (`0`: eager, slow). The `RACEV2_TORCH_*` knobs of
  [docs/dsmd_speedup.md](../../docs/dsmd_speedup.md) apply unchanged (same adapter). The first run compiles for minutes.
- `LMP_RACEV2_DIRECT` (default 1): `lmp_racev2.prepare()` builds the model inputs, the pair style calls
  `PyTorchModel.run` itself (the call shape of dsMD's `PyTorchModelRunner.cpp`) and `lmp_racev2.after()` takes the outputs.
  `0` lets the Python helper call the model: measured 7-10 ms/step slower at LPSC 3,328 atoms (host-bound size; cause not
  identified, a Python frame below `run()` alone reproduces it in dsMD too).
- `LMP_RACEV2_GPU_NEIGH` (default 1: CUDA cell list of `librv2lmpdev`; `py`: the same candidates from torch ops; `0`: the
  LAMMPS full list), `LMP_RACEV2_ORDER_PRE` (default 1: the il128 order is applied to the candidates once per reneighbouring,
  every step keeps it by stable compaction), `LMP_RACEV2_CUE_DEFAULT` (default 1: `CUEQUIVARIANCE_OPS_U1D_ALGOS` handled as
  dsMD's LibTorch backend does).
- `LMP_RACEV2_TIMING=1`: time split of the helper at the end. The example ends with `quit 0`, which skips the slow
  shutdown of the torch inductor worker processes.

## 4. Optional: fix race/sync

```
fix             2 all langevin 300.0 300.0 100.0 48279
fix             3 all race/sync          # last fix with post_force (examples: -var sync 1)
```

On steps without energy / virial output the pair style returns before the forces are on the host (JAX: model execution and
force download on a worker thread; torch: non-blocking copy + CUDA event), the `post_force` fixes defined before
`race/sync` (allowed: `langevin` without `gjf`, `addforce`) run on the CPU meanwhile, and `race/sync` waits and adds the
forces before `final_integrate`. Any other `post_force` fix before or after it keeps the pair style synchronous (warning).
Owner mode (1 rank) only. The result is the same up to the order of two additions per atom (float64 check: same size of
run-to-run difference as two synchronous runs). **Measured: no gain** (within run-to-run noise at water 3,000 / 12,000 and
LPSC 3,328 / 17,836 atoms; the CPU work it can hide is only the Langevin step, about 0.4 ms at 12,000 atoms), so the
examples do not use it. `RACEV2_LMP_ASYNC=0` / `LMP_RACEV2_ASYNC=0` switch it off without editing the input.

## 5. Optional: OPENMP neighbour lists

Only for the paths that still use a LAMMPS neighbour list (`RACEV2_LMP_GPU_NEIGH=0` / `LMP_RACEV2_GPU_NEIGH=0`, or
`pair_style race` in mode halo / ghost): build with `OPENMP=1 bash build.sh ...` (stock `PKG_OPENMP`) and run with
`-pk omp <threads>` (e.g. `-pk omp 16`; with `OMP_NUM_THREADS` to match), which builds the list with threads. Measured
with the LAMMPS list (1 rank, water 12,000 atoms, JAX): neighbour time 4.4 -> 0.3 ms/step, step 156.4 -> 152.5 ms. The
default GPU neighbour search does not need it.

## 6. Units (eV -> kcal/mol)

With `units real` the two pair styles use different constants by default, kept from their measured versions:

| | default | relative to dsMD |
|---|---|---|
| `pair_style race` | 23.060547830619 (CODATA 2018) | + 2.07e-6 |
| `pair_style racev2/torch`, dsMD | 23.0605 | 0 |

Energies, forces and virials differ by that factor (2.07e-6 relative: above a 1e-8 force check, far below the model error).
Choose one constant for both: at run time `RACEV2_EV_TO_KCAL=<value>` (both pair styles read it; the log prints the value
used), or at compile time `-D CMAKE_CXX_FLAGS=-DRACEV2_EV_TO_KCAL_DEFAULT=<value>`. `units metal` uses eV directly.

## 7. Float64 check

With a float64 export / float64 model folder (as in [../dsmd/README.md](../dsmd/README.md) section 7):

```bash
# in run_jax/: forces of the initial configuration in dsMD's constant
RACEV2_EV_TO_KCAL=23.0605 RACEV2_PREALLOCATE=0 mpirun -np 1 ... lmp_racev2 -in .../in.racev2_jax -var mode gate -var data ... (as above)
python integrations/lammps/tools/lmp_dump2forces.py forces.dump energy0.txt forces        # -> forces.rank0 (gid = id - 1)
# in run_torch/: the same with in.racev2_torch -var mode gate
python integrations/tools/compare_forces.py --tol-f 1e-8 --tol-e 1e-10 run_jax/forces run_torch/forces
```

`dsmd2lammps.py` numbers the atoms in xyz order, so the dumps also compare 1:1 with a dsMD dump of the same system
(`force_dump_gid.py`). Measured with this kit on a fresh stock LAMMPS (f64, run 0, against the dsMD JAX reference): water 3,000 / LPSC 3,328
atoms, `race` max|dF| 6.2e-12 / 3.3e-12 kcal/mol/Å, `racev2/torch` 6.1e-12 / 3.3e-12, |dE| rel ≤ 5.9e-14 (`race` with
`RACEV2_EV_TO_KCAL=23.0605`; with the CODATA default the same after rescaling by `--scale`). LAMMPS is about 10x further
from dsMD than dsMD's own paths are from each other (1e-13), most likely because its atom order and ghost coordinates (x + box) round
differently; both are far inside the 1e-8 tolerance.

## 8. Speed and limits

- Same GPU work as dsMD per step; with the default GPU neighbour search LAMMPS adds only CPU integration and a force
  copy per step. Measured with this kit on a fresh stock LAMMPS and a fresh stock dsMD + dsMD kit in the same job (GH200,
  f32, TF32 off, 1 rank, ms/step, mean of 2 interleaved rounds):

  | system | `race` | dsMD JAX | `racev2/torch` | dsMD torch.compile |
  |---|---|---|---|---|
  | water 12,000 atoms | 143.6 | 143.2 | 157.5 | 157.0 |
  | LPSC 3,328 atoms | 28.4 | 28.6 | 37.5 | 36.0 |
- `racev2/torch`: 1 rank only; no per-atom energy / virial. `race`: per-atom energies (not in mode halo), no per-atom
  virial; mode halo runs the graph arrays through the host.
- The custom kernels are inference-only and were tuned / tested on `sm_90`.
