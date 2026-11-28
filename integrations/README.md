# Drop-in kits: RACE v2 in DeepScaleMD and LAMMPS

Everything needed to run RACE v2 with the final fast kernels (`race_v2/kernels`) inside a **stock** MD code: only the
added files, a 15-line patch for dsMD, and one install script per code. The model side (export, torch conversion, kernel
libraries) stays in this repository.

| kit | for | paths | entry |
|---|---|---|---|
| [`dsmd/`](dsmd/README.md) | DeepScaleMD upstream 8f22b59 | JAX (`mlip_backend: pjrt`) and torch (`mlip_backend: pytorch`, `torch.compile`) | `bash dsmd/install.sh <dsmd_src>`, then the usual CMake build with `-DENABLE_PJRT=ON` |
| [`lammps/`](lammps/README.md) | LAMMPS 22 Jul 2025 | `pair_style race` (JAX export, C++) and `pair_style racev2/torch` (embedded Python), one binary | `bash lammps/install.sh <lammps_src>`, `bash lammps/build.sh <lammps_src> <build_dir>` |

```
integrations/
├── README.md
├── common/pjrt/            PJRT runtime racev2_pjrt.{h,cpp} + PJRT C API / XLA FFI headers (used by both kits)
├── tools/
│   ├── racev2_buckets.py          bucket sizes of a JAX export (--buckets n:e:0:u, BAM_INDEXED_MAX_PRESENT) from a structure
│   ├── export_set_autotune_dir.py re-point the GEMM autotune cache directory of a copied / moved export
│   └── compare_forces.py          float64 check: forces / energy of two force dumps against tolerances
├── dsmd/
│   ├── README.md  install.sh  dsmd_racev2.patch
│   └── files/                     added files, same paths as in the dsMD tree (cmake/, include/racev2/, src/racev2/,
│                                  MLIP_tools/*/adapters/racev2.py, tools/racev2/force_dump_gid.py)
└── lammps/
    ├── README.md  install.sh  build.sh
    ├── src/                       pair_race.{h,cpp}, pair_racev2_torch.{h,cpp}, racev2_lmp_dev.h,
    │                              fix_race_sync.{h,cpp}, race_async.h (optional fix race/sync)  (-> <lammps>/src)
    ├── cuda/racev2_lmp_dev.cu     CUDA helper library of both pair styles: GPU neighbour search, edge selection,
    │                              model inputs, force scatter (built by build.sh, outside LAMMPS)
    ├── python/lmp_racev2.py       Python side of pair_style racev2/torch (on PYTHONPATH)
    ├── examples/in.racev2_jax, in.racev2_torch
    └── tools/dsmd2lammps.py, lmp_dump2forces.py
```

Order of work for a new machine: build the kernel libraries and the models as in [dsmd/README.md](dsmd/README.md)
sections 3-5 (the same export directory and the same torch model folder serve dsMD and LAMMPS), then install one or both
kits. The LAMMPS torch pair style uses the Python part of the dsMD kit (`mlip_convert` of a dsMD tree with the kit
installed); dsMD itself need not be built for it.

Units: dsMD and `racev2/torch` convert eV to kcal/mol with 23.0605, `pair_style race` with CODATA 23.060547830619
(2.07e-6 relative); `RACEV2_EV_TO_KCAL` sets either LAMMPS pair style to the other value.
