RACE v2 PJRT runtime (from https://github.com/myung-group/BAM_V2, `integrations/common/pjrt`; MIT licence).

`racev2_pjrt.{h,cpp}` runs a model exported by `python -m race_v2.export.lammps` (StableHLO) on one GPU through the PJRT C
API of the CUDA plugin of jaxlib (`xla_cuda_plugin.so`, opened with dlopen at run time; nothing of JAX is linked). It also
opens the custom-kernel libraries of the export (`edge_tp_lib` lines of `racev2_lammps_meta.txt`) and registers their XLA FFI
targets before it compiles.

`third_party/` holds the PJRT C API headers (`pjrt_c_api.h`, `pjrt_c_api_ffi_extension.h`) and the XLA FFI headers
(`xla/ffi/api/*.h`); header-only, no XLA build needed. Headers: PJRT C API 0.117; tested with the plugin of jax / jaxlib
0.12.0.1 (`jax-cuda12-plugin`, `jax-cuda12-pjrt`). Use the plugin of the same jaxlib that exported the model.

One copy serves both integrations:
- dsMD: `integrations/dsmd/install.sh` copies it to `third_party/racev2/` (used by `src/racev2/PjrtBackend.cpp`,
  `mlip_backend: pjrt`).
- LAMMPS: `integrations/lammps/install.sh` copies `racev2_pjrt.{h,cpp}` and the two PJRT headers into `src/` (used by
  `pair_style race`).
