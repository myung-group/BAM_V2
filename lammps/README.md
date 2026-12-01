# Moved: LAMMPS pair styles are in [`integrations/lammps`](../integrations/lammps/README.md)

`pair_style race` (JAX export through PJRT) now lives in `integrations/lammps/` together with `pair_style racev2/torch`,
as a drop-in kit for a stock LAMMPS tree (`install.sh` + `build.sh`). The new `pair_style race` is a superset of the one
that was here: the same input syntax and modes (owner / ghost / halo), plus the custom-kernel exports (edge / node /
radial-MLP FFI libraries, shared radial rows), the graph built on the GPU, and `RACEV2_EV_TO_KCAL`. Its PJRT runtime
(`racev2_pjrt.{h,cpp}`, formerly `racev2_pjrt.cc` here) is shared with the dsMD kit in `integrations/common/pjrt/`.
The previous version of this directory (host-side graph, `test_pjrt.cc`, Cray build script) is in the git history
(last commit that touched it: 0025f4f).
