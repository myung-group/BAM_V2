# Fast inference for DeepScaleMD (dsMD): custom CUDA kernels, knobs and export

RACE v2.1 runs in DeepScaleMD either as a JAX export (StableHLO + PJRT, `race_v2/export/lammps.py`) or as the PyTorch port
under `torch.compile` (`race_v2_torch`, called by the dsMD `racev2` adapter). Both paths use the same custom CUDA kernels,
generated from one source tree, `race_v2/kernels/`:

| kernel | source | what it does |
|---|---|---|
| `edge_tp` | `edge_tp/gen.py`, `common.cuh` (generator) | receiver-CSR edge tensor product (gather, product, segment sum in one kernel; fwd + bwd); output per degree (`lsplit`) or one array (`seg`); shared radial rows (weight index, pair-rows-first backward) |
| `node_tp` | `node_tp/gen.py` | channelwise node products of the bilinear update on per-degree blocks |
| `radial_mlp` | `radial_mlp/radial_mlp.cu` | fused hidden radial MLP (fwd / bwd) and the input gradient of the last radial layer with a fixed cuBLASLt algorithm |

The JAX path binds them through XLA FFI handlers, the torch path through their C ABI launchers (built with
`-DRV2_NO_XLA_FFI`) as `torch.library.custom_op`s.

**The custom kernels are inference-only: they have first derivatives (forces, stress) but no second derivatives.**
Training with a force / stress loss differentiates the forces once more, so `race_v2.training` refuses
`BAM_EDGE_TP=csr` (`require_first_order_context`), and every torch custom op raises on a double backward. Train with the
default `BAM_EDGE_TP=cue` (cuEquivariance) and export with `csr`.

Drop-in kits that add both paths to a stock DeepScaleMD or LAMMPS source tree (install script, build, run, float64 check):
[integrations/README.md](../integrations/README.md).

## Building the libraries

Libraries are built on first use (JAX) or by one command (torch) on a GPU node with nvcc (developed with CUDA 12.8,
`-arch=sm_90a`, GH200), and cached by the hash of source + flags. They are never written into the source tree.

| path | cache directory | build |
|---|---|---|
| JAX | `BAM_EDGE_TP_CACHE` (radial: `BAM_RADIAL_CACHE`), default `~/.cache/race_v2/edge_tp` | automatic at export time; `python -m race_v2.kernels.radial_mlp.build` |
| torch | `RACEV2_KERNELS_CACHE`, default `~/.cache/race_v2/torch_kernels` | `python -m race_v2_torch.build_kernels [--force]` |

Kernel sources for the torch path: `RACEV2_KERNELS` (default `<repo>/race_v2/kernels`); `RACEV2_EDGE_TP_SRC` /
`RACEV2_EDGE_TP_CACHE` override the edge kernels of `edge_tp_csr.py` only. Set `NVCC` (or `CUDA_HOME`) if nvcc is not on
`PATH`. On a cluster with a small home file system point the cache variables at a scratch directory.

## JAX export for dsMD

One command per system size (water 12,000 atoms shown):

```bash
BAM_HALO_FFI=0 BAM_NODE_FAST=1 BAM_INDEXED_LINEAR=tiles BAM_INDEXED_MAX_PRESENT=2 BAM_EDGE_TP=csr \
XLA_FLAGS=--xla_gpu_per_fusion_autotune_cache_dir=<export>/autotune_cache \
python -m race_v2.export.lammps nx1r.json --ckpt nx1r_ft_final.pkl --out <export> --backend cue --dtype float32 \
  --matmul-precision highest --buckets 12241:1747154:0:1263523
```

- `--buckets n_pad:e_pad[:k_pad[:u_pad]]`: padded atoms, edges, owned atoms (halo exports only, `0` otherwise) and shared
  radial rows (edges i <- j and j <- i of one species pair share a radial row; about 0.72 x e_pad in water and LPSC).
  LPSC 17,836 atoms: `BAM_INDEXED_MAX_PRESENT=4 --buckets 18193:1248301:0:1032787`.
- `BAM_INDEXED_MAX_PRESENT` = the largest number of different species in one graph.
- `XLA_FLAGS=--xla_gpu_per_fusion_autotune_cache_dir=...` is stored in the export's compile options: dsMD compiles with the
  GEMM autotuning results in that directory (fill it once, e.g. with `--xla_gpu_exhaustive_tiling_search=true`, and
  reuse it for later exports of the same sizes).
- Multi-rank halo exports (one cutoff of ghosts, per-layer exchange): `BAM_HALO_FFI=1` and per-rank buckets with `k_pad`.
- Run dsMD with `RACEV2_PREALLOCATE=1`; two ranks on one GPU need `RACEV2_MEM_FRACTION` (e.g. 0.45) per rank.

## Knobs and defaults

JAX (environment, read at export / trace time; the export command above sets the ones whose default differs):

| knob | default | meaning |
|---|---|---|
| `BAM_EDGE_TP` | `cue` | `csr`: custom edge kernels (inference only; set at export) |
| `BAM_EDGE_TP_OUT`, `BAM_NODE_PROD`, `BAM_NODE_LAYOUT` | `lsplit`, `ffi`, `kernel` | with `csr`: edge kernel output per degree, `node_tp` kernel, layers on per-degree node blocks (`seg`, `cue`, `e3nn` = previous behaviour) |
| `BAM_INDEXED_LINEAR` | `gather` | species-indexed linears; `tiles` (species-aligned tile GEMMs) for exports |
| `BAM_RADIAL_HIDDEN`, `BAM_RADIAL_DX` | `fused2`, `lt` | fused hidden radial MLP; cuBLASLt dX (`BAM_RADIAL_LT_CFG` overrides the algorithm); `xla` = previous |
| `BAM_EDGE_TP_PREFETCH` | `3` | build time: PTX prefetch of the next edge's rows in the big float32 forward kernels (`0` off) |
| `BAM_NODE_ORDER` | `edge` | nodes renumbered inside the export by their first receiving edge (speed independent of the atom order); `0` off |
| `BAM_EDGE_TP_DH_TIE` | `1` | keeps the radial dX GEMM next to the edge kernel (memory at large sizes) |
| `BAM_EDGE_TP_U_BWD`, `BAM_EDGE_TP_SPLIT_MAX_UE` | `auto`, `0.8` | shared radial rows: `split` backward (first edge of a row stores, the others add in a second pass) when rows / edges <= 0.8 (water), else pair-rows-first `pfirst` (LPSC); `pfirst` / `split` / `mixed` / `sor` force one |
| `BAM_HALO_SEG` | `1` | halo exports: exchange the per-degree node segments directly (`0`: through the e3nn layout) |
| `BAM_EDGE_TP_GSPLIT` | `2:4:2:6` | build time: the big edge kernels launch one block per (receiver segment, path group) (`fw:fm:bw:bm` = warps / minimum blocks per SM of the forward / backward); `0`: one block per segment (previous) |
| `BAM_EDGE_TP_DXBULK` | `0` | build time (needs GSPLIT): the backward adds an edge's dx row part by one TMA bulk reduction (`cp.reduce.async.bulk`) instead of vector reds (measured slower) |
| `BAM_RADIAL_LAST`, `BAM_RADIAL_DX=sg` | `xla`, - | hand-written SIMT GEMMs for the last radial layer (`sgemm.cuh`; not faster than Triton / cuBLASLt on GH200, kept for A/B) |

torch (`RACEV2_TORCH_COMPILE=1` in the dsMD `racev2` adapter; the knobs apply to the compiled path only):

| knob | default | meaning |
|---|---|---|
| `RACEV2_TORCH_EDGE_TP` | `csr` | custom edge kernels (`cue`: cuEquivariance) |
| `RACEV2_TORCH_RADIAL_TRITON` | `1` | last radial layer as a Triton GEMM |
| `RACEV2_TORCH_NODE_LAYOUT` | `kernel` | layers on per-degree blocks above `RACEV2_TORCH_NODE_FAST_MIN` nodes (`e3nn`: previous) |
| `RACEV2_TORCH_EDGE_TP_OUT`, `RACEV2_TORCH_NODE_PROD` | `lsplit`, `ffi` | as `BAM_EDGE_TP_OUT`, `BAM_NODE_PROD` |
| `RACEV2_TORCH_RADIAL_HIDDEN`, `RACEV2_TORCH_RADIAL_DX` | `fused2`, `lt` | as JAX; `lt` from `RACEV2_TORCH_LT_MIN_ROWS` (1,000,000) edges, algorithm `RACEV2_TORCH_LT_CFG` (`55,19,31,1,0,0,0`) |
| `RACEV2_TORCH_RADIAL_ROWS` | `auto` | shared radial rows when the first call has at least `RACEV2_TORCH_ROWS_MIN_EDGES` (1,000,000) edges and at most `RACEV2_TORCH_ROWS_AUTO_MAX` (0.95) of them need a row of their own |
| `RACEV2_TORCH_NODE_ORDER` | `edge` | as `BAM_NODE_ORDER` |
| `RACEV2_TORCH_U_BWD` | `pfirst` | shared radial rows: backward kernel `pfirst` (pair rows first) or `sor` (store-or-red, one pass, as `BAM_EDGE_TP_U_BWD=sor`) |
| `RACEV2_TORCH_SG` | - | letters `f` / `d`: the last radial layer's forward / input-gradient product by the SIMT GEMMs of `radial_mlp.cu` (A/B only) |
| `RACEV2_TORCH_RADIAL_W` | `auto` | radial weights of as few big layers as needed are recomputed in the backward pass to fit the GPU (`keep`, `remat`, `1`-`3`) |

## Measured (GH200, float32, TF32 off, 1 rank, ms per MD step, 2026-11-28)

Stock DeepScaleMD 8f22b59 + `integrations/dsmd` kit, mean of 2 interleaved rounds:

| system | JAX export | torch.compile |
|---|---|---|
| water 12,000 atoms | 143.2 (before GSPLIT / split: 151.3) | 156.5 (before GSPLIT: 162.2) |
| LPSC 17,836 atoms | 127.1 (before: 135.2) | 137.5 (before GSPLIT: 145.4) |

The same kit's LAMMPS pair styles (GPU neighbour search, 1 rank) in the same job: water 12,000 atoms `race` 143.6,
`racev2/torch` 157.5; LPSC 3,328 atoms 28.4 / 37.5 (dsMD 28.6 / 36.0).

Correctness gates (float64, dsMD, 1 and 2 ranks): forces within 1e-8 and energies within 1e-10 of the reference path.
