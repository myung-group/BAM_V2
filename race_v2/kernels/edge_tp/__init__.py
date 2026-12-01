"""Custom CUDA edge tensor-product kernels ("csr": receiver-run CSR, XLA FFI custom calls + jax.custom_vjp) for the RACE
message aggregation  m_i = sum_{j in N(i)} R(r_ij) (x) [x_j (x) Y(r_ij)]  (the cue channelwise tensor product of
race.py cue_edge_tensor_product), opt-in for inference:

    BAM_EDGE_TP=cue   (default) cuEquivariance segmented_polynomial uniform_1d, unchanged
    BAM_EDGE_TP=csr   these kernels (read at trace time).  First derivatives only (energy, forces, virial / stress):
                      training with a force or stress loss, Hessians etc. must use cue -- training refuses csr
                      (race_v2.training.utils.compute_loss) and any second derivative through the kernels raises.

Pieces: gen.py (descriptor -> CUDA source, adopted variants B fwd / B2 bwd / L0 of the 67_edgetp prototype plus f64
instances and weight_index (_u) instances), build.py (nvcc -O3 -arch=sm_90a, no fast math, cached by hash),
jax_op.py (library loading, build_segments, custom_vjp op), common.cuh / ffi_shim.h.

Library cache: $BAM_EDGE_TP_CACHE, else $XDG_CACHE_HOME/race_v2/edge_tp, else ~/.cache/race_v2/edge_tp.  The first use of a
descriptor builds its library there (needs nvcc, CUDA >= 12.8, ~20-60 s; run it on a compute node), later uses load it.
Build ahead:  python -m race_v2.kernels.edge_tp.build 64x0e+64x1o+64x2e+64x3o 0e+1o+2e+3o 0e+1o+2e+3o

Kernel-generator knobs (impl_jax5 93; read when a library is BUILT, part of its hash; gen.plan_knobs):
    BAM_EDGE_TP_PREFETCH=3   (default) big f32 forward kernels prefetch the next iteration's rows; 0 = off (edge_tp-7 code);
                             1 / 5: also / only the backward (slower), 2 / 4 / 6: by discarded loads
    BAM_EDGE_TP_PF_DIST / _PF_FWD / _PF_BWD / _PF_FIRST / _PF_CUR / _PF_SEG / _PF_AHEAD, BAM_EDGE_TP_PTAB, _G_EARLY,
    _G_BATCH, _PERSIST, _FWD_PLAN, _FWD_MINB, _BWD_MINB: experiments without gain, off by default (RESULT.md of impl_jax5)
  impl_jax7 (gen.gsplit / gsplit_fgroups / dxbulk / xexp):
    BAM_EDGE_TP_GSPLIT=fw:fm:bw:bm   (default 2:4:2:6) the big kernels launch one block per (segment, path group): grid
                             (n_seg, G), fw / bw warps per block, fm / bm minimum blocks per SM (__launch_bounds__); 0 = one
                             block per segment holding all groups (edge_tp-8).  The groups of a segment no longer wait for each
                             other (their costs differ, the last iteration, the prologue's load chain) -- the per-segment
                             fixed cost of impl_jax5 7.7.
    BAM_EDGE_TP_GSPLIT_FG=l1|l4|c8   forward path groups with GSPLIT (l1: the B groups, default)
    BAM_EDGE_TP_DXBULK=1     f32 backward (with GSPLIT): the dx row part of an edge added by one TMA bulk reduction
                             (cp.reduce.async.bulk .add.f32) from shared memory instead of 16 vector reds per lane (slower)
    BAM_EDGE_TP_SOR_DEFER=1  store-or-red backward (_r): the later edges of a row wait / add after the path loop
    BAM_EDGE_TP_XEXP=d|h|r   TIMING EXPERIMENTS ONLY (wrong results): leave out the dsh / h-dw-dx products / dx reds

Supported: C = 64 channels, sh 0e+1o+2e+3o, inputs 64x0e or 64x0e+64x1o+64x2e+64x3o (nx1r); float32 / float64; GPU sm_90.
Padding contract: edges e >= e_real are in no segment (their outputs / cotangents are exactly zero), as the LAMMPS / dsMD
export already requires; without an e_real (plain model calls) every edge counts, exactly like cue."""
import os


def method() -> str:
    """BAM_EDGE_TP (read at trace time): 'cue' (default) or 'csr'."""
    m = (os.environ.get("BAM_EDGE_TP", "cue") or "cue").strip().lower()
    if m not in ("cue", "csr"):
        raise ValueError(f"BAM_EDGE_TP must be 'cue' or 'csr', got {m!r}")
    return m


def u_bwd() -> str:
    """BAM_EDGE_TP_U_BWD (read at trace time; csr with shared radial rows only):
      'auto'   (default since impl_jax4 91) 'pfirst' for a bucket with at most pfirst_max_rows() shared rows, else 'mixed'
               (resolved per traced program by u_bwd_for(n_rows)); since impl_jax5 93 there is no bound by default:
               auto = pfirst at every size (see pfirst_max_rows);
      'pfirst' (impl_jax4 91, edge_tp-6) the shared rows reordered "pair rows first" in the graph (race.py _pair_first), the
               _p backward kernel: dw [U, NW] (not [E, NW] as mixed), rows with two edges zeroed + vector red, rows with one
               edge a plain store; the last-layer dX GEMM on the U rows, no segment sum.  3 GiB less XLA temp memory and
               ~2 ms/step at water 12,000 -- but at water 24,000 on a 96 GB GPU, where XLA has to rematerialise to fit,
               it needs 81 GiB against 67 GiB of mixed (jobs 22428 / 22429 / 22430), hence 'auto';
      'mixed'  (the J5 default; edge_tp-4) the _m backward kernel writes dw per edge, the radial last-layer dX GEMM runs on
               the E rows and is segment-summed to the shared rows -- jax_op.edge_tensor_product_lastlayer;
      'atomic' the _u backward: memset of dw [U, NW] + vector red into the shared rows (the edgetp stage-1 code, for A/B);
      'split'  (impl_jax5 93, edge_tp-7) dw [U, NW] like pfirst, written in two passes of the _p kernel over two segment
               sets (race.py _pair_split): the first segment edge of every row stores, the other edges add by vector red --
               no zero fill and one read-modify-write less per pair row than pfirst;
      'mixedg' (impl_jax7) the mixed (_m) kernel (dw per edge: plain stores, no zero fill, no red) and the radial dX GEMM
               on the U rows summing the (at most two) edge rows of a shared row as it loads them (radial_mlp.sg_dxg,
               rows from race.py _pair_rows2) -- pfirst's GEMM size without its memset / vector reds; dw [E, NW] instead
               of [U, NW] (more temporary memory);
      'sor'    (impl_jax7, edge_tp-9) store-or-red: the _r kernel writes dw [U, NW] in ONE pass with no memset and no row
               renumbering -- per (row, path group) a counter decides: the first segment edge stores, the others wait for
               its DONE flag and add by vector red; rows no segment edge wrote are zeroed after the kernel.  The radial dX
               GEMM on the U rows as pfirst.  Measured slower than pfirst (the waiting: water 12,000 15.1 / 12.1 ms with
               BAM_EDGE_TP_SOR_DEFER=1 vs 10.6 ms per call, jobs 22531 / 22536): kept for A/B."""
    m = (os.environ.get("BAM_EDGE_TP_U_BWD", "auto") or "auto").strip().lower()
    if m not in ("auto", "mixed", "atomic", "pfirst", "split", "mixedg", "sor"):
        raise ValueError(f"BAM_EDGE_TP_U_BWD must be 'auto', 'mixed', 'atomic', 'pfirst', 'split', 'mixedg' or 'sor', got {m!r}")
    return m


def u_bwd_small() -> str:
    """BAM_EDGE_TP_U_BWD_AUTO (impl_jax5 93): what 'auto' takes for a bucket with at most pfirst_max_rows() shared rows:
    'pfirst' or 'split' (the default is set where the measurement of 93 decided it)."""
    m = (os.environ.get("BAM_EDGE_TP_U_BWD_AUTO", U_BWD_AUTO_DEFAULT) or U_BWD_AUTO_DEFAULT).strip().lower()
    if m not in ("pfirst", "split", "mixedg", "sor", "mixed"):
        raise ValueError(f"BAM_EDGE_TP_U_BWD_AUTO must be 'pfirst', 'split', 'mixedg', 'sor' or 'mixed', got {m!r}")
    return m


U_BWD_AUTO_DEFAULT = "pfirst"


def pfirst_max_rows() -> int:
    """BAM_EDGE_TP_PFIRST_MAX_U (default: no bound since impl_jax5 93): the largest number of shared radial rows (u_pad of
    the bucket) for which BAM_EDGE_TP_U_BWD=auto takes 'pfirst' (above: 'mixed').
    History: impl_jax4 set 1,900,000 because pfirst needed 81 GiB of XLA temp at the 2,527,046 rows of water 24,000 while
    mixed got 67 GiB.  Cause (job 22436, HLO dump): XLA's scheduler postponed the dX GEMMs -- the consumers of dw
    [U, NW] -- to the end of the program, four dw arrays were alive at once and rematerialising w could not help.  With
    the scheduling dependency of jax_op (BAM_EDGE_TP_DH_TIE=1, default) pfirst needs 61.8 GiB there, less than mixed
    (67.0 GiB), and is faster (job 22443: 329.5 vs 336.6 ms/step)."""
    return int(float(os.environ.get("BAM_EDGE_TP_PFIRST_MAX_U", PFIRST_MAX_U_DEFAULT) or PFIRST_MAX_U_DEFAULT))


PFIRST_MAX_U_DEFAULT = "1e18"


def split_max_ue() -> float:
    """BAM_EDGE_TP_SPLIT_MAX_UE (impl_jax7, read at trace time; default 0.8): with BAM_EDGE_TP_U_BWD=auto (and the
    default BAM_EDGE_TP_U_BWD_AUTO), a bucket with shared rows / edges <= this ratio takes 'split', above it 'pfirst'.
    Measured with the GSPLIT kernels (job 22543, dsMD f32): water 12,000 (U / E = 0.72, 38 % of the rows have two
    edges) split 143.7 vs pfirst 145.9 ms; LPSC 17,836 (U / E = 0.83) split 128.1 vs pfirst 127.7 ms."""
    return float(os.environ.get("BAM_EDGE_TP_SPLIT_MAX_UE", SPLIT_MAX_UE_DEFAULT) or SPLIT_MAX_UE_DEFAULT)


SPLIT_MAX_UE_DEFAULT = "0.8"


def u_bwd_for(n_rows: int, n_edges: int = 0) -> str:
    """u_bwd() with 'auto' resolved for a program with n_rows shared radial rows (and n_edges edges: with the default
    BAM_EDGE_TP_U_BWD_AUTO, 'split' when n_rows / n_edges <= split_max_ue(), else 'pfirst'; impl_jax7)."""
    m = u_bwd()
    if m == "auto":
        if int(n_rows) > pfirst_max_rows():
            return "mixed"
        if "BAM_EDGE_TP_U_BWD_AUTO" not in os.environ and n_edges:
            return "split" if int(n_rows) <= split_max_ue() * int(n_edges) else "pfirst"
        return u_bwd_small()
    return m


def require_first_order_context(what: str):
    """Raise when csr is selected in a context that needs second derivatives (training with a force / stress loss)."""
    if method() == "csr":
        raise RuntimeError(f"{what}: BAM_EDGE_TP=csr is first-derivative only (inference); training with forces / stress "
                           "needs second derivatives -> unset BAM_EDGE_TP (cue, the default)")


from .jax_op import (SECOND_ORDER_MSG, STATS, Segments, build_segments, edge_tensor_product,  # noqa: E402,F401
                     edge_tensor_product_lastlayer, library)
