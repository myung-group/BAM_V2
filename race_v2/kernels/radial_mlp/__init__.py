"""Radial-MLP pieces for inference (impl_jax3, 90_*), all opt-in by environment knobs read at trace time:

    BAM_RADIAL_W1_MERGE=0|1|2   (a) the five layers' first radial GEMMs [rows, 28] x [28, 64] of one shared input as ONE
                                [rows, 28] x [28, 5*64] GEMM (models.race radial_merge).  1: forward merged, backward by
                                autodiff (XLA concatenates the five cotangents, one [rows, 320] x [320, 28] GEMM);
                                2: forward merged, backward per layer (custom_vjp: sum_l dz_l W_l^T, as without merge).
    BAM_RADIAL_HIDDEN=xla|fused|fused2   (default fused2 since 90b; xla = J5)
                                (b) fused: the hidden part (28 -> 64 -> 64 -> 64, silu) of each layer's radial MLP in one
                                CUDA kernel (forward: activations in shared memory, the pre-activations stored for the
                                backward; backward: one kernel, dx only).  fused2: the same kernels with the next tile's
                                input and the stored pre-activations loaded ahead of their use (v2, input width <= 32).
                                xla: plain jnp (J5).
    BAM_RADIAL_DX=xla|lt        (default lt since 90b; xla = J5)
                                (c) lt: the radial last layer's input gradient dh = dw W^T by cuBLASLt with a fixed algorithm
                                (BAM_RADIAL_LT_CFG: JSON file {"<N>": [id, tile, stages, splitk, reduction, swizzle, custom]
                                or {"<M>": [...], ...}} or "<N>:<id>,<tile>,...;..."; default DEFAULT_LT = the 90a sweep
                                (w90/lt_cfg.json, job 22419), nearest row count; N not in the table: heuristic #0) instead of
                                XLA's cuBLASLt autotuned choice.
(b) and (c) need the edge_tp csr method (inference, first derivatives); the kernels are FFI custom calls of
libracev2_radial_mlp_<hash>.so (built by build.py), registered next to the edge_tp libraries so that the LAMMPS / dsMD
export copies and lists them (edge_tp_lib line)."""
import json
import os


def merge_mode() -> str:
    m = (os.environ.get("BAM_RADIAL_W1_MERGE", "0") or "0").strip()
    if m not in ("0", "1", "2"):
        raise ValueError(f"BAM_RADIAL_W1_MERGE must be 0, 1 or 2, got {m!r}")
    return m


def hidden_mode() -> str:
    m = (os.environ.get("BAM_RADIAL_HIDDEN", "fused2") or "fused2").strip().lower()
    if m not in ("xla", "fused", "fused2"):
        raise ValueError(f"BAM_RADIAL_HIDDEN must be xla, fused or fused2, got {m!r}")
    return m


def dx_mode() -> str:
    """BAM_RADIAL_DX: lt (default; fixed cuBLASLt algorithm), xla (J5), sg (impl_jax7: the hand-written SIMT GEMM of
    radial_mlp.cu / sgemm.cuh)."""
    m = (os.environ.get("BAM_RADIAL_DX", DX_DEFAULT) or DX_DEFAULT).strip().lower()
    if m not in ("xla", "lt", "sg"):
        raise ValueError(f"BAM_RADIAL_DX must be xla, lt or sg, got {m!r}")
    return m


DX_DEFAULT = "lt"


def last_mode() -> str:
    """BAM_RADIAL_LAST (impl_jax7, read at trace time): the forward GEMM w = h W of the radial MLP's last layer --
    xla (default: XLA's dot, a Triton fusion with the autotune cache) or sg (the SIMT GEMM racev2_sgf of radial_mlp.cu;
    a custom call: XLA cannot rematerialise it)."""
    m = (os.environ.get("BAM_RADIAL_LAST", LAST_DEFAULT) or LAST_DEFAULT).strip().lower()
    if m not in ("xla", "sg"):
        raise ValueError(f"BAM_RADIAL_LAST must be xla or sg, got {m!r}")
    return m


LAST_DEFAULT = "xla"


# 90a cuBLASLt sweep (job 22419, w90/ltsweep90.cu, cuBLASLt 12.9.3 of the JAX wheel, GH200): dx[M, 64] = dy[M, N] W^T,
# best [algo id, tile, stages, split-k, reduction, swizzle, custom] per N and M (E rows of the 4 export buckets); the nearest
# M is used.  (63_gemm, cuBLASLt 12.8: the same tile 19 / stages 31 for N 1472.)
# impl_jax5 93 a (job 22435, w93/ltsweep90.cu): re-swept at the row counts of the merged code -- the U rows of the pair-
# rows-first backward (water 3,000: 315,881; 12,000: 1,263,523; 24,000: 2,527,046), the E rows of LPSC 17,836 / 11,232
# (1,248,301 / 786,102) and of water 24,000 (3,494,308, mixed): [55, 19, 31] is the best everywhere (49.1 - 51.3 TFLOP/s
# for N 1472; heuristic #0 43 - 45); only the nearest-M rule at 315,881 picked the tile-17 entry of 232,920 (1.44 vs 1.26 ms).
_T19 = [55, 19, 31, 1, 0, 0, 0]
DEFAULT_LT = {1472: {"436789": _T19, "1747154": _T19, "232920": [55, 17, 31, 1, 0, 0, 0], "454920": _T19,
                     "315881": _T19, "786102": _T19, "1248301": _T19, "1263523": _T19, "2527046": _T19, "3494308": _T19},
              256: {"436789": _T19, "1747154": _T19, "232920": _T19, "454920": _T19,
                    "315881": _T19, "786102": _T19, "1248301": _T19, "1263523": _T19, "2527046": _T19, "3494308": _T19}}


def lt_config(n: int, m: int = 0):
    """[id, tile, stages, splitk, reduction, swizzle, custom] for the dx GEMM with N = n (rows m: the nearest entry of a
    per-row table {"<N>": {"<M>": [...], ...}} when given), from BAM_RADIAL_LT_CFG or DEFAULT_LT."""
    spec = os.environ.get("BAM_RADIAL_LT_CFG", "").strip()
    table = {str(k): v for k, v in DEFAULT_LT.items()}
    if spec:
        if os.path.exists(spec):
            table = json.load(open(spec))
        else:
            table = {}
            for part in spec.split(";"):
                if part.strip():
                    k, v = part.split(":")
                    table[k.strip()] = [int(x) for x in v.split(",")]
    e = table.get(str(n))
    if e is None:
        return [-1, 0, 0, 1, 0, 0, 0]
    if isinstance(e, dict):                     # per row count: nearest M
        if not e:
            return [-1, 0, 0, 1, 0, 0, 0]
        best = min(e.keys(), key=lambda k: abs(int(k) - m))
        e = e[best]
    e = [int(x) for x in e] + [0] * (7 - len(e))
    return e[:7]


from .jax_op import STATS, hidden_fused, last_layer_lt, ltdx, library, sg_last, sg_dx, sg_dxg, dx_any  # noqa: E402,F401
