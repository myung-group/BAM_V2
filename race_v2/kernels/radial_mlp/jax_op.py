"""JAX side of the radial_mlp kernels (see __init__.py): library loading / FFI registration and the custom_vjp ops.

    a = hidden_fused(x, [W_0, W_1, ..., W_{L-1}])     # silu(... silu(silu(x W_0) W_1) ... W_{L-1}), H = 64, no bias
    w = last_layer_lt(h, W)                           # h @ W; backward dh = ltdx(g, W) (fixed cuBLASLt algorithm)
    dx = ltdx(dy, W)                                  # dy @ W^T

First derivatives only (the raw FFI calls carry a jvp rule that raises, as edge_tp).  On a CPU backend (tests) and with
BAM_RADIAL_REF=1 the ops run their jnp reference inside the same custom_vjp structure (plumbing tests without a GPU)."""
import ctypes
import functools
import os
import threading

import numpy as np

import jax
import jax.numpy as jnp

from . import build as _build

SECOND_ORDER_MSG = ("race_v2.kernels.radial_mlp (BAM_RADIAL_HIDDEN=fused / BAM_RADIAL_DX=lt): first derivatives only; a "
                    "second derivative was requested -- unset these knobs for training")
_LOCK = threading.Lock()
_LIB = None
STATS = {"fused_calls": 0, "lt_calls": 0, "merge_calls": 0}


def library(log=None):
    """build (cached) + dlopen + register the FFI targets for CUDA; listed in edge_tp.jax_op._LIBS so that the LAMMPS /
    dsMD export copies the library and names its targets (edge_tp_lib line)."""
    global _LIB
    with _LOCK:
        if _LIB is not None:
            return _LIB
        so, spec = _build.build(log=log)
        lib = ctypes.cdll.LoadLibrary(so)
        for dt_t in spec["targets"].values():
            for tg in dt_t.values():
                for t in tg.values():
                    jax.ffi.register_ffi_target(t, jax.ffi.pycapsule(getattr(lib, t)), platform="CUDA")
        from race_v2.kernels.edge_tp import jax_op as ETPJ
        ETPJ._LIBS[("radial_mlp", spec["hash"], "")] = (lib, spec, so)
        _LIB = (lib, spec, so)
        return _LIB


def _ref() -> bool:
    return os.environ.get("BAM_RADIAL_REF", "0") == "1" or jax.default_backend() == "cpu"


def _dt(dtype):
    dtype = jnp.dtype(dtype)
    if dtype == jnp.float32:
        return "f32"
    if dtype == jnp.float64:
        return "f64"
    raise NotImplementedError(f"radial_mlp: float32 / float64 only, got {dtype}")


def _silu(z):
    return z * (1.0 / (1.0 + jnp.exp(-z)))       # = jax.nn.silu (its XLA expression)


def _ref_fwd(x, W0, Wh):
    zs = [jnp.dot(x, W0)]
    for l in range(Wh.shape[0]):
        zs.append(jnp.dot(_silu(zs[-1]), Wh[l]))
    return _silu(zs[-1]), jnp.stack(zs)


def _ref_bwd(g, z, W0, Wh):
    L = z.shape[0]

    def ds(zz, gg):
        s = 1.0 / (1.0 + jnp.exp(-zz))
        return gg * s + (zz * gg) * (s * (1.0 - s))
    d = ds(z[L - 1], g)
    for l in range(L - 1, 0, -1):
        d = ds(z[l - 1], jnp.dot(d, Wh[l - 1].T))
    return jnp.dot(d, W0.T)


def _fwd_call(x, W0, Wh, ver=1):
    U = x.shape[0]
    L = Wh.shape[0] + 1
    if _ref():
        return _ref_fwd(x, W0, Wh)
    library()
    t = _build.TARGETS[_dt(x.dtype)]["radial"]["fwd" if ver == 1 else "fwd2"]
    return jax.ffi.ffi_call(t, (jax.ShapeDtypeStruct((U, 64), x.dtype), jax.ShapeDtypeStruct((L, U, 64), x.dtype)))(x, W0, Wh)


def _bwd_call(g, z, W0, Wh, ver=1):
    if _ref():
        return _ref_bwd(g, z, W0, Wh)
    library()
    t = _build.TARGETS[_dt(g.dtype)]["radial"]["bwd" if ver == 1 else "bwd2"]
    return jax.ffi.ffi_call(t, jax.ShapeDtypeStruct((g.shape[0], W0.shape[0]), g.dtype))(g, z, W0, Wh)


@functools.partial(jax.custom_jvp, nondiff_argnums=(3,))
def _fwd_prim(x, W0, Wh, ver):
    return _fwd_call(x, W0, Wh, ver)


@_fwd_prim.defjvp
def _fwd_prim_jvp(ver, primals, tangents):
    raise NotImplementedError(SECOND_ORDER_MSG)


@functools.partial(jax.custom_jvp, nondiff_argnums=(4,))
def _bwd_prim(g, z, W0, Wh, ver):
    return _bwd_call(g, z, W0, Wh, ver)


@_bwd_prim.defjvp
def _bwd_prim_jvp(ver, primals, tangents):
    raise NotImplementedError(SECOND_ORDER_MSG)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def _hidden_op(x, W0, Wh, ver):
    return _fwd_prim(x, W0, Wh, ver)[0]


def _hidden_op_fwd(x, W0, Wh, ver):
    xv, w0, wh = x.value, W0.value, Wh.value
    a, z = _fwd_prim(xv, w0, wh, ver)
    flags = {k: () for k, p in (("x", x.perturbed), ("w", W0.perturbed or Wh.perturbed)) if p}
    return a, (xv if "w" in flags else None, z, w0, wh, flags)


def _hidden_op_bwd(ver, res, g):
    xv, z, w0, wh, flags = res
    if isinstance(g, jax.custom_derivatives.SymbolicZero):
        return (None, None, None)
    dx = _bwd_prim(g, z, w0, wh, ver) if "x" in flags else None
    dw0 = dwh = None
    if "w" in flags:          # not the inference path: weight cotangents by the jnp reference
        _, vjp = jax.vjp(lambda a_, b_: _ref_fwd(xv, a_, b_)[0], w0, wh)
        dw0, dwh = vjp(g)
    return (dx, dw0, dwh)


_hidden_op.defvjp(_hidden_op_fwd, _hidden_op_bwd, symbolic_zeros=True)


def hidden_fused(x, ws, version=1):
    """silu(... silu(silu(x @ ws[0]) @ ws[1]) ... @ ws[-1]) for x [U, K0] (K0 % 4 == 0, <= 64; version 2: <= 32),
    ws[0] [K0, 64], ws[1:] [64, 64] (1 <= len(ws) <= 4), float32 / float64.  version: kernel v1 / v2 (prefetching)."""
    W0 = ws[0]
    Wh = jnp.stack(ws[1:]) if len(ws) > 1 else jnp.zeros((0, 64, 64), x.dtype)
    if x.ndim != 2 or W0.shape != (x.shape[1], 64) or Wh.shape[1:] != (64, 64) or x.shape[1] % 4 \
            or x.shape[1] > (64 if version == 1 else 32) or not 1 <= len(ws) <= 4 or version not in (1, 2):
        raise ValueError(f"radial_mlp.hidden_fused: x {x.shape}, ws {[w.shape for w in ws]}")
    for w in ws:
        if jnp.dtype(w.dtype) != jnp.dtype(x.dtype):
            raise TypeError(f"radial_mlp.hidden_fused: dtypes differ ({x.dtype}, {w.dtype})")
    STATS["fused_calls"] += 1
    return _hidden_op(x, W0, Wh, int(version))


def _ltdx_call(dy, W):
    from . import lt_config
    if _ref():
        return jnp.dot(dy, W.T)
    library()
    cfg = lt_config(int(dy.shape[1]), int(dy.shape[0]))
    t = _build.TARGETS[_dt(dy.dtype)]["radial"]["ltdx"]
    if _dt(dy.dtype) == "f64":
        cfg = [-1, 0, 0, 1, 0, 0, 0]              # f64: the heuristic algorithm (the gate checks the plumbing)
    a = dict(zip(("algo_id", "tile", "stages", "splitk", "reduction", "swizzle", "custom"), (np.int32(v) for v in cfg)))
    return jax.ffi.ffi_call(t, jax.ShapeDtypeStruct((dy.shape[0], W.shape[0]), dy.dtype))(dy, W, **a)


@jax.custom_jvp
def _ltdx_prim(dy, W):
    return _ltdx_call(dy, W)


@_ltdx_prim.defjvp
def _ltdx_prim_jvp(primals, tangents):
    raise NotImplementedError(SECOND_ORDER_MSG)


def ltdx(dy, W):
    """dy [M, N] @ W[K, N]^T -> [M, K] by cuBLASLt with the configured algorithm (first derivatives only)."""
    if dy.ndim != 2 or W.ndim != 2 or dy.shape[1] != W.shape[1]:
        raise ValueError(f"radial_mlp.ltdx: dy {dy.shape}, W {W.shape}")
    STATS["lt_calls"] += 1
    return _ltdx_prim(dy, W)


# ---------------------------------------------------------------------------------------------------- SIMT GEMMs (impl_jax7)
def _sgf_call(h, W):
    if _ref():
        return jnp.dot(h, W)
    library()
    t = _build.TARGETS[_dt(h.dtype)]["radial"]["sgf"]
    return jax.ffi.ffi_call(t, jax.ShapeDtypeStruct((h.shape[0], W.shape[1]), h.dtype))(h, W)


def _sgdx_call(dy, W):
    if _ref():
        return jnp.dot(dy, W.T)
    library()
    t = _build.TARGETS[_dt(dy.dtype)]["radial"]["sgdx"]
    return jax.ffi.ffi_call(t, jax.ShapeDtypeStruct((dy.shape[0], W.shape[0]), dy.dtype))(dy, jnp.transpose(W))


def _rows2(dy, r1, r2):
    """A'[u] = dy[r1[u]] (r1 >= 0) + dy[r2[u]] (r2 >= 0)  (the jnp reference of the gathered GEMM operand)"""
    z = jnp.zeros((), dy.dtype)
    a = jnp.where((r1 >= 0)[:, None], dy[jnp.maximum(r1, 0)], z)
    return a + jnp.where((r2 >= 0)[:, None], dy[jnp.maximum(r2, 0)], z)


def _sgdxg_call(dy, W, r1, r2):
    if _ref():
        return jnp.dot(_rows2(dy, r1, r2), W.T)
    library()
    t = _build.TARGETS[_dt(dy.dtype)]["radial"]["sgdxg"]
    return jax.ffi.ffi_call(t, jax.ShapeDtypeStruct((r1.shape[0], W.shape[0]), dy.dtype))(
        dy, jnp.transpose(W), r1.astype(jnp.int32), r2.astype(jnp.int32))


@jax.custom_jvp
def sg_last(h, W):
    """h [M, 64] @ W [64, N] by the SIMT GEMM (no derivative rule: used inside custom_vjp primals only)."""
    return _sgf_call(h, W)


@sg_last.defjvp
def _sg_last_jvp(primals, tangents):
    raise NotImplementedError(SECOND_ORDER_MSG)


@jax.custom_jvp
def sg_dx(dy, W):
    """dy [M, K] @ W [64, K]^T -> [M, 64] by the SIMT GEMM."""
    return _sgdx_call(dy, W)


@sg_dx.defjvp
def _sg_dx_jvp(primals, tangents):
    raise NotImplementedError(SECOND_ORDER_MSG)


@jax.custom_jvp
def sg_dxg(dy, W, r1, r2):
    """(dy[r1] + dy[r2]) @ W^T -> [len(r1), 64]: rows r < 0 count as zero; r2 < -1 traps (a row with more than two
    edges).  The radial dX GEMM of the mixedg backward (BAM_EDGE_TP_U_BWD=mixedg: dw per edge, summed per shared row
    while it is loaded)."""
    return _sgdxg_call(dy, W, r1, r2)


@sg_dxg.defjvp
def _sg_dxg_jvp(primals, tangents):
    raise NotImplementedError(SECOND_ORDER_MSG)


def dx_any(dy, W):
    """dy @ W^T by the BAM_RADIAL_DX method (lt / sg / xla)."""
    from . import dx_mode
    m = dx_mode()
    if m == "sg" and dy.shape[1] % 16 == 0 and W.shape[0] == 64:
        return sg_dx(dy, W)
    if m in ("lt", "sg"):
        return ltdx(dy, W)
    return jnp.dot(dy, W.T)


def last_fwd(h, W, precision=None):
    """w = h @ W of the last radial layer by the BAM_RADIAL_LAST method (sg: SIMT GEMM, needs K = 64, N % 64 == 0)."""
    from . import last_mode
    if last_mode() == "sg" and h.shape[1] == 64 and W.shape[1] % 64 == 0:
        return sg_last(h, W)
    with (jax.default_matmul_precision(precision) if precision else _null()):
        return jnp.dot(h, W)


@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def _last_op(h, W, precision):
    return last_fwd(h, W, precision)


def _null():
    import contextlib
    return contextlib.nullcontext()


def _last_op_fwd(h, W, precision):
    return _last_op(h, W, precision), (h, W)


def _last_op_bwd(precision, res, g):
    h, W = res
    with (jax.default_matmul_precision(precision) if precision else _null()):
        dW = jnp.dot(h.T, g)                      # dead code in force-only programs (XLA removes it)
    return dx_any(g, W), dW


_last_op.defvjp(_last_op_fwd, _last_op_bwd)


def last_layer_lt(h, W, precision=None):
    """h @ W (the radial MLP's last, bias-free layer) whose input gradient is ltdx(g, W)."""
    return _last_op(h, W, precision)
