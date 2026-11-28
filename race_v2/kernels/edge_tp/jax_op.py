"""JAX side of the edge_tp kernels: library loading / FFI target registration, the in-graph receiver segments and the
custom_vjp edge tensor product.

    segs = build_segments(receivers, e_real, n_out)          # once per model call (RACE._prelude), shared by all layers
    out = edge_tensor_product(key, w, x, sh, senders, segs, weight_index=None)    # receivers: segs.receivers
          # == cue uniform_1d(w[, weight_index], x[senders], sh -> receivers) over the real edges, ir_mul layout

FFI operands (generated handlers, gen.py; EDGE_TP_API.md):
    fwd        (w, x, sh, senders, receivers, perm, seg_start, seg_cnt, e_real[, weight_index]) scale -> out [n_out, OD]
    bwd        (... same ..., g [n_out, OD]) scale -> dw (shape of w), dx (shape of x), dsh partials [ng, E, 16]
    bwd-no-dx  (... same ..., g) scale -> dw, dsh partials

Mixed backward of the shared radial rows (weight_index; edge_tp-4, impl_jax2 86_*):
    out = edge_tensor_product_lastlayer(key, h, w_last, x, sh, senders, segs, weight_index)
          # == edge_tensor_product(key, h @ w_last, x, sh, senders, segs, weight_index): the radial MLP's last (bias-free)
          # layer inside the op.  Forward: w = h @ w_last on the U shared rows + the _u forward kernel (unchanged).
          # Backward: the _m kernel writes dw per EDGE ([E, NW]: no memset, no vector red into the shared rows), the
          # last-layer dX GEMM runs on the E rows (dh_E = dw_E @ w_last^T, [E, hidden]) and its result is segment-summed
          # to the U rows (dh = segment_sum(dh_E, weight_index); with <= 2 edges per row 0 + a + b == 0 + b + a, so the
          # sum is order independent).  dw_last (only when w_last is perturbed, i.e. training-like calls; inference does
          # not need it) = h[weight_index]^T @ dw_E.

custom_vjp(symbolic_zeros=True): when x is not perturbed (layer 0 for forces) the backward runs the no-dx kernel.
First derivatives only: the backward is wrapped in a custom_jvp whose rule raises, so any second derivative (force-loss
training, Hessians, jvp of a gradient) fails loudly at trace time instead of giving wrong numbers."""
import ctypes
import functools
import threading
from typing import NamedTuple, Optional

import numpy as np

import jax
import jax.numpy as jnp

from . import build as _build

SECOND_ORDER_MSG = ("BAM_EDGE_TP=csr: the custom edge tensor-product kernel has first derivatives only (energy, forces, "
                    "virial); a second derivative was requested (training with a force / stress loss, a Hessian, a jvp of "
                    "a gradient).  Use BAM_EDGE_TP=cue (the default) for this.")

_LOCK = threading.Lock()
_LIBS = {}         # descriptor key -> (ctypes lib, spec, so path)
_OPS = {}          # (hash, dt, widx) -> custom_vjp op; (hash, dt, "lastlayer", precision) -> the mixed-backward op
STATS = {"segment_builds": 0, "csr_calls": 0}     # trace-time counters (tests: one segment build per traced model call)


def library(key, log=None, olay="seg"):
    """dlopen the kernel library of descriptor key = (irreps_in, sh_irreps, irreps_out) (built and cached on first use,
    see build.py) and register its FFI targets for the CUDA platform.  -> (lib, spec, so path).
    olay: output layout (gen.olayout; 'lsplit' = one out / g array per output degree, its own library; _LIBS key
    (irreps_in, sh_irreps, irreps_out, 'lsplit'))."""
    key = tuple(str(k) for k in key)[:3] + (() if olay == "seg" else (str(olay),))
    with _LOCK:
        if key in _LIBS:
            return _LIBS[key]
        so, spec = _build.build(*key[:3], log=log, olay=olay)
        lib = ctypes.cdll.LoadLibrary(so)
        for dt_t in spec["targets"].values():
            for tg in dt_t.values():
                for t in tg.values():
                    jax.ffi.register_ffi_target(t, jax.ffi.pycapsule(getattr(lib, t)), platform="CUDA")
        _LIBS[key] = (lib, spec, so)
        return _LIBS[key]


class Segments(NamedTuple):
    """Receiver segments of one edge list (int32 device arrays): segment s = output row s covers the positions
    start[s] .. start[s] + cnt[s] - 1 of perm, all with receiver s; the segments tile perm[0, sum(cnt)) in row order
    (start = exclusive cumsum of cnt); real edges (e < e_real) with a receiver in [0, n_out) only; every row
    0..n_out-1 is one segment.  receivers: the receivers array they were built from (passed to the kernels, which check
    receivers[perm[i]] == s; also the identity check of race.py)."""
    perm: jax.Array
    start: jax.Array
    cnt: jax.Array
    e_real: jax.Array                  # (1,) int32
    receivers: Optional[object] = None

    @property
    def n_out(self):
        return self.start.shape[0]

    @property
    def n_edges(self):
        return self.perm.shape[0]


def build_segments(receivers, e_real, n_out, keep_receivers=True, mask=None, count=True):
    """Receiver CSR of the real edges, built in the graph without any host synchronization: one stable argsort of the
    receivers (XLA's CUB radix sort on the GPU; padding edges e >= e_real are keyed n_out so they sort last and belong to
    no segment), counts by segment_sum, starts by cumsum.  Deterministic.  e_real: int or int32 scalar / (1,) array,
    clipped to [0, E].
    mask (bool [E], optional): only the edges with mask set are put in segments (the others are unsegmented, like the
    padding edges); count=False: not counted in STATS["segment_builds"].
    Contract: the receivers of the real edges are in [0, n_out) (as for cue).  A real edge with a receiver outside that
    range is keyed n_out as well: it is left out of the output and its dw / dsh rows are exactly zero (the backward's
    unsegmented-row kernel zeroes perm[sum(cnt):], with the padding edges)."""
    if count:
        STATS["segment_builds"] += 1
    E = receivers.shape[0]
    e = jnp.arange(E, dtype=jnp.int32)
    er = jnp.clip(jnp.asarray(e_real, jnp.int32).reshape(()), 0, E)
    r = receivers.astype(jnp.int32)
    keep = (e < er) & (r >= 0) & (r < n_out)
    if mask is not None:          # segments of a SUBSET of the edges (the split backward: first / other edges of a row)
        keep = keep & mask
    rr = jnp.where(keep, r, n_out)
    cnt = jax.ops.segment_sum(jnp.ones((E,), jnp.int32), rr, num_segments=n_out)        # key n_out: dropped
    perm = jnp.argsort(rr, stable=True).astype(jnp.int32)
    start = (jnp.cumsum(cnt) - cnt).astype(jnp.int32)
    return Segments(perm, start, cnt.astype(jnp.int32), er.reshape((1,)), receivers if keep_receivers else None)


def _dt(dtype):
    dtype = jnp.dtype(dtype)
    if dtype == jnp.float32:
        return "f32"
    if dtype == jnp.float64:
        return "f64"
    raise NotImplementedError(f"BAM_EDGE_TP=csr supports float32 / float64, got {dtype}")


def _out_blocks(spec):
    """None (one out array [n_out, OD]) or the block widths of the 'lsplit' layout (one array per output degree)."""
    ob = spec.get("out_blocks")
    return None if not ob else tuple(int(v) for v in ob["OB"])


def _g_tuple(g, n_out, OB, jdt):
    """cotangent of the 'lsplit' output tuple as arrays (symbolic zeros instantiated); None when every block is zero"""
    SZ = jax.custom_derivatives.SymbolicZero
    if all(isinstance(gi, SZ) for gi in g):
        return None
    return tuple(jnp.zeros((n_out, ob), jdt) if isinstance(gi, SZ) else gi for gi, ob in zip(g, OB))


def _make_op(spec, dt, widx, scale=1.0):
    """scale: the kernels' output scale (default 1: race.py divides by the norm, as cue; 'lsplit' callers pass 1 / norm
    so that no elementwise pass over the output / its cotangent is left)."""
    tg = spec["targets"][dt]["widx" if widx else "plain"]
    ng = spec["ng_part"][dt]
    OD = spec["dims"]["OD"]
    OB = _out_blocks(spec)
    jdt = jnp.float32 if dt == "f32" else jnp.float64
    one = (np.float32 if dt == "f32" else np.float64)(scale)     # kernel scale (attribute)

    def fwd_call(w, x, sh, *idx):
        n_out = idx[3].shape[0]                                  # idx = snd, rcv, perm, start, cnt, e_real[, uidx]
        if OB is not None:
            return tuple(jax.ffi.ffi_call(tg["fwd"], tuple(jax.ShapeDtypeStruct((n_out, ob), jdt) for ob in OB))(
                w, x, sh, *idx, scale=one))
        return jax.ffi.ffi_call(tg["fwd"], jax.ShapeDtypeStruct((n_out, OD), jdt))(w, x, sh, *idx, scale=one)

    def bwd_call(need_dx, w, x, sh, *rest):
        idx, g = rest[:-1], rest[-1]
        E = sh.shape[0]
        part = jax.ShapeDtypeStruct((ng, E, 16), jdt)
        kargs = (w, x, sh) + idx + (tuple(g) if OB is not None else (g,))
        if need_dx:
            dw, dx, dshp = jax.ffi.ffi_call(tg["bwd"], (jax.ShapeDtypeStruct(w.shape, jdt), jax.ShapeDtypeStruct(x.shape, jdt),
                                                       part))(*kargs, scale=one)
        else:
            dw, dshp = jax.ffi.ffi_call(tg["bwdn"], (jax.ShapeDtypeStruct(w.shape, jdt), part))(*kargs, scale=one)
            dx = jnp.zeros((0,), jdt)                            # placeholder (dropped)
        dsh = dshp[0] if ng == 1 else jnp.sum(dshp, axis=0)
        return dw, dx, dsh

    # Both raw kernel calls carry a jvp rule that raises: a first derivative goes through op's custom_vjp (no jvp of
    # these), any higher derivative differentiates the forward call inside op_fwd or the backward call inside op_bwd
    @functools.partial(jax.custom_jvp, nondiff_argnums=(0,))
    def bwd_prim(need_dx, *args):
        return bwd_call(need_dx, *args)

    @bwd_prim.defjvp
    def bwd_prim_jvp(need_dx, primals, tangents):
        raise NotImplementedError(SECOND_ORDER_MSG)

    @jax.custom_jvp
    def fwd_prim(*args):
        return fwd_call(*args)

    @fwd_prim.defjvp
    def fwd_prim_jvp(primals, tangents):
        raise NotImplementedError(SECOND_ORDER_MSG)

    @jax.custom_vjp
    def op(w, x, sh, *idx):
        return fwd_prim(w, x, sh, *idx)

    def op_fwd(w, x, sh, *idx):
        vals = tuple(a.value for a in (w, x, sh) + idx)
        out = fwd_prim(*vals)
        return out, ((vals,) if x.perturbed else (vals, None))        # pytree structure carries need_dx

    def op_bwd(res, g):
        vals = res[0]
        need_dx = len(res) == 1
        n_idx = len(vals) - 3
        if OB is not None:
            g = _g_tuple(g, vals[6].shape[0], OB, jdt)           # vals[6] = seg_start
            if g is None:
                return (None,) * (3 + n_idx)
        elif isinstance(g, jax.custom_derivatives.SymbolicZero):
            return (None,) * (3 + n_idx)
        dw, dx, dsh = bwd_prim(need_dx, *vals, g)
        return (dw, dx if need_dx else None, dsh) + (None,) * n_idx

    op.defvjp(op_fwd, op_bwd, symbolic_zeros=True)
    return op


def _prec_ctx(precision):
    import contextlib
    return jax.default_matmul_precision(precision) if precision else contextlib.nullcontext()


def _make_op_lastlayer(spec, dt, precision, scale=1.0, pfirst=False, use_lt=False, split=False, gather=False, sor=False):
    """custom_vjp op (h, w_last, x, sh, snd, rcv, perm, start, cnt, e_real, uidx) -> out: the _u forward of w = h @ w_last,
    the mixed (_m) backward.  precision: jax.default_matmul_precision of the two GEMMs (the radial MLP's), or None.
    scale: the kernels' output scale (see _make_op).
    use_lt (impl_jax3 (c), BAM_RADIAL_DX=lt): the dX GEMM dw @ w_last^T (E rows: mixed; U rows: pfirst) by the
    fixed-algorithm cuBLASLt op (race_v2.kernels.radial_mlp.ltdx) instead of jnp.dot."""
    # pfirst (BAM_EDGE_TP_U_BWD=pfirst): idx ends with p_rows (1,); the _p backward writes dw on the U rows (pair rows
    # first: rows < p_rows zeroed + red, the others a plain store); the dX GEMM on the U rows, no segment sum
    # split (BAM_EDGE_TP_U_BWD=split, impl_jax5 93): idx ends with the two segment sets of the backward and pp --
    # (perm1, start1, cnt1, perm2, start2, cnt2, pp (3,)); the _s backward = two passes of the _p kernel (first edge of a
    # row: store, the others: red), dw on the U rows like pfirst; the forward uses the segments of all edges
    # gather (impl_jax7, BAM_EDGE_TP_U_BWD=mixedg): idx ends with (r1, r2) [U] -- the segment edges of every shared row
    # (race.py _pair_rows2); the mixed (_m) backward writes dw per EDGE (plain stores, no zero fill, no red) and the
    # radial dX GEMM sums the two edge rows of a shared row while it loads them: dh[u] = (dw[r1[u]] + dw[r2[u]]) W^T
    # (radial_mlp.sg_dxg) -- the U-row GEMM of pfirst without its memset and vector reds
    assert not (pfirst and split) and not (gather and (pfirst or split))
    ptab_m = bool(spec.get("ptab")) and not (pfirst or split or sor)   # mixed with position-ordered index arrays: the
    #                                                             edge-indexed uidx comes last (for the segment sum)
    if gather and ptab_m:
        raise NotImplementedError("edge_tp csr: BAM_EDGE_TP_U_BWD=mixedg with a BAM_EDGE_TP_PTAB=1 library")
    n_extra = 7 if split else (2 if gather else (1 if (pfirst or ptab_m) else 0))
    # sor (impl_jax7, BAM_EDGE_TP_U_BWD=sor): the _r backward (store-or-red, dw on the U rows, one pass, no renumbering)
    urow = pfirst or split or sor                            # dw on the rows of w (else: one row per edge)
    tg_u = spec["targets"][dt]["widx"]
    tg_m = spec["targets"][dt]["split" if split else ("pfirst" if pfirst else ("sor" if sor else "mixed"))]
    ng = spec["ng_part"][dt]
    OD, NW = spec["dims"]["OD"], spec["dims"]["NW"]
    OB = _out_blocks(spec)
    jdt = jnp.float32 if dt == "f32" else jnp.float64
    one = (np.float32 if dt == "f32" else np.float64)(scale)

    def fwd_call(w, x, sh, *idx):
        if n_extra:
            idx = idx[:-n_extra]                                 # the forward (_u) has no p_rows / second segment sets
        n_out = idx[3].shape[0]
        if OB is not None:
            return tuple(jax.ffi.ffi_call(tg_u["fwd"], tuple(jax.ShapeDtypeStruct((n_out, ob), jdt) for ob in OB))(
                w, x, sh, *idx, scale=one))
        return jax.ffi.ffi_call(tg_u["fwd"], jax.ShapeDtypeStruct((n_out, OD), jdt))(w, x, sh, *idx, scale=one)

    def bwd_call(need_dx, w, x, sh, *rest):
        idx, g = rest[:-1], rest[-1]
        E = sh.shape[0]
        part = jax.ShapeDtypeStruct((ng, E, 16), jdt)
        dwe = jax.ShapeDtypeStruct(w.shape if urow else (E, NW), jdt)        # one dw row per EDGE (mixed) / per row (pfirst)
        if split:        # idx = snd, rcv, perm, start, cnt, e_real, uidx, perm1, start1, cnt1, perm2, start2, cnt2, pp
            snd_, rcv_, _p0, _s0, _c0, er_, ui_, p1, s1, c1, p2, s2, c2, pp = idx
            idx = (snd_, rcv_, p1, s1, c1, er_, ui_, p2, s2, c2, pp)
        elif ptab_m:
            idx = idx[:-1]                                       # the trailing edge-indexed uidx is not a kernel operand
        elif gather:
            idx = idx[:-2]                                       # r1, r2: operands of the dX GEMM only
        kargs = (w, x, sh) + idx + (tuple(g) if OB is not None else (g,))
        fl = (jax.ShapeDtypeStruct((w.shape[0] * ng,), jnp.int32),) if sor else ()      # sor: the counters (scratch)
        if need_dx:
            r = jax.ffi.ffi_call(tg_m["bwd"], (dwe, jax.ShapeDtypeStruct(x.shape, jdt), part) + fl)(*kargs, scale=one)
            dw_e, dx, dshp = r[:3]
        else:
            r = jax.ffi.ffi_call(tg_m["bwdn"], (dwe, part) + fl)(*kargs, scale=one)
            dw_e, dshp = r[:2]
            dx = jnp.zeros((0,), jdt)
        dsh = dshp[0] if ng == 1 else jnp.sum(dshp, axis=0)
        return dw_e, dx, dsh

    @functools.partial(jax.custom_jvp, nondiff_argnums=(0,))
    def bwd_prim(need_dx, *args):
        return bwd_call(need_dx, *args)

    @bwd_prim.defjvp
    def bwd_prim_jvp(need_dx, primals, tangents):
        raise NotImplementedError(SECOND_ORDER_MSG)

    @jax.custom_jvp
    def fwd_prim(*args):
        return fwd_call(*args)

    @fwd_prim.defjvp
    def fwd_prim_jvp(primals, tangents):
        raise NotImplementedError(SECOND_ORDER_MSG)

    def last(h, w_last):
        from race_v2.kernels.radial_mlp.jax_op import last_fwd
        return last_fwd(h, w_last, precision)                    # = the MLP's last DenseLinear (no bias); BAM_RADIAL_LAST

    @jax.custom_vjp
    def op(h, w_last, x, sh, *idx):
        return fwd_prim(last(h, w_last), x, sh, *idx)

    def op_fwd(h, w_last, x, sh, *idx):
        hv, wl = h.value, w_last.value
        vals = tuple(a.value for a in (x, sh) + idx)
        w = last(hv, wl)
        out = fwd_prim(w, *vals)
        # which inputs are perturbed: carried by the pytree STRUCTURE of the residuals (static), not as array leaves
        flags = {k: () for k, p in (("h", h.perturbed), ("wl", w_last.perturbed), ("x", x.perturbed)) if p}
        return out, (w, hv if "wl" in flags else None, wl, vals, flags)

    def op_bwd(res, g):
        w, hv, wl, vals, flags = res
        h_p, wl_p, x_p = "h" in flags, "wl" in flags, "x" in flags
        n_idx = len(vals) - 2
        if OB is not None:
            g = _g_tuple(g, vals[5].shape[0], OB, jdt)           # vals[5] = seg_start
            if g is None:
                return (None,) * (4 + n_idx)
        elif isinstance(g, jax.custom_derivatives.SymbolicZero):
            return (None,) * (4 + n_idx)
        dw_e, dx, dsh = bwd_prim(x_p, w, *vals, g)
        uidx = None if urow else vals[-3 if gather else -1]
        dh = dwl = None
        with _prec_ctx(precision):
            def dxg(dw_):                                        # last-layer dX GEMM: [rows, hidden]
                if use_lt:
                    from race_v2.kernels.radial_mlp import dx_any
                    return dx_any(dw_, wl)                       # (c): fixed cuBLASLt algorithm / SIMT GEMM (BAM_RADIAL_DX)
                return jnp.dot(dw_, wl.T)
            if gather:
                if h_p:
                    from race_v2.kernels.radial_mlp import sg_dxg
                    dh = sg_dxg(dw_e, wl, vals[-2], vals[-1])    # [U, hidden]: the two edge rows summed on load
                if wl_p:
                    dwl = jnp.dot(hv[uidx].T, dw_e)
            elif urow:
                if h_p:
                    dh = dxg(dw_e)                               # dw on the U rows: the dX GEMM as in the atomic path
                if wl_p:
                    dwl = jnp.dot(hv.T, dw_e)
            else:
                if h_p:
                    dh_e = dxg(dw_e)                             # on the E rows
                    dh = jax.ops.segment_sum(dh_e, uidx, num_segments=w.shape[0])
                if wl_p:
                    dwl = jnp.dot(hv[uidx].T, dw_e)
        if h_p and x_p and dh_tie():
            # Scheduling dependency (impl_jax5 93, BAM_EDGE_TP_DH_TIE=1): dx += min(|dh[0, 0]|, 0) = dx + 0 exactly, but
            # XLA cannot fold it, so everything downstream of dx (the node backward, the next layer's backward kernel)
            # waits for dh -- the dX GEMM that consumes dw runs right after this kernel and dw [rows, NW] dies there.
            # Without it XLA's scheduler may postpone all dX GEMMs to the end of the program (their only consumer is the
            # sum of the layers' radial cotangents): with dw as large as w the simulated peak is the same either way,
            # but then four dw arrays are alive at once and the rematerialisation pass (which can recompute w = h W but
            # not a custom-call output) cannot bring a large bucket under its memory limit (water 24,000: 84 GiB
            # instead of <= 72 GiB; jobs 22436 / HLO dump).
            dx = dx + jnp.minimum(jnp.abs(dh[0, 0]), jnp.zeros((), dh.dtype)).astype(dx.dtype)
        return (dh, dwl, dx if x_p else None, dsh) + (None,) * n_idx

    op.defvjp(op_fwd, op_bwd, symbolic_zeros=True)
    return op


def dh_tie() -> bool:
    """BAM_EDGE_TP_DH_TIE (read at trace time; default 1): see _make_op_lastlayer.op_bwd."""
    import os
    return (os.environ.get("BAM_EDGE_TP_DH_TIE", "1") or "1").strip() != "0"


def edge_tensor_product_lastlayer(key, h, w_last, x, sh, senders, segs: Segments, weight_index, receivers=None,
                                  precision=None, olay="seg", scale=1.0, p_rows=None, split=None, gather=None, sor=False):
    """edge_tensor_product(key, h @ w_last, x, sh, senders, segs, weight_index) with the radial MLP's last layer inside
    the op (module docstring: mixed backward).  h [U, hidden] (the last hidden activation on the shared rows),
    w_last [hidden, NW], weight_index [E] in [0, U) (checked by the kernels for the segment edges).  precision: the
    jax.default_matmul_precision of the radial MLP (race.py BAM_RADIAL_MATMUL_PRECISION), or None (the ambient one)."""
    _, spec, _ = library(key, olay=olay)
    dt = _dt(h.dtype)
    # split = (segs1, segs2, pp): BAM_EDGE_TP_U_BWD=split (race.py _pair_split: segments of the first / the other segment
    # edges of every shared row, pp = [rows without a segment edge (numbered first), 0, rows of w])
    if sum(a is not None for a in (split, p_rows, gather)) + bool(sor) > 1:
        raise ValueError("edge_tp csr: p_rows (pfirst), split, gather (mixedg) and sor are exclusive")
    bmode = ("split" if split is not None else ("pfirst" if p_rows is not None else
             ("mixedg" if gather is not None else ("sor" if sor else "mixed"))))
    if (bmode if bmode != "mixedg" else "mixed") not in spec["targets"].get(dt, {}):
        raise RuntimeError(f"edge_tp csr: library {spec['hash']} has no {bmode} backward (gen {spec.get('gen_version')})")
    for a, nm in ((w_last, "w_last"), (x, "x"), (sh, "sh")):
        if jnp.dtype(a.dtype) != jnp.dtype(h.dtype):
            raise TypeError(f"edge_tp csr: dtypes differ (h {h.dtype}, {nm} {a.dtype})")
    E = sh.shape[0]
    NW = spec["dims"]["NW"]
    if h.ndim != 2 or w_last.shape != (h.shape[1], NW):
        raise ValueError(f"edge_tp csr: h {h.shape} / w_last {w_last.shape}, expected [U, k] / [k, {NW}]")
    if senders.shape != (E,) or segs.n_edges != E:
        raise ValueError(f"edge_tp csr: {E} edges in sh, senders {senders.shape}, segments over {segs.n_edges} edges")
    rcv = segs.receivers if receivers is None else receivers
    if rcv is None or getattr(rcv, "shape", None) != (E,):
        raise ValueError(f"edge_tp csr: the receivers ({E},) the segments were built from are needed")
    if weight_index is None or weight_index.shape != (E,):
        raise ValueError(f"edge_tp csr: weight_index {None if weight_index is None else weight_index.shape}, expected ({E},)")
    pf = p_rows is not None
    from race_v2.kernels.radial_mlp import dx_mode
    from race_v2.kernels.radial_mlp import last_mode
    use_lt = dx_mode() in ("lt", "sg")
    k = (spec["hash"], dt, "lastlayer", precision, float(scale), bmode, use_lt, dh_tie(), dx_mode(), last_mode())
    if k not in _OPS:
        _OPS[k] = _make_op_lastlayer(spec, dt, precision, float(scale), pfirst=pf, use_lt=use_lt, split=split is not None,
                                     gather=gather is not None, sor=bool(sor))
    STATS["csr_calls"] += 1
    STATS[bmode + "_calls"] = STATS.get(bmode + "_calls", 0) + 1
    pt = _ptab(spec, segs)
    if spec.get("ptab") and split is not None:
        raise NotImplementedError("edge_tp csr: BAM_EDGE_TP_U_BWD=split with a BAM_EDGE_TP_PTAB=1 library (two segment sets "
                                  "would need two sets of position-ordered index arrays)")
    idx = (pt(senders.astype(jnp.int32)), pt(jnp.asarray(rcv).astype(jnp.int32)), segs.perm, segs.start, segs.cnt, segs.e_real,
           pt(weight_index.astype(jnp.int32)))
    if pf:
        idx = idx + (jnp.asarray(p_rows, jnp.int32).reshape((1,)),)
    elif spec.get("ptab") and split is None:
        idx = idx + (weight_index.astype(jnp.int32),)            # mixed: the edge-indexed uidx (segment sum of dh)
    if gather is not None:
        r1, r2 = gather
        if r1.shape != (h.shape[0],) or r2.shape != (h.shape[0],):
            raise ValueError(f"edge_tp csr: gather rows {r1.shape} / {r2.shape}, expected ({h.shape[0]},)")
        idx = idx + (jnp.asarray(r1, jnp.int32), jnp.asarray(r2, jnp.int32))
    if split is not None:
        s1, s2, pp = split
        for sg in (s1, s2):
            if sg.n_edges != E or sg.n_out != segs.n_out:
                raise ValueError(f"edge_tp csr: split segments over {sg.n_edges} edges / {sg.n_out} rows, expected {E} / {segs.n_out}")
        idx = idx + (s1.perm, s1.start, s1.cnt, s2.perm, s2.start, s2.cnt, jnp.asarray(pp, jnp.int32).reshape((3,)))
    return _OPS[k](h, w_last, x, sh, *idx)


def edge_tensor_product(key, w, x, sh, senders, segs: Segments, weight_index=None, receivers=None, olay="seg",
                        scale=1.0):
    """out[r] = sum_{real e: rcv[e] = r} TP(w[e] (or w[weight_index[e]]), x[senders[e]], sh[e]) for the descriptor key
    (irreps_in, sh_irreps, irreps_out) of race.py _cue_descriptor; x, sh, out in the cue ir_mul layout.
    receivers: the receivers the segments were built from (default segs.receivers); the kernels check
    receivers[perm[i]] == row for every segment edge.
    Shapes / lengths are checked on the host (trace time here, and again by the FFI handlers); the VALUES of the segment
    arrays, receivers, senders and weight_index are checked by the kernels (device guard: a violation stops the kernel
    with 'racev2 edge_tp guard: ...' and cudaErrorAssert, never a silent out-of-range access).  weight_index rows shared
    by at most 2 edges give bitwise deterministic dw."""
    _, spec, _ = library(key, olay=olay)
    dt = _dt(w.dtype)
    if jnp.dtype(x.dtype) != jnp.dtype(w.dtype) or jnp.dtype(sh.dtype) != jnp.dtype(w.dtype):
        raise TypeError(f"edge_tp csr: dtypes differ (w {w.dtype}, x {x.dtype}, sh {sh.dtype})")
    E = sh.shape[0]
    if senders.shape != (E,) or segs.n_edges != E:
        raise ValueError(f"edge_tp csr: {E} edges in sh, senders {senders.shape}, segments over {segs.n_edges} edges")
    rcv = segs.receivers if receivers is None else receivers
    if rcv is None or getattr(rcv, "shape", None) != (E,):
        raise ValueError(f"edge_tp csr: the receivers ({E},) the segments were built from are needed (pass receivers= or "
                         f"build_segments(..., keep_receivers=True)); got {None if rcv is None else rcv.shape}")
    if weight_index is not None and weight_index.shape != (E,):
        raise ValueError(f"edge_tp csr: weight_index {weight_index.shape}, expected ({E},)")
    widx = weight_index is not None
    k = (spec["hash"], dt, widx, float(scale))
    if k not in _OPS:
        _OPS[k] = _make_op(spec, dt, widx, float(scale))
    STATS["csr_calls"] += 1
    pt = _ptab(spec, segs)
    idx = (pt(senders.astype(jnp.int32)), pt(jnp.asarray(rcv).astype(jnp.int32)), segs.perm, segs.start, segs.cnt, segs.e_real)
    if widx:
        idx = idx + (pt(weight_index.astype(jnp.int32)),)
    return _OPS[k](w, x, sh, *idx)


def _ptab(spec, segs):
    """BAM_EDGE_TP_PTAB libraries (spec['ptab']): the kernels read the index arrays at the segment position -> a[perm]
    (three int32 gathers per traced call; XLA merges the repeats of the layers); else the identity."""
    if spec.get("ptab"):
        return lambda a: a[segs.perm]
    return lambda a: a
