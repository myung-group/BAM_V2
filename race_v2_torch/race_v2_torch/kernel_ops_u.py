"""Shared radial rows ("J2") for the torch.compile path: the csr edge kernels with a weight index (impl_torch stage 2b).

The radial weights of an edge depend on |r_ij| and on the ordered species pair only, so the two edges i <- j and j <- i of ONE
species have the same row. With uidx [E] (row of every edge) the radial MLP runs on the U unique rows (U / E = 0.72 for
water) and the edge kernel reads w[uidx[e]]:
    out[r] = scale * sum_{e in segment r} TP(w[uidx[e]], x[snd[e]], sh[e])
The kernels are the weight-index instances of the generated edge_tp library (edge_tp-6, kernels/edge_tp/gen.py; the same
library file as the plain instances of kernel_ops.py):
    forward   _u   (launcher 'widx')
    backward  _p   (launcher 'pfirst', default): the rows come ordered "pair rows first" (RACEv2KL._pair_first): rows [0, P) are
                   written by two segment edges (or none) -> the launcher zeroes them and the kernel accumulates (vector red, a
                   two-term sum: order independent, bitwise deterministic); rows [P, U) are written by exactly one edge -> plain
                   store. dw [U, NW]: the last radial layer's input gradient is a product on U rows.
              _u   (launcher 'widx', atomic True): memset of the whole dw + red for every row (reference of the row logic)
    (the mixed backward _m of the JAX path -- dw per edge, product on E rows, then a segment sum -- is not used: it exists there
    to keep XLA's memory in check; here pair-rows-first gives the smaller product and the smaller dw.)
Ops (torch.library.custom_op, first derivatives only; RACEV2_TORCH_KERNEL_REF=1 / no library: plain-torch reference):
    racev2::edge_tp_lsu_fwd / _bwd       'big' layers, output / cotangent as 4 arrays per degree (olayout 'lsplit')
    racev2::edge_tp_sgu_fwd / _bwd       layer 0 (one output array, cue ir_mul layout)
    racev2::edge_radial_lsu_fwd / _bwd   'big' layers with the last radial layer inside (RACEV2_TORCH_RADIAL_W=remat)"""
import ctypes
import glob
import json
import os
from typing import Dict, List, Tuple

import torch
from torch import Tensor

from . import kernel_ops as KO

_P, _LL, _I = KO._P, KO._LL, KO._I
_UL: Dict[str, dict] = {}


def load_edge_u(key, olay: str) -> str:
    """The weight-index instances of descriptor key with output layout olay ('lsplit': big layers, 'seg': layer 0)."""
    key = tuple(str(k) for k in key)
    gen = KO._module("racev2_edge_tp_gen6", os.path.join(KO._KROOT, "edge_tp", "gen.py"))
    dims, paths, kind = gen.descriptor(*key)
    ol = gen.olayout(dims, paths, kind, olay)
    digest = gen.descriptor_digest(dims, paths)
    name = f"u{olay}_{digest}"
    if name in _UL:
        return name
    C = dims["C"]
    if ol is None:
        ob, where = [dims["OD"]], [(0, p["ooff"], C) for p in paths]
    else:
        ob, where = list(ol["OB"]), [ol["ref"][q] for q in range(len(paths))]
    if len(ob) not in (1, 4):
        raise NotImplementedError(f"edge_tp weight index: {len(ob)} output arrays")
    ent = dict(dims=dims, OB=ob, nb=len(ob), paths=paths, where=where, fn=None, ng={"f32": 3, "f64": 3}, kind=kind)
    if not KO.REF:
        found = []
        for js in sorted(glob.glob(os.path.join(KO._KCACHE, "libracev2_edge_tp_*.json"))):
            with open(js) as f:
                spec = json.load(f)
            if tuple(spec.get("key", ())) == key and spec.get("ffi") is False and spec.get("olay") == olay \
                    and "pfirst" in spec.get("launchers", {}).get("f32", {}):
                found.append((js, spec))
        if len(found) != 1:
            raise RuntimeError(f"edge_tp weight index: {len(found)} no-FFI {olay} libraries for {key} in {KO._KCACHE} (build: "
                               f"python -m race_v2_torch.build_kernels on a GPU node)")
        js, spec = found[0]
        if spec.get("descriptor_digest") != digest or spec.get("abi") != 1 or spec["dims"] != dims:
            raise RuntimeError(f"edge_tp weight index: library {js} does not match the descriptor of this environment")
        lib = ctypes.CDLL(os.path.join(os.path.dirname(js), spec["so"]), mode=ctypes.RTLD_LOCAL)
        es = getattr(lib, spec["error_string"])
        es.restype, es.argtypes = ctypes.c_char_p, [_I]
        fns = {}
        common = [_P, _P, _LL, _P, _LL, _P, _LL, _P, _P, _P, _P, _P, _LL, _P, _P]
        nb = len(ob)
        for dt, S in (("f32", ctypes.c_float), ("f64", ctypes.c_double)):
            ln = spec["launchers"][dt]
            f = getattr(lib, ln["widx"]["fwd"])
            f.argtypes, f.restype = common + [_P] * nb + [S], _I
            fns[(dt, "fwd")] = f
            for k in ("bwd", "bwdn"):
                f = getattr(lib, ln["pfirst"][k])
                f.argtypes, f.restype = common + [_P] + [_P] * nb + [_P, _P, _P, S], _I
                fns[(dt, k, False)] = f
                f = getattr(lib, ln["widx"][k])
                f.argtypes, f.restype = common + [_P] * nb + [_P, _P, _P, S], _I
                fns[(dt, k, True)] = f
                if "sor" in ln:                    # impl_jax7 store-or-red (edge_tp-9): p_rows -> the counters flg
                    f = getattr(lib, ln["sor"][k])
                    f.argtypes, f.restype = common + [_P] + [_P] * nb + [_P, _P, _P, S], _I
                    fns[(dt, k, "sor")] = f
        ent.update(fn=fns, es=es, lib=lib, ng=spec["ng_part"], so=spec["so"])
    _UL[name] = ent
    return name


def u_bwd() -> str:
    """RACEV2_TORCH_U_BWD (impl_jax7): 'pfirst' (default) or 'sor' -- the backward kernel of the shared radial rows."""
    v = os.environ.get("RACEV2_TORCH_U_BWD", U_BWD_DEFAULT).strip().lower() or U_BWD_DEFAULT
    if v not in ("pfirst", "sor"):
        raise ValueError(f"RACEV2_TORCH_U_BWD must be pfirst or sor, got {v!r}")
    return v


U_BWD_DEFAULT = "pfirst"


# ------------------------------------------------------------------------------------------------ reference (plain torch)
def _cols(L: dict, q: int, device) -> Tuple[int, Tensor]:
    """(output array, columns [d3 * C] of path q's segment (component-major, then channel))"""
    p, C = L["paths"][q], L["dims"]["C"]
    b, pos, stride = L["where"][q]
    k = torch.arange(p["d3"], device=device)[:, None] * stride
    c = torch.arange(C, device=device)[None, :]
    return b, (pos + k + c).reshape(-1)


def _cf(p: dict, ref: Tensor) -> Tensor:
    cf = torch.zeros((p["d1"], p["d2"], p["d3"]), dtype=ref.dtype, device=ref.device)
    for (i, j, k, c) in p["nz"]:
        cf[i, j, k] = c
    return cf


def _ref_fwd(L: dict, w, x, sh, snd, rcv, perm, cnt, uidx, scale: float) -> List[Tensor]:
    C = L["dims"]["C"]
    n = cnt.shape[0]
    e_in = perm[:int(cnt.sum())].long()
    ws = w.index_select(0, uidx.long().index_select(0, e_in))
    xs, shs, r = x.index_select(0, snd.long().index_select(0, e_in)), sh.index_select(0, e_in), rcv.long().index_select(0, e_in)
    outs = [torch.zeros((n, ob), dtype=w.dtype, device=w.device) for ob in L["OB"]]
    for q, p in enumerate(L["paths"]):
        wq = ws[:, p["w"] * C:(p["w"] + 1) * C]
        xq = xs[:, p["xoff"]:p["xoff"] + p["d1"] * C].reshape(-1, p["d1"], C)
        sq = shs[:, p["shoff"]:p["shoff"] + p["d2"]]
        msg = torch.einsum("ec,eic,ej,ijk->ekc", wq, xq, sq, _cf(p, w))
        agg = torch.zeros((n, p["d3"], C), dtype=w.dtype, device=w.device).index_add(0, r, msg)
        b, cols = _cols(L, q, w.device)
        outs[b][:, cols] = scale * agg.reshape(n, -1)
    return outs


def _ref_bwd(L: dict, w, x, sh, snd, rcv, perm, cnt, uidx, gs, scale: float, need_dx: bool):
    C = L["dims"]["C"]
    n = cnt.shape[0]
    e_in = perm[:int(cnt.sum())].long()
    u_in = uidx.long().index_select(0, e_in)
    s_in = snd.long().index_select(0, e_in)
    ws, xs, shs, r = w.index_select(0, u_in), x.index_select(0, s_in), sh.index_select(0, e_in), rcv.long().index_select(0, e_in)
    dws, dxs, dshs = torch.zeros_like(ws), torch.zeros_like(xs), torch.zeros_like(shs)
    for q, p in enumerate(L["paths"]):
        cf = _cf(p, w)
        b, cols = _cols(L, q, w.device)
        gm = scale * gs[b].index_select(1, cols).reshape(n, p["d3"], C).index_select(0, r)
        wq = ws[:, p["w"] * C:(p["w"] + 1) * C]
        xq = xs[:, p["xoff"]:p["xoff"] + p["d1"] * C].reshape(-1, p["d1"], C)
        sq = shs[:, p["shoff"]:p["shoff"] + p["d2"]]
        dws[:, p["w"] * C:(p["w"] + 1) * C] += torch.einsum("ekc,eic,ej,ijk->ec", gm, xq, sq, cf)
        dxs[:, p["xoff"]:p["xoff"] + p["d1"] * C] += torch.einsum("ekc,ec,ej,ijk->eic", gm, wq, sq, cf).reshape(-1, p["d1"] * C)
        dshs[:, p["shoff"]:p["shoff"] + p["d2"]] += torch.einsum("ekc,ec,eic,ijk->ej", gm, wq, xq, cf)
    dw = torch.zeros_like(w).index_add(0, u_in, dws)
    dsh = torch.zeros_like(sh).index_copy(0, e_in, dshs)
    dx = torch.zeros_like(x).index_add(0, s_in, dxs) if need_dx else x.new_empty((0, x.shape[1]))
    return dw, dx, dsh


# ------------------------------------------------------------------------------------------------ kernel calls
def _shapes(L, w, x, sh, snd, rcv, perm, start, cnt, e_real, uidx, p_rows):
    d = L["dims"]
    E = sh.shape[0]
    if (w.dim() != 2 or w.shape[1] != d["NW"] or x.dim() != 2 or x.shape[1] != d["XD"] or sh.dim() != 2 or sh.shape[1] != d["SD"]
            or snd.numel() != E or rcv.numel() != E or perm.numel() != E or uidx.numel() != E or start.numel() != cnt.numel()
            or e_real.numel() != 1 or p_rows.numel() != 1 or w.dtype != x.dtype or sh.dtype != x.dtype):
        raise ValueError(f"edge_tp weight index: shapes w {tuple(w.shape)} x {tuple(x.shape)} sh {tuple(sh.shape)} snd "
                         f"{snd.numel()} rcv {rcv.numel()} perm {perm.numel()} uidx {uidx.numel()} start {start.numel()} cnt "
                         f"{cnt.numel()}, dims {d}")


def _ints(*ts):
    return [KO._arr(t, torch.int32) for t in ts]


def fwd_call(L: dict, w, x, sh, snd, rcv, perm, start, cnt, e_real, uidx, p_rows, scale: float) -> List[Tensor]:
    _shapes(L, w, x, sh, snd, rcv, perm, start, cnt, e_real, uidx, p_rows)
    if L["fn"] is None:
        return _ref_fwd(L, w, x, sh, snd, rcv, perm, cnt, uidx, scale)
    w, x, sh = KO._arr(w), KO._arr(x), KO._arr(sh)
    snd, rcv, perm, start, cnt, e_real, uidx = _ints(snd, rcv, perm, start, cnt, e_real, uidx)
    n_seg = start.shape[0]
    outs = [torch.empty((n_seg, ob), dtype=x.dtype, device=x.device) for ob in L["OB"]]
    rc = L["fn"][(KO._dt(x), "fwd")](KO._stream(x), KO._ptr(w), w.shape[0], KO._ptr(x), x.shape[0], KO._ptr(sh), sh.shape[0],
                                     KO._ptr(snd), KO._ptr(rcv), KO._ptr(perm), KO._ptr(start), KO._ptr(cnt), n_seg,
                                     KO._ptr(e_real), KO._ptr(uidx), *[KO._ptr(o) for o in outs], scale)
    KO._check(L, rc, "edge_tp weight index fwd")
    return outs


def bwd_call(L: dict, w, x, sh, snd, rcv, perm, start, cnt, e_real, uidx, p_rows, gs: List[Tensor], scale: float,
             need_dx: bool, atomic: bool):
    """-> (dw [rows of w, NW], dx [n_x, XD] (need_dx, else [0, XD]), dsh [E, 16])"""
    _shapes(L, w, x, sh, snd, rcv, perm, start, cnt, e_real, uidx, p_rows)
    n_seg = start.shape[0]
    if len(gs) != L["nb"]:
        raise ValueError(f"edge_tp weight index bwd: {len(gs)} cotangent arrays, expected {L['nb']}")
    for g, ob in zip(gs, L["OB"]):
        if g.shape != (n_seg, ob) or g.dtype != x.dtype:
            raise ValueError(f"edge_tp weight index bwd: g {tuple(g.shape)} {g.dtype}, expected ({n_seg}, {ob})")
    if L["fn"] is None:
        return _ref_bwd(L, w, x, sh, snd, rcv, perm, cnt, uidx, gs, scale, need_dx)
    w, x, sh = KO._arr(w), KO._arr(x), KO._arr(sh)
    gs = [KO._arr(g) for g in gs]
    snd, rcv, perm, start, cnt, e_real, uidx, p_rows = _ints(snd, rcv, perm, start, cnt, e_real, uidx, p_rows)
    dt = KO._dt(x)
    E = sh.shape[0]
    dw = torch.empty_like(w)
    dx = torch.empty_like(x) if need_dx else x.new_empty((0, x.shape[1]))
    dsh = torch.empty((L["ng"][dt], E, sh.shape[1]), dtype=x.dtype, device=x.device)
    head = [KO._stream(x), KO._ptr(w), w.shape[0], KO._ptr(x), x.shape[0], KO._ptr(sh), E, KO._ptr(snd), KO._ptr(rcv),
            KO._ptr(perm), KO._ptr(start), KO._ptr(cnt), n_seg, KO._ptr(e_real), KO._ptr(uidx)]
    mode = bool(atomic)
    if not atomic:
        if u_bwd() == "sor" and (dt, "bwd", "sor") in L["fn"]:
            # store-or-red (RACEV2_TORCH_U_BWD=sor): one pass, no memset; works for any row order (the pair-rows-first
            # numbering of RACEv2KL is kept but not needed)
            flg = torch.empty((w.shape[0] * L["ng"][dt],), dtype=torch.int32, device=x.device)
            head.append(KO._ptr(flg))
            mode = "sor"
        else:
            head.append(KO._ptr(p_rows))
    rc = L["fn"][(dt, "bwd" if need_dx else "bwdn", mode)](
        *head, *[KO._ptr(g) for g in gs], KO._ptr(dw), KO._ptr(dx) if need_dx else _P(0), KO._ptr(dsh), scale)
    KO._check(L, rc, "edge_tp weight index bwd")
    return dw, dx, dsh.sum(0)


# ------------------------------------------------------------------------------------------------ ops: big layers (4 arrays)
@torch.library.custom_op("racev2::edge_tp_lsu_fwd", mutates_args=())
def edge_tp_lsu_fwd(w: Tensor, x: Tensor, sh: Tensor, snd: Tensor, rcv: Tensor, perm: Tensor, start: Tensor, cnt: Tensor,
                    e_real: Tensor, uidx: Tensor, p_rows: Tensor, lib: str, scale: float,
                    atomic: bool) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """w [U, NW] (shared rows, pair rows first: p_rows [1] = number of rows written by two segment edges or none)"""
    o = fwd_call(_UL[lib], w, x, sh, snd, rcv, perm, start, cnt, e_real, uidx, p_rows, scale)
    return o[0], o[1], o[2], o[3]


@edge_tp_lsu_fwd.register_fake
def _(w, x, sh, snd, rcv, perm, start, cnt, e_real, uidx, p_rows, lib, scale, atomic):
    ob = _UL[lib]["OB"]
    n = start.shape[0]
    return x.new_empty((n, ob[0])), x.new_empty((n, ob[1])), x.new_empty((n, ob[2])), x.new_empty((n, ob[3]))


@torch.library.custom_op("racev2::edge_tp_lsu_bwd", mutates_args=())
def edge_tp_lsu_bwd(w: Tensor, x: Tensor, sh: Tensor, snd: Tensor, rcv: Tensor, perm: Tensor, start: Tensor, cnt: Tensor,
                    e_real: Tensor, uidx: Tensor, p_rows: Tensor, g0: Tensor, g1: Tensor, g2: Tensor, g3: Tensor, lib: str,
                    scale: float, atomic: bool, need_dx: bool) -> Tuple[Tensor, Tensor, Tensor]:
    return bwd_call(_UL[lib], w, x, sh, snd, rcv, perm, start, cnt, e_real, uidx, p_rows, [g0, g1, g2, g3], scale, need_dx,
                    atomic)


@edge_tp_lsu_bwd.register_fake
def _(w, x, sh, snd, rcv, perm, start, cnt, e_real, uidx, p_rows, g0, g1, g2, g3, lib, scale, atomic, need_dx):
    dx = x.new_empty(x.shape) if need_dx else x.new_empty((0, x.shape[1]))
    return w.new_empty(w.shape), dx, sh.new_empty(sh.shape)


def _lsu_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:11])
    ctx.lib, ctx.scale, ctx.atomic = inputs[11], inputs[12], inputs[13]


def _lsu_backward(ctx, g0, g1, g2, g3):
    s = ctx.saved_tensors
    need_dx = bool(ctx.needs_input_grad[1])
    dw, dx, dsh = torch.ops.racev2.edge_tp_lsu_bwd(*s, g0, g1, g2, g3, ctx.lib, ctx.scale, ctx.atomic, need_dx)
    return (dw, (dx if need_dx else None), dsh) + (None,) * 11


edge_tp_lsu_fwd.register_autograd(_lsu_backward, setup_context=_lsu_setup)
edge_tp_lsu_bwd.register_autograd(KO._raise2, setup_context=KO._no_ctx)


# ------------------------------------------------------------------------------------------------ ops: layer 0 (one array)
@torch.library.custom_op("racev2::edge_tp_sgu_fwd", mutates_args=())
def edge_tp_sgu_fwd(w: Tensor, x: Tensor, sh: Tensor, snd: Tensor, rcv: Tensor, perm: Tensor, start: Tensor, cnt: Tensor,
                    e_real: Tensor, uidx: Tensor, p_rows: Tensor, lib: str, scale: float, atomic: bool) -> Tensor:
    return fwd_call(_UL[lib], w, x, sh, snd, rcv, perm, start, cnt, e_real, uidx, p_rows, scale)[0]


@edge_tp_sgu_fwd.register_fake
def _(w, x, sh, snd, rcv, perm, start, cnt, e_real, uidx, p_rows, lib, scale, atomic):
    return x.new_empty((start.shape[0], _UL[lib]["OB"][0]))


@torch.library.custom_op("racev2::edge_tp_sgu_bwd", mutates_args=())
def edge_tp_sgu_bwd(w: Tensor, x: Tensor, sh: Tensor, snd: Tensor, rcv: Tensor, perm: Tensor, start: Tensor, cnt: Tensor,
                    e_real: Tensor, uidx: Tensor, p_rows: Tensor, g: Tensor, lib: str, scale: float, atomic: bool,
                    need_dx: bool) -> Tuple[Tensor, Tensor, Tensor]:
    return bwd_call(_UL[lib], w, x, sh, snd, rcv, perm, start, cnt, e_real, uidx, p_rows, [g], scale, need_dx, atomic)


@edge_tp_sgu_bwd.register_fake
def _(w, x, sh, snd, rcv, perm, start, cnt, e_real, uidx, p_rows, g, lib, scale, atomic, need_dx):
    dx = x.new_empty(x.shape) if need_dx else x.new_empty((0, x.shape[1]))
    return w.new_empty(w.shape), dx, sh.new_empty(sh.shape)


def _sgu_backward(ctx, g):
    s = ctx.saved_tensors
    need_dx = bool(ctx.needs_input_grad[1])
    dw, dx, dsh = torch.ops.racev2.edge_tp_sgu_bwd(*s, g, ctx.lib, ctx.scale, ctx.atomic, need_dx)
    return (dw, (dx if need_dx else None), dsh) + (None,) * 11


edge_tp_sgu_fwd.register_autograd(_sgu_backward, setup_context=_lsu_setup)
edge_tp_sgu_bwd.register_autograd(KO._raise2, setup_context=KO._no_ctx)


# ------------------------------------------------------------------------------------------------ ops: last radial layer inside
@torch.library.custom_op("racev2::edge_radial_lsu_fwd", mutates_args=())
def edge_radial_lsu_fwd(a: Tensor, wl: Tensor, wlt: Tensor, x: Tensor, sh: Tensor, snd: Tensor, rcv: Tensor, perm: Tensor,
                        start: Tensor, cnt: Tensor, e_real: Tensor, uidx: Tensor, p_rows: Tensor, lib: str, scale: float,
                        triton: bool, cfg: str, atomic: bool) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """a [U, 64] (hidden radial output of the shared rows) -> the 4 output blocks for w = a @ wl [U, NW]; w is not kept"""
    w = KO._last_mm(a, wl, triton)
    o = fwd_call(_UL[lib], w, x, sh, snd, rcv, perm, start, cnt, e_real, uidx, p_rows, scale)
    del w
    return o[0], o[1], o[2], o[3]


@edge_radial_lsu_fwd.register_fake
def _(a, wl, wlt, x, sh, snd, rcv, perm, start, cnt, e_real, uidx, p_rows, lib, scale, triton, cfg, atomic):
    ob = _UL[lib]["OB"]
    n = start.shape[0]
    return x.new_empty((n, ob[0])), x.new_empty((n, ob[1])), x.new_empty((n, ob[2])), x.new_empty((n, ob[3]))


@torch.library.custom_op("racev2::edge_radial_lsu_bwd", mutates_args=())
def edge_radial_lsu_bwd(a: Tensor, wl: Tensor, wlt: Tensor, x: Tensor, sh: Tensor, snd: Tensor, rcv: Tensor, perm: Tensor,
                        start: Tensor, cnt: Tensor, e_real: Tensor, uidx: Tensor, p_rows: Tensor, g0: Tensor, g1: Tensor,
                        g2: Tensor, g3: Tensor, lib: str, scale: float, triton: bool, cfg: str, atomic: bool,
                        need_dx: bool) -> Tuple[Tensor, Tensor, Tensor]:
    """-> (da [U, 64], dx, dsh): w = a @ wl again, the kernel's backward (dw on the U rows), da = dw @ wl^T"""
    w = KO._last_mm(a, wl, triton)
    dw, dx, dsh = bwd_call(_UL[lib], w, x, sh, snd, rcv, perm, start, cnt, e_real, uidx, p_rows, [g0, g1, g2, g3], scale,
                           need_dx, atomic)
    del w
    da = KO._ltdx_call(dw, wl, cfg) if cfg else torch.mm(dw, wlt)
    del dw
    return da, dx, dsh


@edge_radial_lsu_bwd.register_fake
def _(a, wl, wlt, x, sh, snd, rcv, perm, start, cnt, e_real, uidx, p_rows, g0, g1, g2, g3, lib, scale, triton, cfg, atomic,
      need_dx):
    dx = x.new_empty(x.shape) if need_dx else x.new_empty((0, x.shape[1]))
    return a.new_empty(a.shape), dx, sh.new_empty(sh.shape)


def _eru_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:13])
    ctx.lib, ctx.scale, ctx.triton, ctx.cfg, ctx.atomic = inputs[13], inputs[14], inputs[15], inputs[16], inputs[17]


def _eru_backward(ctx, g0, g1, g2, g3):
    s = ctx.saved_tensors
    need_dx = bool(ctx.needs_input_grad[3])
    da, dx, dsh = torch.ops.racev2.edge_radial_lsu_bwd(*s, g0, g1, g2, g3, ctx.lib, ctx.scale, ctx.triton, ctx.cfg, ctx.atomic,
                                                       need_dx)
    return (da, None, None, (dx if need_dx else None), dsh) + (None,) * 13


edge_radial_lsu_fwd.register_autograd(_eru_backward, setup_context=_eru_setup)
edge_radial_lsu_bwd.register_autograd(KO._raise2, setup_context=KO._no_ctx)


# ------------------------------------------------------------------------------------------------ pairing (outside the graph)
def pair_edges(pos: Tensor, species: Tensor, receivers: Tensor, senders: Tensor, shift: Tensor, window: int = 3):
    """Rows of the shared radial weights of an edge list, on the device, no host synchronization (the algorithm of dsMD's
    PjrtEdgePairs for the JAX path, written with tensor operators): the edges are sorted by the key min(i, j) * n + max(i, j)
    (edges of two different species: a sentinel, never paired); an edge's partner is an edge of the same key with receiver
    and sender exchanged and the opposite vector (|v + v'| <= tol per component; the images of one pair differ by lattice
    vectors), looked for among the `window` neighbours on either side in the sorted order (an edge without a partner there
    keeps a row of its own: always exact). The first edge of a mutual pair and every unpaired edge own a row.
    -> (partner [E] (-1: none), rep [E] bool (owns a row), row [E] (row of the rep edges), n_rows (0-dim, device))"""
    e = receivers.shape[0]
    n = pos.shape[0]
    r, s = receivers.long(), senders.long()
    same = species.index_select(0, r) == species.index_select(0, s)
    sentinel = n * n
    key = torch.where(same, torch.minimum(r, s) * n + torch.maximum(r, s), torch.full_like(r, sentinel))
    skey, order = torch.sort(key)
    v = pos.index_select(0, s) - pos.index_select(0, r) + shift
    vs, rs, ss = v.index_select(0, order), r.index_select(0, order), s.index_select(0, order)
    tol = 1e-6 if pos.dtype == torch.float64 else 1e-4
    live = skey != sentinel
    part = torch.full_like(order, -1)
    for d in range(1, int(window) + 1):
        for o in (d, -d):
            ok = (live & (torch.roll(skey, -o) == skey) & (torch.roll(rs, -o) == ss) & (torch.roll(ss, -o) == rs)
                  & ((vs + torch.roll(vs, -o, 0)).abs().amax(dim=1) <= tol))
            part = torch.where((part < 0) & ok, torch.roll(order, -o), part)
    partner = torch.empty_like(part).scatter_(0, order, part)
    ar = torch.arange(e, dtype=partner.dtype, device=partner.device)
    mutual = (partner >= 0) & (partner.index_select(0, partner.clamp(min=0)) == ar)
    partner = torch.where(mutual, partner, torch.full_like(partner, -1))
    rep = (~mutual) | (ar < partner)
    row = torch.cumsum(rep.to(torch.int64), 0) - 1
    return partner, rep, row, (row[-1] + 1 if e > 0 else torch.zeros((), dtype=torch.int64, device=pos.device))


def fill_rows(partner: Tensor, rep: Tensor, row: Tensor, n_rows: int, e_pad: int, u_pad: int):
    """uidx [e_pad], urep [u_pad] (int64, device) of a bucket from pair_edges (n_rows = its row count on the host): real edges
    take their pair's row; the padding edges (e >= E: no message) spread over the padding rows n_rows .. u_pad - 1 (over all
    rows when there is none), the padding rows take padding edges in turn as their radial input (any edge when there is none):
    dsMD's rows_fill_kernel."""
    e = partner.shape[0]
    dev = partner.device
    if n_rows > u_pad or e > e_pad or u_pad < 1:
        raise ValueError(f"shared radial rows: {e} edges / {n_rows} rows do not fit the bucket {e_pad} / {u_pad}")
    uidx = torch.where(rep, row, row.index_select(0, partner.clamp(min=0)))
    pad, spare = e_pad - e, u_pad - n_rows
    if pad > 0:
        t = torch.arange(pad, dtype=torch.int64, device=dev)
        uidx = torch.cat([uidx, (n_rows + t % spare) if spare > 0 else (t % u_pad)])
    t = torch.arange(u_pad + 1, dtype=torch.int64, device=dev)
    urep = (e + torch.remainder(t - n_rows, pad)) if pad > 0 else torch.remainder(t - n_rows, max(e, 1))
    ar = torch.arange(e, dtype=torch.int64, device=dev)
    urep = urep.scatter(0, torch.where(rep, row, torch.full_like(row, u_pad)), ar)[:u_pad]
    return uidx, urep
