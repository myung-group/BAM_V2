"""Custom CUDA kernels of the torch.compile path as torch custom ops (impl_torch stage 2, jobs 92_*): the ports of the JAX-side
node / radial work (impl_jax4, impl_jax3). The kernels are the generated ones of the JAX path (the one source tree
race_v2/kernels, built without the XLA FFI handlers by race_v2_torch.build_kernels), called through their C ABI launchers
by ctypes on the current torch stream; every op is a torch.library.custom_op (opaque to torch.compile, no graph break)
with a registered backward that is itself an op (first derivatives only: forces = autograd of the energy; a second
backward raises).

  racev2::edge_tp_ls_fwd / _bwd    receiver-CSR edge tensor product of the 'big' layers with the output (and its cotangent) as
                                   ONE ARRAY PER OUTPUT DEGREE, out_l [n, (2l+1) * k_l * C] = the operand [n (2l+1), k_l C] of the
                                   node linear of that degree (edge_tp gen.py olayout 'lsplit'); 1 / <N> inside the kernel (scale)
  racev2::node_tp_fwd / _bwd       channelwise node product a (x) b, operands [N, 2l+1, C] per degree, result
                                   [N, 2l+1, k_l * C] per degree (node_tp gen.py); _fwdh / _bwdh: the two channel halves of one
                                   array per degree (bilinear update)
  racev2::radial_hidden_fwd / _bwd the hidden part of a radial MLP (K0 -> 64 -> ... -> 64, silu) in one kernel each way
  racev2::radial_last_lt, racev2::radial_ltdx   last radial layer whose input gradient dh = dw W^T runs a fixed cuBLASLt algorithm

Libraries: RACEV2_KERNELS_CACHE (default ~/.cache/race_v2/torch_kernels; sources RACEV2_KERNELS, default
<repo>/race_v2/kernels; kernel_paths.py), looked up by descriptor / path digest computed in this environment.
RACEV2_TORCH_KERNEL_REF=1 (tests, CPU): every op runs a plain-torch reference of the same operation and layouts inside the same
op / autograd structure, no library is loaded."""
import ctypes
import glob
import hashlib
import importlib.util
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import Tensor

from .kernel_paths import kernels_cache, kernels_root

_KROOT = kernels_root()           # <repo>/race_v2/kernels (RACEV2_KERNELS)
_KCACHE = kernels_cache()         # built libraries (RACEV2_KERNELS_CACHE), outside the source tree
REF = os.environ.get("RACEV2_TORCH_KERNEL_REF", "0") == "1"
_P, _LL, _I = ctypes.c_void_p, ctypes.c_longlong, ctypes.c_int
SECOND_ORDER_MSG = ("race_v2_torch.kernel_ops: the custom kernels of the torch.compile path have first derivatives only "
                    "(inference forces); a second derivative needs the eager model")
_EL: Dict[str, dict] = {}     # edge lsplit libraries by name
_NL: Dict[str, dict] = {}     # node product libraries by name
_RL: Dict[str, object] = {}   # radial library
_MOD: Dict[str, object] = {}


def _module(name: str, path: str):
    if name not in _MOD:
        sp = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        _MOD[name] = mod
    return _MOD[name]


def _dt(t: Tensor) -> str:
    if t.dtype == torch.float32:
        return "f32"
    if t.dtype == torch.float64:
        return "f64"
    raise TypeError(f"kernel_ops: dtype {t.dtype} (float32 / float64 only)")


def _arr(t: Tensor, dtype=None, align: int = 32) -> Tensor:
    """contiguous and aligned (the kernels read float4 / double2 / 4 doubles)"""
    if dtype is not None and t.dtype != dtype:
        t = t.to(dtype)
    if not t.is_contiguous():
        t = t.contiguous()
    if t.numel() > 0 and t.data_ptr() % align:
        t = t.clone()
    return t


def _ptr(t: Tensor):
    return _P(t.data_ptr()) if t.numel() > 0 else _P(0)


def _stream(t: Tensor):
    return _P(torch.cuda.current_stream(t.device).cuda_stream)


def _raise2(ctx, *g):
    raise RuntimeError(SECOND_ORDER_MSG)


def _no_ctx(ctx, inputs, output):
    pass


# =============================================================================================== edge TP, output per degree
def load_edge_ls(key) -> str:
    """The lsplit library of descriptor key (irreps_in, sh_irreps, irreps_out; 'big' kind) -> the name the ops take."""
    key = tuple(str(k) for k in key)
    gen = _module("racev2_edge_tp_gen6", os.path.join(_KROOT, "edge_tp", "gen.py"))
    dims, paths, kind = gen.descriptor(*key)
    ol = gen.olayout(dims, paths, kind, "lsplit")
    digest = gen.descriptor_digest(dims, paths)
    name = "ls_" + digest
    if name in _EL:
        return name
    if ol["nb"] != 4:
        raise NotImplementedError(f"edge_tp lsplit: {ol['nb']} output degrees (the ops take 4)")
    ent = dict(dims=dims, OB=list(ol["OB"]), d3=list(ol["d3"]), k=list(ol["k"]), paths=paths, ref=ol["ref"], fn=None, es=None,
               ng={"f32": 3, "f64": 3})
    if not REF:
        found = []
        for js in sorted(glob.glob(os.path.join(_KCACHE, "libracev2_edge_tp_*.json"))):
            with open(js) as f:
                spec = json.load(f)
            if tuple(spec.get("key", ())) == key and spec.get("ffi") is False and spec.get("olay") == "lsplit":
                found.append((js, spec))
        if len(found) != 1:
            raise RuntimeError(f"edge_tp lsplit: {len(found)} no-FFI lsplit libraries for {key} in {_KCACHE} (build: "
                               f"python -m race_v2_torch.build_kernels on a GPU node)")
        js, spec = found[0]
        if spec.get("descriptor_digest") != digest or spec.get("abi") != 1 or spec["dims"] != dims:
            raise RuntimeError(f"edge_tp lsplit: library {js} does not match the descriptor of this environment")
        if spec["out_blocks"]["OB"] != ent["OB"]:
            raise RuntimeError(f"edge_tp lsplit: library {js}: output blocks {spec['out_blocks']} vs {ent['OB']}")
        lib = ctypes.CDLL(os.path.join(os.path.dirname(js), spec["so"]), mode=ctypes.RTLD_LOCAL)
        es = getattr(lib, spec["error_string"])
        es.restype, es.argtypes = ctypes.c_char_p, [_I]
        abi = getattr(lib, spec["abi_version"])
        abi.restype = _I
        if abi() != 1:
            raise RuntimeError(f"edge_tp lsplit: {spec['so']} launcher ABI {abi()} (expected 1)")
        fns = {}
        common = [_P, _P, _LL, _P, _LL, _P, _LL, _P, _P, _P, _P, _P, _LL, _P, _P]
        for dt, S in (("f32", ctypes.c_float), ("f64", ctypes.c_double)):
            for k in ("fwd", "bwd", "bwdn"):
                fn = getattr(lib, spec["launchers"][dt]["plain"][k])
                fn.argtypes = common + ([_P] * 4 + [S] if k == "fwd" else [_P] * 4 + [_P, _P, _P, S])
                fn.restype = _I
                fns[(dt, k)] = fn
        ent.update(fn=fns, es=es, lib=lib, ng=spec["ng_part"], so=spec["so"])
    _EL[name] = ent
    return name


def _edge_ref(L: dict, w, x, sh, snd, rcv, perm, cnt, scale: float) -> List[Tensor]:
    """plain torch: the segment contract (edges perm[0, total)), dense CG, the lsplit blocks"""
    d, C = L["dims"], L["dims"]["C"]
    n = cnt.shape[0]
    total = int(cnt.sum())
    e_in = perm[:total].long()
    ws, xs, shs, r = w.index_select(0, e_in), x.index_select(0, snd.long().index_select(0, e_in)), sh.index_select(0, e_in), \
        rcv.long().index_select(0, e_in)
    pieces = {}
    for q, p in enumerate(L["paths"]):
        cf = torch.zeros((p["d1"], p["d2"], p["d3"]), dtype=w.dtype, device=w.device)
        for (i, j, k, c) in p["nz"]:
            cf[i, j, k] = c
        wq = ws[:, p["w"] * C:(p["w"] + 1) * C]
        xq = xs[:, p["xoff"]:p["xoff"] + p["d1"] * C].reshape(-1, p["d1"], C)
        sq = shs[:, p["shoff"]:p["shoff"] + p["d2"]]
        msg = torch.einsum("ec,eic,ej,ijk->ekc", wq, xq, sq, cf)
        agg = torch.zeros((n, p["d3"], C), dtype=w.dtype, device=w.device).index_add(0, r, msg)
        b, pos, stride = L["ref"][q]
        pieces[(b, pos // C)] = agg
    outs = []
    for b, (ob, kk, d3) in enumerate(zip(L["OB"], L["k"], L["d3"])):
        blk = torch.cat([pieces[(b, j)] for j in range(kk)], dim=2)          # [n, d3, k * C]
        outs.append((scale * blk).reshape(n, ob))
    return outs


def _edge_ref_bwd(L: dict, w, x, sh, snd, rcv, perm, cnt, gs, scale: float, need_dx: bool):
    """analytic backward of _edge_ref (the op bodies run below autograd): -> dw, dx, dsh"""
    C = L["dims"]["C"]
    n = cnt.shape[0]
    total = int(cnt.sum())
    e_in = perm[:total].long()
    s_in = snd.long().index_select(0, e_in)
    ws, xs, shs, r = w.index_select(0, e_in), x.index_select(0, s_in), sh.index_select(0, e_in), rcv.long().index_select(0, e_in)
    dws, dxs, dshs = torch.zeros_like(ws), torch.zeros_like(xs), torch.zeros_like(shs)
    for q, p in enumerate(L["paths"]):
        cf = torch.zeros((p["d1"], p["d2"], p["d3"]), dtype=w.dtype, device=w.device)
        for (i, j, k, c) in p["nz"]:
            cf[i, j, k] = c
        b, pos, stride = L["ref"][q]
        gm = scale * gs[b].reshape(n, p["d3"], stride)[:, :, pos:pos + C].index_select(0, r)          # [e, d3, C]
        wq = ws[:, p["w"] * C:(p["w"] + 1) * C]
        xq = xs[:, p["xoff"]:p["xoff"] + p["d1"] * C].reshape(-1, p["d1"], C)
        sq = shs[:, p["shoff"]:p["shoff"] + p["d2"]]
        dws[:, p["w"] * C:(p["w"] + 1) * C] += torch.einsum("ekc,eic,ej,ijk->ec", gm, xq, sq, cf)
        dxs[:, p["xoff"]:p["xoff"] + p["d1"] * C] += torch.einsum("ekc,ec,ej,ijk->eic", gm, wq, sq, cf).reshape(-1, p["d1"] * C)
        dshs[:, p["shoff"]:p["shoff"] + p["d2"]] += torch.einsum("ekc,ec,eic,ijk->ej", gm, wq, xq, cf)
    dw = torch.zeros_like(w).index_copy(0, e_in, dws)
    dsh = torch.zeros_like(sh).index_copy(0, e_in, dshs)
    dx = torch.zeros_like(x).index_add(0, s_in, dxs) if need_dx else x.new_empty((0, x.shape[1]))
    return dw, dx, dsh


def _edge_shapes(L, w, x, sh, snd, rcv, perm, start, cnt, e_real):
    d = L["dims"]
    E = sh.shape[0]
    if (w.dim() != 2 or w.shape[1] != d["NW"] or w.shape[0] != E or x.dim() != 2 or x.shape[1] != d["XD"]
            or sh.dim() != 2 or sh.shape[1] != d["SD"] or snd.numel() != E or rcv.numel() != E or perm.numel() != E
            or start.numel() != cnt.numel() or e_real.numel() != 1 or w.dtype != x.dtype or sh.dtype != x.dtype):
        raise ValueError(f"edge_tp lsplit: shapes w {tuple(w.shape)} x {tuple(x.shape)} sh {tuple(sh.shape)} snd {snd.numel()} "
                         f"rcv {rcv.numel()} perm {perm.numel()} start {start.numel()} cnt {cnt.numel()}, dims {d}")


def _check(L: dict, rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"kernel_ops {what}: launcher returned {rc}: {L['es'](rc).decode()}")


def _edge_ls_fwd_call(L: dict, w, x, sh, snd, rcv, perm, start, cnt, e_real, scale: float) -> List[Tensor]:
    _edge_shapes(L, w, x, sh, snd, rcv, perm, start, cnt, e_real)
    if L["fn"] is None:
        return _edge_ref(L, w, x, sh, snd, rcv, perm, cnt, scale)
    w, x, sh = _arr(w), _arr(x), _arr(sh)
    i32 = torch.int32
    snd, rcv, perm, start, cnt, e_real = [_arr(t, i32) for t in (snd, rcv, perm, start, cnt, e_real)]
    n_seg = start.shape[0]
    outs = [torch.empty((n_seg, ob), dtype=x.dtype, device=x.device) for ob in L["OB"]]
    rc = L["fn"][(_dt(x), "fwd")](_stream(x), _ptr(w), w.shape[0], _ptr(x), x.shape[0], _ptr(sh), sh.shape[0], _ptr(snd),
                                  _ptr(rcv), _ptr(perm), _ptr(start), _ptr(cnt), n_seg, _ptr(e_real), _P(0),
                                  _ptr(outs[0]), _ptr(outs[1]), _ptr(outs[2]), _ptr(outs[3]), scale)
    _check(L, rc, "edge_tp_ls fwd")
    return outs


@torch.library.custom_op("racev2::edge_tp_ls_fwd", mutates_args=())
def edge_tp_ls_fwd(w: Tensor, x: Tensor, sh: Tensor, snd: Tensor, rcv: Tensor, perm: Tensor, start: Tensor, cnt: Tensor,
                   e_real: Tensor, lib: str, scale: float) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    o = _edge_ls_fwd_call(_EL[lib], w, x, sh, snd, rcv, perm, start, cnt, e_real, scale)
    return o[0], o[1], o[2], o[3]


@edge_tp_ls_fwd.register_fake
def _(w, x, sh, snd, rcv, perm, start, cnt, e_real, lib, scale):
    ob = _EL[lib]["OB"]
    n = start.shape[0]
    return x.new_empty((n, ob[0])), x.new_empty((n, ob[1])), x.new_empty((n, ob[2])), x.new_empty((n, ob[3]))


def _edge_ls_bwd_call(L: dict, w, x, sh, snd, rcv, perm, start, cnt, e_real, gs: List[Tensor], scale: float, need_dx: bool):
    """-> (dw [E, NW], dx [n_x, XD] (need_dx, else [0, XD]), dsh [E, 16])"""
    _edge_shapes(L, w, x, sh, snd, rcv, perm, start, cnt, e_real)
    n_seg = start.shape[0]
    for g, ob in zip(gs, L["OB"]):
        if g.shape != (n_seg, ob) or g.dtype != x.dtype:
            raise ValueError(f"edge_tp lsplit bwd: g {tuple(g.shape)} {g.dtype}, expected ({n_seg}, {ob})")
    if L["fn"] is None:
        return _edge_ref_bwd(L, w, x, sh, snd, rcv, perm, cnt, gs, scale, need_dx)
    w, x, sh = _arr(w), _arr(x), _arr(sh)
    gs = [_arr(g) for g in gs]
    i32 = torch.int32
    snd, rcv, perm, start, cnt, e_real = [_arr(t, i32) for t in (snd, rcv, perm, start, cnt, e_real)]
    dt = _dt(x)
    E = sh.shape[0]
    dw = torch.empty_like(w)
    dx = torch.empty_like(x) if need_dx else x.new_empty((0, x.shape[1]))
    dsh = torch.empty((L["ng"][dt], E, sh.shape[1]), dtype=x.dtype, device=x.device)
    rc = L["fn"][(dt, "bwd" if need_dx else "bwdn")](
        _stream(x), _ptr(w), w.shape[0], _ptr(x), x.shape[0], _ptr(sh), E, _ptr(snd), _ptr(rcv), _ptr(perm), _ptr(start),
        _ptr(cnt), n_seg, _ptr(e_real), _P(0), _ptr(gs[0]), _ptr(gs[1]), _ptr(gs[2]), _ptr(gs[3]), _ptr(dw),
        _ptr(dx) if need_dx else _P(0), _ptr(dsh), scale)
    _check(L, rc, "edge_tp_ls bwd")
    return dw, dx, dsh.sum(0)


@torch.library.custom_op("racev2::edge_tp_ls_bwd", mutates_args=())
def edge_tp_ls_bwd(w: Tensor, x: Tensor, sh: Tensor, snd: Tensor, rcv: Tensor, perm: Tensor, start: Tensor, cnt: Tensor,
                   e_real: Tensor, g0: Tensor, g1: Tensor, g2: Tensor, g3: Tensor, lib: str, scale: float,
                   need_dx: bool) -> Tuple[Tensor, Tensor, Tensor]:
    """-> (dw [E, NW], dx [n_x, XD] (need_dx, else [0, XD]), dsh [E, 16])"""
    return _edge_ls_bwd_call(_EL[lib], w, x, sh, snd, rcv, perm, start, cnt, e_real, [g0, g1, g2, g3], scale, need_dx)


@edge_tp_ls_bwd.register_fake
def _(w, x, sh, snd, rcv, perm, start, cnt, e_real, g0, g1, g2, g3, lib, scale, need_dx):
    dx = x.new_empty(x.shape) if need_dx else x.new_empty((0, x.shape[1]))
    return w.new_empty(w.shape), dx, sh.new_empty(sh.shape)


def _edge_setup(ctx, inputs, output):
    w, x, sh, snd, rcv, perm, start, cnt, e_real, lib, scale = inputs
    ctx.save_for_backward(w, x, sh, snd, rcv, perm, start, cnt, e_real)
    ctx.lib, ctx.scale = lib, scale


def _edge_backward(ctx, g0, g1, g2, g3):
    w, x, sh, snd, rcv, perm, start, cnt, e_real = ctx.saved_tensors
    need_dx = bool(ctx.needs_input_grad[1])
    dw, dx, dsh = torch.ops.racev2.edge_tp_ls_bwd(w, x, sh, snd, rcv, perm, start, cnt, e_real, g0, g1, g2, g3, ctx.lib,
                                                  ctx.scale, need_dx)
    return dw, (dx if need_dx else None), dsh, None, None, None, None, None, None, None, None


edge_tp_ls_fwd.register_autograd(_edge_backward, setup_context=_edge_setup)
edge_tp_ls_bwd.register_autograd(_raise2, setup_context=_no_ctx)


# =============================================================================================== node product
def node_paths_of(cw) -> Tuple[List[int], List[dict]]:
    """(dims, paths) of kernels/node_tp/gen.py from a race_v2_torch.model.ChannelwiseProduct: every CG path in the order of
    its output blocks / entries (the order of NodeProductCue's output segments), coefficients = the module's CG tensors."""
    lps = [(l, p) for _, l, p in cw.irreps]
    dims = [2 * l + 1 for l, _ in lps]
    # the CG tensors of a fresh float64 module with the same irreps (multiplicity 1): the buffers of a loaded model follow the
    # model's dtype (a float32 model would give float32-rounded coefficients and another digest than the library's)
    from .model import ChannelwiseProduct
    from .o3 import Irreps
    cw = ChannelwiseProduct(Irreps([(1, l, p) for l, p in lps]))
    paths = []
    for nb, (entries, d3) in enumerate(cw.blocks):
        i3 = lps.index((cw.irreps_out[nb][1], cw.irreps_out[nb][2]))
        assert dims[i3] == d3
        for i1, i2, name in entries:
            cg = getattr(cw, name).detach().cpu().to(torch.float64).numpy()
            nz = [(int(i), int(j), int(k), float(cg[i, j, k])) for i, j, k in zip(*np.nonzero(cg != 0.0))]
            paths.append(dict(i1=int(i1), i2=int(i2), i3=int(i3), nz=nz))
    return dims, paths


def node_paths(lps=((0, 1), (1, -1), (2, 1), (3, -1))):
    from .model import ChannelwiseProduct
    from .o3 import Irreps
    return node_paths_of(ChannelwiseProduct(Irreps([(1, l, p) for l, p in lps])))


def node_digest(dims, paths) -> str:
    return hashlib.sha1(json.dumps({"dims": [int(d) for d in dims], "paths": paths}, sort_keys=True).encode()).hexdigest()[:12]


def load_node(cw) -> str:
    """The node-product library of a ChannelwiseProduct (multiplicity independent) -> the name the ops take."""
    dims, paths = node_paths_of(cw)
    dig = node_digest(dims, paths)
    name = "np_" + dig
    if name in _NL:
        return name
    if len(dims) != 4:
        raise NotImplementedError(f"node_tp: {len(dims)} irreps (the ops take 4)")
    k, j = [0] * len(dims), []
    for p in paths:
        j.append(k[p["i3"]])
        k[p["i3"]] += 1
    ent = dict(dims=dims, k=k, j=j, paths=paths, fn=None)
    if not REF:
        found = []
        for js in sorted(glob.glob(os.path.join(_KCACHE, "libracev2_node_tp_*.json"))):
            with open(js) as f:
                spec = json.load(f)
            if spec.get("paths_digest") == dig and spec.get("ffi") is False:
                found.append((js, spec))
        if len(found) != 1:
            raise RuntimeError(f"node_tp: {len(found)} libraries with path digest {dig} in {_KCACHE} (build: "
                               f"python -m race_v2_torch.build_kernels on a GPU node)")
        js, spec = found[0]
        if spec["dims"] != dims or spec["k"] != k:
            raise RuntimeError(f"node_tp: library {js}: dims / k {spec['dims']} {spec['k']} vs {dims} {k}")
        lib = ctypes.CDLL(os.path.join(os.path.dirname(js), spec["so"]), mode=ctypes.RTLD_LOCAL)
        fns = {}
        for dt in ("f32", "f64"):
            f = getattr(lib, spec["launchers"][dt]["fwd"])
            f.argtypes, f.restype = [_P] + [_P] * 12 + [_LL, _I, _I, _I, _I, _I], _I
            b = getattr(lib, spec["launchers"][dt]["bwd"])
            b.argtypes, b.restype = [_P] + [_P] * 20 + [_LL, _I, _I, _I, _I, _I], _I
            fns[(dt, "fwd")], fns[(dt, "bwd")] = f, b
        ent.update(fn=fns, lib=lib, so=spec["so"], es=lambda rc: f"rv2nc code {rc} (sizes / channel multiple)".encode())
    _NL[name] = ent
    return name


def _node_ref(L: dict, a: List[Tensor], b: List[Tensor], C: int, aoff: int, boff: int) -> List[Tensor]:
    pieces = {}
    for q, p in enumerate(L["paths"]):
        d1, d2, d3 = L["dims"][p["i1"]], L["dims"][p["i2"]], L["dims"][p["i3"]]
        cf = torch.zeros((d1, d2, d3), dtype=a[0].dtype, device=a[0].device)
        for (i, jj, kk, c) in p["nz"]:
            cf[i, jj, kk] = c
        pieces[(p["i3"], L["j"][q])] = torch.einsum("nic,njc,ijk->nkc", a[p["i1"]][:, :, aoff:aoff + C],
                                                    b[p["i2"]][:, :, boff:boff + C], cf)
    return [torch.cat([pieces[(bk, jj)] for jj in range(L["k"][bk])], dim=2) for bk in range(len(L["dims"]))]


def _node_geom(L: dict, a: List[Tensor], halves: bool):
    n, ca = a[0].shape[0], a[0].shape[2]
    for t, d in zip(a, L["dims"]):
        if t.dim() != 3 or t.shape != (n, d, ca) or t.dtype != a[0].dtype:
            raise ValueError(f"node_tp: operand {tuple(t.shape)} {t.dtype}, expected ({n}, {d}, {ca}) {a[0].dtype}")
    c = ca // 2 if halves else ca
    vn = 4 if a[0].dtype == torch.float32 else 2
    if c % vn or (halves and ca % 2):
        raise ValueError(f"node_tp: {ca} channels (halves {halves}) are not a multiple of the vector width {vn}")
    return n, c, ca, 0, (c if halves else 0)


def _node_fwd(a: List[Tensor], b: List[Tensor], lib: str, halves: bool) -> List[Tensor]:
    L = _NL[lib]
    n, c, ca, aoff, boff = _node_geom(L, a, halves)
    if not halves:
        _node_geom(L, b, False)
        if b[0].shape != a[0].shape:
            raise ValueError("node_tp: a / b shapes differ")
    if L["fn"] is None:
        return _node_ref(L, a, b, c, aoff, boff)
    a = [_arr(t) for t in a]
    b = a if halves else [_arr(t) for t in b]
    outs = [torch.empty((n, d, k * c), dtype=a[0].dtype, device=a[0].device) for d, k in zip(L["dims"], L["k"])]
    rc = L["fn"][(_dt(a[0]), "fwd")](_stream(a[0]), *[_ptr(t) for t in a], *[_ptr(t) for t in b], *[_ptr(t) for t in outs],
                                     n, c, ca, aoff, ca, boff)
    _check(L, rc, "node_tp fwd")
    return outs


def _node_bwd(a: List[Tensor], b: List[Tensor], g: List[Tensor], lib: str, halves: bool) -> List[Tensor]:
    """-> da (4) + db (4), or (halves) dz (4)"""
    L = _NL[lib]
    n, c, ca, aoff, boff = _node_geom(L, a, halves)
    for t, d, k in zip(g, L["dims"], L["k"]):
        if t.shape != (n, d, k * c) or t.dtype != a[0].dtype:
            raise ValueError(f"node_tp bwd: g {tuple(t.shape)} {t.dtype}, expected ({n}, {d}, {k * c})")
    if L["fn"] is None:
        da = [torch.zeros_like(t) for t in a]
        db = da if halves else [torch.zeros_like(t) for t in b]
        bb = a if halves else b
        for q, p in enumerate(L["paths"]):
            d1, d2, d3 = L["dims"][p["i1"]], L["dims"][p["i2"]], L["dims"][p["i3"]]
            cf = torch.zeros((d1, d2, d3), dtype=a[0].dtype, device=a[0].device)
            for (i, jj, kk, cc) in p["nz"]:
                cf[i, jj, kk] = cc
            jq = L["j"][q]
            gq = g[p["i3"]][:, :, jq * c:(jq + 1) * c]
            av, bv = a[p["i1"]][:, :, aoff:aoff + c], bb[p["i2"]][:, :, boff:boff + c]
            da[p["i1"]][:, :, aoff:aoff + c] += torch.einsum("nkc,njc,ijk->nic", gq, bv, cf)
            db[p["i2"]][:, :, boff:boff + c] += torch.einsum("nkc,nic,ijk->njc", gq, av, cf)
        return da if halves else da + db
    a = [_arr(t) for t in a]
    b = a if halves else [_arr(t) for t in b]
    g = [_arr(t) for t in g]
    da = [torch.empty_like(t) for t in a]
    db = da if halves else [torch.empty_like(t) for t in b]
    rc = L["fn"][(_dt(a[0]), "bwd")](_stream(a[0]), *[_ptr(t) for t in a], *[_ptr(t) for t in b], *[_ptr(t) for t in g],
                                     *[_ptr(t) for t in da], *[_ptr(t) for t in db], n, c, ca, aoff, ca, boff)
    _check(L, rc, "node_tp bwd")
    return da if halves else da + db


def _node_fake_out(a, lib, halves):
    L = _NL[lib]
    n, ca = a[0].shape[0], a[0].shape[2]
    c = ca // 2 if halves else ca
    return tuple(a[0].new_empty((n, d, k * c)) for d, k in zip(L["dims"], L["k"]))


@torch.library.custom_op("racev2::node_tp_fwd", mutates_args=())
def node_tp_fwd(a0: Tensor, a1: Tensor, a2: Tensor, a3: Tensor, b0: Tensor, b1: Tensor, b2: Tensor, b3: Tensor,
                lib: str) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    o = _node_fwd([a0, a1, a2, a3], [b0, b1, b2, b3], lib, False)
    return o[0], o[1], o[2], o[3]


@node_tp_fwd.register_fake
def _(a0, a1, a2, a3, b0, b1, b2, b3, lib):
    return _node_fake_out([a0, a1, a2, a3], lib, False)


@torch.library.custom_op("racev2::node_tp_bwd", mutates_args=())
def node_tp_bwd(a0: Tensor, a1: Tensor, a2: Tensor, a3: Tensor, b0: Tensor, b1: Tensor, b2: Tensor, b3: Tensor,
                g0: Tensor, g1: Tensor, g2: Tensor, g3: Tensor,
                lib: str) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    d = _node_bwd([a0, a1, a2, a3], [b0, b1, b2, b3], [g0, g1, g2, g3], lib, False)
    return d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]


@node_tp_bwd.register_fake
def _(a0, a1, a2, a3, b0, b1, b2, b3, g0, g1, g2, g3, lib):
    return tuple(t.new_empty(t.shape) for t in (a0, a1, a2, a3, b0, b1, b2, b3))


@torch.library.custom_op("racev2::node_tp_fwdh", mutates_args=())
def node_tp_fwdh(z0: Tensor, z1: Tensor, z2: Tensor, z3: Tensor, lib: str) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    z = [z0, z1, z2, z3]
    o = _node_fwd(z, z, lib, True)
    return o[0], o[1], o[2], o[3]


@node_tp_fwdh.register_fake
def _(z0, z1, z2, z3, lib):
    return _node_fake_out([z0, z1, z2, z3], lib, True)


@torch.library.custom_op("racev2::node_tp_bwdh", mutates_args=())
def node_tp_bwdh(z0: Tensor, z1: Tensor, z2: Tensor, z3: Tensor, g0: Tensor, g1: Tensor, g2: Tensor, g3: Tensor,
                 lib: str) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    z = [z0, z1, z2, z3]
    d = _node_bwd(z, z, [g0, g1, g2, g3], lib, True)
    return d[0], d[1], d[2], d[3]


@node_tp_bwdh.register_fake
def _(z0, z1, z2, z3, g0, g1, g2, g3, lib):
    return tuple(t.new_empty(t.shape) for t in (z0, z1, z2, z3))


def _np_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:8])
    ctx.lib = inputs[8]


def _np_backward(ctx, g0, g1, g2, g3):
    s = ctx.saved_tensors
    d = torch.ops.racev2.node_tp_bwd(*s, g0, g1, g2, g3, ctx.lib)
    return (*d, None)


def _nph_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:4])
    ctx.lib = inputs[4]


def _nph_backward(ctx, g0, g1, g2, g3):
    s = ctx.saved_tensors
    d = torch.ops.racev2.node_tp_bwdh(*s, g0, g1, g2, g3, ctx.lib)
    return (*d, None)


node_tp_fwd.register_autograd(_np_backward, setup_context=_np_setup)
node_tp_fwdh.register_autograd(_nph_backward, setup_context=_nph_setup)
node_tp_bwd.register_autograd(_raise2, setup_context=_no_ctx)
node_tp_bwdh.register_autograd(_raise2, setup_context=_no_ctx)


# =============================================================================================== radial MLP
RH = 64


def load_radial() -> bool:
    """The radial_mlp library (fused hidden MLP kernels + cuBLASLt dx). -> True when loaded (False: reference mode)."""
    if "lib" in _RL or REF:
        return not REF
    found = sorted(glob.glob(os.path.join(_KCACHE, "libracev2_radial_mlp_*.json")))
    if len(found) != 1:
        raise RuntimeError(f"radial_mlp: {len(found)} libraries in {_KCACHE} (build: python -m race_v2_torch.build_kernels on a GPU node)")
    with open(found[0]) as f:
        spec = json.load(f)
    lib = ctypes.CDLL(os.path.join(os.path.dirname(found[0]), spec["so"]), mode=ctypes.RTLD_LOCAL)
    fns = {}
    for dt in ("f32", "f64"):
        for ver, sfx in ((1, ""), (2, "2")):
            f = getattr(lib, f"rmlpc_fwd{sfx}_{dt}")
            f.argtypes, f.restype = [_P, _P, _P, _P, _I, _I, _I, _P, _P], _I
            b = getattr(lib, f"rmlpc_bwd{sfx}_{dt}")
            b.argtypes, b.restype = [_P, _P, _P, _P, _P, _I, _I, _I, _P], _I
            fns[(dt, "fwd", ver)], fns[(dt, "bwd", ver)] = f, b
        lt = getattr(lib, f"rmlpc_ltdx_{dt}")
        lt.argtypes, lt.restype = [_P, _P, _P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, _P, _P], _I
        fns[(dt, "ltdx")] = lt
        if hasattr(lib, f"rmlpc_sgf_{dt}"):            # impl_jax7 SIMT GEMMs (RACEV2_TORCH_SG)
            f = getattr(lib, f"rmlpc_sgf_{dt}")
            f.argtypes, f.restype = [_P, _P, _P, ctypes.c_int64, ctypes.c_int64, _P], _I
            g = getattr(lib, f"rmlpc_sgdx_{dt}")
            g.argtypes, g.restype = [_P, _P, _P, ctypes.c_int64, ctypes.c_int64, _P, _P, _P], _I
            fns[(dt, "sgf")], fns[(dt, "sgdx")] = f, g
    es = lib.rmlpc_strerror
    es.restype, es.argtypes = ctypes.c_char_p, [_I]
    lh = lib.rmlpc_ltdx_last_heuristic
    lh.restype = _I
    _RL.update(lib=lib, fn=fns, es=es, so=spec["so"], last_heuristic=lh, noted=set())
    return True


def _silu(z):
    return z * torch.sigmoid(z)


def _radial_args(x_or_g, w0, wh, ver):
    k0 = w0.shape[0]
    if (w0.dim() != 2 or w0.shape[1] != RH or wh.dim() != 3 or tuple(wh.shape[1:]) != (RH, RH) or k0 % 4 or k0 < 4
            or k0 > (32 if ver == 2 else 64) or not 1 <= wh.shape[0] + 1 <= 4 or ver not in (1, 2)
            or x_or_g.shape[0] >= (1 << 30) or w0.dtype != x_or_g.dtype or wh.dtype != x_or_g.dtype):
        raise ValueError(f"radial_hidden: w0 {tuple(w0.shape)}, wh {tuple(wh.shape)}, version {ver}, rows {x_or_g.shape[0]}")
    return k0, wh.shape[0] + 1


@torch.library.custom_op("racev2::radial_hidden_fwd", mutates_args=())
def radial_hidden_fwd(x: Tensor, w0: Tensor, wh: Tensor, ver: int) -> Tuple[Tensor, Tensor]:
    """a = silu(... silu(silu(x w0) wh[0]) ... wh[L-2]) [U, 64], and the pre-activations z [L, U, 64] (for the backward)"""
    k0, nl = _radial_args(x, w0, wh, ver)
    u = x.shape[0]
    if x.dim() != 2 or x.shape[1] != k0:
        raise ValueError(f"radial_hidden: x {tuple(x.shape)}, w0 {tuple(w0.shape)}")
    if "lib" not in _RL:
        zs = [x @ w0]
        for l in range(nl - 1):
            zs.append(_silu(zs[-1]) @ wh[l])
        return _silu(zs[-1]), torch.stack(zs)
    x, w0, wh = _arr(x), _arr(w0), _arr(wh)
    a = torch.empty((u, RH), dtype=x.dtype, device=x.device)
    z = torch.empty((nl, u, RH), dtype=x.dtype, device=x.device)
    rc = _RL["fn"][(_dt(x), "fwd", ver)](_stream(x), _ptr(x), _ptr(w0), _ptr(wh), u, k0, nl, _ptr(a), _ptr(z))
    _check(_RL, rc, "radial_hidden fwd")
    return a, z


@radial_hidden_fwd.register_fake
def _(x, w0, wh, ver):
    return x.new_empty((x.shape[0], RH)), x.new_empty((wh.shape[0] + 1, x.shape[0], RH))


@torch.library.custom_op("racev2::radial_hidden_bwd", mutates_args=())
def radial_hidden_bwd(g: Tensor, z: Tensor, w0: Tensor, wh: Tensor, ver: int) -> Tensor:
    """dx [U, K0] of radial_hidden_fwd for the cotangent g [U, 64] of a"""
    k0, nl = _radial_args(g, w0, wh, ver)
    u = g.shape[0]
    if tuple(g.shape) != (u, RH) or tuple(z.shape) != (nl, u, RH) or z.dtype != g.dtype:
        raise ValueError(f"radial_hidden bwd: g {tuple(g.shape)}, z {tuple(z.shape)}")
    if "lib" not in _RL:
        def ds(zz, gg):
            s = torch.sigmoid(zz)
            return gg * s + (zz * gg) * (s * (1.0 - s))
        d = ds(z[nl - 1], g)
        for l in range(nl - 1, 0, -1):
            d = ds(z[l - 1], d @ wh[l - 1].t())
        return d @ w0.t()
    g, z, w0, wh = _arr(g), _arr(z), _arr(w0), _arr(wh)
    dx = torch.empty((u, k0), dtype=g.dtype, device=g.device)
    rc = _RL["fn"][(_dt(g), "bwd", ver)](_stream(g), _ptr(g), _ptr(z), _ptr(w0), _ptr(wh), u, k0, nl, _ptr(dx))
    _check(_RL, rc, "radial_hidden bwd")
    return dx


@radial_hidden_bwd.register_fake
def _(g, z, w0, wh, ver):
    return g.new_empty((g.shape[0], w0.shape[0]))


def _rh_setup(ctx, inputs, output):
    x, w0, wh, ver = inputs
    ctx.save_for_backward(output[1], w0, wh)
    ctx.ver = ver


def _rh_backward(ctx, ga, gz):
    z, w0, wh = ctx.saved_tensors
    return torch.ops.racev2.radial_hidden_bwd(ga, z, w0, wh, ctx.ver), None, None, None


radial_hidden_fwd.register_autograd(_rh_backward, setup_context=_rh_setup)
radial_hidden_bwd.register_autograd(_raise2, setup_context=_no_ctx)


def sg_mode() -> str:
    """RACEV2_TORCH_SG (impl_jax7): '' (default) or letters f (the last radial layer's forward product w = h W) / d (its
    input gradient dh = dw W^T) by the SIMT GEMMs of radial_mlp.cu (sgemm.cuh) instead of Triton / cuBLASLt."""
    return os.environ.get("RACEV2_TORCH_SG", "").strip().lower()


def _sg_ok(kind: str, a: Tensor) -> bool:
    return kind in sg_mode() and "lib" in _RL and a.is_cuda and (_dt(a), "sgf") in _RL["fn"]


def _sgf_call(h: Tensor, w: Tensor) -> Tensor:
    h, w = _arr(h), _arr(w)
    out = torch.empty((h.shape[0], w.shape[1]), dtype=h.dtype, device=h.device)
    rc = _RL["fn"][(_dt(h), "sgf")](_stream(h), _ptr(h), _ptr(w), h.shape[0], w.shape[1], _ptr(out))
    _check(_RL, rc, "radial sgf")
    return out


def _sgdx_call(dy: Tensor, w: Tensor) -> Tensor:
    dy = _arr(dy)
    wt = _arr(w.t().contiguous())
    out = torch.empty((dy.shape[0], w.shape[0]), dtype=dy.dtype, device=dy.device)
    rc = _RL["fn"][(_dt(dy), "sgdx")](_stream(dy), _ptr(dy), _ptr(wt), dy.shape[0], dy.shape[1], None, None, _ptr(out))
    _check(_RL, rc, "radial sgdx")
    return out


def _ltdx_call(dy: Tensor, w: Tensor, cfg: str) -> Tensor:
    if dy.dim() != 2 or w.dim() != 2 or dy.shape[1] != w.shape[1] or dy.dtype != w.dtype:
        raise ValueError(f"radial_ltdx: dy {tuple(dy.shape)} {dy.dtype}, w {tuple(w.shape)} {w.dtype}")
    if "lib" not in _RL:
        return dy @ w.t()
    if _sg_ok("d", dy) and w.shape[0] == 64 and dy.shape[1] % 16 == 0:
        return _sgdx_call(dy, w)
    dy, w = _arr(dy), _arr(w)
    m, n, k = dy.shape[0], dy.shape[1], w.shape[0]
    dx = torch.empty((m, k), dtype=dy.dtype, device=dy.device)
    v = [int(t) for t in cfg.split(",")] if (cfg and dy.dtype == torch.float32) else [-1, 0, 0, 1, 0, 0, 0]
    v = (v + [0] * 7)[:7]
    algo = (_I * 7)(*v)
    rc = _RL["fn"][(_dt(dy), "ltdx")](_stream(dy), _ptr(dy), _ptr(w), m, n, k, algo, _ptr(dx))
    _check(_RL, rc, "radial_ltdx")
    key = (m, n, k, str(dy.dtype), cfg)
    if key not in _RL["noted"]:
        _RL["noted"].add(key)
        if m > 1024:
            import sys
            sys.stderr.write(f"[racev2] radial_ltdx: [{m}, {n}] x [{k}, {n}]^T {dy.dtype} cfg '{cfg}': "
                             f"{'cuBLASLt heuristic algorithm' if _RL['last_heuristic']() else 'fixed algorithm ' + str(v)}\n")
    return dx


@torch.library.custom_op("racev2::radial_ltdx", mutates_args=())
def radial_ltdx(dy: Tensor, w: Tensor, cfg: str) -> Tensor:
    """dx [M, K] = dy [M, N] @ w [K, N]^T by cuBLASLt with the algorithm cfg = 'id,tile,stages,splitk,reduction,swizzle,custom'
    (float64, an empty cfg or a rejected algorithm: cuBLASLt's heuristic). No TF32 (CUBLAS_COMPUTE_32F)."""
    return _ltdx_call(dy, w, cfg)


@radial_ltdx.register_fake
def _(dy, w, cfg):
    return dy.new_empty((dy.shape[0], w.shape[0]))


@torch.library.custom_op("racev2::radial_last_lt", mutates_args=())
def radial_last_lt(h: Tensor, w: Tensor, triton: bool, cfg: str) -> Tensor:
    """y = h @ w (the Triton kernel of radial_triton.py when triton, else torch.mm); backward: radial_ltdx(gy, w, cfg)"""
    if _sg_ok("f", h) and h.shape[1] == 64 and w.shape[1] % 64 == 0:
        return _sgf_call(h, w)
    if triton and h.is_cuda:
        from . import radial_triton
        return radial_triton.mm(h.contiguous(), w)
    return torch.mm(h, w)


@radial_last_lt.register_fake
def _(h, w, triton, cfg):
    return h.new_empty((h.shape[0], w.shape[1]))


def _rl_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[1])
    ctx.cfg = inputs[3]


def _rl_backward(ctx, gy):
    w, = ctx.saved_tensors
    return torch.ops.racev2.radial_ltdx(gy, w, ctx.cfg), None, None, None


radial_last_lt.register_autograd(_rl_backward, setup_context=_rl_setup)
radial_ltdx.register_autograd(_raise2, setup_context=_no_ctx)


# =============================================================================================== edge TP with the last radial
# layer inside (RACEV2_TORCH_RADIAL_W=remat): the radial weights w = a @ W [E, NW] (the largest arrays of a call: 4 layers x
# E x 1,472) are made inside the forward op and freed when it returns; the backward op makes them again from a [E, 64]
# (one more last-layer product per layer) -- the explicit form of what XLA's rematerialization does for the JAX path at
# water 24,000. The same numbers as radial_last (+ radial_ltdx) followed by edge_tp_ls: the same kernels in the same order.
def _last_mm(a: Tensor, wl: Tensor, triton: bool) -> Tensor:
    if _sg_ok("f", a) and a.shape[1] == 64 and wl.shape[1] % 64 == 0:
        return _sgf_call(a, wl)
    if triton and a.is_cuda:
        from . import radial_triton
        return radial_triton.mm(a.contiguous(), wl)
    return torch.mm(a, wl)


@torch.library.custom_op("racev2::edge_radial_ls_fwd", mutates_args=())
def edge_radial_ls_fwd(a: Tensor, wl: Tensor, wlt: Tensor, x: Tensor, sh: Tensor, snd: Tensor, rcv: Tensor, perm: Tensor,
                       start: Tensor, cnt: Tensor, e_real: Tensor, lib: str, scale: float, triton: bool,
                       cfg: str) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """a [E, 64] (hidden radial output), wl [64, NW] (last radial layer), wlt = wl^T -> the 4 output blocks of edge_tp_ls_fwd
    for w = a @ wl"""
    w = _last_mm(a, wl, triton)
    o = _edge_ls_fwd_call(_EL[lib], w, x, sh, snd, rcv, perm, start, cnt, e_real, scale)
    del w
    return o[0], o[1], o[2], o[3]


@edge_radial_ls_fwd.register_fake
def _(a, wl, wlt, x, sh, snd, rcv, perm, start, cnt, e_real, lib, scale, triton, cfg):
    ob = _EL[lib]["OB"]
    n = start.shape[0]
    return x.new_empty((n, ob[0])), x.new_empty((n, ob[1])), x.new_empty((n, ob[2])), x.new_empty((n, ob[3]))


@torch.library.custom_op("racev2::edge_radial_ls_bwd", mutates_args=())
def edge_radial_ls_bwd(a: Tensor, wl: Tensor, wlt: Tensor, x: Tensor, sh: Tensor, snd: Tensor, rcv: Tensor, perm: Tensor,
                       start: Tensor, cnt: Tensor, e_real: Tensor, g0: Tensor, g1: Tensor, g2: Tensor, g3: Tensor, lib: str,
                       scale: float, triton: bool, cfg: str, need_dx: bool) -> Tuple[Tensor, Tensor, Tensor]:
    """-> (da [E, 64], dx, dsh): w = a @ wl again, the edge kernel's backward, da = dw @ wl^T (cfg: cuBLASLt, else torch.mm)"""
    w = _last_mm(a, wl, triton)
    dw, dx, dsh = _edge_ls_bwd_call(_EL[lib], w, x, sh, snd, rcv, perm, start, cnt, e_real, [g0, g1, g2, g3], scale, need_dx)
    del w
    da = _ltdx_call(dw, wl, cfg) if cfg else torch.mm(dw, wlt)
    del dw
    return da, dx, dsh


@edge_radial_ls_bwd.register_fake
def _(a, wl, wlt, x, sh, snd, rcv, perm, start, cnt, e_real, g0, g1, g2, g3, lib, scale, triton, cfg, need_dx):
    dx = x.new_empty(x.shape) if need_dx else x.new_empty((0, x.shape[1]))
    return a.new_empty(a.shape), dx, sh.new_empty(sh.shape)


def _er_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:11])
    ctx.lib, ctx.scale, ctx.triton, ctx.cfg = inputs[11], inputs[12], inputs[13], inputs[14]


def _er_backward(ctx, g0, g1, g2, g3):
    a, wl, wlt, x, sh, snd, rcv, perm, start, cnt, e_real = ctx.saved_tensors
    need_dx = bool(ctx.needs_input_grad[3])
    da, dx, dsh = torch.ops.racev2.edge_radial_ls_bwd(a, wl, wlt, x, sh, snd, rcv, perm, start, cnt, e_real, g0, g1, g2, g3,
                                                      ctx.lib, ctx.scale, ctx.triton, ctx.cfg, need_dx)
    return da, None, None, (dx if need_dx else None), dsh, None, None, None, None, None, None, None, None, None, None


edge_radial_ls_fwd.register_autograd(_er_backward, setup_context=_er_setup)
edge_radial_ls_bwd.register_autograd(_raise2, setup_context=_no_ctx)
