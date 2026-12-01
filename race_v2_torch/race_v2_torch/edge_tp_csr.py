"""Receiver-CSR CUDA edge tensor product (the generated kernels of race_v2/kernels/edge_tp, the JAX path's source tree)
as torch custom ops, for the torch.compile path of the racev2 adapter (RACEV2_TORCH_EDGE_TP=csr).

The same operation and layouts as CueEdgeTensorProduct's cue call (cue ir_mul layout, plain w = one row per edge):
    out[r] = sum_{e in segment r} TP(w[e], x[snd[e]], sh[e])
The C ABI launchers rv2c_* (EDGE_TP_API.md section 4.1) are called by ctypes on the current torch stream inside the ops
racev2::edge_tp_csr_fwd / racev2::edge_tp_csr_bwd (torch.library.custom_op with register_fake: opaque to torch.compile, no
graph break; register_autograd: first derivative only, a second backward raises).
Segments (build_segments, once per call, shared by all layers): stable sort of the edges by receiver on the device, no host
sync. Edges that carry no message (r2 == 0: the adapter's padding self-edges with a zero vector; their radial functions and
spherical harmonics are masked to zero, so cue adds exact zeros for them) and receivers outside [0, n) are in no segment:
key n, sorted to the end (perm[total, E)); e_real = E, so every edge index is valid for the kernels' guard, and the bwd
launcher writes zeros into dw / dsh of the unsegmented edges (segment contract, EDGE_TP_API.md section 2).
Library: the no-FFI build with output layout 'seg' of each layer's descriptor (python -m race_v2_torch.build_kernels), looked
up in RACEV2_EDGE_TP_CACHE (default: the torch kernel cache, kernel_paths.py) by descriptor key and digest; the digest is
computed in this environment by edge_tp/gen.py (RACEV2_EDGE_TP_SRC, default <repo>/race_v2/kernels/edge_tp) and must equal
the library's."""
import ctypes
import glob
import importlib.util
import json
import os
from typing import Dict, List, Tuple

import torch
from torch import Tensor

from .kernel_paths import edge_tp_cache, edge_tp_src

_SRC = edge_tp_src()
_CACHE = edge_tp_cache()
_P, _LL = ctypes.c_void_p, ctypes.c_longlong
_LIBS: Dict[str, dict] = {}           # library hash -> {"spec", "lib", "fn": {(dt, kind): ctypes fn}}
_GEN = None


def _gen():
    global _GEN
    if _GEN is None:
        sp = importlib.util.spec_from_file_location("racev2_edge_tp_gen", os.path.join(_SRC, "gen.py"))
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        _GEN = mod
    return _GEN


def load(key: Tuple[str, str, str]) -> str:
    """The no-FFI library of descriptor key (irreps_in, sh_irreps, irreps_out) -> its hash (the name the ops take)."""
    key = tuple(str(k) for k in key)
    gen = _gen()
    dims, paths, kind = gen.descriptor(*key)
    digest = gen.descriptor_digest(dims, paths)
    found = []
    for js in sorted(glob.glob(os.path.join(_CACHE, "libracev2_edge_tp_*.json"))):
        with open(js) as f:
            spec = json.load(f)
        # output layout 'seg' (one out array; libraries of older generators have no 'olay'): the cache also holds the
        # 'lsplit' library of the same descriptor (kernel_ops.load_edge_ls)
        if tuple(spec.get("key", ())) == key and spec.get("ffi") is False and spec.get("olay") in (None, "seg"):
            found.append((js, spec))
    if not found:
        raise RuntimeError(f"RACEV2_TORCH_EDGE_TP=csr: no no-FFI edge_tp library for {key} in {_CACHE} (build on a GPU node: "
                           f"python -m race_v2_torch.build_kernels)")
    if len(found) > 1:
        raise RuntimeError(f"RACEV2_TORCH_EDGE_TP=csr: {len(found)} no-FFI libraries for {key} in {_CACHE}: "
                           f"{[os.path.basename(j) for j, _ in found]}")
    js, spec = found[0]
    h = spec["hash"]
    if h in _LIBS:
        return h
    if spec.get("descriptor_digest") != digest or spec.get("abi") != 1 or spec["dims"] != dims or spec["kind"] != kind:
        raise RuntimeError(f"RACEV2_TORCH_EDGE_TP=csr: library {js} does not match the descriptor of this environment "
                           f"(digest {spec.get('descriptor_digest')} vs {digest}, abi {spec.get('abi')})")
    lib = ctypes.CDLL(os.path.join(os.path.dirname(js), spec["so"]), mode=ctypes.RTLD_LOCAL)
    es = getattr(lib, spec["error_string"])
    es.restype, es.argtypes = ctypes.c_char_p, [ctypes.c_int]
    abi = getattr(lib, spec["abi_version"])
    abi.restype = ctypes.c_int
    if abi() != 1:
        raise RuntimeError(f"RACEV2_TORCH_EDGE_TP=csr: {spec['so']} launcher ABI {abi()} (expected 1)")
    fns = {}
    common = [_P, _P, _LL, _P, _LL, _P, _LL, _P, _P, _P, _P, _P, _LL, _P, _P]
    for dt, S in (("f32", ctypes.c_float), ("f64", ctypes.c_double)):
        for k in ("fwd", "bwd", "bwdn"):
            fn = getattr(lib, spec["launchers"][dt]["plain"][k])
            fn.argtypes = common + ([_P, S] if k == "fwd" else [_P, _P, _P, _P, S])
            fn.restype = ctypes.c_int
            fns[(dt, k)] = fn
    _LIBS[h] = {"spec": spec, "lib": lib, "fn": fns, "es": es, "path": os.path.join(os.path.dirname(js), spec["so"])}
    return h


def _dt(t: Tensor) -> str:
    if t.dtype == torch.float32:
        return "f32"
    if t.dtype == torch.float64:
        return "f64"
    raise TypeError(f"edge_tp csr: dtype {t.dtype} (float32 / float64 only)")


def _arr(t: Tensor, dtype=None) -> Tensor:
    """contiguous, 16 B aligned (the kernels read float4 / double2)"""
    if dtype is not None and t.dtype != dtype:
        t = t.to(dtype)
    if not t.is_contiguous():
        t = t.contiguous()
    if t.data_ptr() % 16:
        t = t.clone()
    return t


def _ptr(t: Tensor):
    return _P(t.data_ptr()) if t.numel() > 0 else _P(0)


def _check(L: dict, rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"edge_tp csr {what}: launcher returned {rc}: {L['es'](rc).decode()}")


def _idx(snd, rcv, perm, start, cnt, e_real):
    i32 = torch.int32
    return [_arr(t, i32) for t in (snd, rcv, perm, start, cnt, e_real)]


def _shapes(L, w, x, sh, snd, rcv, perm, start, cnt, e_real):
    d = L["spec"]["dims"]
    E = sh.shape[0]
    if (w.dim() != 2 or w.shape[1] != d["NW"] or w.shape[0] != E or x.dim() != 2 or x.shape[1] != d["XD"]
            or sh.dim() != 2 or sh.shape[1] != d["SD"] or snd.numel() != E or rcv.numel() != E or perm.numel() != E
            or start.numel() != cnt.numel() or e_real.numel() != 1 or w.dtype != x.dtype or sh.dtype != x.dtype):
        raise ValueError(f"edge_tp csr: shapes w {tuple(w.shape)} x {tuple(x.shape)} sh {tuple(sh.shape)} snd {snd.numel()} "
                         f"rcv {rcv.numel()} perm {perm.numel()} start {start.numel()} cnt {cnt.numel()} e_real "
                         f"{e_real.numel()}, dims {d}")


@torch.library.custom_op("racev2::edge_tp_csr_fwd", mutates_args=())
def edge_tp_csr_fwd(w: Tensor, x: Tensor, sh: Tensor, snd: Tensor, rcv: Tensor, perm: Tensor, start: Tensor, cnt: Tensor,
                    e_real: Tensor, lib: str) -> Tensor:
    L = _LIBS[lib]
    _shapes(L, w, x, sh, snd, rcv, perm, start, cnt, e_real)
    w, x, sh = _arr(w), _arr(x), _arr(sh)
    snd, rcv, perm, start, cnt, e_real = _idx(snd, rcv, perm, start, cnt, e_real)
    n_seg = start.shape[0]
    out = torch.empty((n_seg, L["spec"]["dims"]["OD"]), dtype=x.dtype, device=x.device)
    st = _P(torch.cuda.current_stream(x.device).cuda_stream)
    rc = L["fn"][(_dt(x), "fwd")](st, _ptr(w), w.shape[0], _ptr(x), x.shape[0], _ptr(sh), sh.shape[0], _ptr(snd), _ptr(rcv),
                                  _ptr(perm), _ptr(start), _ptr(cnt), n_seg, _ptr(e_real), _P(0), _ptr(out), 1.0)
    _check(L, rc, "fwd")
    return out


@edge_tp_csr_fwd.register_fake
def _(w, x, sh, snd, rcv, perm, start, cnt, e_real, lib):
    return x.new_empty((start.shape[0], _LIBS[lib]["spec"]["dims"]["OD"]))


@torch.library.custom_op("racev2::edge_tp_csr_bwd", mutates_args=())
def edge_tp_csr_bwd(w: Tensor, x: Tensor, sh: Tensor, snd: Tensor, rcv: Tensor, perm: Tensor, start: Tensor, cnt: Tensor,
                    e_real: Tensor, g: Tensor, lib: str, need_dx: bool) -> Tuple[Tensor, Tensor, Tensor]:
    """-> (dw [E, NW], dx [n_x, XD] (need_dx, else [0, XD]), dsh [E, 16]) (dsh = sum of the kernel's group partials)"""
    L = _LIBS[lib]
    _shapes(L, w, x, sh, snd, rcv, perm, start, cnt, e_real)
    w, x, sh, g = _arr(w), _arr(x), _arr(sh), _arr(g)
    snd, rcv, perm, start, cnt, e_real = _idx(snd, rcv, perm, start, cnt, e_real)
    n_seg = start.shape[0]
    if g.shape != (n_seg, L["spec"]["dims"]["OD"]) or g.dtype != x.dtype:
        raise ValueError(f"edge_tp csr bwd: g {tuple(g.shape)} {g.dtype}")
    dt = _dt(x)
    E = sh.shape[0]
    dw = torch.empty_like(w)
    dx = torch.empty_like(x) if need_dx else x.new_empty((0, x.shape[1]))
    dsh = torch.empty((L["spec"]["ng_part"][dt], E, sh.shape[1]), dtype=x.dtype, device=x.device)
    st = _P(torch.cuda.current_stream(x.device).cuda_stream)
    rc = L["fn"][(dt, "bwd" if need_dx else "bwdn")](
        st, _ptr(w), w.shape[0], _ptr(x), x.shape[0], _ptr(sh), E, _ptr(snd), _ptr(rcv), _ptr(perm), _ptr(start), _ptr(cnt),
        n_seg, _ptr(e_real), _P(0), _ptr(g), _ptr(dw), _ptr(dx) if need_dx else _P(0), _ptr(dsh), 1.0)
    _check(L, rc, "bwd" if need_dx else "bwdn")
    return dw, dx, dsh.sum(0)


@edge_tp_csr_bwd.register_fake
def _(w, x, sh, snd, rcv, perm, start, cnt, e_real, g, lib, need_dx):
    dx = x.new_empty(x.shape) if need_dx else x.new_empty((0, x.shape[1]))
    return w.new_empty(w.shape), dx, sh.new_empty(sh.shape)


def _setup_fwd(ctx, inputs, output):
    w, x, sh, snd, rcv, perm, start, cnt, e_real, lib = inputs
    ctx.save_for_backward(w, x, sh, snd, rcv, perm, start, cnt, e_real)
    ctx.lib = lib


def _backward_fwd(ctx, g):
    w, x, sh, snd, rcv, perm, start, cnt, e_real = ctx.saved_tensors
    need_dx = bool(ctx.needs_input_grad[1])
    dw, dx, dsh = torch.ops.racev2.edge_tp_csr_bwd(w, x, sh, snd, rcv, perm, start, cnt, e_real, g, ctx.lib, need_dx)
    return dw, (dx if need_dx else None), dsh, None, None, None, None, None, None, None


edge_tp_csr_fwd.register_autograd(_backward_fwd, setup_context=_setup_fwd)

SECOND_ORDER_MSG = ("RACEV2_TORCH_EDGE_TP=csr: the csr edge tensor product has first derivatives only (inference forces); "
                    "a second derivative (double backward, force-loss training) needs the cue kernel (RACEV2_TORCH_EDGE_TP=cue)")


def _setup_bwd(ctx, inputs, output):
    pass


def _backward_bwd(ctx, gdw, gdx, gdsh):
    raise RuntimeError(SECOND_ORDER_MSG)


edge_tp_csr_bwd.register_autograd(_backward_bwd, setup_context=_setup_bwd)


def build_segments(senders: Tensor, receivers: Tensor, ok: Tensor, n_out: int) -> List[Tensor]:
    """Receiver segments of one edge list, for all layers -> [snd, rcv, perm, seg_start, seg_cnt, e_real] (int32, device).
    Stable sort of the edges by receiver; the edges without a message (ok False) and receivers outside [0, n_out) get key
    n_out (no segment, sorted to the end); no host sync (static shapes)."""
    r = receivers.long()
    key = torch.where(ok & (r >= 0) & (r < n_out), r, torch.full_like(r, n_out))
    skey, perm = torch.sort(key, stable=True)
    bounds = torch.searchsorted(skey, torch.arange(n_out + 1, dtype=skey.dtype, device=skey.device))
    start = bounds[:-1].to(torch.int32)
    cnt = (bounds[1:] - bounds[:-1]).to(torch.int32)
    e_real = torch.full((1,), receivers.shape[0], dtype=torch.int32, device=receivers.device)
    return [senders.to(torch.int32), receivers.to(torch.int32), perm.to(torch.int32), start, cnt, e_real]


def edge_tp(lib: str, w: Tensor, x: Tensor, sh: Tensor, segs: List[Tensor]) -> Tensor:
    """x: [n, XD] in the cue ir_mul layout (gathered at the senders by the kernel) -> raw output [n_out, OD]"""
    return torch.ops.racev2.edge_tp_csr_fwd(w, x, sh, segs[0], segs[1], segs[2], segs[3], segs[4], segs[5], lib)
