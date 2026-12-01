"""Custom CUDA node-product kernels (impl_jax4 91; XLA FFI custom calls + jax.custom_vjp), opt-in for inference through
the fast node path of race.py (BAM_NODE_FAST=1, BAM_NODE_PROD=ffi):

    blocks = node_product(irreps, a, b)        a, b: one array [N, 2l+1, C] per irrep of `irreps`
    blocks = node_product_halves(irreps, z)    z: one array [N, 2l+1, 2C] per irrep; a = channels [0, C), b = [C, 2C)
    -> one array [N, 2l3+1, k_l3 * C] per irrep: every CG path l1 (x) l2 -> l3 of race.py _cue_node_product (the same
       coefficients, read from that cue polynomial), K index = path * C + channel (paths in output-segment order)

The result is what a node linear multiplies ([N (2l3+1), k C] @ [k C, r], one product per degree): no slice /
concatenate / transpose between the product and the linear, forward or backward (gen.py docstring).

Library: gen.py -> node_tp_<hash>.cu -> nvcc (the flags, cache directory BAM_EDGE_TP_CACHE and FFI headers of
race_v2.kernels.edge_tp.build) -> libracev2_node_tp_<hash>.so; f32 and f64 instances, pair and halves handlers.
The export lists it with the edge libraries (metadata edge_tp_lib lines: the C++ runtime dlopens the file and registers
every target, whatever the kernels do).  First derivatives only: a second derivative raises (as edge_tp)."""
import ctypes
import fcntl
import functools
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

from . import gen
from ..edge_tp import build as _eb

SECOND_ORDER_MSG = ("BAM_NODE_PROD=ffi: the custom node-product kernel has first derivatives only (energy, forces, "
                    "virial); a second derivative was requested.  Use BAM_NODE_PROD=cue for this.")
_LOCK = threading.Lock()
_LIBS = {}      # str(irreps) -> (ctypes lib, spec, so path)
_OPS = {}
_PATHS = {}
STATS = {"calls": 0}


def paths_from_cue(irreps):
    """(dims, paths) of gen.py from the cue polynomial of race.py _cue_node_product (multiplicity-independent)."""
    key = str(irreps)
    if key not in _PATHS:
        from race_v2.models import race as R
        import e3nn_jax as e3nn
        irr = e3nn.Irreps(key)
        poly, seg_irs = R._cue_node_product(irr, 4)
        [(ope, stp)] = poly.operations
        if stp.subscripts != "iu,ju,ku+ijk" or tuple(ope.buffers) != (0, 1, 2):
            raise NotImplementedError(f"node_tp: polynomial {stp.subscripts} {tuple(ope.buffers)}")
        irs = [ir for _, ir in irr]
        if any(mul != 1 for mul, _ in irr) or len(set(irs)) != len(irs):
            raise NotImplementedError(f"node_tp: irreps {irr} (expected distinct irreps with multiplicity 1)")
        dims = [ir.dim for ir in irs]
        paths = []
        for p, ir3 in zip(stp.paths, seg_irs):
            i1, i2, seg = p.indices
            cf = np.asarray(p.coefficients, np.float64)
            assert cf.shape == (dims[i1], dims[i2], ir3.dim), (cf.shape, dims, ir3)
            assert seg == len(paths), "one output segment per path, in path order"
            nz = [(int(i), int(j), int(k), float(cf[i, j, k])) for i, j, k in zip(*np.nonzero(cf != 0.0))]
            paths.append(dict(i1=int(i1), i2=int(i2), i3=irs.index(ir3), nz=nz))
        _PATHS[key] = (dims, paths)
    return _PATHS[key]


def build(irreps, force=False, log=None):
    """-> (so path, spec); cached by hash in the edge_tp cache directory (nvcc only when the library is missing)."""
    dims, paths = paths_from_cue(irreps)
    tc = _eb.toolchain_tag(True)
    h = gen.source_hash(dims, paths, tc)
    cdir = _eb.cache_dir()
    so = os.path.join(cdir, f"libracev2_node_tp_{h}.so")
    js = os.path.join(cdir, f"libracev2_node_tp_{h}.json")
    lock = os.path.join(cdir, f"node_tp_{h}.lock")

    def cached():
        if force or not (os.path.exists(so) and os.path.exists(js)):
            return None
        spec = json.load(open(js))
        spec["cached"] = True
        return spec
    spec = cached()
    if spec is not None:
        return so, spec
    with open(lock, "w") as fl:
        fcntl.flock(fl, fcntl.LOCK_EX)
        spec = cached()
        if spec is not None:
            return so, spec
        t0 = time.time()
        cu, spec = gen.generate(dims, paths, cdir, toolchain=tc)
        assert spec["hash"] == h
        nvcc = _eb.nvcc_path()
        tmp = so + f".tmp{os.getpid()}"
        cmd = [nvcc] + _eb.flags(True) + ["-I", _eb.HERE, "-I", _eb.jax_ffi_include(), "-o", tmp, cu]
        if log:
            log(f"node_tp: building {os.path.basename(so)} with {nvcc} in {cdir}")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stdout[-20000:] + r.stderr[-20000:])
            raise RuntimeError(f"node_tp: nvcc failed ({r.returncode}) for {cu}")
        info = _eb.ptxas_info(r.stdout + r.stderr)
        for k, v in spec["kernels"].items():
            v.update(info.get(k, {}))
        spec.update(cmd=" ".join(cmd), nvcc_version=_eb.nvcc_version(nvcc), build_s=round(time.time() - t0, 1),
                    so=os.path.basename(so), cu=os.path.basename(cu), irreps=str(irreps))
        os.replace(tmp, so)
        tmpj = js + f".tmp{os.getpid()}"
        json.dump(spec, open(tmpj, "w"), indent=1)
        os.replace(tmpj, js)
        spec["cached"] = False
        return so, spec


def library(irreps, log=None):
    import jax
    key = str(irreps)
    with _LOCK:
        if key in _LIBS:
            return _LIBS[key]
        so, spec = build(irreps, log=log)
        lib = ctypes.cdll.LoadLibrary(so)
        for dt_t in spec["targets"].values():
            for t in dt_t.values():
                jax.ffi.register_ffi_target(t, jax.ffi.pycapsule(getattr(lib, t)), platform="CUDA")
        _LIBS[key] = (lib, spec, so)
        return _LIBS[key]


def export_libs():
    """[(key, spec, so)] of the libraries loaded in this process (race_v2.export.lammps copies them next to the export)."""
    return [((k,), spec, so) for k, (_lib, spec, so) in sorted(_LIBS.items())]


def _dt(dtype):
    import jax.numpy as jnp
    dtype = jnp.dtype(dtype)
    if dtype == jnp.float32:
        return "f32"
    if dtype == jnp.float64:
        return "f64"
    raise NotImplementedError(f"node_tp supports float32 / float64, got {dtype}")


def _make_ops(spec, dt):
    import jax
    import jax.numpy as jnp
    tg = spec["targets"][dt]
    D, kk = spec["dims"], spec["k"]
    L = len(D)
    jdt = jnp.float32 if dt == "f32" else jnp.float64
    SZ = jax.custom_derivatives.SymbolicZero

    def o_shapes(n, C):
        return tuple(jax.ShapeDtypeStruct((n, d, k * C), jdt) for d, k in zip(D, kk))

    def g_arrays(g, n, C):
        if all(isinstance(x, SZ) for x in g):
            return None
        return tuple(jnp.zeros((n, d, k * C), jdt) if isinstance(x, SZ) else x for x, d, k in zip(g, D, kk))

    def raising(f):
        @jax.custom_jvp
        def prim(*args):
            return f(*args)

        @prim.defjvp
        def _jvp(primals, tangents):
            raise NotImplementedError(SECOND_ORDER_MSG)
        return prim

    # ---- pair: (a_0..a_{L-1}, b_0..b_{L-1}) -> blocks
    fwd_p = raising(lambda *ab: tuple(jax.ffi.ffi_call(tg["fwd"], o_shapes(ab[0].shape[0], ab[0].shape[2]))(*ab)))

    def _bwd_p(*abg):
        sh = tuple(jax.ShapeDtypeStruct(x.shape, jdt) for x in abg[:2 * L])
        return tuple(jax.ffi.ffi_call(tg["bwd"], sh)(*abg))
    bwd_p = raising(_bwd_p)

    @jax.custom_vjp
    def pair(*ab):
        return fwd_p(*ab)

    def pair_fwd(*ab):
        vals = tuple(x.value for x in ab)
        # which inputs are perturbed: the pytree STRUCTURE of the residuals (static), not array leaves
        return fwd_p(*vals), (vals, {i: () for i, x in enumerate(ab) if x.perturbed})

    def pair_bwd(res, g):
        vals, pert = res
        g = g_arrays(g, vals[0].shape[0], vals[0].shape[2])
        if g is None or not pert:
            return (None,) * (2 * L)
        d = bwd_p(*vals, *g)
        return tuple(x if i in pert else None for i, x in enumerate(d))
    pair.defvjp(pair_fwd, pair_bwd, symbolic_zeros=True)

    # ---- halves: (z_0..z_{L-1}) -> blocks
    fwd_h = raising(lambda *z: tuple(jax.ffi.ffi_call(tg["fwdh"], o_shapes(z[0].shape[0], z[0].shape[2] // 2))(*z)))

    def _bwd_h(*zg):
        sh = tuple(jax.ShapeDtypeStruct(x.shape, jdt) for x in zg[:L])
        return tuple(jax.ffi.ffi_call(tg["bwdh"], sh)(*zg))
    bwd_h = raising(_bwd_h)

    @jax.custom_vjp
    def halves(*z):
        return fwd_h(*z)

    def halves_fwd(*z):
        vals = tuple(x.value for x in z)
        return fwd_h(*vals), (vals, {i: () for i, x in enumerate(z) if x.perturbed})

    def halves_bwd(res, g):
        vals, pert = res
        g = g_arrays(g, vals[0].shape[0], vals[0].shape[2] // 2)
        if g is None or not pert:
            return (None,) * L
        d = bwd_h(*vals, *g)
        return tuple(x if i in pert else None for i, x in enumerate(d))
    halves.defvjp(halves_fwd, halves_bwd, symbolic_zeros=True)
    return pair, halves


def _ops(irreps, dtype):
    _, spec, _ = library(irreps)
    dt = _dt(dtype)
    k = (spec["hash"], dt)
    if k not in _OPS:
        _OPS[k] = _make_ops(spec, dt)
    return spec, _OPS[k]


def _check(spec, arrs, what, width=None):
    D = spec["dims"]
    if len(arrs) != len(D):
        raise ValueError(f"node_tp: {len(arrs)} {what} arrays, expected {len(D)}")
    n, c = arrs[0].shape[0], arrs[0].shape[2]
    for x, d in zip(arrs, D):
        if x.ndim != 3 or x.shape != (n, d, c) or x.dtype != arrs[0].dtype:
            raise ValueError(f"node_tp: {what} array {x.shape} {x.dtype}, expected ({n}, {d}, {c}) {arrs[0].dtype}")
    if width is not None and c != width:
        raise ValueError(f"node_tp: {what} arrays have {c} channels, expected {width}")
    vn = 4 if arrs[0].dtype == np.float32 else 2
    if c % (2 * vn if what == "z" else vn):
        raise ValueError(f"node_tp: {c} channels ({what}) are not a multiple of the vector width")
    return n, c


def node_product(irreps, a, b):
    """a, b: lists of [N, 2l+1, C] (one per irrep of irreps) -> tuple of [N, 2l3+1, k_l3 * C] (module docstring)."""
    spec, (pair, _) = _ops(irreps, a[0].dtype)
    _, c = _check(spec, a, "a")
    _check(spec, b, "b", c)
    STATS["calls"] += 1
    return pair(*a, *b)


def node_product_halves(irreps, z):
    """z: list of [N, 2l+1, 2C]; a = channels [0, C), b = channels [C, 2C) -> tuple of [N, 2l3+1, k_l3 * C]."""
    spec, (_, halves) = _ops(irreps, z[0].dtype)
    _check(spec, z, "z")
    STATS["calls"] += 1
    return halves(*z)


def blocks_info(irreps):
    """(dims, k) of the output blocks without building / loading a library (trace-time shapes)."""
    dims, paths = paths_from_cue(irreps)
    return dims, gen.layout(dims, paths)["k"]
