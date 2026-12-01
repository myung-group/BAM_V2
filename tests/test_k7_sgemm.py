"""Tests of the impl_jax7 pieces (GPU sm_90 + nvcc; skipped otherwise):

  * radial_mlp SIMT GEMMs (sgemm.cuh): sg_last  w = h W  (K = 64, N = 256 / 1472), sg_dx  dh = dy W^T, sg_dxg (rows of a
    pair summed on load, r < 0 = zero row) -- f64 vs jnp highest <= 1e-14 relative, f32 vs the f64 reference within
    2 x XLA's own f32 error (rounding level), bitwise deterministic
  * BAM_EDGE_TP_U_BWD=mixedg: edge_tensor_product_lastlayer(gather=race._pair_rows2(...)) -- the _m kernel + the gathered
    dX GEMM -- vs cue uniform_1d (f64 <= 1e-12) and vs the stage-1 _u op (<= 1e-13); f32 as accurate as cue f32
  * BAM_EDGE_TP_U_BWD=sor (store-or-red _r kernel): the same checks; f32 dw / dh / dsh bitwise deterministic (<= 2 edges
    per row: a + b == b + a); the raw _r kernel's dw == the _u kernel's dw (f64 1e-13, f32 bitwise)
Run:  pytest -q tests/test_k7_sgemm.py"""
import os
import sys

import numpy as np
import pytest

import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_edge_tp import BIG, L0, make_graph, rel   # noqa: E402
from test_edge_tp_mixed import operands, cue_ref, NAMES, MODES   # noqa: E402

HAS_GPU = any(d.platform == "gpu" for d in jax.devices())
pytestmark = pytest.mark.skipif(not HAS_GPU, reason="the kernels need a CUDA GPU")


@pytest.fixture(autouse=True, scope="module")
def x64():
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", old)


def _rows(M, E, seed):
    """r1 / r2 [M]: a random assignment of E rows to M outputs, M - (E - M) singles and E - M pairs, some empty rows"""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(E)
    r1 = np.full(M, -1, np.int32)
    r2 = np.full(M, -1, np.int32)
    p = 0
    for u in range(M):
        if u % 17 == 5:
            continue                                   # an output row with no input row
        r1[u] = perm[p]; p += 1
        if u < E - M and p < E:
            r2[u] = perm[p]; p += 1
    return jnp.asarray(r1), jnp.asarray(r2)


@pytest.mark.parametrize("M", [1, 257, 3001])
@pytest.mark.parametrize("N", [256, 1472])
def test_sg_last_and_dx(M, N):
    from race_v2.kernels import radial_mlp as RM
    k = jax.random.split(jax.random.PRNGKey(M + N), 4)
    h = jax.random.normal(k[0], (M, 64), jnp.float64)
    W = jax.random.normal(k[1], (64, N), jnp.float64) / 8
    dy = jax.random.normal(k[2], (M, N), jnp.float64)
    hi = "highest"
    ref_w = jnp.dot(h, W, precision=hi)
    ref_d = jnp.dot(dy, W.T, precision=hi)
    got_w = jax.jit(RM.sg_last)(h, W)
    got_d = jax.jit(RM.sg_dx)(dy, W)
    assert rel(got_w, ref_w) <= 1e-14, rel(got_w, ref_w)
    assert rel(got_d, ref_d) <= 1e-14, rel(got_d, ref_d)
    h32, W32, dy32 = (a.astype(jnp.float32) for a in (h, W, dy))
    r64w = jnp.dot(h32.astype(jnp.float64), W32.astype(jnp.float64), precision=hi)
    r64d = jnp.dot(dy32.astype(jnp.float64), W32.astype(jnp.float64).T, precision=hi)
    xw = jnp.dot(h32, W32, precision=hi)
    xd = jnp.dot(dy32, W32.T, precision=hi)
    gw, gw2 = jax.jit(RM.sg_last)(h32, W32), jax.jit(RM.sg_last)(h32, W32)
    gd, gd2 = jax.jit(RM.sg_dx)(dy32, W32), jax.jit(RM.sg_dx)(dy32, W32)
    assert gw.dtype == jnp.float32 and gd.dtype == jnp.float32
    # one FMA chain per output in k order (64 / 1472 terms): rounding error ~ sqrt(K) eps of the largest terms, a few
    # times XLA's blocked sums -- the tolerances of the fixed-algorithm cuBLASLt dX (test_edge_tp_mixed: 4e-6)
    assert rel(gw, r64w) <= max(2 * rel(xw, r64w), 1e-6), (rel(gw, r64w), rel(xw, r64w))
    assert rel(gd, r64d) <= max(2 * rel(xd, r64d), 4e-6), (rel(gd, r64d), rel(xd, r64d))
    assert bool(jnp.array_equal(gw, gw2)) and bool(jnp.array_equal(gd, gd2)), "not bitwise deterministic"


@pytest.mark.parametrize("M,E", [(1, 1), (300, 450), (2999, 4100)])
def test_sg_dxg(M, E):
    from race_v2.kernels import radial_mlp as RM
    from race_v2.kernels.radial_mlp.jax_op import _rows2
    k = jax.random.split(jax.random.PRNGKey(E), 2)
    dy = jax.random.normal(k[0], (E, 1472), jnp.float64)
    W = jax.random.normal(k[1], (64, 1472), jnp.float64) / 8
    r1, r2 = _rows(M, E, E)
    ref = jnp.dot(_rows2(dy, r1, r2), W.T, precision="highest")
    got = jax.jit(RM.sg_dxg)(dy, W, r1, r2)
    assert rel(got, ref) <= 1e-14, rel(got, ref)
    empty = np.asarray(r1) < 0
    assert bool(jnp.all(got[empty] == 0)), "output rows without input rows must be exactly 0"
    d32, W32 = dy.astype(jnp.float32), W.astype(jnp.float32)
    r64 = jnp.dot(_rows2(d32.astype(jnp.float64), r1, r2), W32.astype(jnp.float64).T, precision="highest")
    x32 = jnp.dot(_rows2(d32, r1, r2), W32.T, precision="highest")
    g32 = jax.jit(RM.sg_dxg)(d32, W32, r1, r2)
    assert rel(g32, r64) <= max(2 * rel(x32, r64), 4e-6), (rel(g32, r64), rel(x32, r64))


def ours_mixedg(key, g, nodx=False, wl_const=False, sor=False):
    """as test_edge_tp_mixed.ours_fn with the mixedg backward (rows of race._pair_rows2 under the edge_real context)"""
    from race_v2.kernels import edge_tp as ETP
    from race_v2.models import race as RR
    rc, sd, ui = jnp.asarray(g["rc"]), jnp.asarray(g["sd"]), jnp.asarray(g["uidx"])
    U = max(g["U"], 1)

    @jax.jit
    def run(h, wl, x, sh, ct):
        segs = ETP.build_segments(rc, g["e_real"], g["n_pad"])
        with RR.edge_real(jnp.int32(g["e_real"])):
            RR._PAIR_ROWS2 = None
            r1, r2 = RR._pair_rows2(ui, jnp.zeros((U,), jnp.int32), rc, g["n_pad"])

        def f(ha, wa, xa, sa):
            if sor:
                return ETP.edge_tensor_product_lastlayer(key, ha, wa, xa, sa, sd, segs, ui, precision="highest", sor=True)
            return ETP.edge_tensor_product_lastlayer(key, ha, wa, xa, sa, sd, segs, ui, precision="highest",
                                                     gather=(r1, r2))
        if wl_const and nodx:
            o, vjp = jax.vjp(lambda a, c: f(a, wl, x, c), h, sh)
            dh, dsh = vjp(ct)
            return o, dh, None, None, dsh
        if wl_const:
            o, vjp = jax.vjp(lambda a, b, c: f(a, wl, b, c), h, x, sh)
            dh, dx, dsh = vjp(ct)
            return o, dh, None, dx, dsh
        if nodx:
            o, vjp = jax.vjp(lambda a, w_, c: f(a, w_, x, c), h, wl, sh)
            dh, dwl, dsh = vjp(ct)
            return o, dh, dwl, None, dsh
        o, vjp = jax.vjp(f, h, wl, x, sh)
        return (o,) + tuple(vjp(ct))
    return run


@pytest.mark.parametrize("layer", ["big", "l0"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("nodx,wl_const", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("sor", [False, True])
def test_mixedg_f64_vs_cue(layer, mode, nodx, wl_const, sor):
    from test_edge_tp_mixed import ours_fn
    key = BIG if layer == "big" else L0
    g = make_graph(3, e_real_mode=mode, widx=True)
    h, wl, x, sh, ct = operands(key, g, jnp.float64)
    ref = cue_ref(key, h, wl, x, sh, ct, g, nodx)
    got = ours_mixedg(key, g, nodx, wl_const, sor=sor)(h, wl, x, sh, ct)
    for name, a, b in zip(NAMES, got, ref):
        if a is None:
            continue
        assert bool(jnp.all(jnp.isfinite(a))), f"{name}: non-finite values (NaN padding leaked)"
        assert rel(a, b) <= 1e-12, (name, rel(a, b))
    if not (nodx or wl_const):
        old = ours_fn(key, g, nodx, wl_const, variant="atomic")(h, wl, x, sh, ct)
        for i, name in enumerate(NAMES):
            assert rel(got[i], old[i]) <= 1e-13, ("vs atomic", name, rel(got[i], old[i]))


@pytest.mark.parametrize("layer", ["big", "l0"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("sor", [False, True])
def test_mixedg_f32_accuracy(layer, mode, sor):
    key = BIG if layer == "big" else L0
    g = make_graph(5, e_real_mode=mode, widx=True)
    h, wl, x, sh, ct = operands(key, g, jnp.float64)
    a32 = tuple(a.astype(jnp.float32) for a in (h, wl, x, sh, ct))
    ref = cue_ref(key, *(a.astype(jnp.float64) for a in a32), g, False)
    cue32 = cue_ref(key, *a32, g, False)
    run = ours_mixedg(key, g, False, wl_const=True, sor=sor)
    got, got2 = run(*a32), run(*a32)
    for i, name in enumerate(NAMES):
        if got[i] is None:
            continue
        e_o, e_c = rel(got[i], ref[i]), rel(cue32[i], ref[i])
        assert e_o <= max(2.0 * e_c, 4e-6 if name == "dh" else 1e-6), (name, e_o, e_c)
        if name != "dx":
            assert bool(jnp.array_equal(got[i], got2[i])), f"{name} not bitwise deterministic"


@pytest.mark.parametrize("layer", ["big", "l0"])
@pytest.mark.parametrize("dt", ["f64", "f32"])
@pytest.mark.parametrize("nodx", [False, True])
def test_raw_sor_kernel_vs_atomic(layer, dt, nodx):
    """The _r kernel's dw [U, NW] == the _u kernel's (memset + red) dw: f64 <= 1e-13, f32 bitwise (two-term sums); rows
    without a segment edge exactly 0; dsh bitwise equal; dx up to the atomic order."""
    from race_v2.kernels import edge_tp as ETP
    from race_v2.kernels.edge_tp import jax_op as J
    key = BIG if layer == "big" else L0
    g = make_graph(11, e_real_mode="pad", widx=True)
    h, wl, x, sh, ct = operands(key, g, jnp.float64)
    jd = jnp.float64 if dt == "f64" else jnp.float32
    w = jnp.dot(h, wl, precision="highest")
    w, x, sh, ct = (a.astype(jd) for a in (w, x, sh, ct))
    _, spec, _ = ETP.library(key)
    ng, NW, E, U = spec["ng_part"][dt], spec["dims"]["NW"], g["E"], w.shape[0]
    segs = ETP.build_segments(jnp.asarray(g["rc"]), g["e_real"], g["n_pad"])
    pt = J._ptab(spec, segs)
    idx = (pt(jnp.asarray(g["sd"])), pt(jnp.asarray(g["rc"])), segs.perm, segs.start, segs.cnt, segs.e_real,
           pt(jnp.asarray(g["uidx"])))
    one = np.float64(1.0) if dt == "f64" else np.float32(1.0)
    kk = "bwdn" if nodx else "bwd"
    part = jax.ShapeDtypeStruct((ng, E, 16), jd)
    base = (jax.ShapeDtypeStruct((U, NW), jd),) + (() if nodx else (jax.ShapeDtypeStruct(x.shape, jd),)) + (part,)
    rr = jax.ffi.ffi_call(spec["targets"][dt]["sor"][kk], base + (jax.ShapeDtypeStruct((U * ng,), jnp.int32),))(
        w, x, sh, *idx, ct, scale=one)
    ru = jax.ffi.ffi_call(spec["targets"][dt]["widx"][kk], base)(w, x, sh, *idx, ct, scale=one)
    dwr, dwu = np.asarray(rr[0], np.float64), np.asarray(ru[0], np.float64)
    assert np.all(np.isfinite(dwr))
    assert rel(dwr, dwu) <= (1e-13 if dt == "f64" else 0.0), rel(dwr, dwu)
    if dt == "f32":
        assert np.array_equal(np.asarray(rr[0]), np.asarray(ru[0])), "f32 dw of _r != _u (pair sums must be exact)"
    i_dsh = 1 if nodx else 2
    assert np.array_equal(np.asarray(rr[i_dsh]), np.asarray(ru[i_dsh])), "dsh differs between _r and _u"
    if not nodx:
        assert rel(rr[1], ru[1]) <= (1e-13 if dt == "f64" else 1e-6), rel(rr[1], ru[1])
