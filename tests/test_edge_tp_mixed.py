"""Tests of the mixed backward of the shared radial rows (edge_tp-4, race_v2.kernels.edge_tp.edge_tensor_product_lastlayer,
BAM_EDGE_TP_U_BWD=mixed).  GPU (sm_90) + nvcc needed; skipped otherwise.  Graphs of test_edge_tp.make_graph with
weight_index (pairs of real edges share a row, padding edges point into real rows), rows of 513 / 600 / 2000 edges
(non-staged path, > 512), isolated real rows (empty segments), e_real == E and e_real == 0:

  * f64: out, dh, dw_last, dx, dsh of the op (with and without dx, w_last perturbed or not) vs cue uniform_1d on
    w = h @ w_last over the real edges (<= 1e-12 relative), and dh vs the stage-1 _u op (memset + red): <= 1e-13
  * the raw _m kernel: dw per edge; its segment sum over weight_index == the _u kernel's dw (f64 <= 1e-13; f32 the pair
    sums bitwise), rows of the padding edges exactly 0, every row finite
  * f32: as accurate as cue f32 against the f64 reference on the f32-rounded inputs; out / dh / dsh bitwise
    deterministic (dh: <= 2 edges per row -> order independent sums); NaN padding does not leak
  * second derivatives through the op raise (first derivatives only)
Run:  pytest -q tests/test_edge_tp_mixed.py"""
import os
import sys

import numpy as np
import pytest

import jax
import jax.numpy as jnp
import e3nn_jax as e3nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_edge_tp import BIG, L0, make_graph, rel   # noqa: E402

HAS_GPU = any(d.platform == "gpu" for d in jax.devices())
pytestmark = pytest.mark.skipif(not HAS_GPU, reason="edge_tp kernels need a CUDA GPU")
HID = 64


@pytest.fixture(autouse=True, scope="module")
def x64():
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", old)


def operands(key, g, dt, seed=1, nan_pad=True):
    from race_v2.kernels.edge_tp import gen
    dims, _, _ = gen.descriptor(*key)
    k = jax.random.split(jax.random.PRNGKey(seed), 5)
    U = max(g["U"], 1)
    h = jax.random.normal(k[0], (U, HID), jnp.float64)
    wl = jax.random.normal(k[4], (HID, dims["NW"]), jnp.float64) / 8.0
    sh = jax.random.normal(k[1], (g["E"], 16), jnp.float64)
    x = jax.random.normal(k[2], (g["n_pad"], dims["XD"]), jnp.float64)
    ct = jax.random.normal(k[3], (g["n_pad"], dims["OD"]), jnp.float64)
    if nan_pad:
        sh = sh.at[g["e_real"]:].set(jnp.nan)
        x = x.at[g["n_real"]:].set(jnp.nan)
        ct = ct.at[g["n_real"]:].set(jnp.nan)
    return tuple(a.astype(dt) for a in (h, wl, x, sh, ct))


def cue_ref(key, h, wl, x, sh, ct, g, nodx=False):
    """cue uniform_1d on w = h @ w_last over the real edges: (out, dh, dw_last, dx | None, dsh) (dsh padded with 0)."""
    import cuequivariance_jax as cuex
    from race_v2.models.race import _cue_descriptor
    poly = _cue_descriptor(*(e3nn.Irreps(k_) for k_ in key)).polynomial
    er, n_out, E = g["e_real"], g["n_pad"], sh.shape[0]
    if er == 0:
        z = jnp.zeros((n_out, poly.outputs[0].size), h.dtype)
        return z, jnp.zeros_like(h), jnp.zeros_like(wl), (None if nodx else jnp.zeros_like(x)), jnp.zeros_like(sh)
    rc, sd, ui = (jnp.asarray(g[k_][:er]) for k_ in ("rc", "sd", "uidx"))

    def f(ha, wa, xa, sa):
        with jax.default_matmul_precision("highest"):
            w = jnp.dot(ha, wa)
        [o] = cuex.segmented_polynomial(poly, [w, xa, sa], [jax.ShapeDtypeStruct((n_out, poly.outputs[0].size), h.dtype)],
                                        [ui, sd, None, rc], method="uniform_1d")
        return o
    o, vjp = jax.vjp(f, h, wl, x, sh[:er])
    dh, dwl, dx, dsh = vjp(ct)
    return o, dh, dwl, (None if nodx else dx), jnp.zeros((E, 16), h.dtype).at[:er].set(dsh)


def ours_fn(key, g, nodx=False, wl_const=False, variant="mixed"):
    """jitted (h, w_last, x, sh, ct) -> (out, dh, dw_last | None, dx | None, dsh).  variant 'atomic': the stage-1 _u op
    on w = h @ w_last (reference for dh)."""
    from race_v2.kernels import edge_tp as ETP
    rc, sd, ui = jnp.asarray(g["rc"]), jnp.asarray(g["sd"]), jnp.asarray(g["uidx"])

    @jax.jit
    def run(h, wl, x, sh, ct):
        segs = ETP.build_segments(rc, g["e_real"], g["n_pad"])

        def f(ha, wa, xa, sa):
            if variant == "atomic":
                with jax.default_matmul_precision("highest"):
                    w = jnp.dot(ha, wa)
                return ETP.edge_tensor_product(key, w, xa, sa, sd, segs, weight_index=ui)
            return ETP.edge_tensor_product_lastlayer(key, ha, wa, xa, sa, sd, segs, ui, precision="highest")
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


MODES = ["pad", "all", "zero"]
NAMES = ("out", "dh", "dw_last", "dx", "dsh")


@pytest.mark.parametrize("layer", ["big", "l0"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("nodx,wl_const", [(False, False), (True, False), (False, True), (True, True)])
def test_f64_vs_cue(layer, mode, nodx, wl_const):
    key = BIG if layer == "big" else L0
    g = make_graph(3, e_real_mode=mode, widx=True)
    h, wl, x, sh, ct = operands(key, g, jnp.float64)
    ref = cue_ref(key, h, wl, x, sh, ct, g, nodx)
    got = ours_fn(key, g, nodx, wl_const)(h, wl, x, sh, ct)
    for name, a, b in zip(NAMES, got, ref):
        if a is None:
            continue
        assert bool(jnp.all(jnp.isfinite(a))), f"{name}: non-finite values (NaN padding leaked)"
        assert rel(a, b) <= 1e-12, (name, rel(a, b))
    assert bool(jnp.all(got[4][g["e_real"]:] == 0)), "dsh of padding edges must be exactly 0"
    if not (nodx or wl_const):
        old = ours_fn(key, g, nodx, wl_const, variant="atomic")(h, wl, x, sh, ct)
        for name in ("out", "dh", "dw_last", "dx", "dsh"):
            i = NAMES.index(name)
            assert rel(got[i], old[i]) <= 1e-13, ("vs atomic", name, rel(got[i], old[i]))


@pytest.mark.parametrize("layer", ["big", "l0"])
@pytest.mark.parametrize("dt", ["f64", "f32"])
@pytest.mark.parametrize("nodx", [False, True])
def test_raw_mixed_kernel_dw_per_edge(layer, dt, nodx):
    """The _m kernel's dw [E, NW]: segment sum over weight_index == the _u kernel's dw [U, NW]; rows of the padding edges
    exactly 0; dsh bitwise identical to the _u kernel's, dx up to the atomic order (the dw store is the only difference)."""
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
    pt = J._ptab(spec, segs)          # BAM_EDGE_TP_PTAB libraries read the index arrays at the segment position
    idx = (pt(jnp.asarray(g["sd"])), pt(jnp.asarray(g["rc"])), segs.perm, segs.start, segs.cnt, segs.e_real,
           pt(jnp.asarray(g["uidx"])))
    one = np.float64(1.0) if dt == "f64" else np.float32(1.0)
    kk = "bwdn" if nodx else "bwd"
    part = jax.ShapeDtypeStruct((ng, E, 16), jd)
    outs_m = (jax.ShapeDtypeStruct((E, NW), jd),) + (() if nodx else (jax.ShapeDtypeStruct(x.shape, jd),)) + (part,)
    outs_u = (jax.ShapeDtypeStruct((U, NW), jd),) + (() if nodx else (jax.ShapeDtypeStruct(x.shape, jd),)) + (part,)
    rm = jax.ffi.ffi_call(spec["targets"][dt]["mixed"][kk], outs_m)(w, x, sh, *idx, ct, scale=one)
    ru = jax.ffi.ffi_call(spec["targets"][dt]["widx"][kk], outs_u)(w, x, sh, *idx, ct, scale=one)
    dwe, dwu = np.asarray(rm[0], np.float64), np.asarray(ru[0], np.float64)
    assert np.all(np.isfinite(dwe))
    er = g["e_real"]
    assert np.all(dwe[er:] == 0), "dw rows of the padding edges must be exactly 0"
    s = np.zeros_like(dwu)
    np.add.at(s, np.asarray(g["uidx"])[:er], dwe[:er])
    assert rel(s, dwu) <= (1e-13 if dt == "f64" else 1e-6), rel(s, dwu)
    if dt == "f32":
        # <= 2 edges per row: the pair sum a + b (+ 0) is what the vector red computes, bitwise
        s32 = np.zeros(dwu.shape, np.float32)
        np.add.at(s32, np.asarray(g["uidx"])[:er], np.asarray(rm[0])[:er])
        assert np.array_equal(s32, np.asarray(ru[0])), "pair sums of the per-edge rows != the red rows (f32)"
    assert np.array_equal(np.asarray(rm[-1]), np.asarray(ru[-1])), "dsh differs between _m and _u"
    if not nodx:      # dx: vector red into the sender rows in both kernels (atomic order): equal up to rounding
        assert rel(rm[1], ru[1]) <= (1e-13 if dt == "f64" else 1e-6), rel(rm[1], ru[1])


def _lt_dx():
    try:
        from race_v2.kernels.radial_mlp import dx_mode
        return dx_mode() == "lt"
    except Exception:   # noqa: BLE001
        return False


LT_DX = _lt_dx()


@pytest.mark.parametrize("layer", ["big", "l0"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("nodx", [False, True])
def test_f32_accuracy_and_determinism(layer, mode, nodx):
    key = BIG if layer == "big" else L0
    g = make_graph(5, e_real_mode=mode, widx=True)
    h, wl, x, sh, ct = operands(key, g, jnp.float64)
    a32 = tuple(a.astype(jnp.float32) for a in (h, wl, x, sh, ct))
    ref = cue_ref(key, *(a.astype(jnp.float64) for a in a32), g, nodx)
    cue32 = cue_ref(key, *a32, g, nodx)
    run = ours_fn(key, g, nodx, wl_const=True)
    got, got2 = run(*a32), run(*a32)
    for i, name in enumerate(NAMES):
        if got[i] is None:
            continue
        assert got[i].dtype == jnp.float32, (name, got[i].dtype)
        assert bool(jnp.all(jnp.isfinite(got[i]))), f"{name}: non-finite values (NaN padding leaked)"
        e_o, e_c = rel(got[i], ref[i]), rel(cue32[i], ref[i])
        # dh with BAM_RADIAL_DX=lt (the default of the merged tree, impl_jax5): the 1472-term dX GEMM runs with a fixed
        # cuBLASLt algorithm whose summation order differs from XLA's pick; at the few hundred rows of this test its
        # float32 rounding error is ~1.2e-6 of max|dh| (XLA's dot: ~3e-7; both ~sqrt(1472) eps) -> 4e-6 for dh then
        tol_abs = 4e-6 if (name == "dh" and LT_DX) else 1e-6
        assert e_o <= max(2.0 * e_c, tol_abs), (name, e_o, e_c)
        if mode == "zero":
            assert bool(jnp.all(got[i] == 0)), f"{name} must be exactly 0 with e_real == 0"
        if name == "dx":
            assert rel(got2[i], got[i]) <= 1e-6
        else:
            assert bool(jnp.array_equal(got[i], got2[i])), f"{name} not bitwise deterministic"


def test_second_derivatives_raise():
    from race_v2.kernels import edge_tp as ETP
    key = L0
    g = make_graph(7, e_real_mode="pad", widx=True)
    h, wl, x, sh, ct = operands(key, g, jnp.float64, nan_pad=False)
    rc, sd, ui = jnp.asarray(g["rc"]), jnp.asarray(g["sd"]), jnp.asarray(g["uidx"])

    def energy(h_, sh_):
        segs = ETP.build_segments(rc, g["e_real"], g["n_pad"])
        return jnp.sum(ETP.edge_tensor_product_lastlayer(key, h_, wl, x, sh_, sd, segs, ui) * ct)
    jax.jit(jax.grad(energy, argnums=(0, 1)))(h, sh)            # first derivatives: fine
    with pytest.raises(NotImplementedError, match="first derivatives only"):
        jax.jit(jax.grad(lambda s: jnp.sum(jax.grad(energy, argnums=1)(h, s) ** 2)))(sh)
    with pytest.raises(NotImplementedError, match="first derivatives only"):
        jax.jit(jax.grad(lambda a: jnp.sum(jax.grad(energy, argnums=0)(a, sh) ** 2)))(h)
