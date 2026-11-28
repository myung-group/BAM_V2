"""Tests of the impl_jax4 (91) producer layouts.  GPU (sm_90) + nvcc needed; skipped otherwise.

  * node_tp kernels (race_v2.kernels.node_tp): node_product / node_product_halves forward and vjp, float32 / float64,
    vs the numpy reference of gen.py (explicit sums over the paths of the cue polynomial) and vs the cue polynomial
    (uniform_1d) re-laid out; a second derivative raises
  * edge_tp output layout 'lsplit' (one array per output degree, kernel scale) vs 'seg': plain / weight_index /
    last-layer (mixed) ops; forward blocks == re-laid seg output * scale, vjp of the same cotangent equal
  * pair-rows-first backward (_p, BAM_EDGE_TP_U_BWD=pfirst): race._pair_first renumbering (rows with exactly one
    segment edge last, P = the others) and the op vs the mixed op (out, dh, dx, dsh)
Run:  pytest -q tests/test_node_layout91.py"""
import numpy as np
import pytest

import jax
import jax.numpy as jnp
import e3nn_jax as e3nn

HAS_GPU = any(d.platform == "gpu" for d in jax.devices())
pytestmark = pytest.mark.skipif(not HAS_GPU, reason="the kernels need a CUDA GPU")
IRREPS = e3nn.Irreps("0e+1o+2e+3o")
KEY = ("64x0e+64x1o+64x2e+64x3o", "1x0e+1x1o+1x2e+1x3o", "64x0e+64x1o+64x2e+64x3o")


@pytest.fixture(autouse=True, scope="module")
def x64():
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", old)


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def _node_ref_bwd(dims, paths, lay, a, b, g, C):
    rda = [np.zeros(v.shape, np.float64) for v in a]
    rdb = [np.zeros(v.shape, np.float64) for v in b]
    for q, p in enumerate(paths):
        j = lay["j"][q]
        gq = np.asarray(g[p["i3"]], np.float64)[:, :, j * C:(j + 1) * C]
        for (i, jj, k, c) in p["nz"]:
            rda[p["i1"]][:, i, :] += c * np.asarray(b[p["i2"]], np.float64)[:, jj, :] * gq[:, k, :]
            rdb[p["i2"]][:, jj, :] += c * np.asarray(a[p["i1"]], np.float64)[:, i, :] * gq[:, k, :]
    return rda, rdb


@pytest.mark.parametrize("dt,tol", [(np.float32, 3e-5), (np.float64, 1e-12)])
@pytest.mark.parametrize("mode,C,N", [("pair", 128, 1537), ("pair", 64, 3), ("halves", 64, 1537)])
def test_node_product(dt, tol, mode, C, N):
    from race_v2.kernels import node_tp as NTP
    from race_v2.kernels.node_tp import gen as NG
    dims, paths = NTP.paths_from_cue(IRREPS)
    lay = NG.layout(dims, paths)
    rng = np.random.default_rng(3)
    if mode == "pair":
        a = [rng.standard_normal((N, d, C)).astype(dt) for d in dims]
        b = [rng.standard_normal((N, d, C)).astype(dt) for d in dims]
        f = lambda *ab: NTP.node_product(IRREPS, list(ab[:4]), list(ab[4:]))
        args = [jnp.asarray(v) for v in a + b]
    else:
        z = [rng.standard_normal((N, d, 2 * C)).astype(dt) for d in dims]
        a, b = [v[:, :, :C] for v in z], [v[:, :, C:] for v in z]
        f = lambda *zz: NTP.node_product_halves(IRREPS, list(zz))
        args = [jnp.asarray(v) for v in z]
    o, vjp = jax.vjp(jax.jit(f), *args)
    ref = NG.reference(dims, paths, [v.astype(np.float64) for v in a], [v.astype(np.float64) for v in b])
    assert max(rel(x, y) for x, y in zip(o, ref)) < tol
    g = [rng.standard_normal(np.shape(x)).astype(dt) for x in o]
    d = vjp(tuple(jnp.asarray(v) for v in g))
    rda, rdb = _node_ref_bwd(dims, paths, lay, a, b, g, C)
    if mode == "pair":
        assert max(rel(x, y) for x, y in zip(d[:4], rda)) < tol and max(rel(x, y) for x, y in zip(d[4:], rdb)) < tol
    else:
        assert max(rel(np.asarray(x)[:, :, :C], y) for x, y in zip(d, rda)) < tol
        assert max(rel(np.asarray(x)[:, :, C:], y) for x, y in zip(d, rdb)) < tol


def test_node_product_vs_cue():
    import cuequivariance_jax as cuex
    from race_v2.kernels import node_tp as NTP
    from race_v2.models import race as R
    N, C = 257, 128
    rng = np.random.default_rng(4)
    dims, _ = NTP.paths_from_cue(IRREPS)
    a = [jnp.asarray(rng.standard_normal((N, d, C))) for d in dims]
    b = [jnp.asarray(rng.standard_normal((N, d, C))) for d in dims]
    o = NTP.node_product(IRREPS, a, b)
    poly, p_irs = R._cue_node_product(IRREPS, C)
    [pr] = cuex.segmented_polynomial(poly, [jnp.concatenate([v.reshape(N, -1) for v in a], 1),
                                            jnp.concatenate([v.reshape(N, -1) for v in b], 1)],
                                     [jax.ShapeDtypeStruct((N, poly.outputs[0].size), jnp.float64)], method="uniform_1d")
    off, cnt = 0, [0] * len(dims)
    for ir in p_irs:
        bi = dims.index(ir.dim)
        seg = np.asarray(pr)[:, off:off + ir.dim * C].reshape(N, ir.dim, C)
        assert rel(np.asarray(o[bi])[:, :, cnt[bi] * C:(cnt[bi] + 1) * C], seg) < 1e-12
        off += ir.dim * C
        cnt[bi] += 1


def test_node_product_second_derivative_raises():
    from race_v2.kernels import node_tp as NTP
    dims, _ = NTP.paths_from_cue(IRREPS)
    a = [jnp.ones((5, d, 64), jnp.float32) for d in dims]
    inner = lambda s: sum(jnp.sum(x) for x in NTP.node_product(IRREPS, [s * v for v in a], a))
    with pytest.raises(NotImplementedError, match="first derivatives only"):
        jax.grad(lambda t: jax.grad(inner)(t))(1.0)


def _edge_case(dt, seed=5):
    from race_v2.kernels import edge_tp as ETP
    from race_v2.kernels.edge_tp import gen as EG
    dims, paths, kind = EG.descriptor(*KEY)
    ol = EG.olayout(dims, paths, kind, "lsplit")
    rng = np.random.default_rng(seed)
    N, E, U, HID = 300, 12011, 8400, 64
    c = dict(N=N, E=E, U=U, e_real=E - 97, dims=dims, paths=paths, ol=ol)
    c["rcv"] = rng.integers(0, N, E).astype(np.int32)
    c["snd"] = rng.integers(0, N, E).astype(np.int32)
    c["x"] = rng.standard_normal((N, dims["XD"])).astype(dt)
    c["sh"] = rng.standard_normal((E, 16)).astype(dt)
    c["w"] = (0.1 * rng.standard_normal((E, dims["NW"]))).astype(dt)
    uidx = np.concatenate([np.arange(U), rng.permutation(U)[:E - U]]).astype(np.int32)
    c["uidx"] = uidx[rng.permutation(E)]
    c["wu"] = (0.1 * rng.standard_normal((U, dims["NW"]))).astype(dt)
    c["h"] = rng.standard_normal((U, HID)).astype(dt)
    c["wl"] = (0.05 * rng.standard_normal((HID, dims["NW"]))).astype(dt)
    c["g"] = rng.standard_normal((N, dims["OD"])).astype(dt)
    c["segs"] = ETP.build_segments(jnp.asarray(c["rcv"]), c["e_real"], N)
    return c


def _to_blocks(c, seg):
    C = c["dims"]["C"]
    blocks = [[None] * (ob // C) for ob in c["ol"]["OB"]]
    for q, p in enumerate(c["paths"]):
        b, pos, stride = c["ol"]["ref"][q]
        for k in range(p["d3"]):
            blocks[b][(pos + k * stride) // C] = np.asarray(seg)[:, p["ooff"] + k * C:p["ooff"] + (k + 1) * C]
    return tuple(np.concatenate(bl, axis=1) for bl in blocks)


@pytest.mark.parametrize("dt,tol", [(np.float32, 2e-5), (np.float64, 1e-12)])
@pytest.mark.parametrize("variant", ["plain", "widx", "lastlayer"])
def test_edge_lsplit_vs_seg(dt, tol, variant):
    from race_v2.kernels import edge_tp as ETP
    c = _edge_case(dt)
    J = jnp.asarray
    scale = 1.0 / 63.25

    def mk(olay, sc):
        if variant == "plain":
            return (lambda w, x, sh: ETP.edge_tensor_product(KEY, w, x, sh, J(c["snd"]), c["segs"], olay=olay, scale=sc),
                    (J(c["w"]), J(c["x"]), J(c["sh"])))
        if variant == "widx":
            return (lambda w, x, sh: ETP.edge_tensor_product(KEY, w, x, sh, J(c["snd"]), c["segs"], weight_index=J(c["uidx"]),
                                                             olay=olay, scale=sc), (J(c["wu"]), J(c["x"]), J(c["sh"])))
        return (lambda h, x, sh: ETP.edge_tensor_product_lastlayer(KEY, h, J(c["wl"]), x, sh, J(c["snd"]), c["segs"],
                                                                   J(c["uidx"]), olay=olay, scale=sc),
                (J(c["h"]), J(c["x"]), J(c["sh"])))
    f_s, args = mk("seg", 1.0)
    f_l, _ = mk("lsplit", scale)
    o_s, vjp_s = jax.vjp(jax.jit(f_s), *args)
    o_l, vjp_l = jax.vjp(jax.jit(f_l), *args)
    assert isinstance(o_l, tuple) and len(o_l) == 4
    assert max(rel(a, b) for a, b in zip(o_l, _to_blocks(c, np.asarray(o_s, np.float64) * scale))) < tol
    d_s = vjp_s(J(c["g"]))
    d_l = vjp_l(tuple(J(v) for v in _to_blocks(c, c["g"])))
    for a, b in zip(d_l, d_s):
        assert rel(a, np.asarray(b, np.float64) * scale) < tol


@pytest.mark.parametrize("dt,tol", [(np.float32, 2e-5), (np.float64, 1e-12)])
@pytest.mark.parametrize("olay", ["seg", "lsplit"])
def test_pair_first_vs_mixed(dt, tol, olay):
    from race_v2.kernels import edge_tp as ETP
    from race_v2.models import race as R
    c = _edge_case(dt, seed=6)
    J = jnp.asarray
    U = c["U"]
    with R.edge_real(c["e_real"]):
        uidx2, old_of_new, p_rows = R._pair_first(J(c["uidx"]), jnp.arange(U, dtype=jnp.int32), J(c["rcv"]), c["N"])
    R._PAIR_FIRST = None
    cnt = np.bincount(c["uidx"][:c["e_real"]], minlength=U)
    assert int(p_rows[0]) == int((cnt != 1).sum())
    assert sorted(np.asarray(old_of_new).tolist()) == list(range(U))
    new_cnt = np.bincount(np.asarray(uidx2)[:c["e_real"]], minlength=U)
    assert (new_cnt[:int(p_rows[0])] != 1).all() and (new_cnt[int(p_rows[0]):] == 1).all()
    sc = 1.0 if olay == "seg" else 1.0 / 63.25
    g = J(c["g"]) if olay == "seg" else tuple(J(v) for v in _to_blocks(c, c["g"]))
    f_m = lambda h, x, sh: ETP.edge_tensor_product_lastlayer(KEY, h, J(c["wl"]), x, sh, J(c["snd"]), c["segs"], J(c["uidx"]),
                                                             olay=olay, scale=sc)
    f_p = lambda h, x, sh: ETP.edge_tensor_product_lastlayer(KEY, h, J(c["wl"]), x, sh, J(c["snd"]), c["segs"], uidx2,
                                                             olay=olay, scale=sc, p_rows=p_rows)
    o_m, vjp_m = jax.vjp(jax.jit(f_m), J(c["h"]), J(c["x"]), J(c["sh"]))
    o_p, vjp_p = jax.vjp(jax.jit(f_p), J(c["h"])[old_of_new], J(c["x"]), J(c["sh"]))
    om = o_m if isinstance(o_m, tuple) else (o_m,)
    op = o_p if isinstance(o_p, tuple) else (o_p,)
    assert max(rel(a, b) for a, b in zip(op, om)) < tol
    d_m, d_p = vjp_m(g), vjp_p(g)
    assert rel(d_p[0], np.asarray(d_m[0])[np.asarray(old_of_new)]) < tol
    assert rel(d_p[1], d_m[1]) < tol and rel(d_p[2], d_m[2]) < tol
    assert all(np.isfinite(np.asarray(v)).all() for v in d_p)
