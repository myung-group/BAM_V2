"""Tests of the custom edge tensor-product kernels (race_v2.kernels.edge_tp, BAM_EDGE_TP=csr).  GPU (sm_90) + nvcc needed
(the kernel library is built on first use, see race_v2/kernels/edge_tp/build.py); skipped otherwise.

  * csr vs cue uniform_1d in float64 (<= 1e-12 relative) and float32 (as accurate as cue f32 against the f64 reference
    on the f32-rounded inputs), each for forward, backward with dx and backward without dx, with and without
    weight_index (HALF_EDGE rows shared by edge pairs), both layer kinds, on graphs with rows of 513 / 600 / 2000 edges
    (the non-staged path, > 512), isolated real atoms (rows without edges between others), e_real == E, e_real == 0,
    padding edges with NaN inputs (exactly zero outputs / cotangents): 24 cases in f64, 24 in f32
  * determinism of the float32 kernels (out, dw, dsh bitwise; dx up to the atomic order)
  * real edges with a receiver outside [0, n_out) (left out of the segments): excluded from out, dw / dsh rows exactly
    0 (no uninitialized output, buffers poisoned with NaN first), the rest equal to cue over the in-range edges
  * host-side FFI validation of the fwd, bwd and bwd-no-dx handlers (wrong lengths -> an error, no out-of-range reads)
  * device guard: every trap condition of the kernels (segment range, contiguity, perm entry outside [0, e_real),
    receivers[perm[i]] != row, sender / weight_index out of range, perm after the segments in the backward's zeroing
    kernel, swapped segment arrays) x fwd / bwd / bwd-no-dx x segments of <= 512 (smem-staged) and > 512 edges, plus the
    f64 / layer-0 / plain instances: one subprocess per case (a trap leaves the CUDA context unusable); each must stop
    with the expected 'racev2 edge_tp guard: ...' message (recorded; env EDGE_TP_GUARD_JSON = output json)
  * first derivatives only: second derivatives raise; training (compute_loss) refuses BAM_EDGE_TP=csr
  * csr with BAM_EDGE_CHUNKS > 1 or without a cue layer: the export refuses with that reason, a model call warns once
Run:  pytest -q tests/test_edge_tp.py"""
import os

import numpy as np
import pytest

import jax
import jax.numpy as jnp
import e3nn_jax as e3nn

HAS_GPU = any(d.platform == "gpu" for d in jax.devices())
pytestmark = pytest.mark.skipif(not HAS_GPU, reason="edge_tp kernels need a CUDA GPU")

SH = "1x0e+1x1o+1x2e+1x3o"
BIG = ("64x0e+64x1o+64x2e+64x3o", SH, "64x0e+64x1o+64x2e+64x3o")     # nx1r layers 1..4
L0 = ("64x0e", SH, "64x0e+64x1o+64x2e+64x3o")                         # nx1r layer 0


@pytest.fixture(autouse=True, scope="module")
def x64():
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", old)


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    m = np.abs(b).max() if b.size else 0.0
    d = np.abs(a - b).max() if b.size else 0.0
    return float(d / m) if m > 0 else float(d)


def make_graph(seed, n_real=260, n_pad=280, special=((5, 513), (17, 600), (42, 2000)), isolated=range(60, 70),
               max_cnt=40, n_pad_edges=300, e_real_mode="pad", widx=False):
    """Random graph (numpy): rows with given edge counts, isolated real rows, shuffled (not grouped) edge list, padding
    edges e >= e_real spread over the padding rows.  e_real_mode: 'pad' (padding present), 'all' (e_real == E),
    'zero' (e_real == 0: every edge is padding).  widx: pairs of real edges share a weight row (as HALF_EDGE); the
    padding edges point INTO real rows (as dsMD when u_pad == u)."""
    rng = np.random.default_rng(seed)
    cnt = rng.integers(0, max_cnt, n_real)
    for r, c in special:
        cnt[r] = c
    cnt[list(isolated)] = 0
    rcv = np.repeat(np.arange(n_real), cnt)
    snd = rng.integers(0, n_real, len(rcv))
    p = rng.permutation(len(rcv))
    rcv, snd = rcv[p], snd[p]
    e = len(rcv)
    if e_real_mode == "all":
        npe = 0
    else:
        npe = n_pad_edges
    pr = n_real + np.arange(npe) % (n_pad - n_real)
    rc = np.concatenate([rcv, pr]).astype(np.int32)
    sd = np.concatenate([snd, pr]).astype(np.int32)
    e_real = 0 if e_real_mode == "zero" else e
    uidx = None
    if widx:
        perm = rng.permutation(e)
        npair = int(0.35 * e)
        partner = -np.ones(e, np.int64)
        a, b = perm[:npair], perm[npair:2 * npair]
        partner[a], partner[b] = b, a
        k = np.arange(e)
        rep = (partner < 0) | (k < partner)
        row = np.cumsum(rep) - 1
        u_real = np.where(rep, row, row[np.maximum(partner, 0)])
        U = int(rep.sum())
        uidx = np.concatenate([u_real, np.arange(npe) % max(U, 1)]).astype(np.int32)
    return dict(rc=rc, sd=sd, e=e, E=len(rc), e_real=e_real, n_real=n_real, n_pad=n_pad, uidx=uidx,
                U=(int(uidx[:e].max()) + 1 if (widx and e) else 0))


def operands(key, g, dt, seed=1, nan_pad=True):
    from race_v2.kernels.edge_tp import gen
    dims, _, _ = gen.descriptor(*key)
    k = jax.random.split(jax.random.PRNGKey(seed), 4)
    rows = g["U"] if g["uidx"] is not None else g["E"]
    w = jax.random.normal(k[0], (rows, dims["NW"]), jnp.float64)
    sh = jax.random.normal(k[1], (g["E"], 16), jnp.float64)
    x = jax.random.normal(k[2], (g["n_pad"], dims["XD"]), jnp.float64)
    ct = jax.random.normal(k[3], (g["n_pad"], dims["OD"]), jnp.float64)
    if nan_pad:
        er = g["e_real"]
        sh = sh.at[er:].set(jnp.nan)
        if g["uidx"] is None:
            w = w.at[er:].set(jnp.nan)
        x = x.at[g["n_real"]:].set(jnp.nan)
        ct = ct.at[g["n_real"]:].set(jnp.nan)
    return tuple(a.astype(dt) for a in (w, x, sh, ct))


def cue_ref(key, w, x, sh, ct, g, nodx=False):
    """cue uniform_1d over the real edges only: (out, dw, dx, dsh) (dx None when nodx); dw / dsh padded with zeros."""
    import cuequivariance_jax as cuex
    from race_v2.models.race import _cue_descriptor
    poly = _cue_descriptor(*(e3nn.Irreps(k_) for k_ in key)).polynomial
    er, n_out = g["e_real"], g["n_pad"]
    rc, sd = jnp.asarray(g["rc"][:er]), jnp.asarray(g["sd"][:er])
    ui = None if g["uidx"] is None else jnp.asarray(g["uidx"][:er])
    widx = ui is not None
    if er == 0:
        z = jnp.zeros((n_out, poly.outputs[0].size), w.dtype)
        return z, jnp.zeros_like(w), (None if nodx else jnp.zeros_like(x)), jnp.zeros_like(sh)
    shr = sh[:er]
    wr = w if widx else w[:er]

    def f(wa, xa, sa):
        [o] = cuex.segmented_polynomial(poly, [wa, xa, sa], [jax.ShapeDtypeStruct((n_out, poly.outputs[0].size), w.dtype)],
                                        [ui, sd, None, rc], method="uniform_1d")
        return o
    o, vjp = jax.vjp(f, wr, x, shr)
    dw, dx, dsh = vjp(ct)
    E = sh.shape[0]
    if not widx:
        dw = jnp.zeros_like(w).at[:er].set(dw)
    dsh = jnp.zeros((E, 16), w.dtype).at[:er].set(dsh)
    return o, dw, (None if nodx else dx), dsh


def ours_fn(key, g, nodx=False):
    """jitted (w, x, sh, ct) -> (out, dw, dx | None, dsh) of the csr op on graph g (segments built in the graph)"""
    from race_v2.kernels import edge_tp as ETP
    rc, sd = jnp.asarray(g["rc"]), jnp.asarray(g["sd"])
    ui = None if g["uidx"] is None else jnp.asarray(g["uidx"])

    @jax.jit
    def run(w, x, sh, ct):
        segs = ETP.build_segments(rc, g["e_real"], g["n_pad"])
        if nodx:
            o, vjp = jax.vjp(lambda a, c: ETP.edge_tensor_product(key, a, x, c, sd, segs, weight_index=ui), w, sh)
            dw, dsh = vjp(ct)
            return o, dw, None, dsh
        o, vjp = jax.vjp(lambda a, b, c: ETP.edge_tensor_product(key, a, b, c, sd, segs, weight_index=ui), w, x, sh)
        dw, dx, dsh = vjp(ct)
        return o, dw, dx, dsh
    return run


def ours(key, w, x, sh, ct, g, nodx=False):
    return ours_fn(key, g, nodx)(w, x, sh, ct)


CASES = [("pad", False), ("pad", True), ("all", False), ("all", True), ("zero", False), ("zero", True)]


@pytest.mark.parametrize("layer", ["big", "l0"])
@pytest.mark.parametrize("mode,widx", CASES)
@pytest.mark.parametrize("nodx", [False, True])
def test_f64_vs_cue(layer, mode, widx, nodx):
    key = BIG if layer == "big" else L0
    g = make_graph(3, e_real_mode=mode, widx=widx)
    w, x, sh, ct = operands(key, g, jnp.float64)
    ref = cue_ref(key, w, x, sh, ct, g, nodx)
    got = ours(key, w, x, sh, ct, g, nodx)
    for name, a, b in zip(("out", "dw", "dx", "dsh"), got, ref):
        if b is None:
            continue
        assert bool(jnp.all(jnp.isfinite(a))), f"{name}: non-finite values (NaN padding leaked)"
        assert rel(a, b) <= 1e-12, (name, rel(a, b))
    er = g["e_real"]
    assert bool(jnp.all(got[3][er:] == 0)), "dsh of padding edges must be exactly 0"
    if not widx:
        assert bool(jnp.all(got[1][er:] == 0)), "dw of padding edges must be exactly 0"


@pytest.mark.parametrize("layer", ["big", "l0"])
@pytest.mark.parametrize("mode,widx", CASES)
@pytest.mark.parametrize("nodx", [False, True])
def test_f32_accuracy_and_determinism(layer, mode, widx, nodx):
    """The float32 kernels that run in production (fwd B / bwd B2 / bwd-no-dx B2, L0), every case of test_f64_vs_cue:
    error against the f64 reference on the f32-rounded inputs <= max(2 x the error of cue f32, 1e-6); e_real == 0 ->
    exactly zero; NaN padding does not leak; padding cotangents exactly 0; out / dw / dsh bitwise deterministic."""
    key = BIG if layer == "big" else L0
    g = make_graph(5, e_real_mode=mode, widx=widx)
    w, x, sh, ct = operands(key, g, jnp.float64)
    w32, x32, sh32, ct32 = (a.astype(jnp.float32) for a in (w, x, sh, ct))
    ref = cue_ref(key, *(a.astype(jnp.float64) for a in (w32, x32, sh32, ct32)), g, nodx)   # f64 on the f32-rounded inputs
    cue32 = cue_ref(key, w32, x32, sh32, ct32, g, nodx)
    got = ours(key, w32, x32, sh32, ct32, g, nodx)
    got2 = ours(key, w32, x32, sh32, ct32, g, nodx)
    for i, name in enumerate(("out", "dw", "dx", "dsh")):
        if ref[i] is None:
            assert got[i] is None
            continue
        assert got[i].dtype == jnp.float32, (name, got[i].dtype)
        assert bool(jnp.all(jnp.isfinite(got[i]))), f"{name}: non-finite values (NaN padding leaked)"
        e_o, e_c = rel(got[i], ref[i]), rel(cue32[i], ref[i])
        assert e_o <= max(2.0 * e_c, 1e-6), (name, e_o, e_c)
        if mode == "zero":
            assert bool(jnp.all(got[i] == 0)), f"{name} must be exactly 0 with e_real == 0"
        if name == "dx":
            assert rel(got2[i], got[i]) <= 1e-6
        else:
            assert bool(jnp.array_equal(got[i], got2[i])), f"{name} not bitwise deterministic"
    er = g["e_real"]
    assert bool(jnp.all(got[3][er:] == 0)), "dsh of padding edges must be exactly 0"
    if not widx:
        assert bool(jnp.all(got[1][er:] == 0)), "dw of padding edges must be exactly 0"


def test_ffi_validation():
    """The handlers check lengths on the host: wrong arrays give an error instead of out-of-range reads.
    Operands: w, x, sh, senders, receivers, perm, seg_start, seg_cnt, e_real[, weight_index]."""
    from race_v2.kernels import edge_tp as ETP
    _, spec, _ = ETP.library(BIG)
    g = make_graph(7, special=(), isolated=(), n_real=40, n_pad=45, max_cnt=10, n_pad_edges=20)
    w, x, sh, ct = operands(BIG, g, jnp.float32, nan_pad=False)
    segs = ETP.build_segments(jnp.asarray(g["rc"]), g["e_real"], g["n_pad"])
    from race_v2.kernels.edge_tp import jax_op as _J
    pt = _J._ptab(spec, segs)         # BAM_EDGE_TP_PTAB libraries: index arrays in segment-position order
    sd, rc = pt(jnp.asarray(g["sd"])), pt(jnp.asarray(g["rc"]))
    OD = spec["dims"]["OD"]
    t = spec["targets"]["f32"]["plain"]["fwd"]
    one = np.float32(1.0)
    base = (w, x, sh, sd, rc, segs.perm, segs.start, segs.cnt, segs.e_real)

    def mod(i, v):
        b_ = list(base)
        b_[i] = v
        return tuple(b_)

    def call(*a, target=t, n_out=g["n_pad"]):
        return jax.block_until_ready(jax.ffi.ffi_call(target, jax.ShapeDtypeStruct((n_out, OD), jnp.float32))(*a, scale=one))
    call(*base)                                                                             # valid
    bad = [(mod(5, segs.perm[:-1]), {}, "perm must"), (mod(3, sd[:-1]), {}, "senders must"),
           (mod(4, rc[:-1]), {}, "receivers must"), (mod(7, segs.cnt[:-1]), {}, "seg_start / seg_cnt"),
           (base, {"n_out": g["n_pad"] + 1}, "out must be"), (mod(0, w[:-1]), {}, "one row per edge"),
           (mod(1, x[:, :-4]), {}, "x must be"), (mod(8, jnp.zeros((2,), jnp.int32)), {}, "e_real must")]
    for args, kw, msg in bad:
        with pytest.raises(Exception, match=msg):
            call(*args, **kw)
    tu = spec["targets"]["f32"]["widx"]["fwd"]
    ui = jnp.zeros((g["E"] - 1,), jnp.int32)
    with pytest.raises(Exception, match="weight_index"):
        call(*base, ui, target=tu)


@pytest.mark.parametrize("nodx", [False, True])
def test_ffi_validation_bwd(nodx):
    """The backward handlers (with / without dx) check g, e_real, dw, dx, dsh and weight_index on the host as well.
    Operands: w, x, sh, senders, receivers, perm, seg_start, seg_cnt, e_real[, weight_index], g."""
    from race_v2.kernels import edge_tp as ETP
    _, spec, _ = ETP.library(BIG)
    g = make_graph(7, special=(), isolated=(), n_real=40, n_pad=45, max_cnt=10, n_pad_edges=20)
    w, x, sh, ct = operands(BIG, g, jnp.float32, nan_pad=False)
    segs = ETP.build_segments(jnp.asarray(g["rc"]), g["e_real"], g["n_pad"])
    from race_v2.kernels.edge_tp import jax_op as _J
    pt = _J._ptab(spec, segs)
    sd, rc = pt(jnp.asarray(g["sd"])), pt(jnp.asarray(g["rc"]))
    E = g["E"]
    ng = spec["ng_part"]["f32"]
    kk = "bwdn" if nodx else "bwd"
    one = np.float32(1.0)
    sds = lambda *s_: jax.ShapeDtypeStruct(s_, jnp.float32)

    def call(gg=ct, er=segs.e_real, dw_s=w.shape, dx_s=x.shape, dsh_s=(ng, E, 16), w_=w, ui=None):
        outs = (sds(*dw_s),) + (() if nodx else (sds(*dx_s),)) + (sds(*dsh_s),)
        t = spec["targets"]["f32"]["plain" if ui is None else "widx"][kk]
        u = () if ui is None else (ui,)
        return jax.block_until_ready(jax.ffi.ffi_call(t, outs)(w_, x, sh, sd, rc, segs.perm, segs.start, segs.cnt, er,
                                                              *u, gg, scale=one))
    call()                                                                                  # valid
    call(ui=jnp.zeros((E,), jnp.int32))                                                     # valid (weight_index)
    bad = [({"gg": ct[:-1]}, "g must be"), ({"er": jnp.zeros((2,), jnp.int32)}, "e_real must"),
           ({"dw_s": (w.shape[0] - 1, w.shape[1])}, "dw must"), ({"dsh_s": (ng + 1, E, 16)}, "dsh must"),
           ({"w_": w[:-1], "dw_s": (w.shape[0] - 1, w.shape[1])}, "one row per edge"),
           ({"ui": jnp.zeros((E - 1,), jnp.int32)}, "weight_index")]
    if not nodx:
        bad.append(({"dx_s": (x.shape[0] + 1, x.shape[1])}, "dx must"))
    for kw, msg in bad:
        with pytest.raises(Exception, match=msg):
            call(**kw)


_GUARD_SCRIPT = r"""
import json
import os
import sys
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from race_v2.kernels import edge_tp as ETP
c = json.loads(sys.argv[1])
SH = "1x0e+1x1o+1x2e+1x3o"
KEYS = {"big": ("64x0e+64x1o+64x2e+64x3o", SH, "64x0e+64x1o+64x2e+64x3o"), "l0": ("64x0e", SH, "64x0e+64x1o+64x2e+64x3o")}
_, spec, _ = ETP.library(KEYS[c["layer"]])
dims, dt, widx, kern = spec["dims"], c["dt"], c["widx"], c["kernel"]
jdt = jnp.float32 if dt == "f32" else jnp.float64
rng = np.random.default_rng(0)
n, MID = 48, 5
LAST = n - 1
cnt = rng.integers(5, 20, n)
cnt[10] = 0                                        # an isolated row
cnt[MID] = 600 if c["path"] == "large" else 12     # > 512: the non-staged path
cnt[LAST] = 700 if c["path"] == "large" else 9
rcv_real = np.repeat(np.arange(n), cnt)[rng.permutation(int(cnt.sum()))]
e_real = len(rcv_real)
rcv = np.concatenate([rcv_real, rng.integers(0, n, 40)]).astype(np.int32)     # 40 padding edges (e >= e_real)
E = len(rcv)
snd = rng.integers(0, n, E).astype(np.int32)
U = E // 2 + 1
uidx = rng.integers(0, U, E).astype(np.int32)
rr = np.where(np.arange(E) < e_real, rcv, n)                                    # valid segments, as build_segments
perm = np.argsort(rr, kind="stable").astype(np.int32)
seg_cnt = np.bincount(rr, minlength=n + 1)[:n].astype(np.int32)
seg_start = (np.cumsum(seg_cnt) - seg_cnt).astype(np.int32)
er = np.array([e_real], np.int32)
rows_w = U if widx else E
w = jnp.asarray(rng.standard_normal((rows_w, dims["NW"])), jdt)
x = jnp.asarray(rng.standard_normal((n, dims["XD"])), jdt)
sh = jnp.asarray(rng.standard_normal((E, 16)), jdt)
g = jnp.asarray(rng.standard_normal((n, dims["OD"])), jdt)
tg = spec["targets"][dt]["widx" if widx else "plain"][kern]
ng = spec["ng_part"][dt]
one = (np.float32 if dt == "f32" else np.float64)(1.0)
sds = lambda *s_: jax.ShapeDtypeStruct(s_, jdt)


def call(snd, rcv, perm, seg_start, seg_cnt, uidx):
    if spec.get("ptab"):       # BAM_EDGE_TP_PTAB library: the kernels read snd / rcv / uidx at the segment position, as the
        pc = np.clip(perm, 0, E - 1)       # graph passes them (a[perm]); a bad perm entry is trapped before they are used
        snd, rcv, uidx = snd[pc], rcv[pc], uidx[pc]
    idx = [snd, rcv, perm, seg_start, seg_cnt, er] + ([uidx] if widx else [])
    args = [w, x, sh] + [jnp.asarray(a) for a in idx]
    if kern == "fwd":
        outs = sds(n, dims["OD"])
    else:
        args.append(g)
        outs = (sds(rows_w, dims["NW"]),) + ((sds(n, dims["XD"]),) if kern == "bwd" else ()) + (sds(ng, E, 16),)
    return jax.block_until_ready(jax.ffi.ffi_call(tg, outs)(*args, scale=one))


call(snd, rcv, perm, seg_start, seg_cnt, uidx)
print("valid ok", flush=True)
snd, rcv, perm, seg_start, seg_cnt, uidx = (a.copy() for a in (snd, rcv, perm, seg_start, seg_cnt, uidx))
cond = c["cond"]
row = LAST if cond in ("cnt_neg", "end_over") else MID
pos = int(seg_start[row]) + 3                      # an edge position inside the segment of row
if cond == "start_neg":                            # range check only (the next segment stays contiguous)
    end = int(seg_start[row] + seg_cnt[row]); seg_start[row] = -1; seg_cnt[row] = end + 1
elif cond == "cnt_neg":                            # last segment: no next segment to break
    seg_cnt[row] = -1
elif cond == "end_over":
    seg_cnt[row] = E - seg_start[row] + 1
elif cond == "noncontig":                          # same end, start one later: the edge at seg_start[row] is in no segment
    seg_start[row] += 1; seg_cnt[row] -= 1
elif cond == "perm_big":
    perm[pos] = E + 5
elif cond == "perm_neg":
    perm[pos] = -2
elif cond == "perm_pad":                           # a padding edge inside a segment
    perm[pos] = e_real
elif cond == "rcv":                                # receivers changed after the segments were built (stale segments)
    rcv[perm[pos]] = (row + 1) % n
elif cond == "snd":
    snd[perm[pos]] = n + 3
elif cond == "uidx":
    uidx[perm[pos]] = rows_w
elif cond == "tail":                               # a position after the segments: the backward's zeroing kernel
    perm[E - 1] = E + 7
elif cond == "swap":                               # seg_start / seg_cnt passed in the wrong order
    seg_start, seg_cnt = seg_cnt, seg_start
try:
    call(snd, rcv, perm, seg_start, seg_cnt, uidx)
    print("RESULT ok-no-error", flush=True)
except Exception as ex:   # noqa: BLE001
    print("RESULT raised", type(ex).__name__, str(ex)[:400].replace(chr(10), " "), flush=True)
os._exit(0)                                        # no teardown on a broken CUDA context
"""

GUARD_EXPECT = {"start_neg": "segment range", "cnt_neg": "segment range", "end_over": "segment range",
                "noncontig": "segments not contiguous", "perm_big": "outside [0, e_real)", "perm_neg": "outside [0, e_real)",
                "perm_pad": "outside [0, e_real)", "rcv": "!= the row of its segment", "snd": "senders[e] outside",
                "uidx": "weight_index[e] outside", "tail": "after the segments", "swap": "racev2 edge_tp guard: "}
GUARD_MAIN = ["start_neg", "cnt_neg", "end_over", "noncontig", "perm_big", "perm_neg", "perm_pad", "rcv", "snd", "uidx"]


def guard_cases():
    """every condition x fwd / bwd / bwdn x segments of <= 512 ('small', smem-staged) and > 512 ('large') edges on the
    production f32 big-layer weight_index kernels; the zeroing kernel (bwd / bwdn, also plain: dw zeroing); swapped
    arrays; a sample of the f64 / plain / layer-0 instances (same prologue code)"""
    cs = [dict(layer="big", dt="f32", widx=True, kernel=k, path=p, cond=c) for k in ("fwd", "bwd", "bwdn")
          for p in ("small", "large") for c in GUARD_MAIN]
    cs += [dict(layer="big", dt="f32", widx=u, kernel=k, path="small", cond="tail") for k in ("bwd", "bwdn")
           for u in (True, False)]
    cs.append(dict(layer="big", dt="f32", widx=True, kernel="fwd", path="small", cond="swap"))
    for k in ("fwd", "bwd"):
        cs += [dict(layer="big", dt="f64", widx=True, kernel=k, path="large", cond="rcv"),
               dict(layer="big", dt="f64", widx=False, kernel=k, path="large", cond="noncontig"),
               dict(layer="big", dt="f32", widx=False, kernel=k, path="large", cond="perm_pad")]
    for k in ("fwd", "bwdn"):
        cs += [dict(layer="l0", dt="f32", widx=True, kernel=k, path="large", cond="rcv"),
               dict(layer="l0", dt="f64", widx=False, kernel=k, path="large", cond="perm_big")]
    return cs


def _guard_run(c):
    import json
    import re
    import subprocess
    import sys
    import time
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false")
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, "-c", _GUARD_SCRIPT, json.dumps(c)], capture_output=True, text=True,
                           timeout=900, env=env)
        out, rc_ = r.stdout + "\n" + r.stderr, r.returncode
        stdout = r.stdout
    except subprocess.TimeoutExpired as ex:
        out, rc_, stdout = f"TIMEOUT {ex}", None, ""
    lines = [l.strip() for l in out.splitlines() if "Assertion `racev2 edge_tp guard" in l]
    msgs = sorted(set(re.findall(r"Assertion `(racev2 edge_tp guard: [^`]*)` failed", out)))
    res = [l for l in stdout.splitlines() if l.startswith("RESULT")]
    ok = ("valid ok" in stdout and "RESULT ok-no-error" not in stdout
          and any(GUARD_EXPECT[c["cond"]] in m for m in msgs))
    return {"case": c, "ok": bool(ok), "returncode": rc_, "guard_messages": msgs, "n_guard_lines": len(lines),
            "first_guard_line": lines[0][:400] if lines else None, "result": res[-1][:400] if res else None,
            "tail": "" if ok else out[-2500:], "s": round(time.time() - t0, 1)}


def test_device_guards():
    """Every device-guard condition stops the kernel with its message (racev2 edge_tp guard: ..., cudaErrorAssert) after
    a valid call of the same program succeeded -- never a silent result or an out-of-range access.  One subprocess per
    case (a trap leaves the CUDA context unusable), EDGE_TP_GUARD_WORKERS (default 8) at a time; the record (messages,
    return codes, the Python-side error) goes to EDGE_TP_GUARD_JSON when set."""
    import json
    from concurrent.futures import ThreadPoolExecutor
    from race_v2.kernels import edge_tp as ETP
    ETP.library(BIG)
    ETP.library(L0)                                   # built (cached) before the subprocesses start
    cases = guard_cases()
    with ThreadPoolExecutor(max_workers=int(os.environ.get("EDGE_TP_GUARD_WORKERS", "8"))) as ex:
        res = list(ex.map(_guard_run, cases))
    if os.environ.get("EDGE_TP_GUARD_JSON"):
        json.dump({"n": len(res), "n_ok": sum(r["ok"] for r in res), "results": res},
                  open(os.environ["EDGE_TP_GUARD_JSON"], "w"), indent=1)
    bad = [r for r in res if not r["ok"]]
    assert not bad, f"{len(bad)} of {len(res)} guard cases failed: " + "; ".join(
        f"{r['case']}: rc {r['returncode']} msgs {r['guard_messages']} result {r['result']} tail {r['tail'][-600:]!r}"
        for r in bad[:4])


def cue_ref_sel(key, w, x, sh, ct, rc, sd, ui, sel, n_out, nodx=False):
    """cue uniform_1d over the edges sel only: (out, dw, dx, dsh) with dw (plain) / dsh scattered back to all E rows
    (zeros elsewhere)."""
    import cuequivariance_jax as cuex
    from race_v2.models.race import _cue_descriptor
    poly = _cue_descriptor(*(e3nn.Irreps(k_) for k_ in key)).polynomial
    sel = jnp.asarray(sel)
    widx = ui is not None
    rcs, sds_, shs = jnp.asarray(rc)[sel], jnp.asarray(sd)[sel], sh[sel]
    uis = jnp.asarray(ui)[sel] if widx else None
    ws = w if widx else w[sel]

    def f(wa, xa, sa):
        [o] = cuex.segmented_polynomial(poly, [wa, xa, sa], [jax.ShapeDtypeStruct((n_out, poly.outputs[0].size), w.dtype)],
                                        [uis, sds_, None, rcs], method="uniform_1d")
        return o
    o, vjp = jax.vjp(f, ws, x, shs)
    dw, dx, dsh = vjp(ct)
    if not widx:
        dw = jnp.zeros_like(w).at[sel].set(dw)
    dsh = jnp.zeros_like(sh).at[sel].set(dsh)
    return o, dw, (None if nodx else dx), dsh


@pytest.mark.parametrize("dt", ["f64", "f32"])
@pytest.mark.parametrize("widx", [False, True])
@pytest.mark.parametrize("nodx", [False, True])
def test_unsegmented_real_edges_zero(dt, widx, nodx):
    """Rec 2: real edges whose receiver is outside [0, n_out) (keyed past every row by build_segments, in no segment) are
    left out of out, and their dw / dsh rows are exactly 0 -- the backward's unsegmented-row kernel zeroes perm[sum(cnt):]
    with the padding edges (before stage 1b they stayed uninitialized).  The output buffers are poisoned with NaN before
    the checked call.  Everything else equals cue over the in-range real edges (f64 <= 1e-12, f32 <= 1e-5 relative)."""
    key = BIG
    g = make_graph(11, special=((5, 600), (17, 40)), widx=widx)
    rc = g["rc"].copy()
    rng = np.random.default_rng(3)
    bad = rng.choice(g["e"], 25, replace=False)
    rc[bad[:12]] = -1 - rng.integers(0, 5, 12)                  # negative receivers
    rc[bad[12:]] = g["n_pad"] + rng.integers(0, 5, 13)          # receivers >= n_out
    g = dict(g, rc=rc)
    jdt = jnp.float64 if dt == "f64" else jnp.float32
    w, x, sh, ct = (a.astype(jdt) for a in operands(key, g, jnp.float64, nan_pad=False))
    good = np.setdiff1d(np.arange(g["e"]), bad)
    ref = cue_ref_sel(key, *(a.astype(jnp.float64) for a in (w, x, sh, ct)), np.clip(rc, 0, g["n_pad"] - 1), g["sd"],
                      g["uidx"], good, g["n_pad"], nodx)
    run = ours_fn(key, g, nodx)
    first = jax.block_until_ready(run(w, x, sh, ct))           # compile + run
    shapes = [a.shape for a in first if a is not None]
    poison = [jnp.full(s_, jnp.nan, jdt) for s_ in shapes for _ in range(2)]
    jax.block_until_ready(poison)
    del poison                                                   # freed blocks full of NaN: reused by the next call
    got = jax.block_until_ready(run(w, x, sh, ct))
    tol = 1e-12 if dt == "f64" else 1e-5
    for res_ in (first, got):
        for name, a, b in zip(("out", "dw", "dx", "dsh"), res_, ref):
            if b is None:
                continue
            assert bool(jnp.all(jnp.isfinite(a))), f"{name}: non-finite values (uninitialized rows?)"
            assert rel(a, b) <= tol, (name, rel(a, b))
        assert bool(jnp.all(res_[3][bad] == 0)), "dsh of real edges with an out-of-range receiver must be exactly 0"
        assert bool(jnp.all(res_[3][g["e_real"]:] == 0)), "dsh of padding edges must be exactly 0"
        if not widx:
            assert bool(jnp.all(res_[1][bad] == 0)), "dw of real edges with an out-of-range receiver must be exactly 0"
            assert bool(jnp.all(res_[1][g["e_real"]:] == 0)), "dw of padding edges must be exactly 0"


def test_second_derivatives_raise():
    from race_v2.kernels import edge_tp as ETP
    g = make_graph(9, special=(), isolated=(), n_real=30, n_pad=33, max_cnt=8, n_pad_edges=10)
    w, x, sh, ct = operands(BIG, g, jnp.float64, nan_pad=False)
    segs = ETP.build_segments(jnp.asarray(g["rc"]), g["e_real"], g["n_pad"])
    sd = jnp.asarray(g["sd"])

    def energy(w, x, sh):
        return jnp.sum(jnp.sin(ETP.edge_tensor_product(BIG, w, x, sh, sd, segs)))
    gx = jax.jit(jax.grad(energy, argnums=2))(w, x, sh)                  # first derivative: fine
    assert bool(jnp.all(jnp.isfinite(gx)))
    with pytest.raises(NotImplementedError, match="first derivatives only"):
        jax.grad(lambda w_: jnp.sum(jax.grad(energy, argnums=2)(w_, x, sh) ** 2))(w)       # force-loss style
    with pytest.raises(NotImplementedError, match="first derivatives only"):
        jax.jacrev(jax.grad(energy, argnums=2), argnums=2)(w, x, sh)      # reverse-over-reverse Hessian
    with pytest.raises(Exception):
        jax.hessian(lambda s_: energy(w, x, s_))(sh)                       # forward-over-reverse: refused too
    with pytest.raises(Exception):
        jax.jvp(lambda s_: energy(w, x, s_), (sh,), (sh,))                 # forward mode: custom_vjp refuses


def test_training_refuses_csr(monkeypatch):
    from race_v2.training.utils import compute_loss
    monkeypatch.setenv("BAM_EDGE_TP", "csr")
    with pytest.raises(RuntimeError, match="first-derivative only"):
        compute_loss(None, None, None, 1.0, 1.0, 1.0, 0.01)
    monkeypatch.setenv("BAM_EDGE_TP", "bogus")
    from race_v2.kernels.edge_tp import method
    with pytest.raises(ValueError):
        method()
    monkeypatch.delenv("BAM_EDGE_TP")
    assert method() == "cue"


def test_csr_unsupported_refused(monkeypatch):
    """Rec 4: csr with BAM_EDGE_CHUNKS > 1 or without a cue layer -- the LAMMPS export (export / make_stage_fns) refuses
    with that reason before tracing (stage 1: a misleading 'segments of the prelude do not reach every layer'); a model
    call warns once (RuntimeWarning) and runs without the kernel."""
    import warnings
    from types import SimpleNamespace as NS
    from race_v2.export import lammps as Lx
    from race_v2.models import race as R
    m_e3nn, m_cue = NS(layers=[NS(tp_backend="e3nn")] * 2), NS(layers=[NS(tp_backend="cue")] * 2)
    monkeypatch.setenv("BAM_EDGE_TP", "csr")
    monkeypatch.setenv("BAM_EDGE_CHUNKS", "0")
    with pytest.raises(RuntimeError, match="cannot be exported for this model: tp_backend e3nn"):
        Lx._require_csr_exportable(m_e3nn)
    with pytest.raises(RuntimeError, match="tp_backend e3nn"):
        Lx.make_stage_fns(m_e3nn, 5.0, 4, 8)
    Lx._require_csr_exportable(m_cue)                              # supported: no error
    monkeypatch.setenv("BAM_EDGE_CHUNKS", "2")
    with pytest.raises(RuntimeError, match="BAM_EDGE_CHUNKS=2 > 1"):
        Lx._require_csr_exportable(m_cue)
    with pytest.raises(RuntimeError, match="BAM_EDGE_CHUNKS=2 > 1"):
        Lx.make_stage_fns(m_cue, 5.0, 4, 8)
    R._WARNED.discard("csr_fallback")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        assert R.RACE._edge_segments(m_cue, None) is None          # model call: no segments, the kernel is not used
    assert any(issubclass(r_.category, RuntimeWarning) and "BAM_EDGE_CHUNKS=2" in str(r_.message) for r_ in rec), \
        [str(r_.message) for r_ in rec]
    monkeypatch.setenv("BAM_EDGE_TP", "cue")
    Lx._require_csr_exportable(m_e3nn)                             # cue: nothing to refuse
