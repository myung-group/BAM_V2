"""Kernel generator: cue channelwise edge tensor-product descriptor -> straight-line CUDA receiver-run (CSR) kernels, their
C ABI launchers (rv2c_*) and XLA FFI handlers, one translation unit edge_tp_<hash>.cu per descriptor (moved from the
67_edgetp prototype, src_r1b/gen.py; only the adopted variants are kept).  The API of the generated library (entry points,
argument lists, layouts, segment contract, guards, how a non-JAX binding calls it) is summarised in
docs/dsmd_speedup.md.

Operation (cue ir_mul layout, no conversions): w [rows, NW] (path segment p = C channels), x [N, XD] (l1 segment
(2 l1 + 1, C)), sh [E, 16], out [n_seg, OD] (path output segment (2 l3 + 1, C)):

    out[r] = scale * sum_{real e: rcv[e] = r} TP(w[wrow(e)], x[snd[e]], sh[e]),   wrow(e) = e, or uidx[e] (weight_index)

Segments (built in the graph, jax_op.build_segments): segment s = output row s (s = blockIdx.x; every row 0..n_seg-1 is
exactly one segment, rows without edges have cnt 0 -> zeros) covers the positions seg_start[s] .. seg_start[s] +
seg_cnt[s] - 1 of the edge permutation perm; the segments tile perm[0, total) in row order (seg_start = exclusive cumsum
of seg_cnt); they hold the real edges with a receiver in [0, n_seg); the padding edges (e >= e_real) and real edges with
a receiver outside [0, n_seg) are in no segment (perm[total, E)).
Device guard (every kernel, prologue, before any data access; common.cuh RV2_FAIL = __assert_fail + __trap): the block
of segment s checks seg_start[s] >= 0, seg_cnt[s] >= 0, seg_start[s] + seg_cnt[s] <= E and seg_start[s] ==
seg_start[s-1] + seg_cnt[s-1] (seg_start[0] == 0); every edge e = perm[i] of the segment is checked for 0 <= e < e_real,
receivers[e] == s (catches segments of another / an older edge list), senders[e] in [0, rows of x), weight_index[e] in
[0, rows of w).  The backward's unsegmented-row kernel checks perm[total, E) in [0, E).  A violation stops the kernel with
the message "racev2 edge_tp guard: <what>" (stderr) and cudaErrorAssert -- never an out-of-range read / write.
Thread map: block = one segment (256 threads); warp -> path group; half-warp = one edge (f32: lane = one float4 of the C = 64
channels; f64: 32 lanes = one edge, double2 per lane).  Segments of <= CH edges stage perm / snd (/ uidx) in shared memory
(the guard pass), longer ones read them from global memory again (same arithmetic).
  B   (f32 fwd, big layers): groups by l1 block {0,1} / {2} / {3} with 2 / 3 / 3 warps that split the edges; partial rows
      reduced through smem at the segment end (named barrier per group), one store per output vector, no atomics.
  B2  (f32 bwd, big layers): the B groups, g row staged in smem (scaled), 2 blocks / SM; dw stored per edge (weight_index:
      vector red into the shared row, memset first), dx vector red per (edge, l1 row) = the minimum, dsh per (group, edge)
      partial [3, E, 16] (summed by the caller); rv2_zero_unsegmented zeroes dw / dsh of the edges in no segment.
      impl_jax5 93 (edge_tp-8): the big f32 fwd kernels prefetch (PTX prefetch.global.L1) the sh / x / w rows of the
      NEXT iteration's edges at the start of an iteration (staged segments): the kernels are bound by the latency of
      the loads that follow the FMAs one path at a time, not by memory traffic (w93/kbench93.py, jobs 22436 / 22444).
  L0  (layer 0, 4 paths): one group of 8 warps that split the edges (f64 fwd: 4 groups x 2 warps, smem limit).
  f64 instances (tests / float64 gate): fwd A (8 path groups of 1 warp, every warp walks all edges), bwd B (the B2
      structure with g read from global memory), L0.
weight_index instances (suffix _u) read the w row uidx[e] (HALF_EDGE: the two edges i <- j and j <- i of one species
share a radial row) and red dw into it; with at most 2 edges per row (pairs, the HALF_EDGE rule) the sum is order
independent (0 + a + b == 0 + b + a) -> bitwise deterministic.  More edges per row are summed correctly, but in atomic
order (not bitwise reproducible); this is not checked (device values).
mixed backward instances (suffix _m, bwd / bwdn only; edge_tp-4, impl_jax2 86_*): read w through uidx like _u but store
dw per EDGE (dw [E, NW], the plain store: no memset of dw, no vector red; rv2_zero_unsegmented zeroes the dw rows of the
edges in no segment, as plain).  The caller sums the per-edge rows into the shared rows after the next (cheaper) step:
jax_op.edge_tensor_product_lastlayer runs the radial last-layer dX GEMM on the E rows ([E, NW] x [NW, hidden]) and
segment-sums its [E, hidden] result to the U rows.  The forward of _m is the _u forward (same targets).

Supported descriptors (else NotImplementedError): uniform multiplicity C = 64, sh = 0e+1o+2e+3o (16 components),
input 64x0e (layer-0 kind 'l0') or 64x0e+64x1o+64x2e+64x3o in this order (kind 'big').

Usage (CPU only, no JAX needed -- also by file path: python .../edge_tp/gen.py):
    python -m race_v2.kernels.edge_tp.gen <irreps_in> <sh_irreps> <irreps_out> [<out dir>]
    python -m race_v2.kernels.edge_tp.gen --digest <irreps_in> <sh_irreps> <irreps_out>   (descriptor digest only)"""
import hashlib
import json
import os
import sys

import numpy as np

CH = 512           # edges of a segment staged in smem (perm, snd, uidx); longer segments read them from global memory
NT = 256           # threads per block (8 warps)
GEN_VERSION = "edge_tp-9"          # 9 (impl_jax7): + store-or-red bwd instances _r, GSPLIT / DXBULK knobs
#                                            # 8: forward kernels prefetch the next iteration's rows (BAM_EDGE_TP_PREFETCH=3 default); experiment knobs (plan_knobs); 7: + split backward (two passes of the _p kernels; impl_jax5 93); 6: + _p (pair rows first); 5: + output layout lsplit (one out / g array per output degree; impl_jax4 91); 2: device-side index guard (trap), toolchain in the hash; 3: segment guard
                                   # (seg_row dropped, receivers / e_real passed), C ABI launchers, no-FFI build;
                                   # 4: + mixed bwd instances _m (w via uidx, dw per edge)
RV2C_ABI = 1                       # argument lists of the rv2c_* launchers (EDGE_TP_API.md); rv2c_abi_version_<hash>()
HERE = os.path.dirname(os.path.abspath(__file__))


def cue_descriptor(irreps_in, sh_irreps, irreps_out):
    """The cue channelwise_tensor_product of race.py _cue_descriptor (same construction)."""
    import cuequivariance as cue
    return cue.descriptors.channelwise_tensor_product(cue.Irreps(cue.O3, str(irreps_in)), cue.Irreps(cue.O3, str(sh_irreps)),
                                                      cue.Irreps(cue.O3, str(irreps_out)))


def descriptor(irreps_in, sh_irreps, irreps_out):
    """-> (dims, paths, kind) of the descriptor's single segmented tensor product."""
    e = cue_descriptor(irreps_in, sh_irreps, irreps_out)
    ops = e.polynomial.operations
    if len(ops) != 1:
        raise NotImplementedError(f"edge_tp csr: {len(ops)} operations in the descriptor (expected 1)")
    [(ope, stp)] = ops
    if tuple(ope.buffers) != (0, 1, 2, 3):
        raise NotImplementedError(f"edge_tp csr: operation buffers {tuple(ope.buffers)} (expected w, x, sh -> out)")
    if stp.subscripts != "uv,iu,jv,kuv+ijk":
        raise NotImplementedError(f"edge_tp csr: subscripts {stp.subscripts}")
    C = stp.operands[1].segments[0][1]
    xoff = np.cumsum([0] + [s[0] * s[1] for s in stp.operands[1].segments])
    shoff = np.cumsum([0] + [s[0] for s in stp.operands[2].segments])
    ooff = np.cumsum([0] + [s[0] * s[1] for s in stp.operands[3].segments])
    paths = []
    for p in stp.paths:
        a, b, c, d = p.indices
        cf = np.asarray(p.coefficients, dtype=np.float64)
        nz = [(int(i), int(j), int(k), float(cf[i, j, k])) for i, j, k in zip(*np.nonzero(cf != 0.0))]
        paths.append(dict(w=int(a), x=int(b), sh=int(c), o=int(d), d1=cf.shape[0], d2=cf.shape[1], d3=cf.shape[2], nz=nz,
                          xoff=int(xoff[b]), shoff=int(shoff[c]), ooff=int(ooff[d])))
    dims = dict(C=int(C), NW=int(stp.operands[0].size), XD=int(stp.operands[1].size), SD=int(stp.operands[2].size),
                OD=int(stp.operands[3].size))
    xseg = [tuple(int(v) for v in s) for s in stp.operands[1].segments]
    ok = (C == 64 and dims["SD"] == 16 and all(int(np.prod(s)) == C for s in stp.operands[0].segments)
          and all(s[1] == C for s in stp.operands[3].segments))
    if ok and xseg == [(1, 64)]:
        kind = "l0"
    elif ok and xseg == [(1, 64), (3, 64), (5, 64), (7, 64)]:
        kind = "big"
    else:
        raise NotImplementedError(
            f"edge_tp csr supports C = 64 channels, sh 0e+1o+2e+3o and inputs 64x0e or 64x0e+64x1o+64x2e+64x3o; got "
            f"{irreps_in} x {sh_irreps} -> {irreps_out} (C {C}, x segments {xseg}, sh dim {dims['SD']}); use BAM_EDGE_TP=cue")
    if kind == "l0" and len(paths) > 4:
        raise NotImplementedError(f"edge_tp csr: layer-0 descriptor with {len(paths)} paths")
    return dims, paths, kind


def n_ik(p):
    return len({(i, k) for i, j, k, _ in p["nz"]})


OLAYS = ("seg", "lsplit")


def olayout(dims, paths, kind, olay):
    """Output layout of the kernels (impl_jax4 91, environment BAM_EDGE_TP_OUT read by race.py):
    'seg'    one array out [n_seg, OD], path output segment (2 l3 + 1, C) at the descriptor's offset (cue ir_mul; J5);
    'lsplit' ('big' descriptors only) one array PER OUTPUT DEGREE l3, out_l [n_seg, (2 l3 + 1) * k_l * C] = the matrix
             [n_seg * (2 l3 + 1), k_l * C] the node linear of that degree multiplies (k_l paths end in l3; component-major,
             then path in output-segment order, then channel): the consumer needs no slice / concatenate / transpose, and
             the backward takes the four cotangent blocks as they leave the linear's dX products.
    -> None ('seg') or dict(nb, OB: block sizes, cum: block offsets in the concatenation (the smem staging of g),
       ref: {path q: (block, offset of component 0 in the block, stride per component)})."""
    if olay not in OLAYS:
        raise ValueError(f"edge_tp: output layout {olay!r} (expected one of {OLAYS})")
    if olay == "seg":
        return None
    if kind != "big":
        raise NotImplementedError("edge_tp: output layout 'lsplit' is for the big descriptors only")
    C = dims["C"]
    by_l = {}
    for q in sorted(range(len(paths)), key=lambda q: paths[q]["o"]):
        by_l.setdefault(paths[q]["d3"], []).append(q)
    ds = sorted(by_l)
    OB, ref = [], {}
    for b, d3 in enumerate(ds):
        k = len(by_l[d3])
        OB.append(d3 * k * C)
        for j, q in enumerate(by_l[d3]):
            ref[q] = (b, j * C, k * C)
    assert sum(OB) == dims["OD"], (OB, dims["OD"])
    cum = [int(v) for v in np.cumsum([0] + OB[:-1])]
    return dict(nb=len(OB), OB=OB, cum=cum, ref=ref, d3=ds, k=[len(by_l[d]) for d in ds])


def lpt(paths, ng, cost):
    groups, load = [[] for _ in range(ng)], [0.0] * ng
    for q in sorted(range(len(paths)), key=lambda q: -cost(paths[q])):
        g = min(range(ng), key=lambda g: load[g])
        groups[g].append(q)
        load[g] += cost(paths[q])
    return [sorted(g, key=lambda q: (paths[q]["x"], q)) for g in groups], load


COST_FWD = lambda p: 4 * (n_ik(p) + p["d3"]) + len(p["nz"])


def lit(v, dt):
    if dt == "f32":
        return repr(float(np.float32(v))) + "f"
    return repr(float(v))


class K:
    """Emitter for one kernel (dtype f32: float4 / 16 lanes per edge; f64: double2 / 32 lanes per edge);
    widx: the weight_index instance (w row uidx[e])."""

    def __init__(self, dims, paths, dt, widx, dw_edge=False, ol=None, pfirst=False, gs=0, sor=False):
        self.d, self.P, self.dt, self.widx = dims, paths, dt, widx
        # gs (impl_jax7, BAM_EDGE_TP_GSPLIT): one BLOCK per (segment, path group) with gs warps (grid (n_seg, G),
        # blockIdx.y = group) instead of one block per segment holding every group: the groups of a segment no longer
        # wait for each other (unequal costs, the last iteration, the prologue's load chain) -- the SM refills a warp
        # slot as soon as the block of one group ends.  0 = the one-block-per-segment kernels (edge_tp-8).
        self.gs = int(gs)
        self.NTB = 32 * self.gs if self.gs else NT
        # pfirst (bwd instances _p, widx, edge_tp-6): the shared rows are ordered "pair rows first" by the caller -- rows
        # [0, P) (P = *p_rows, a device scalar) are zeroed by the launcher and accumulated by vector red, rows >= P have
        # exactly one segment edge and get a plain store (no memset, no red); dw [rows of w, NW] as _u
        self.pfirst = bool(pfirst)
        assert not (self.pfirst and (dw_edge or not widx))
        # sor (bwd instances _r, impl_jax7 'store or red'): dw [rows of w, NW] in ONE pass without a memset -- per (row, path
        # group) an int counter flg[u * G + g] (zeroed by the launcher): the edge that increments it from 0 stores its dw
        # parts and then sets the DONE bit (release); every later edge of the row waits for DONE (acquire) and adds by
        # vector red.  The first edge never waits -> no deadlock.  Rows no segment edge touched are zeroed afterwards.
        self.sor = bool(sor)
        assert not (self.sor and (dw_edge or not widx or self.pfirst))
        self.ol = ol                                      # olayout(...) of 'lsplit', None: one out / g array (J5)
        self.dw_edge = bool(dw_edge) or not widx          # dw row = the edge (plain, mixed _m) or uidx[e] (_u, red)
        self.S = "float" if dt == "f32" else "double"
        self.V = "float4" if dt == "f32" else "double2"
        self.VN = 4 if dt == "f32" else 2
        self.LPE = dims["C"] // self.VN
        assert self.LPE in (16, 32), self.LPE
        self.EPW = 32 // self.LPE
        self.Z = "vzero4()" if dt == "f32" else "vzero2()"
        self.WROW = "u" if widx else "e"
        self.DWROW = "e" if self.dw_edge else "u"

    def off(self, floats):      # offset in vectors
        assert floats % self.VN == 0
        return floats // self.VN

    # output / cotangent addressing: one array (J5) or one array per output degree ('lsplit')
    def o_args(self, name, const):
        c = "const " if const else ""
        if self.ol is None:
            return f"{c}{self.S}* __restrict__ {name}"
        return ", ".join(f"{c}{self.S}* __restrict__ {name}{b}" for b in range(self.ol["nb"]))

    def o_rows(self, name, const, lane=True):
        """row pointers (vector typed, + lane q when lane) of the segment's row in the out / g array(s)"""
        c = "const " if const else ""
        lq = " + q" if lane else ""
        if self.ol is None:
            return [f"  {c}{self.V}* {name}_r = reinterpret_cast<{c}{self.V}*>({name} + (size_t)row * {self.d['OD']}){lq};"]
        return [f"  {c}{self.V}* {name}_r{b} = reinterpret_cast<{c}{self.V}*>({name}{b} + (size_t)row * {ob}){lq};"
                for b, ob in enumerate(self.ol["OB"])]

    def o_ref(self, name, q, k):
        """(row pointer name, vector offset) of component k of path q's output"""
        if self.ol is None:
            return f"{name}_r", self.off(self.P[q]["ooff"] + k * self.d["C"])
        b, pos, stride = self.ol["ref"][q]
        return f"{name}_r{b}", self.off(pos + k * stride)

    def o_cat(self, q, k):
        """vector offset of component k of path q in the concatenation of the blocks (smem staging of g)"""
        if self.ol is None:
            return self.off(self.P[q]["ooff"] + k * self.d["C"])
        b, pos, stride = self.ol["ref"][q]
        return self.off(self.ol["cum"][b] + pos + k * stride)

    def m_expr(self, p, i, k):
        terms = [(j, c) for (ii, j, kk, c) in p["nz"] if ii == i and kk == k]
        s = f"{lit(terms[0][1], self.dt)} * sh[{p['shoff'] + terms[0][0]}]"
        for j, c in terms[1:]:
            s = f"rv2_fma<{self.S}>({lit(c, self.dt)}, sh[{p['shoff'] + j}], {s})"
        return s

    def idx_args(self):
        return ("const int* __restrict__ snd, const int* __restrict__ rcv, const int* __restrict__ perm, "
                "const int* __restrict__ seg_start, const int* __restrict__ seg_cnt, const int* __restrict__ e_real"
                + (", const int* __restrict__ uidx" if self.widx else "")
                + (", const int* __restrict__ p_rows" if self.pfirst else "")
                + (", int* __restrict__ flg" if self.sor else ""))

    def pers(self):
        """persistent blocks (BAM_EDGE_TP_PERSIST) for this kernel: big f32 only"""
        return persist() > 0 and self.dt == "f32" and self.d["XD"] > 64 and not self.gs

    def geom(self, G):
        """(grid expression, threads per block, extra kernel argument) of the launch"""
        if self.gs:
            return f"dim3((unsigned)n_seg, {G})", self.NTB, ""
        g, x = _grid(self.d, self.dt)
        return g, NT, x

    def head(self, name, sig, minb, extra_smem=(), early=(), ahead_g=None):
        if self.pers():
            sig = sig + ", int n_seg_all"
        L = [f'extern "C" __global__ void __launch_bounds__({self.NTB}, {minb}) {name}({sig}) {{',
             f"  __shared__ int s_e[{CH}];", f"  __shared__ int s_s[{CH}];"]
        if self.widx:
            L.append(f"  __shared__ int s_u[{CH}];")
        L += [f"  {x}" for x in extra_smem]
        if self.pers():
            L += ["  for (int seg_ = blockIdx.x; seg_ < n_seg_all; seg_ += gridDim.x) {   // persistent block: many segments"]
        # prologue = device guard (every value that decides an address, before any data access) + staging into smem:
        # segment-level checks (block-uniform: thread 0 reports, the others return) and one pass over the segment's
        # edges (perm entry a real edge, its receiver the segment's row, sender / weight_index in range; staged into smem
        # when <= CH edges).  Before the main loop and its __syncthreads, so no register of the hot loop is held and no
        # thread uses an index another thread found bad.
        L += ["  const int seg = seg_, row = seg;" if self.pers() else
              "  const int seg = blockIdx.x, row = seg;                 // segment s = output row s"]
        L += list(early)          # loads that depend on the row only (bwd: g staging), issued with the segment loads
        L += [
              "  const int beg = __ldg(seg_start + seg), cnt = __ldg(seg_cnt + seg);",
              "  const long long prev_end = seg == 0 ? 0LL : (long long)__ldg(seg_start + seg - 1) + __ldg(seg_cnt + seg - 1);",
              "  long long er_ = (long long)__ldg(e_real);",
              "  er_ = er_ < 0 ? 0 : (er_ > E ? E : er_);",
              "  const unsigned er = (unsigned)er_;"] + self.ahead(ahead_g) + [
              "  if (beg < 0 || cnt < 0 || (long long)beg + cnt > E) {",
              '    if (threadIdx.x == 0) RV2_FAIL("segment range: seg_start[s] < 0, seg_cnt[s] < 0 or seg_start[s] + seg_cnt[s] > E");',
              "    return;",
              "  }",
              "  if ((long long)beg != prev_end) {",
              '    if (threadIdx.x == 0) RV2_FAIL("segments not contiguous: seg_start[s] != seg_start[s-1] + seg_cnt[s-1] '
              '(or seg_start[0] != 0)");',
              "    return;",
              "  }",
              "  const int warp = __shfl_sync(RV2_FULL, (int)(threadIdx.x >> 5), 0);   // warp-uniform for the compiler",
              f"  const int lane = threadIdx.x & 31, sub = lane / {self.LPE}, q = lane % {self.LPE};",
              f"  const bool staged = cnt <= {CH};",
              "  (void)n_w;",
              f"  for (int t = threadIdx.x; t < cnt; t += {self.NTB}) {{",
              "    const int e = __ldg(perm + beg + t);",
              '    if ((unsigned)e >= er) RV2_FAIL("perm[i] of a segment outside [0, e_real): a padding edge or an index outside [0, E)");',
              ("    const int r_ = __ldg(rcv + beg + t), s = __ldg(snd + beg + t);" + (" const int u = __ldg(uidx + beg + t);" if self.widx else "")
               if ptab() else
               "    const int r_ = __ldg(rcv + e), s = __ldg(snd + e);" + (" const int u = __ldg(uidx + e);" if self.widx else "")),
              '    if (r_ != row) RV2_FAIL("receivers[perm[i]] != the row of its segment (segments of another or an older edge list?)");',
              '    if ((unsigned)s >= (unsigned)n_x) RV2_FAIL("senders[e] outside [0, rows of x)");']
        if self.widx:
            L.append('    if ((unsigned)u >= (unsigned)n_w) RV2_FAIL("weight_index[e] outside [0, rows of w)");')
        L += ["    if (staged) { s_e[t] = e; s_s[t] = s;" + (" s_u[t] = u;" if self.widx else "") + " }"]
        ps = pf_seg()
        if ps and self.dt == "f32" and self.d["XD"] > 64:
            # BAM_EDGE_TP_PF_SEG (impl_jax5 93 experiment): every thread of the guard pass prefetches (L2) the whole w / x /
            # sh rows of ITS edge -- all rows of the segment travel while the prologue finishes (indices already checked)
            if "x" in ps:
                L += [f"    {{ const {self.S}* xr_ = x + (size_t)s * {self.d['XD']};",
                      "      #pragma unroll 8",
                      f"      for (int o = 0; o < {self.d['XD'] // 16}; ++o) rv2_pfl2(xr_ + 16 * o); }}"]
            if "w" in ps:
                L += [f"    {{ const {self.S}* wr_ = w + (size_t){'u' if self.widx else 'e'} * {self.d['NW']};",
                      "      #pragma unroll 8",
                      f"      for (int o = 0; o < {self.d['NW'] // 16}; ++o) rv2_pfl2(wr_ + 16 * o); }}"]
            if "s" in ps:
                L += ["    rv2_pfl2(shv + (size_t)e * 16);"]
        L += ["  }"]
        return L

    def prefetch(self, grp, nw, kind):
        """lines that prefetch the operands of the group's NEXT iteration (see prefetch_mode); kind fwd | bwd"""
        m = prefetch_mode()
        if (self.dt != "f32" or self.d["XD"] <= 64 or m == 0 or (kind == "fwd" and m in (5, 6))
                or (kind == "bwd" and m in (3, 4))):          # big f32 kernels only (the layer-0 kernels were not measured)
            return []
        d, P, V = self.d, self.P, self.V
        dist, what = prefetch_dist(), prefetch_what(kind)
        tn = f"t + {dist * nw * self.EPW}" if kind == "fwd" else f"t0 + {dist * nw * self.EPW} + sub"
        L = [f"      {{ const int tn = {tn}; if (staged && tn < cnt) {{ const int e2 = s_e[tn], s2 = s_s[tn]"
             + (", u2 = s_u[tn];" if self.widx else ";") + " (void)e2; (void)s2;"]
        if "x" in what:
            L.append(f"        const {V}* xr2 = reinterpret_cast<const {V}*>(x + (size_t)s2 * {d['XD']}) + q;")
        if "w" in what:
            L.append(f"        const {V}* wr2 = reinterpret_cast<const {V}*>(w + (size_t){'u2' if self.widx else 'e2'} * {d['NW']}) + q;")
        if "s" in what:
            L.append("        if (q < 4) rv2_pf(shv + (size_t)e2 * 16 + 4 * q);")
        seen = set()
        for q in grp:
            p = P[q]
            if p["x"] not in seen and "x" in what:
                seen.add(p["x"])
                for i in range(p["d1"]):
                    L.append(f"        rv2_pf(xr2 + {self.off(p['xoff'] + i * d['C'])});")
            if "w" in what:
                L.append(f"        rv2_pf(wr2 + {self.off(p['w'] * d['C'])});")
        L.append("      } }")
        return L

    def ahead(self, ahead_g):
        """BAM_EDGE_TP_PF_AHEAD=K (f32 big kernels; impl_jax5 93 experiment): a block prefetches (PTX prefetch.global.L2)
        what the block K segments later reads in its prologue -- its window of perm (and, with BAM_EDGE_TP_PTAB, of the
        position-ordered senders / receivers / weight_index) and, in the backward (ahead_g: list of (pointer name, floats
        per row)), its cotangent rows.  Only addresses inside the arrays are prefetched."""
        K_ = pf_ahead()
        if self.dt != "f32" or self.d["XD"] <= 64 or K_ <= 0 or self.pers():
            return []
        L = [f"  {{ const int segK = seg + {K_};                        // look-ahead prefetch for a later block",
             "    if (segK < (int)gridDim.x) {",
             "      const int begK = __ldg(seg_start + segK), cntK = __ldg(seg_cnt + segK);",
             "      const long long i0 = (long long)begK + 16LL * threadIdx.x;      // one thread per 64-byte line of 16 ints",
             "      if (begK >= 0 && cntK >= 0 && 16 * (int)threadIdx.x < cntK + 16 && i0 >= 0 && i0 < E) {",
             "        rv2_pfl2(perm + i0);"]
        if ptab():
            L.append("        rv2_pfl2(snd + i0); rv2_pfl2(rcv + i0);" + (" rv2_pfl2(uidx + i0);" if self.widx else ""))
        L.append("      }")
        for nm, width in (ahead_g or []):
            L.append(f"      for (int o = threadIdx.x; o < {width // 16}; o += {NT}) rv2_pfl2({nm} + (size_t)segK * {width} + 16 * o);")
        L += ["    }", "  }"]
        return L

    def prefetch_cur(self, grp, kind):
        """BAM_EDGE_TP_PF_CUR (letters f / b = forward / backward kernels; f32 big; impl_jax5 93 experiment): at the top of
        an iteration, PTX prefetch (L1) of every x / w line this iteration will read -- no register is needed (the row
        pointers exist), the loads that follow in program order (one per path, between the FMAs) then overlap."""
        pc = pf_cur()
        if self.dt != "f32" or self.d["XD"] <= 64 or ("f" if kind == "fwd" else "b") not in pc:
            return []
        d, P = self.d, self.P
        L, seen = [], set()
        for q in grp:
            p = P[q]
            if p["x"] not in seen:
                seen.add(p["x"])
                for i in range(p["d1"]):
                    L.append(f"      rv2_pf(xr + {self.off(p['xoff'] + i * d['C'])});")
            L.append(f"      rv2_pf(wr + {self.off(p['w'] * d['C'])});")
        return L

    def prefetch_first(self, kind):
        """BAM_EDGE_TP_PF_FIRST=1 (with a prefetch mode for this kind): after the prologue, 16 threads per edge prefetch
        the whole x and w rows of the segment's first 16 staged edges (the first iterations of every group)."""
        m = prefetch_mode()
        if (self.dt != "f32" or self.d["XD"] <= 64 or m == 0 or not prefetch_first() or (kind == "fwd" and m in (5, 6))
                or (kind == "bwd" and m in (3, 4))):
            return []
        d, V = self.d, self.V
        what = prefetch_what(kind)
        L = ["  if (staged) { const int t_ = threadIdx.x >> 4, q_ = threadIdx.x & 15;",
             "    if (t_ < cnt) {"]
        if "x" in what:
            L += [f"      const {V}* xr1 = reinterpret_cast<const {V}*>(x + (size_t)s_s[t_] * {d['XD']}) + q_;",
                  "      #pragma unroll",
                  f"      for (int o = 0; o < {d['XD'] // d['C']}; ++o) rv2_pf(xr1 + o * {self.off(d['C'])});"]
        if "w" in what:
            L += [f"      const {V}* wr1 = reinterpret_cast<const {V}*>(w + (size_t){'s_u' if self.widx else 's_e'}[t_] * {d['NW']}) + q_;",
                  "      #pragma unroll",
                  f"      for (int o = 0; o < {d['NW'] // d['C']}; ++o) rv2_pf(wr1 + o * {self.off(d['C'])});"]
        L += ["    } }"]
        return L

    def fetch(self):
        ix = "beg + t" if ptab() else "e"            # ptab: the index arrays are in segment-position order
        if self.widx:
            return ("      int e, s, u; if (staged) { e = s_e[t]; s = s_s[t]; u = s_u[t]; } "
                    f"else {{ e = __ldg(perm + beg + t); s = __ldg(snd + {ix}); u = __ldg(uidx + {ix}); }}")
        return ("      int e, s; if (staged) { e = s_e[t]; s = s_s[t]; } "
                f"else {{ e = __ldg(perm + beg + t); s = __ldg(snd + {ix}); }}")

    # ------------------------------------------------------------------------------------------------ forward
    def fwd(self, name, groups, nws, minb):
        d, P, V, S = self.d, self.P, self.V, self.S
        multi = [(gi, grp, nw) for gi, (grp, nw) in enumerate(zip(groups, nws)) if nw > 1]
        nred = sum((nw - 1) * sum(P[q]["d3"] for q in grp) for _, grp, nw in multi) * self.LPE
        if self.gs:          # one group per block: the reduction buffer of the largest group
            nred = max([(nw - 1) * sum(P[q]["d3"] for q in grp) for _, grp, nw in multi] + [0]) * self.LPE
        extra = [f"__shared__ {V} red[{nred}];"] if nred else []
        sig = (f"const {S}* __restrict__ w, const {S}* __restrict__ x, const {S}* __restrict__ shv, {self.idx_args()}, "
               f"{self.o_args('out', False)}, {S} scale, long long E, int n_x, int n_w")
        L = self.head(name, sig, minb, extra)
        L += ["  __syncthreads();"]
        L += self.prefetch_first("fwd")
        L += self.o_rows("out", False)
        w0, rb = 0, 0
        for gi, (grp, nw) in enumerate(zip(groups, nws)):
            cond = f"warp == {w0}" if nw == 1 else f"warp >= {w0} && warp < {w0 + nw}"
            if self.gs:
                assert nw == self.gs, (nw, self.gs)
                cond, w0, rb = f"blockIdx.y == {gi}", 0, 0
            L.append(f"  if ({cond}) {{")
            L.append(f"    const int rank = warp - {w0}; (void)rank;")
            accs = [(q, k) for q in grp for k in range(P[q]["d3"])]
            L.append(f"    {V} " + ", ".join(f"a{q}_{k} = {self.Z}" for q, k in accs) + ";")
            L.append(f"    for (int t = rank * {self.EPW} + sub; t < cnt; t += {nw * self.EPW}) {{")
            L.append(self.fetch())
            L += self.prefetch(grp, nw, "fwd")
            L.append(f"      {S} sh[16]; load_sh16(sh, shv + (size_t)e * 16);")
            L.append(f"      const {V}* xr = reinterpret_cast<const {V}*>(x + (size_t)s * {d['XD']}) + q;")
            L.append(f"      const {V}* wr = reinterpret_cast<const {V}*>(w + (size_t){self.WROW} * {d['NW']}) + q;")
            L += self.prefetch_cur(grp, "fwd")
            cur = None
            for q in grp:
                p = P[q]
                if p["x"] != cur:
                    cur = p["x"]
                    for i in range(p["d1"]):
                        L.append(f"      const {V} x{cur}_{i} = vld(xr + {self.off(p['xoff'] + i * d['C'])});")
                L.append(f"      {{ const {V} wv = vld(wr + {self.off(p['w'] * d['C'])});")
                for i in range(p["d1"]):
                    ks = sorted({k for ii, j, k, _ in p["nz"] if ii == i})
                    if not ks:
                        continue
                    L.append(f"        {{ const {V} xw = vmul(wv, x{cur}_{i});")
                    for k in ks:
                        L.append(f"          vfma(a{q}_{k}, {self.m_expr(p, i, k)}, xw);")
                    L.append("        }")
                L.append("      }")
            L.append("    }")
            if self.EPW == 2:
                L.append("    " + " ".join(f"a{q}_{k} = vadd(a{q}_{k}, vshfl(a{q}_{k}, 16));" for q, k in accs))
            oref = lambda q, k: "{}[{}]".format(*self.o_ref("out", q, k))
            if nw == 1:
                L.append("    if (sub == 0) {")
                L += [f"      {oref(q, k)} = vscale(a{q}_{k}, scale);" for q, k in accs]
                L.append("    }")
            else:
                nf = len(accs)
                L.append("    if (rank > 0 && sub == 0) {")
                L += [f"      red[({rb} + (rank - 1) * {nf} + {fi}) * {self.LPE} + q] = a{q}_{k};" for fi, (q, k) in enumerate(accs)]
                L.append("    }")
                L.append("    __syncthreads();" if self.gs else f"    group_bar({1 + gi}, {32 * nw});")
                L.append("    if (rank == 0 && sub == 0) {")
                for fi, (q, k) in enumerate(accs):
                    s = f"a{q}_{k}"
                    for r in range(1, nw):
                        s = f"vadd({s}, red[({rb} + {r - 1} * {nf} + {fi}) * {self.LPE} + q])"
                    L.append(f"      {oref(q, k)} = vscale({s}, scale);")
                L.append("    }")
                rb += (nw - 1) * nf
            L.append("  }")
            w0 += nw
        assert self.gs or w0 * 32 == NT, (w0, NT)
        if self.pers():
            L += ["  __syncthreads();                                       // every warp done with this segment's smem", "  }"]
        L.append("}")
        return "\n".join(L)

    # ------------------------------------------------------------------------------------------------ backward
    def bwd(self, name, groups, nws, minb, need_dx, g_mode):
        """g_mode: reg (group's g rows in registers, loaded once per segment) | smem (g row staged in smem, scaled) |
        gmem (__ldg at each use; f64 instances).  dsh: one partial [E, 16] per group ([G, E, 16], G = len(groups))."""
        d, P, V, S = self.d, self.P, self.V, self.S
        extra = [f"__shared__ {V} s_g[{self.off(d['OD'])}];"] if g_mode == "smem" else []
        G = len(groups)
        gcomp, gconst = None, []
        if self.gs and g_mode == "smem":
            # one group per block: only the g components (path q, output component k) the group reads, compacted
            gcomp = []
            for grp in groups:
                cm = {}
                for q in grp:
                    for k in sorted({k for _, _, k, _ in P[q]["nz"]}):
                        cm[(q, k)] = len(cm)
                gcomp.append(cm)
            extra = [f"__shared__ {V} s_g[{max(len(c) for c in gcomp) * self.LPE}];"]
        sig = (f"const {S}* __restrict__ w, const {S}* __restrict__ x, const {S}* __restrict__ shv, {self.idx_args()}, "
               f"{self.o_args('g', True)}, {S}* __restrict__ dw, {S}* __restrict__ dx, {S}* __restrict__ dsh, {S} scale, "
               f"long long E, int n_x, int n_w")
        gl = self.o_rows("g", True, lane=False)
        if g_mode == "smem":
            if self.ol is None:
                gblk = [("g_r", self.off(d["OD"]), 0)]
            else:          # the blocks one after the other (o_cat offsets)
                gblk = [(f"g_r{b}", self.off(ob), self.off(cum)) for b, (ob, cum) in enumerate(zip(self.ol["OB"], self.ol["cum"]))]
            if g_batch() and self.dt == "f32":
                # BAM_EDGE_TP_G_BATCH=1 (impl_jax5 93): a thread issues ALL its loads of the cotangent row first (straight
                # line, clamped index: always inside the row) and stores to smem afterwards -- one load round instead of
                # one per vector (the loop below waits for every load before the next: 7 - 9 dependent rounds per block,
                # measured as most of the backward's fixed cost per segment).  Same values, same smem contents.
                ld, st = [], []
                for bi, (ptr, n, base) in enumerate(gblk):
                    for k in range((n + NT - 1) // NT):
                        ld.append(f"  const int gi{bi}_{k} = threadIdx.x + {k * NT}; "
                                  f"const {V} gv{bi}_{k} = vld({ptr} + (gi{bi}_{k} < {n} ? gi{bi}_{k} : {n - 1}));")
                        st.append(f"  if (gi{bi}_{k} < {n}) s_g[{base} + gi{bi}_{k}] = vscale(gv{bi}_{k}, scale);")
                gl += ld + st
            elif gcomp is not None:
                # source of compact component c: (block << 24) | vector offset in the block's row, from a __constant__
                # table per group (all threads of the block load: c = t / LPE, lane t % LPE)
                nb_ = 1 if self.ol is None else self.ol["nb"]
                for gi, cm in enumerate(gcomp):
                    tbl = []
                    for (q, k), pos in sorted(cm.items(), key=lambda a: a[1]):
                        ptr, off = self.o_ref("g", q, k)
                        b_ = 0 if self.ol is None else int(ptr[len("g_r"):])
                        tbl.append((b_ << 24) | off)
                    cname = f"{name}_gsrc{gi}"
                    gconst.append(f"__constant__ int {cname}[{len(tbl)}] = {{{', '.join(str(v) for v in tbl)}}};")
                    sel = " : ".join(f"b_ == {b} ? g_r{b}" for b in range(nb_ - 1)) + (f" : g_r{nb_ - 1}" if nb_ > 1 else "g_r0")
                    if self.ol is None:
                        sel = "g_r"
                    gl += [f"  if (blockIdx.y == {gi}) {{",
                           f"    for (int t = threadIdx.x; t < {len(tbl) * self.LPE}; t += {self.NTB}) {{",
                           f"      const int c_ = t / {self.LPE}, l_ = t % {self.LPE}, v_ = {cname}[c_], b_ = v_ >> 24; (void)b_;",
                           f"      const {V}* src_ = {sel};",
                           f"      s_g[t] = vscale(vld(src_ + (v_ & 0xffffff) + l_), scale);",
                           "    }",
                           "  }"]
            else:
                for ptr, n, base in gblk:
                    gl.append(f"  for (int t = threadIdx.x; t < {n}; t += {NT}) "
                              f"s_g[{base} + t] = vscale(vld({ptr} + t), scale);")
        # BAM_EDGE_TP_G_EARLY=1 (impl_jax5 93): the g row (indexed by the block's own row, always in range) is staged
        # BEFORE the guard prologue, so that its loads travel together with the segment / index loads
        ge = g_early() and g_mode == "smem" and self.dt == "f32" and not self.gs
        if self.ol is None:
            ag = [("g", d["OD"])]
        else:
            ag = [(f"g{b}", ob) for b, ob in enumerate(self.ol["OB"])]
        # BAM_EDGE_TP_DXBULK (impl_jax7, f32 bwd with dx): the dx row part of an edge (the group's l1 blocks, contiguous
        # in x: [xlo, xhi) floats) is staged in smem by its 16 lanes and added to dx[sender] by ONE TMA bulk reduction
        # (cp.reduce.async.bulk .add.f32, 1 - 1.75 KB) instead of 16 vector reds per lane; 2 buffers per edge slot
        bulk = need_dx and dxbulk() and self.dt == "f32"
        if bulk:
            rng = []
            for grp in groups:
                ls = sorted({P[q]["x"] for q in grp})
                lo = min(P[q]["xoff"] for q in grp)
                hi = max(P[q]["xoff"] + P[q]["d1"] * d["C"] for q in grp)
                assert hi - lo == sum(2 * l + 1 for l in ls) * d["C"], "dx bulk: the group's x blocks are not contiguous"
                rng.append((lo, hi))
            maxv = max(self.off(hi - lo) for lo, hi in rng)
            nwarps = self.NTB // 32
            extra = list(extra) + [f"__shared__ __align__(128) {V} s_dxb[{nwarps}][2][2][{maxv}];   // [warp][sub][buffer][float4]"]
        L = self.head(name, sig, minb, extra, early=gl if ge else (), ahead_g=ag if (g_mode == "smem" and not self.gs) else None)
        L += [("  if (cnt == 0) continue;" if self.pers() else "  if (cnt == 0) return;") +
              "                                  // block-uniform: nothing to write for an empty segment"]
        if not ge:
            L += gl
        L += ["  __syncthreads();"]
        L += self.prefetch_first("bwd")
        L.append("  (void)dx;")
        if self.pfirst:
            L.append("  const int P_ = __ldg(p_rows);                        // rows < P_: red (zeroed first), rows >= P_: plain store")
        w0 = 0
        goff = self.o_cat                                   # smem staging
        gld = lambda q, k: "vld({} + {} + q)".format(*self.o_ref("g", q, k))     # global memory
        for gi, (grp, nw) in enumerate(zip(groups, nws)):
            cond = f"warp == {w0}" if nw == 1 else f"warp >= {w0} && warp < {w0 + nw}"
            if self.gs:
                assert nw == self.gs, (nw, self.gs)
                cond, w0 = f"blockIdx.y == {gi}", 0
                if gcomp is not None:
                    goff = lambda q_, k_, cm_=gcomp[gi]: cm_[(q_, k_)] * self.LPE
            L.append(f"  if ({cond}) {{")
            L.append(f"    const int rank = warp - {w0}; (void)rank;")
            if g_mode == "reg":
                for q in grp:
                    for k in range(P[q]["d3"]):
                        L.append(f"    const {V} g{q}_{k} = vscale({gld(q, k)}, scale);")
            # warp-uniform trip count (shuffles inside the loop): the idle half of the last pair recomputes edge t0, no stores
            if bulk:
                L.append("    int it_ = 0;")
            L.append(f"    for (int t0 = rank * {self.EPW}; t0 < cnt; t0 += {nw * self.EPW}) {{")
            L.append("      const bool act = t0 + sub < cnt; const int t = act ? t0 + sub : t0;")
            if bulk:
                L += ["      const int bb_ = it_ & 1; ++it_;",
                      "      if (q == 0) rv2_bulk_wait_read1();          // the bulk op that read this buffer two iterations ago",
                      "      __syncwarp();",
                      f"      {V}* sb_ = &s_dxb[warp][sub][bb_][0];"]
            L.append(self.fetch())
            L += self.prefetch(grp, nw, "bwd")
            if self.sor:
                L += [f"      int* fl_ = flg + (size_t)u * {G} + {gi};",
                      "      int role_ = 2;",
                      "      if (q == 0 && act) role_ = atomicAdd(fl_, 1);          // 0: first edge of the row (this group)",
                      "      role_ = __shfl_sync(RV2_FULL, role_, lane - q);     // the edge's lane 0",
                      "      bool ready_ = role_ == 0; (void)ready_;"]
                if sor_defer():       # later edges keep their dw parts in registers and add them after the path loop
                    L.append(f"      {V} " + ", ".join(f"dwd{q_} = {self.Z}" for q_ in grp) + ";")
            L.append(f"      {S} sh[16]; load_sh16(sh, shv + (size_t)e * 16);")
            L.append(f"      {S} ds[16];")
            L.append("      #pragma unroll")
            L.append(f"      for (int j = 0; j < 16; ++j) ds[j] = {S}(0);")
            L.append(f"      const {V}* xr = reinterpret_cast<const {V}*>(x + (size_t)s * {d['XD']}) + q;")
            L.append(f"      const {V}* wr = reinterpret_cast<const {V}*>(w + (size_t){self.WROW} * {d['NW']}) + q;")
            L.append(f"      {V}* dwr = reinterpret_cast<{V}*>(dw + (size_t){self.DWROW} * {d['NW']}) + q;")
            L += self.prefetch_cur(grp, "bwd")
            if need_dx:
                L.append(f"      {V}* dxr = reinterpret_cast<{V}*>(dx + (size_t)s * {d['XD']}) + q;")
            by_l1 = {}
            for q in grp:
                by_l1.setdefault(P[q]["x"], []).append(q)
            for l1, qs in by_l1.items():
                p0 = P[qs[0]]
                for i in range(p0["d1"]):
                    L.append(f"      const {V} x{l1}_{i} = vld(xr + {self.off(p0['xoff'] + i * d['C'])});")
                    if need_dx:
                        L.append(f"      {V} dx{l1}_{i} = {self.Z};")
                for q in qs:
                    p = P[q]
                    L.append(f"      {{ const {V} wv = vld(wr + {self.off(p['w'] * d['C'])}); {V} dwv = {self.Z};")
                    if g_mode != "reg":
                        used_k = sorted({k for _, _, k, _ in p["nz"]})
                        for k in used_k:
                            src = f"s_g[{goff(q, k)} + q]" if g_mode == "smem" else f"vscale({gld(q, k)}, scale)"
                            L.append(f"        const {V} g{q}_{k} = {src};")
                    for i in range(p["d1"]):
                        ks = sorted({k for ii, j, k, _ in p["nz"] if ii == i})
                        if not ks:
                            continue
                        xe = xexp() if self.dt == "f32" else ""      # timing experiments (wrong results), f32 only
                        L.append(f"        {{ {V} h = {self.Z}; const {V} xw = vmul(wv, x{l1}_{i}); (void)xw;")
                        for k in ks:
                            hpart = "" if "h" in xe else f"vfma(h, m, g{q}_{k}); "
                            gpart = "" if "d" in xe else f"const {S} G = vdot(xw, g{q}_{k});"
                            L.append(f"          {{ const {S} m = {self.m_expr(p, i, k)}; (void)m; {hpart}{gpart}")
                            for (ii, j, kk, c) in p["nz"]:
                                if ii == i and kk == k and "d" not in xe:
                                    jj = p["shoff"] + j
                                    L.append(f"            ds[{jj}] = rv2_fma<{S}>({lit(c, self.dt)}, G, ds[{jj}]);")
                            L.append("          }")
                        if "h" not in xe:
                            L.append(f"          dwv = vfmadd(x{l1}_{i}, h, dwv);")
                            if need_dx:
                                L.append(f"          dx{l1}_{i} = vfmadd(wv, h, dx{l1}_{i});")
                        L.append("        }")
                    dst = f"dwr + {self.off(p['w'] * d['C'])}"
                    if self.sor and sor_defer():
                        L.append(f"        if (act) {{ if (role_ == 0) dwr[{self.off(p['w'] * d['C'])}] = dwv; else dwd{q} = dwv; }} }}")
                    elif self.sor:
                        L.append(f"        if (act) {{ if (ready_ && role_ == 0) dwr[{self.off(p['w'] * d['C'])}] = dwv; "
                                 f"else {{ if (!ready_) {{ rv2_wait_done(fl_); ready_ = true; }} vred({dst}, dwv); }} }} }}")
                    elif self.pfirst:
                        L.append(f"        if (act) {{ if (u < P_) vred({dst}, dwv); else dwr[{self.off(p['w'] * d['C'])}] = dwv; }} }}")
                    elif not self.dw_edge:
                        L.append(f"        if (act) vred({dst}, dwv); }}")       # shared row: memset by the handler
                    else:
                        L.append(f"        if (act) dwr[{self.off(p['w'] * d['C'])}] = dwv; }}")
                if need_dx and bulk:
                    lo = rng[gi][0]
                    for i in range(p0["d1"]):
                        L.append(f"      sb_[{self.off(p0['xoff'] + i * d['C'] - lo)} + q] = dx{l1}_{i};")
                elif need_dx:
                    xe = xexp() if self.dt == "f32" else ""
                    for i in range(p0["d1"]):
                        cond_r = "act && E < 0" if "r" in xe else "act"          # 'r': the dx red never runs (E >= 0)
                        L.append(f"      if ({cond_r}) vred(dxr + {self.off(p0['xoff'] + i * d['C'])}, dx{l1}_{i});")
            if bulk:
                lo, hi = rng[gi]
                L += ["      rv2_fence_proxy_async();                    // the lanes' smem writes -> visible to the bulk copy",
                      "      __syncwarp();",
                      f"      if (act && q == 0) rv2_bulk_red_add(dx + (size_t)s * {d['XD']} + {lo}, sb_, {(hi - lo) * 4});"]
            if self.sor and sor_defer():
                L.append("      if (act && role_ != 0) {                      // later edge: wait for the first, then add")
                L.append("        rv2_wait_done(fl_);")
                for q_ in grp:
                    L.append(f"        vred(dwr + {self.off(P[q_]['w'] * d['C'])}, dwd{q_});")
                L.append("      }")
            if self.sor:
                hm = "RV2_FULL" if self.LPE == 32 else "(0xffffu << (lane & 16))"
                L += ["      if (act && role_ == 0) {                      // publish: this edge's dw parts are stored",
                      "        __threadfence();",
                      f"        __syncwarp({hm});",
                      "        if (q == 0) rv2_set_done(fl_);",
                      "      }"]
            if self.LPE == 32:
                L.append("      #pragma unroll")
                L.append("      for (int j = 0; j < 16; ++j) ds[j] += __shfl_xor_sync(RV2_FULL, ds[j], 16);")
            L.append(f"      const {S} dsv = reduce_scatter16<{S}>(ds, q & 15);")
            dst = f"dsh + ((size_t){gi} * E + e) * 16" if G > 1 else "dsh + (size_t)e * 16"   # e < E (guard)
            L.append(f"      if (act && q < 16) ({dst})[q] = dsv;")
            L.append("    }")
            if bulk:
                L.append("    if ((threadIdx.x & 15) == 0) rv2_bulk_wait_all();     // smem must outlive the bulk ops")
            L.append("  }")
            w0 += nw
        assert self.gs or w0 * 32 == NT
        if self.pers():
            L += ["  __syncthreads();", "  }"]
        L.append("}")
        return "\n".join(gconst + L)


# ---------------------------------------------------------------------------------------------------- C ABI launchers
# One launcher per kernel, no XLA dependency: all the stream work of one call (memsets, the kernel, the unsegmented-row
# kernels).  Uniform argument lists (EDGE_TP_API.md): every fwd launcher takes uidx (ignored by the plain kernels, may be
# null), every bwd / bwdn launcher takes uidx and dx (dx ignored by bwdn, may be null).  Host checks of sizes / null
# pointers / 16-byte alignment -> RV2C_E* (< 0, nothing launched); else the cudaError_t of the launches (0 = ok).
def _launcher_checks(dims, widx, S, extra_null="", extra_align=""):
    NW, XD = dims["NW"], dims["XD"]
    L = ["  if (!rv2c_size_ok(E) || !rv2c_size_ok(n_seg) || !rv2c_size_ok(n_x) || !rv2c_size_ok(n_w)) return RV2C_ESIZE;"]
    if widx:
        L.append("  if (E > 0 && uidx == nullptr) return RV2C_ENULL;")
    else:
        L.append("  if (n_w != E) return RV2C_ESIZE;                       // plain: one w row per edge")
    L += ["  if ((E > 0 && (snd == nullptr || rcv == nullptr || perm == nullptr || sh == nullptr || e_real == nullptr)) ||",
          "      (n_seg > 0 && (seg_start == nullptr || seg_cnt == nullptr || e_real == nullptr)) ||",
          f"      (n_x > 0 && x == nullptr) || (n_w > 0 && w == nullptr){extra_null}) return RV2C_ENULL;",
          f"  if (!rv2c_aligned16(w, n_w * {NW}) || !rv2c_aligned16(x, n_x * {XD}) || !rv2c_aligned16(sh, E * 16){extra_align})",
          "    return RV2C_EALIGN;"]
    return "\n".join(L)


def _grid(dims, dt):
    """(grid expression, extra kernel argument) of a segment kernel launch: one block per segment, or (BAM_EDGE_TP_PERSIST,
    big f32 kernels) at most G persistent blocks that get the number of segments"""
    G = persist()
    if G > 0 and dt == "f32" and dims["XD"] > 64:
        return f"(unsigned)(n_seg < {G} ? n_seg : {G})", ", (int)n_seg"
    return "(unsigned)n_seg", ""


def _o_names(name, ol):
    return [name] if ol is None else [f"{name}{b}" for b in range(ol["nb"])]


def _o_sizes(dims, ol):
    return [dims["OD"]] if ol is None else list(ol["OB"])


def launcher_fwd(lname, kern, dims, dt, widx, ol=None, geom=None):
    """ol (olayout 'lsplit'): one out array per output degree (out0, out1, ...) instead of out.
    geom: (grid, threads, extra argument) of K.geom (default: one block of NT threads per segment)."""
    S = "float" if dt == "f32" else "double"
    gg, gt, gx = geom or (_grid(dims, dt)[0], NT, _grid(dims, dt)[1])
    outs, osz = _o_names("out", ol), _o_sizes(dims, ol)
    checks = _launcher_checks(dims, widx, S, extra_null="".join(f" || (n_seg > 0 && {o} == nullptr)" for o in outs),
                              extra_align="".join(f" || !rv2c_aligned16({o}, n_seg * {z})" for o, z in zip(outs, osz)))
    u_arg = ", uidx" if widx else ""
    return f"""
extern "C" int {lname}(cudaStream_t st, const {S}* w, long long n_w, const {S}* x, long long n_x, const {S}* sh,
    long long E, const int* snd, const int* rcv, const int* perm, const int* seg_start, const int* seg_cnt, long long n_seg,
    const int* e_real, const int* uidx, {", ".join(f"{S}* {o}" for o in outs)}, {S} scale) {{
  (void)uidx;
{checks}
  if (n_seg == 0) return RV2C_OK;
  {kern}<<<{gg}, {gt}, 0, st>>>(w, x, sh, snd, rcv, perm, seg_start, seg_cnt, e_real{u_arg}, {", ".join(outs)}, scale, E,
      (int)n_x, (int)n_w{gx});
  return (int)cudaGetLastError();
}}
"""


def launcher_bwd(lname, kern, dims, dt, need_dx, ng_part, widx, dw_edge=False, ol=None, pfirst=False, geom=None, sor=None):
    """sor: None, or [bit mask of the w segments of each path group] of the store-or-red instance (_r)."""
    """dw_edge (mixed _m, widx True): dw has E rows (one per edge), plain store, no memset.
    ol (olayout 'lsplit'): one g array per output degree (g0, g1, ...) instead of g."""
    S = "float" if dt == "f32" else "double"
    gg, gt, gx = geom or (_grid(dims, dt)[0], NT, _grid(dims, dt)[1])
    NW, XD, OD = dims["NW"], dims["XD"], dims["OD"]
    gs, gsz = _o_names("g", ol), _o_sizes(dims, ol)
    n_dw = "E" if (widx and dw_edge) else "n_w"              # plain: n_w == E (checked)
    dw_edge = bool(dw_edge) or not widx
    extra_null = ("".join(f" || (n_seg > 0 && {g} == nullptr)" for g in gs)
                  + f" || ({n_dw} > 0 && dw == nullptr) || (E > 0 && dsh == nullptr)"
                  + (" || (n_x > 0 && dx == nullptr)" if need_dx else ""))
    extra_align = (" ||\n      " + " || ".join(f"!rv2c_aligned16({g}, n_seg * {z})" for g, z in zip(gs, gsz))
                   + f" || !rv2c_aligned16(dw, {n_dw} * {NW}) || "
                   f"!rv2c_aligned16(dsh, {ng_part} * E * 16)" + (f" || !rv2c_aligned16(dx, n_x * {XD})" if need_dx else ""))
    checks = _launcher_checks(dims, widx, S, extra_null=extra_null, extra_align=extra_align)
    u_arg = (", uidx" if widx else "") + (", p_rows" if pfirst else "") + (", flg" if sor else "")
    dx_arg = "dx" if need_dx else "nullptr"
    pre = ""
    if sor:
        extra_null += " || (n_w > 0 && flg == nullptr)"
        checks = _launcher_checks(dims, widx, S, extra_null=extra_null, extra_align=extra_align)
        pre += (f"  if (n_w > 0) ce = cudaMemsetAsync(flg, 0, (size_t)n_w * {ng_part} * sizeof(int), st);   "
                "// store-or-red counters per (row, group)\n")
    if pfirst:
        extra_null += " || p_rows == nullptr"
        checks = _launcher_checks(dims, widx, S, extra_null=extra_null, extra_align=extra_align)
        pre += (f"  if (n_w > 0) rv2_zero_first_rows<{S}><<<rv2_rows_grid(n_w), 256, 0, st>>>(dw, p_rows, n_w, {NW});   "
                "// pair rows first: only rows [0, *p_rows) are accumulated\n")
    elif not dw_edge and not sor:
        pre += (f"  if (n_w > 0) ce = cudaMemsetAsync(dw, 0, (size_t)n_w * {NW} * sizeof({S}), st);   "
                "// shared rows: accumulated by vector red\n")
    if need_dx:
        pre += f"  if (ce == cudaSuccess && n_x > 0) ce = cudaMemsetAsync(dx, 0, (size_t)n_x * {XD} * sizeof({S}), st);\n"
    zero_dw = "" if not dw_edge else (f"    rv2_zero_unsegmented<{S}><<<rv2_rows_grid(E), 256, 0, st>>>(dw, perm, seg_start, seg_cnt, "
                               f"(int)n_seg, e_real, E, {NW}, 1, 0);\n")
    post = ""
    if sor:
        mk = ", ".join(str(a) for a in sor) + ", 0" * (4 - len(sor))
        post = (f"  if (ce == cudaSuccess && n_w > 0)   // rows of w that no segment edge wrote (per group): zero\n"
                f"    rv2_zero_unflagged<{S}><<<rv2_rows_grid(n_w), 256, 0, st>>>(dw, flg, n_w, {NW}, {len(sor)}, "
                f"make_int4({mk}), {dims['C']});\n")
    return f"""
extern "C" int {lname}(cudaStream_t st, const {S}* w, long long n_w, const {S}* x, long long n_x, const {S}* sh,
    long long E, const int* snd, const int* rcv, const int* perm, const int* seg_start, const int* seg_cnt, long long n_seg,
    const int* e_real, const int* uidx{", const int* p_rows" if pfirst else ""}{", int* flg" if sor else ""}, {", ".join(f"const {S}* {g}" for g in gs)}, {S}* dw, {S}* dx, {S}* dsh, {S} scale) {{
  (void)uidx; (void)dx;
{checks}
  cudaError_t ce = cudaSuccess;
{pre}  if (ce != cudaSuccess) return (int)ce;
  if (n_seg > 0)
    {kern}<<<{gg}, {gt}, 0, st>>>(w, x, sh, snd, rcv, perm, seg_start, seg_cnt, e_real{u_arg}, {", ".join(gs)}, dw,
        {dx_arg}, dsh, scale, E, (int)n_x, (int)n_w{gx});
  if (E > 0) {{      // rows of the edges in no segment (padding, receiver out of range): exactly zero
{zero_dw}    rv2_zero_unsegmented<{S}><<<rv2_rows_grid(E), 256, 0, st>>>(dsh, perm, seg_start, seg_cnt, (int)n_seg, e_real, E,
        16, {ng_part}, E * 16);
  }}
{post}  return (int)cudaGetLastError();
}}
"""


# ---------------------------------------------------------------------------------------------------- FFI handlers
def _common_checks(dims, widx):
    NW, XD = dims["NW"], dims["XD"]
    L = [f'  RV2_REQUIRE(rv2_rank2(w, {NW}), "w must be [rows, {NW}]");',
         f'  RV2_REQUIRE(rv2_rank2(x, {XD}), "x must be [N, {XD}]");',
         '  RV2_REQUIRE(rv2_rank2(sh, 16), "sh must be [E, 16]");',
         "  const int64_t E = rv2_dim0(sh);",
         '  RV2_REQUIRE((int64_t)snd.element_count() == E, "senders must have E = len(sh) entries");',
         '  RV2_REQUIRE((int64_t)rcv.element_count() == E, "receivers must have E = len(sh) entries");',
         '  RV2_REQUIRE((int64_t)perm.element_count() == E, "perm must have E entries (segments of another edge bucket?)");',
         "  const int64_t n_seg = (int64_t)seg_start.element_count();",
         '  RV2_REQUIRE((int64_t)seg_cnt.element_count() == n_seg, "seg_start / seg_cnt must have the same length (n_out)");',
         '  RV2_REQUIRE(e_real.element_count() == 1, "e_real must have one entry");',
         '  RV2_REQUIRE(E < INT_MAX && n_seg < INT_MAX && rv2_dim0(x) < INT_MAX && rv2_dim0(w) < INT_MAX, '
         '"sizes beyond the int32 index range");',
         '  RV2_REQUIRE(rv2_aligned16(w.typed_data(), w.element_count()) && rv2_aligned16(x.typed_data(), x.element_count()) && '
         'rv2_aligned16(sh.typed_data(), sh.element_count()), "w / x / sh must be 16-byte aligned");']
    if widx:
        L.append('  RV2_REQUIRE((int64_t)uidx.element_count() == E, "weight_index must have E entries");')
    else:
        L.append('  RV2_REQUIRE(rv2_dim0(w) == E, "w must have one row per edge (no weight_index)");')
    return L


_IDX_ARGS = ("ffi::Buffer<ffi::S32> snd, ffi::Buffer<ffi::S32> rcv, ffi::Buffer<ffi::S32> perm, "
             "ffi::Buffer<ffi::S32> seg_start, ffi::Buffer<ffi::S32> seg_cnt, ffi::Buffer<ffi::S32> e_real")
_IDX_BIND = ".Arg<ffi::Buffer<ffi::S32>>()" * 6
_IDX_PTRS = ("snd.typed_data(), rcv.typed_data(), perm.typed_data(), seg_start.typed_data(), seg_cnt.typed_data(), n_seg, "
             "e_real.typed_data()")


def ffi_fwd(target, lname, dims, dt, widx, ol=None):
    DT, S = ("ffi::F32", "float") if dt == "f32" else ("ffi::F64", "double")
    u_arg = ", ffi::Buffer<ffi::S32> uidx" if widx else ""
    u_ptr = "uidx.typed_data()" if widx else "nullptr"
    u_bind = ".Arg<ffi::Buffer<ffi::S32>>()" if widx else ""
    checks = "\n".join(_common_checks(dims, widx))
    outs, osz = _o_names("out", ol), _o_sizes(dims, ol)
    ochk = "\n".join(
        f'  RV2_REQUIRE(rv2_rank2(*{o}, {z}) && rv2_dim0(*{o}) == n_seg, "{o} must be [n_seg, {z}]");\n'
        f'  RV2_REQUIRE(rv2_aligned16({o}->typed_data(), {o}->element_count()), "{o} must be 16-byte aligned");'
        for o, z in zip(outs, osz))
    return f"""
static ffi::Error {target}_impl(cudaStream_t st, ffi::Buffer<{DT}> w, ffi::Buffer<{DT}> x, ffi::Buffer<{DT}> sh,
    {_IDX_ARGS}{u_arg}, {S} scale, {", ".join(f"ffi::ResultBuffer<{DT}> {o}" for o in outs)}) {{
{checks}
{ochk}
  return rv2_ffi_status({lname}(st, w.typed_data(), rv2_dim0(w), x.typed_data(), rv2_dim0(x), sh.typed_data(), E,
      {_IDX_PTRS}, {u_ptr}, {", ".join(f"{o}->typed_data()" for o in outs)}, scale), "{target}");
}}
XLA_FFI_DEFINE_HANDLER_SYMBOL({target}, {target}_impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<{DT}>>().Arg<ffi::Buffer<{DT}>>().Arg<ffi::Buffer<{DT}>>()
        {_IDX_BIND}{u_bind}
        .Attr<{S}>("scale"){"".join(f".Ret<ffi::Buffer<{DT}>>()" for _ in outs)},
    {{ffi::Traits::kCmdBufferCompatible}});
"""


def ffi_bwd(target, lname, dims, dt, need_dx, ng_part, widx, dw_edge=False, ol=None, pfirst=False, sor=False):
    DT, S = ("ffi::F32", "float") if dt == "f32" else ("ffi::F64", "double")
    gs, gsz = _o_names("g", ol), _o_sizes(dims, ol)
    gchk = "\n".join(
        f'  RV2_REQUIRE(rv2_rank2({g}, {z}) && rv2_dim0({g}) == n_seg, "{g} must be [n_seg, {z}]");\n'
        f'  RV2_REQUIRE(rv2_aligned16({g}.typed_data(), {g}.element_count()), "{g} must be 16-byte aligned");'
        for g, z in zip(gs, gsz))
    dx_ret = f", ffi::ResultBuffer<{DT}> dx" if need_dx else ""
    dx_ptr = "dx->typed_data()" if need_dx else "nullptr"
    ret_dx = f".Ret<ffi::Buffer<{DT}>>()" if need_dx else ""
    u_arg = ", ffi::Buffer<ffi::S32> uidx" if widx else ""
    u_ptr = "uidx.typed_data()" if widx else "nullptr"
    u_bind = ".Arg<ffi::Buffer<ffi::S32>>()" if widx else ""
    checks = "\n".join(_common_checks(dims, widx))
    if pfirst:
        u_arg += ", ffi::Buffer<ffi::S32> p_rows"
        u_ptr += ", p_rows.typed_data()"
        u_bind += ".Arg<ffi::Buffer<ffi::S32>>()"
        checks += '\n  RV2_REQUIRE(p_rows.element_count() == 1, "p_rows must have one entry");'
    flg_ret, flg_bind = "", ""
    if sor:            # the counters: one more result buffer [rows of w * groups] int32 (scratch, the caller ignores it)
        u_ptr += ", flg->typed_data()"
        flg_ret, flg_bind = ", ffi::ResultBuffer<ffi::S32> flg", ".Ret<ffi::Buffer<ffi::S32>>()"
        checks += f'\n  RV2_REQUIRE((int64_t)flg->element_count() == rv2_dim0(w) * {ng_part}, "flg must have rows of w x {ng_part} entries");'
    if dw_edge and widx:
        dw_check = (f'  RV2_REQUIRE(rv2_rank2(*dw, {dims["NW"]}) && rv2_dim0(*dw) == E, '
                    f'"dw must be [E, {dims["NW"]}] (mixed: one row per edge)");')
    else:
        dw_check = (f'  RV2_REQUIRE(rv2_rank2(*dw, {dims["NW"]}) && rv2_dim0(*dw) == rv2_dim0(w), '
                    '"dw must have the shape of w");')
    dx_checks = ""
    if need_dx:
        dx_checks = (f'  RV2_REQUIRE(rv2_rank2(*dx, {dims["XD"]}) && rv2_dim0(*dx) == rv2_dim0(x), "dx must have the shape of x");\n'
                     '  RV2_REQUIRE(rv2_aligned16(dx->typed_data(), dx->element_count()), "dx must be 16-byte aligned");\n')
    return f"""
static ffi::Error {target}_impl(cudaStream_t st, ffi::Buffer<{DT}> w, ffi::Buffer<{DT}> x, ffi::Buffer<{DT}> sh,
    {_IDX_ARGS}{u_arg}, {", ".join(f"ffi::Buffer<{DT}> {g}" for g in gs)}, {S} scale,
    ffi::ResultBuffer<{DT}> dw{dx_ret}, ffi::ResultBuffer<{DT}> dsh{flg_ret}) {{
{checks}
{gchk}
{dw_check}
  RV2_REQUIRE((int64_t)dsh->element_count() == (int64_t){ng_part} * E * 16, "dsh must be [{ng_part}, E, 16]");
  RV2_REQUIRE(rv2_aligned16(dw->typed_data(), dw->element_count()) &&
              rv2_aligned16(dsh->typed_data(), dsh->element_count()), "dw / dsh must be 16-byte aligned");
{dx_checks}  return rv2_ffi_status({lname}(st, w.typed_data(), rv2_dim0(w), x.typed_data(), rv2_dim0(x), sh.typed_data(), E,
      {_IDX_PTRS}, {u_ptr}, {", ".join(f"{g}.typed_data()" for g in gs)}, dw->typed_data(), {dx_ptr}, dsh->typed_data(), scale), "{target}");
}}
XLA_FFI_DEFINE_HANDLER_SYMBOL({target}, {target}_impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<{DT}>>().Arg<ffi::Buffer<{DT}>>().Arg<ffi::Buffer<{DT}>>()
        {_IDX_BIND}{u_bind}
        {"".join(f".Arg<ffi::Buffer<{DT}>>()" for _ in gs)}
        .Attr<{S}>("scale").Ret<ffi::Buffer<{DT}>>(){ret_dx}.Ret<ffi::Buffer<{DT}>>(){flg_bind},
    {{ffi::Traits::kCmdBufferCompatible}});
"""


def launcher_bwd_split(lname, kern, dims, dt, need_dx, ng_part, ol=None, geom=None):
    """'split' backward (impl_jax5 93, BAM_EDGE_TP_U_BWD=split): two passes of the _p kernel `kern` over two segment sets
    of ONE edge list -- set 1: the first segment edge of every shared row (plain store: *p_store == 0), set 2: the other
    segment edges (vector red: *p_red >= rows of w).  No memset of dw and no red for the rows with one edge; a row with two
    edges costs one store + one red (pfirst: zero + two reds).  pp = [z_rows, p_store = 0, p_red = rows of w]: rows
    [0, z_rows) have no segment edge (the caller numbers them first) and are zeroed here.  dsh: the unsegmented-row kernel
    of set 1 runs between the passes (it zeroes every edge outside set 1; pass 2 then writes its edges)."""
    S = "float" if dt == "f32" else "double"
    gg, gt, gx = geom or (_grid(dims, dt)[0], NT, _grid(dims, dt)[1])
    NW, XD = dims["NW"], dims["XD"]
    gs, gsz = _o_names("g", ol), _o_sizes(dims, ol)
    extra_null = ("".join(f" || (n_seg > 0 && {g} == nullptr)" for g in gs)
                  + " || (n_w > 0 && dw == nullptr) || (E > 0 && dsh == nullptr) || pp == nullptr"
                  + " || (E > 0 && perm2 == nullptr) || (n_seg > 0 && (seg_start2 == nullptr || seg_cnt2 == nullptr))"
                  + (" || (n_x > 0 && dx == nullptr)" if need_dx else ""))
    extra_align = (" ||\n      " + " || ".join(f"!rv2c_aligned16({g}, n_seg * {z})" for g, z in zip(gs, gsz))
                   + f" || !rv2c_aligned16(dw, n_w * {NW}) || "
                   f"!rv2c_aligned16(dsh, {ng_part} * E * 16)" + (f" || !rv2c_aligned16(dx, n_x * {XD})" if need_dx else ""))
    checks = _launcher_checks(dims, True, S, extra_null=extra_null, extra_align=extra_align)
    dx_arg = "dx" if need_dx else "nullptr"
    pre = ""
    if need_dx:
        pre = f"  if (n_x > 0) ce = cudaMemsetAsync(dx, 0, (size_t)n_x * {XD} * sizeof({S}), st);\n"
    return f"""
extern "C" int {lname}(cudaStream_t st, const {S}* w, long long n_w, const {S}* x, long long n_x, const {S}* sh,
    long long E, const int* snd, const int* rcv, const int* perm, const int* seg_start, const int* seg_cnt, long long n_seg,
    const int* e_real, const int* uidx, const int* perm2, const int* seg_start2, const int* seg_cnt2, const int* pp,
    {", ".join(f"const {S}* {g}" for g in gs)}, {S}* dw, {S}* dx, {S}* dsh, {S} scale) {{
  (void)dx;
{checks}
  cudaError_t ce = cudaSuccess;
  if (n_w > 0) rv2_zero_first_rows<{S}><<<rv2_rows_grid(n_w), 256, 0, st>>>(dw, pp, n_w, {NW});   // rows no segment edge writes
{pre}  if (ce != cudaSuccess) return (int)ce;
  if (n_seg > 0)       // pass 1: the first edge of every row, plain store (pp[1] == 0)
    {kern}<<<{gg}, {gt}, 0, st>>>(w, x, sh, snd, rcv, perm, seg_start, seg_cnt, e_real, uidx, pp + 1, {", ".join(gs)}, dw,
        {dx_arg}, dsh, scale, E, (int)n_x, (int)n_w{gx});
  if (E > 0)           // dsh rows of every edge outside set 1 (padding, unsegmented, set 2): zero
    rv2_zero_unsegmented<{S}><<<rv2_rows_grid(E), 256, 0, st>>>(dsh, perm, seg_start, seg_cnt, (int)n_seg, e_real, E,
        16, {ng_part}, E * 16);
  if (n_seg > 0)       // pass 2: the other edges, vector red into the stored rows (pp[2] >= n_w)
    {kern}<<<{gg}, {gt}, 0, st>>>(w, x, sh, snd, rcv, perm2, seg_start2, seg_cnt2, e_real, uidx, pp + 2, {", ".join(gs)}, dw,
        {dx_arg}, dsh, scale, E, (int)n_x, (int)n_w{gx});
  return (int)cudaGetLastError();
}}
"""


def ffi_bwd_split(target, lname, dims, dt, need_dx, ng_part, ol=None):
    DT, S = ("ffi::F32", "float") if dt == "f32" else ("ffi::F64", "double")
    gs, gsz = _o_names("g", ol), _o_sizes(dims, ol)
    gchk = "\n".join(
        f'  RV2_REQUIRE(rv2_rank2({g}, {z}) && rv2_dim0({g}) == n_seg, "{g} must be [n_seg, {z}]");\n'
        f'  RV2_REQUIRE(rv2_aligned16({g}.typed_data(), {g}.element_count()), "{g} must be 16-byte aligned");'
        for g, z in zip(gs, gsz))
    dx_ret = f", ffi::ResultBuffer<{DT}> dx" if need_dx else ""
    dx_ptr = "dx->typed_data()" if need_dx else "nullptr"
    ret_dx = f".Ret<ffi::Buffer<{DT}>>()" if need_dx else ""
    checks = "\n".join(_common_checks(dims, True))
    dx_checks = ""
    if need_dx:
        dx_checks = (f'  RV2_REQUIRE(rv2_rank2(*dx, {dims["XD"]}) && rv2_dim0(*dx) == rv2_dim0(x), "dx must have the shape of x");\n'
                     '  RV2_REQUIRE(rv2_aligned16(dx->typed_data(), dx->element_count()), "dx must be 16-byte aligned");\n')
    return f"""
static ffi::Error {target}_impl(cudaStream_t st, ffi::Buffer<{DT}> w, ffi::Buffer<{DT}> x, ffi::Buffer<{DT}> sh,
    {_IDX_ARGS}, ffi::Buffer<ffi::S32> uidx, ffi::Buffer<ffi::S32> perm2, ffi::Buffer<ffi::S32> seg_start2,
    ffi::Buffer<ffi::S32> seg_cnt2, ffi::Buffer<ffi::S32> pp, {", ".join(f"ffi::Buffer<{DT}> {g}" for g in gs)}, {S} scale,
    ffi::ResultBuffer<{DT}> dw{dx_ret}, ffi::ResultBuffer<{DT}> dsh) {{
{checks}
  RV2_REQUIRE((int64_t)perm2.element_count() == E, "perm2 must have E entries");
  RV2_REQUIRE((int64_t)seg_start2.element_count() == n_seg && (int64_t)seg_cnt2.element_count() == n_seg,
              "seg_start2 / seg_cnt2 must have n_seg entries");
  RV2_REQUIRE(pp.element_count() == 3, "pp must have three entries (z_rows, 0, rows of w)");
{gchk}
  RV2_REQUIRE(rv2_rank2(*dw, {dims["NW"]}) && rv2_dim0(*dw) == rv2_dim0(w), "dw must have the shape of w");
  RV2_REQUIRE((int64_t)dsh->element_count() == (int64_t){ng_part} * E * 16, "dsh must be [{ng_part}, E, 16]");
  RV2_REQUIRE(rv2_aligned16(dw->typed_data(), dw->element_count()) &&
              rv2_aligned16(dsh->typed_data(), dsh->element_count()), "dw / dsh must be 16-byte aligned");
{dx_checks}  return rv2_ffi_status({lname}(st, w.typed_data(), rv2_dim0(w), x.typed_data(), rv2_dim0(x), sh.typed_data(), E,
      {_IDX_PTRS}, uidx.typed_data(), perm2.typed_data(), seg_start2.typed_data(), seg_cnt2.typed_data(), pp.typed_data(),
      {", ".join(f"{g}.typed_data()" for g in gs)}, dw->typed_data(), {dx_ptr}, dsh->typed_data(), scale), "{target}");
}}
XLA_FFI_DEFINE_HANDLER_SYMBOL({target}, {target}_impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<{DT}>>().Arg<ffi::Buffer<{DT}>>().Arg<ffi::Buffer<{DT}>>()
        {_IDX_BIND}{".Arg<ffi::Buffer<ffi::S32>>()" * 5}
        {"".join(f".Arg<ffi::Buffer<{DT}>>()" for _ in gs)}
        .Attr<{S}>("scale").Ret<ffi::Buffer<{DT}>>(){ret_dx}.Ret<ffi::Buffer<{DT}>>(),
    {{ffi::Traits::kCmdBufferCompatible}});
"""


def plan(kind, paths):
    """-> {dt: {"fwd": (variant, groups, nws, minb), "bwd": (variant, groups, nws, minb, g_mode)}} (the adopted set)."""
    if kind == "l0":
        allp = sorted(range(len(paths)), key=lambda q: (paths[q]["x"], q))
        g8 = ([allp], [8])
        g42 = ([[q] for q in allp], [2] * len(allp))         # f64: smem of the 8-warp reduction > 48 KB -> 4 groups x 2 warps
        assert sum(g42[1]) == 8, g42
        return {"f32": {"fwd": ("L0",) + g8 + (2,), "bwd": ("L0",) + g8 + (2, "reg")},
                "f64": {"fwd": ("L0",) + g42 + (1,), "bwd": ("L0",) + g8 + (1, "gmem")}}
    byl1 = lambda ls: sorted([q for q in range(len(paths)) if paths[q]["x"] in ls], key=lambda q: (paths[q]["x"], q))
    gB = ([byl1({0, 1}), byl1({2}), byl1({3})], [2, 3, 3])
    gA, _ = lpt(paths, 8, COST_FWD)
    fv, _pf, fmin, _ge, bmin = plan_knobs()[:5]
    fwd32 = ("B",) + gB + (1,)
    if fv == "C8" and len(paths) == 23 and [len(byl1({l})) for l in range(4)] == [4, 6, 7, 6]:
        # C8 (impl_jax5 93 experiment): 8 path groups of ONE warp each, every warp walks all edges of the segment (two at a
        # time); grouped by the l1 block of x (a warp loads the x components of its own paths only), <= 25 accumulators
        # per thread (2 blocks / SM without spilling), costs 222 .. 285 (mean 249)
        g8 = [[0, 1, 2, 3, 4, 5, 6], [7, 8, 9], [13, 16], [14, 15], [10, 11, 12], [20, 21], [17, 22], [18, 19]]
        assert sorted(q for g in g8 for q in g) == list(range(23))
        fwd32 = ("C8", g8, [1] * 8, 2)
    if fmin:
        fwd32 = fwd32[:3] + (fmin,)
    if fwd32[3] != 1 and fwd32[0] == "B":
        fwd32 = ("B" + str(fwd32[3]) + "f",) + fwd32[1:]
    bwd32 = ("B2",) + gB + (2, "smem")
    if bmin and bmin != 2:
        bwd32 = ("B" + str(bmin),) + gB + (bmin, "smem")
    f64 = {"fwd": ("A", gA, [1] * 8, 1), "bwd": ("B",) + gB + (1, "gmem")}
    gsp = gsplit()
    if gsp:        # impl_jax7: one block per (segment, group); variant names carry the warps per block (K.gs)
        fw, fm, bw, bm = gsp
        fg = gsplit_fgroups()
        if fg == "l4" and len(paths) == 23:          # forward groups = the four l1 blocks (accumulators 16 / 24 / 31 / 28)
            fwd32 = ("L4",) + ([byl1({0}), byl1({1}), byl1({2}), byl1({3})], [1] * 4) + fwd32[3:]
        elif fg == "c8" and len(paths) == 23:        # the C8 path groups (<= 25 accumulators)
            fwd32 = ("C8", [[0, 1, 2, 3, 4, 5, 6], [7, 8, 9], [13, 16], [14, 15], [10, 11, 12], [20, 21], [17, 22], [18, 19]],
                     [1] * 8) + fwd32[3:]
        fwd32 = ("G" + str(fw) + fwd32[0],) + (fwd32[1], [fw] * len(fwd32[1]), fm)
        bwd32 = ("G" + str(bw) + bwd32[0],) + (bwd32[1], [bw] * len(bwd32[1]), bm, bwd32[4])
        f64 = {"fwd": ("G" + str(fw) + "A", gA, [fw] * 8, 1), "bwd": ("G" + str(bw) + "B",) + (gB[0], [bw] * 3, 1, "gmem")}
    return {"f32": {"fwd": fwd32, "bwd": bwd32}, "f64": f64}


def gsplit():
    """BAM_EDGE_TP_GSPLIT (impl_jax7; read when a library is BUILT, part of its hash): 'fw:fm:bw:bm' (default 2:4:2:6) --
    the big kernels launch one block per (segment, path group) with fw (forward) / bw (backward) warps and
    __launch_bounds__ minimum blocks per SM fm / bm (f32; the f64 instances use the same warps, 1 block / SM);
    '0' or '' = off (one block per segment holding all groups, edge_tp-8).
    -> None or (fw, fm, bw, bm)."""
    v = os.environ.get("BAM_EDGE_TP_GSPLIT", GSPLIT_DEFAULT).strip()
    if not v or v == "0":
        return None
    try:
        t = tuple(int(a) for a in v.split(":"))
        assert len(t) == 4 and 1 <= t[0] <= 8 and 1 <= t[2] <= 8 and 1 <= t[1] <= 32 and 1 <= t[3] <= 32
    except (ValueError, AssertionError):
        raise ValueError(f"BAM_EDGE_TP_GSPLIT must be 'fw:fm:bw:bm' (warps 1..8, blocks / SM 1..32), got {v!r}")
    if persist():
        raise ValueError("BAM_EDGE_TP_GSPLIT and BAM_EDGE_TP_PERSIST are exclusive")
    return t


GSPLIT_DEFAULT = "2:4:2:6"     # impl_jax7 (kbench jobs 22516 / 22531): fwd -7 % (water 12,000) / -15 % (LPSC 17,836) per call,
#                                bwd -11 .. -20 %; '0' = the edge_tp-8 one-block-per-segment kernels


def sor_defer() -> bool:
    """BAM_EDGE_TP_SOR_DEFER=1 (impl_jax7; build time, in the hash): in the store-or-red (_r) backward the later edges of a
    row keep their dw parts in registers and wait / add after the path loop (less waiting, more registers)."""
    return (os.environ.get("BAM_EDGE_TP_SOR_DEFER", "0") or "0").strip() == "1"


def dxbulk() -> bool:
    """BAM_EDGE_TP_DXBULK=1 (impl_jax7; build time, in the hash): f32 backward kernels add the dx row part of an edge by a
    TMA bulk reduction from shared memory (K.bwd) instead of vector reds.  Default 0."""
    v = (os.environ.get("BAM_EDGE_TP_DXBULK", "0") or "0").strip() == "1"
    if v and not gsplit():
        raise ValueError("BAM_EDGE_TP_DXBULK=1 needs BAM_EDGE_TP_GSPLIT (the staging buffers of 8 warps exceed 48 KB of "
                         "static shared memory)")
    return v


def xexp() -> str:
    """BAM_EDGE_TP_XEXP (impl_jax7 TIMING EXPERIMENTS ONLY -- the results are wrong): letters of the f32 backward parts
    left out: d (the dsh products: vdot + ds FMAs), h (h, dw, dx products), r (the dx vector reds).  Default ''."""
    v = (os.environ.get("BAM_EDGE_TP_XEXP", "") or "").strip().lower()
    if set(v) - set("dhr"):
        raise ValueError("BAM_EDGE_TP_XEXP: letters of d, h, r")
    return "".join(sorted(set(v)))


def gsplit_fgroups() -> str:
    """BAM_EDGE_TP_GSPLIT_FG (impl_jax7, with BAM_EDGE_TP_GSPLIT; build time, in the hash): path groups of the split big
    forward kernels -- l1 (default: the B groups {0, 1} / {2} / {3} by the l1 block of x), l4 (one group per l1 block),
    c8 (the eight C8 groups)."""
    v = (os.environ.get("BAM_EDGE_TP_GSPLIT_FG", "l1") or "l1").strip().lower()
    if v not in ("l1", "l4", "c8"):
        raise ValueError(f"BAM_EDGE_TP_GSPLIT_FG must be l1, l4 or c8, got {v!r}")
    return v


def plan_knobs():
    """Experiment knobs of the big f32 kernels (impl_jax5 93; part of the library hash; defaults = the adopted plan):
    BAM_EDGE_TP_FWD_PLAN=B|C8, BAM_EDGE_TP_FWD_MINB=<blocks / SM of __launch_bounds__, 0 = the plan's>,
    BAM_EDGE_TP_BWD_MINB=<blocks / SM, 0 = 2>.  -> (fwd plan, None, fwd minb, None, bwd minb)."""
    fv = (os.environ.get("BAM_EDGE_TP_FWD_PLAN", FWD_PLAN_DEFAULT) or FWD_PLAN_DEFAULT).strip()
    if fv not in ("B", "C8"):
        raise ValueError(f"BAM_EDGE_TP_FWD_PLAN must be B or C8, got {fv!r}")
    fmin = int(os.environ.get("BAM_EDGE_TP_FWD_MINB", str(FWD_MINB_DEFAULT)) or FWD_MINB_DEFAULT)
    bmin = int(os.environ.get("BAM_EDGE_TP_BWD_MINB", str(BWD_MINB_DEFAULT)) or BWD_MINB_DEFAULT)
    if not (0 <= fmin <= 4 and 0 <= bmin <= 4):
        raise ValueError("BAM_EDGE_TP_FWD_MINB / BAM_EDGE_TP_BWD_MINB must be 0 .. 4")
    pm = prefetch_mode()
    return (fv, [pm, prefetch_dist(), prefetch_what("fwd"), prefetch_what("bwd"), prefetch_first()] if pm else 0, fmin,
            [(1 if g_early() else 0) + (2 if ptab() else 0) + (4 if g_batch() else 0), pf_ahead(), pf_seg(), pf_cur(), persist()]
            if (g_early() or ptab() or pf_ahead() or pf_seg() or g_batch() or pf_cur() or persist()) else None,
            bmin) + ((list(gsplit()) + [gsplit_fgroups()],) if gsplit() else ()) + (("XEXP-" + xexp(),) if xexp() else ()) \
        + (("DXBULK",) if dxbulk() else ()) + (("SOR_DEFER",) if sor_defer() else ())


def prefetch_mode() -> int:
    """BAM_EDGE_TP_PREFETCH (impl_jax5 93 experiment, f32 kernels, staged segments): 0 off (default); 1: the w / x / sh
    rows of the NEXT iteration's edges are prefetched (PTX prefetch.global.L1) at the start of an iteration; 2: the same
    by a discarded one-float load per 256 bytes (a real load: brings the lines to the SM's L1); 3 / 4: as 1 / 2 in the
    forward kernels only; 5 / 6: in the backward kernels only."""
    m = int(os.environ.get("BAM_EDGE_TP_PREFETCH", str(PREFETCH_DEFAULT)) or PREFETCH_DEFAULT)
    if not 0 <= m <= 6:
        raise ValueError("BAM_EDGE_TP_PREFETCH must be 0 .. 6")
    return m


PREFETCH_DEFAULT = 3          # impl_jax5 93 (jobs 22444 / 22449): PTX prefetch in the big f32 FORWARD kernels (-14 % water
#                               12,000, -18 % LPSC 17,836 per call); every backward variant measured was slower or equal


def prefetch_dist() -> int:
    """BAM_EDGE_TP_PF_DIST: how many iterations ahead the prefetch looks (default 1)."""
    v = int(os.environ.get("BAM_EDGE_TP_PF_DIST", str(PF_DIST_DEFAULT)) or PF_DIST_DEFAULT)
    if not 1 <= v <= 4:
        raise ValueError("BAM_EDGE_TP_PF_DIST must be 1 .. 4")
    return v


def prefetch_what(kind: str) -> str:
    """BAM_EDGE_TP_PF_FWD / BAM_EDGE_TP_PF_BWD: which rows are prefetched -- letters of 's' (sh), 'x', 'w' (default all)."""
    dflt = PF_FWD_DEFAULT if kind == "fwd" else PF_BWD_DEFAULT
    v = (os.environ.get("BAM_EDGE_TP_PF_FWD" if kind == "fwd" else "BAM_EDGE_TP_PF_BWD", dflt) or dflt).strip().lower()
    if not v or set(v) - set("sxw"):
        raise ValueError("BAM_EDGE_TP_PF_FWD / BAM_EDGE_TP_PF_BWD: letters of s, x, w")
    return "".join(sorted(set(v)))


PF_DIST_DEFAULT, PF_FWD_DEFAULT, PF_BWD_DEFAULT = 1, "sxw", "sxw"


def prefetch_first() -> bool:
    """BAM_EDGE_TP_PF_FIRST=1: also prefetch the rows of the segment's first edges right after the prologue."""
    return (os.environ.get("BAM_EDGE_TP_PF_FIRST", PF_FIRST_DEFAULT) or PF_FIRST_DEFAULT).strip() == "1"


PF_FIRST_DEFAULT = "0"


def ptab() -> bool:
    """BAM_EDGE_TP_PTAB=1 (impl_jax5 93): the kernels read senders / receivers / weight_index at the segment POSITION
    (arrays gathered by perm in the graph: snd[perm], rcv[perm], uidx[perm]) instead of at the edge index: one dependent
    load round less in every block's prologue (perm and the three index arrays arrive together)."""
    return (os.environ.get("BAM_EDGE_TP_PTAB", PTAB_DEFAULT) or PTAB_DEFAULT).strip() == "1"


PTAB_DEFAULT = "0"


def pf_cur() -> str:
    """BAM_EDGE_TP_PF_CUR: letters f (forward) / b (backward) -- see K.prefetch_cur (default: none)."""
    v = (os.environ.get("BAM_EDGE_TP_PF_CUR", PF_CUR_DEFAULT) or "").strip().lower()
    if set(v) - set("fb"):
        raise ValueError("BAM_EDGE_TP_PF_CUR: letters of f, b")
    return "".join(sorted(set(v)))


PF_CUR_DEFAULT = ""


def pf_seg() -> str:
    """BAM_EDGE_TP_PF_SEG: letters of w, x, s -- rows prefetched (L2) for every edge of the segment in the guard pass
    (default: none)."""
    v = (os.environ.get("BAM_EDGE_TP_PF_SEG", PF_SEG_DEFAULT) or "").strip().lower()
    if set(v) - set("sxw"):
        raise ValueError("BAM_EDGE_TP_PF_SEG: letters of s, x, w")
    return "".join(sorted(set(v)))


PF_SEG_DEFAULT = ""


def pf_ahead() -> int:
    """BAM_EDGE_TP_PF_AHEAD=K: see K.ahead (0 = off)."""
    v = int(os.environ.get("BAM_EDGE_TP_PF_AHEAD", str(PF_AHEAD_DEFAULT)) or PF_AHEAD_DEFAULT)
    if not 0 <= v <= 4096:
        raise ValueError("BAM_EDGE_TP_PF_AHEAD must be 0 .. 4096")
    return v


PF_AHEAD_DEFAULT = 0


def persist() -> int:
    """BAM_EDGE_TP_PERSIST=G (impl_jax5 93 experiment; 0 = off): the big f32 kernels are launched with at most G blocks;
    block b walks the segments b, b + G, b + 2 G, ... (one __syncthreads between segments) instead of one block per
    segment -- no block launch per segment."""
    v = int(os.environ.get("BAM_EDGE_TP_PERSIST", str(PERSIST_DEFAULT)) or PERSIST_DEFAULT)
    if not 0 <= v <= 65536:
        raise ValueError("BAM_EDGE_TP_PERSIST must be 0 .. 65536")
    return v


PERSIST_DEFAULT = 0


def g_batch() -> bool:
    """BAM_EDGE_TP_G_BATCH=1: f32 bwd kernels load the whole cotangent row in one round (see K.bwd)."""
    return (os.environ.get("BAM_EDGE_TP_G_BATCH", G_BATCH_DEFAULT) or G_BATCH_DEFAULT).strip() == "1"


G_BATCH_DEFAULT = "0"


def g_early() -> bool:
    """BAM_EDGE_TP_G_EARLY=1: f32 bwd kernels stage the cotangent row before the guard prologue (see K.bwd)."""
    return (os.environ.get("BAM_EDGE_TP_G_EARLY", G_EARLY_DEFAULT) or G_EARLY_DEFAULT).strip() == "1"


G_EARLY_DEFAULT = "0"


FWD_PLAN_DEFAULT, FWD_MINB_DEFAULT, BWD_MINB_DEFAULT = "B", 0, 0


def descriptor_digest(dims, paths):
    """sha1 of the descriptor as the kernels see it (dims + paths with their nonzero coefficients): two environments
    (e.g. cuequivariance versions) generate the same kernels / the same w layout iff the digests agree."""
    return hashlib.sha1(json.dumps({"dims": dims, "paths": paths}, sort_keys=True).encode()).hexdigest()[:12]


def source_hash(key, dims, paths, toolchain="", olay="seg"):
    """Hash of everything the generated library depends on: the descriptor, this generator, the C++ headers and the
    toolchain tag of build.py (compiler flags, jaxlib version = FFI headers or "no-ffi"; the nvcc version is checked on a
    cache hit)."""
    h = hashlib.sha1()
    h.update(json.dumps({"key": list(key), "dims": dims, "paths": paths, "CH": CH, "NT": NT, "v": GEN_VERSION,
                         "abi": RV2C_ABI, "toolchain": toolchain, "olay": olay, "plan": list(plan_knobs())},
                        sort_keys=True).encode())
    for f in ("gen.py", "common.cuh", "ffi_shim.h"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:12]


def generate(irreps_in, sh_irreps, irreps_out, out_dir, toolchain="", olay="seg"):
    """-> (path of edge_tp_<hash>.cu, spec dict).  spec['targets'][dt]['plain' | 'widx'] = {fwd, bwd, bwdn: XLA FFI
    target name}, spec['targets'][dt]['mixed'] = {bwd, bwdn} (forward: the widx one),
    spec['launchers'][dt]['plain' | 'widx' | 'mixed'] = the same for the C ABI launchers,
    spec['ng_part'][dt] = number of dsh partials of the bwd kernels, spec['error_string'] / spec['abi_version'] =
    symbol names of the helpers.  The XLA FFI handlers are inside #ifndef RV2_NO_XLA_FFI (compile with -DRV2_NO_XLA_FFI
    for a library without them: kernels + launchers only, no jaxlib headers).  toolchain: see source_hash."""
    key = (str(irreps_in), str(sh_irreps), str(irreps_out))
    dims, paths, kind = descriptor(*key)
    h = source_hash(key, dims, paths, toolchain, olay)
    ol = olayout(dims, paths, kind, olay)
    src = ["// generated by race_v2/kernels/edge_tp/gen.py -- do not edit (API: EDGE_TP_API.md)",
           f"// descriptor {key[0]} x {key[1]} -> {key[2]}, digest {descriptor_digest(dims, paths)}, {GEN_VERSION}, "
           f"launcher ABI {RV2C_ABI}",
           ("#define RV2_PF_TOUCH 1" if prefetch_mode() in (2, 4, 6) else ("#define RV2_PF_PTX 1" if (prefetch_mode() or pf_cur()) else "// no prefetch")),
           ("#define RV2_PF_L2 1" if (pf_ahead() > 0 or pf_seg()) else "// no L2 prefetch"),
           '#include "common.cuh"', ""]
    ffi_src = []
    spec = {"hash": h, "key": list(key), "kind": kind, "dims": dims, "n_paths": len(paths), "toolchain": toolchain,
            "gen_version": GEN_VERSION, "abi": RV2C_ABI, "descriptor_digest": descriptor_digest(dims, paths),
            "nnz": sum(len(p["nz"]) for p in paths), "CH": CH, "NT": NT, "targets": {}, "launchers": {}, "ng_part": {},
            "kernels": {}, "error_string": f"rv2c_error_string_{h}", "abi_version": f"rv2c_abi_version_{h}",
            "olay": olay, "out_blocks": None if ol is None else dict(OB=ol["OB"], d3=ol["d3"], k=ol["k"]),
            "ptab": ptab(), "plan_knobs": list(plan_knobs())}
    for dt, pl in plan(kind, paths).items():
        vf, gf, nwf, minf = pl["fwd"]
        vb, gb, nwb, minb, g_mode = pl["bwd"]
        spec["ng_part"][dt] = len(gb)
        sor_cols = []          # bit mask of the w segments (C columns each) of each backward path group (store-or-red)
        for grp in gb:
            assert all(paths[q]["w"] < 31 for q in grp)
            sor_cols.append(sum(1 << paths[q]["w"] for q in grp))
        for widx, mixed, pfirst, sor in ((False, False, False, False), (True, False, False, False), (True, True, False, False),
                                         (True, False, True, False), (True, False, False, True)):
            if sor and len(gb) > 4:
                continue
            em = K(dims, paths, dt, widx, dw_edge=mixed, ol=ol, pfirst=pfirst, sor=sor)
            emf = em
            gsp = gsplit() if kind == "big" else None
            if gsp:
                em = K(dims, paths, dt, widx, dw_edge=mixed, ol=ol, pfirst=pfirst, gs=nwb[0], sor=sor)
                emf = K(dims, paths, dt, widx, dw_edge=mixed, ol=ol, pfirst=pfirst, gs=nwf[0], sor=sor)
            sfx = "_r" if sor else ("_p" if pfirst else ("_m" if mixed else ("_u" if widx else "")))
            tg, ln = {}, {}
            for kind_k in (("bwd", "bwdn") if (mixed or pfirst or sor) else ("fwd", "bwd", "bwdn")):
                var = vf if kind_k == "fwd" else vb
                kern = f"rv2_{kind_k}_{var}_{dt}{sfx}_{h}"
                lname = f"rv2c_{kind_k}_{var}_{dt}{sfx}_{h}"
                target = f"racev2_tp_{kind_k}_{var}_{dt}{sfx}_{h}"
                if kind_k == "fwd":
                    src.append(emf.fwd(kern, gf, nwf, minf))
                    src.append(launcher_fwd(lname, kern, dims, dt, widx, ol, geom=emf.geom(len(gf))))
                    ffi_src.append(ffi_fwd(target, lname, dims, dt, widx, ol))
                else:
                    src.append(em.bwd(kern, gb, nwb, minb, kind_k == "bwd", g_mode))
                    src.append(launcher_bwd(lname, kern, dims, dt, kind_k == "bwd", len(gb), widx, mixed, ol, pfirst,
                                            geom=em.geom(len(gb)), sor=sor_cols if sor else None))
                    ffi_src.append(ffi_bwd(target, lname, dims, dt, kind_k == "bwd", len(gb), widx, mixed, ol, pfirst, sor=sor))
                tg[kind_k], ln[kind_k] = target, lname
                spec["kernels"][kern] = {"kind": kind_k, "variant": var, "dt": dt, "widx": widx, "mixed": mixed, "pfirst": pfirst,
                                         "sor": sor,
                                         "target": target,
                                         "launcher": lname,
                                         "groups": gf if kind_k == "fwd" else gb, "nws": nwf if kind_k == "fwd" else nwb,
                                         "minblocks": minf if kind_k == "fwd" else minb,
                                         "g_mode": None if kind_k == "fwd" else g_mode}
            vk = "sor" if sor else ("pfirst" if pfirst else ("mixed" if mixed else ("widx" if widx else "plain")))
            spec["targets"].setdefault(dt, {})[vk] = tg
            spec["launchers"].setdefault(dt, {})[vk] = ln
            if pfirst:        # 'split' (edge_tp-7): two passes of the _p kernels, own launchers / handlers (suffix _s)
                tg2, ln2 = {}, {}
                for kind_k in ("bwd", "bwdn"):
                    kern = f"rv2_{kind_k}_{vb}_{dt}_p_{h}"
                    lname = f"rv2c_{kind_k}_{vb}_{dt}_s_{h}"
                    target = f"racev2_tp_{kind_k}_{vb}_{dt}_s_{h}"
                    src.append(launcher_bwd_split(lname, kern, dims, dt, kind_k == "bwd", len(gb), ol, geom=em.geom(len(gb))))
                    ffi_src.append(ffi_bwd_split(target, lname, dims, dt, kind_k == "bwd", len(gb), ol))
                    tg2[kind_k], ln2[kind_k] = target, lname
                spec["targets"][dt]["split"] = tg2
                spec["launchers"][dt]["split"] = ln2
    src.append(f'extern "C" const char* rv2c_error_string_{h}(int code) {{ return rv2c_strerror(code); }}')
    src.append(f'extern "C" int rv2c_abi_version_{h}(void) {{ return {RV2C_ABI}; }}')
    src += ["#ifndef RV2_NO_XLA_FFI", '#include "ffi_shim.h"'] + ffi_src + ["#endif  // RV2_NO_XLA_FFI"]
    os.makedirs(out_dir, exist_ok=True)
    cu = os.path.join(out_dir, f"edge_tp_{h}.cu")
    tmp = cu + f".tmp{os.getpid()}"
    open(tmp, "w").write("\n\n".join(src) + "\n")
    os.replace(tmp, cu)
    return cu, spec


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--digest":
        dims_, paths_, kind_ = descriptor(*a[1:4])
        print(descriptor_digest(dims_, paths_), kind_, dims_)
        sys.exit(0)
    olay_ = "seg"
    for x_ in list(a):
        if x_.startswith("--olay="):
            olay_ = x_.split("=", 1)[1]
            a.remove(x_)
    cu, spec = generate(a[0], a[1], a[2], a[3] if len(a) > 3 else os.path.join(HERE, "_gen"), olay=olay_)
    print(cu, spec["kind"], spec["dims"], "digest", spec["descriptor_digest"], len(spec["kernels"]), "kernels")
    for k, v in spec["kernels"].items():
        print(" ", k, v["groups"], v["nws"])
