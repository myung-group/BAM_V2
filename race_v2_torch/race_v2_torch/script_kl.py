"""RACEv2Script with the node side in the KERNEL LAYOUT (impl_torch stage 2; the torch.compile path of the racev2 adapter only).

The port of the JAX node-side work (impl_jax4 RESULT.md, items E / P / L / T) and of the fused radial MLP (impl_jax3):

  RACEv2KL(model, ..., opts)      a RACEv2Script whose forward_static (above node_fast_min nodes) evaluates the layers on
                                  PER-DEGREE BLOCKS
                                  [N, 2l+1, channels] (one array per degree l = 0..3, the operand layout of the node matrix
                                  products) instead of e3nn arrays [N, 2048]:
    E  tp_out 'lsplit'   the csr edge kernel writes its output as 4 arrays out_l [N, (2l+1) k_l 64] = the operand of linear_m
                         ([N (2l+1), k_l 64] @ [k_l 64, r]), 1 / <N> folded into the kernel (kernel_ops.edge_tp_ls_*)
    P  prod 'ffi'        the two channelwise node products (m (x) x and the bilinear update's two channel halves) by the
                         node_tp CUDA kernel: operands [N, 2l+1, C] per degree, result [N, 2l+1, k_l C] per degree = the operand
                         of linear_2 / linear_bl (kernel_ops.node_tp_*; 'halves' mode reads both halves of one array)
    L  layout            features, atomic basis, x features, skip, Chebyshev history stay per-degree blocks between the layers:
                         no e3nn <-> kernel index_select, no split / permute / cat copies around the matrix products; the
                         readouts read the l = 0 block only
    S  sort              (the torch form of the species-aligned tiles, item T) the whole call runs with the nodes renumbered in
                         species order (the adapter's perm / inv; senders / receivers renumbered, energies gathered back at the
                         end), so every species-indexed linear is one matrix product per species on a contiguous row range: no
                         gather / scatter of [N, 2048] arrays per layer. (The torch path never had the one-hot GEMM of the JAX
                         path: its species-indexed linears already multiplied per species, on rows gathered by species.)
                         Gated, but measured without gain (job 22439: +0.7 ms at water 12,000, +0.3 ms at LPSC 17,836 against
                         sort off), so the adapter's default is off: rows gathered by species per block and back.
  RadialKL                        RadialTS with  hidden 'fused' / 'fused2': the hidden layers (28 -> 64 -> 64 -> 64, silu) as one
                                  CUDA kernel forward and one backward (kernel_ops.radial_hidden_*; the radial scale folded
                                  into the first weight on the kernel-layout path),  dx 'lt': the last layer's input gradient
                                  by cuBLASLt with a fixed algorithm (kernel_ops.radial_last_lt)

The same function as RACEv2Script.forward_static (the same operations per row; different matrix-product kernels and a
different order of some multiplications by constants: rounding-level differences only, no approximation). First derivatives
only. Not TorchScript; eager, TorchScript and layer exchange never use this module."""
import math
from typing import List, Optional

import torch
from torch import Tensor, nn

from . import kernel_ops as KO
from . import kernel_ops_u as KU
from .script import RACEv2Script, RadialTS, SegLinearTS

DEFAULT_LT_CFG = "55,19,31,1,0,0,0"      # impl_jax3 90a sweep (cuBLASLt, N = 1472 / 256, GH200); rejected -> heuristic
OPTS = dict(layout="e3nn", prod="ffi", tp_out="lsplit", sort=True, hidden="mm", dx="mm", lt_cfg=DEFAULT_LT_CFG, radial_w="keep",
            lt_min_rows=0, rows="edge", u_atomic=False)
# rows "shared" (kernel layout with tp_out 'lsplit'; "J2"): forward_static gets uidx / urep (kernel_ops_u.pair_edges + fill_rows,
# made by the racev2 adapter) and the radial MLP runs on the shared rows (kernel_ops_u module docstring); u_atomic: the atomic
# backward kernel instead of pair-rows-first
# dx "lt" is used from lt_min_rows edges on (the racev2 adapter's default: LT_MIN_ROWS; measured gain at 1.25 M and 1.75 M rows,
# job 22439; at 143 k rows the fixed algorithm was slower than torch.mm in the unit timing of t92_gpu.py: 0.77 vs 0.66 ms)
LT_MIN_ROWS = 1000000
# radial_w "auto": the radial weights are recomputed in the backward pass (kernel_ops.edge_radial_ls_*) when keeping them would
# not fit: estimated peak of a call with kept weights = KEEP_BYTES_PER_EDGE x edges x (itemsize / 4) against AUTO_FRACTION of
# the device memory. Measured with kept weights (float32, 1 GH200, nvidia-smi maximum incl. the allocator's cache, snapshot
# 84a): water 12,000 78.4e9 B / 1.748 M edges = 44.9 kB per edge, LPSC 17,836 54.0e9 B / 1.249 M = 43.2 kB; water 24,000
# (3.5 M edges) does not fit 102.6e9 B. The rule switches at ~2.05 M edges per GPU (float32).
KEEP_BYTES_PER_EDGE = 45.0e3
AUTO_FRACTION = 0.90
# 92e2: 'auto' recomputes only as many big layers as needed (per-layer remat, like XLA's rematerialization of some w GEMMs).
# Peak of a call with every radial weight kept, float32, nvidia-smi maximum (snapshot 92c / 92d, jobs 22447 / 22456): water
# 12,000 per edge 66.06e9 B (E 1.748 M), shared rows 50.34e9 B (U 1.264 M); water 24,000 shared rows 99.30e9 B (E 3.46 M, U 2.53 M)
# -> about KEEP_BYTES_E per edge + KEEP_BYTES_U per radial row (U = E without shared rows); recomputing one big layer saves
# w [rows, 1472] (W_BYTES_ROW per row) for every recomputed layer but one (see set_edge_budget); k = the fewest layers that bring
# the estimate under AUTO_FRACTION of the device (water 24,000 with shared rows: k = 2; keep also fits there, 92.5 GiB of 95).
KEEP_BYTES_E = 5.3e3
KEEP_BYTES_U = 32.5e3
W_BYTES_ROW = 1472 * 4.0


def _fold(seg: SegLinearTS, extra: float = 1.0) -> SegLinearTS:
    """The scale of every output block (path weight, low-rank factor; times extra) folded into the last weight (float64, at
    construction): seg_apply then has no elementwise pass after the matrix product."""
    with torch.no_grad():
        for o in range(len(seg.out_d)):
            s = seg.scale[o] * extra
            if seg.has_v[o]:
                seg.vs[o] *= s
            else:
                seg.us[o] *= s
            seg.scale[o] = 1.0
    return seg


def seg_apply(seg: SegLinearTS, blocks: List[Optional[Tensor]]) -> List[Optional[Tensor]]:
    """SegLinearTS on per-degree blocks: blocks[q] [N, d_q, n_paths_q * c] (any shape with these N * d_q rows of K columns; a
    view of the producer's array) for run q -> [N, d, mul_out] per output block (None: no instruction writes it)."""
    outs: List[Optional[Tensor]] = [None] * len(seg.out_d)
    for q in range(len(seg.run_out)):
        o = seg.run_out[q]
        if o < 0 or blocks[q] is None:
            continue
        d = seg.run_d[q]
        k = seg.run_np[q] * seg.c
        r = seg.out_r[o]
        n = blocks[q].shape[0]
        h = torch.matmul(blocks[q].reshape(n * d, k), seg.us[o, :k, :r])
        if seg.has_v[o]:
            h = torch.matmul(h, seg.vs[o, :r, :])
        if seg.scale[o] != 1.0:
            h = h * seg.scale[o]
        outs[o] = h.view(n, d, seg.mo)
    return outs


def raw_blocks(seg: SegLinearTS, raw: Tensor) -> List[Tensor]:
    """a kernel's path-major output raw [N, sum (2l+1) c] -> the blocks seg_apply reads (one copy per degree; the fallbacks
    tp_out 'seg' and prod 'cue')"""
    n = raw.shape[0]
    parts = raw.split(seg.run_sizes, dim=1)
    return [parts[q].view(n, seg.run_np[q], seg.run_d[q], seg.c).permute(0, 2, 1, 3).reshape(n, seg.run_d[q],
                                                                                           seg.run_np[q] * seg.c)
            for q in range(len(seg.run_sizes))]


class RadialKL(nn.Module):
    """RadialTS (shares its weights) with the fused hidden kernel and / or the cuBLASLt input gradient of the last layer.
    forward(x): x = the radial basis already multiplied by the layer's radial scale (as RadialTS: ConvTS scales first);
    forward_scaled(x): x unscaled, the scale folded into the first weight (fused) or applied here."""

    def __init__(self, ts: RadialTS, hidden: str, dx: str, lt_cfg: str, scale: Optional[Tensor], lt_min_rows: int = 0):
        super().__init__()
        self.layers = ts.layers
        self.n = ts.n
        self.triton_last = ts.triton_last
        self.register_buffer("w_last_t", ts.w_last_t.detach().clone())
        # W^T of the last layer whatever triton_last is (RadialTS keeps it for the Triton path only)
        self.register_buffer("w_last_t_any", ts.layers[ts.n - 1].w.detach().t().contiguous().clone())
        ws = [layer.w.detach().cpu().to(torch.float64) for layer in ts.layers]
        ok = (self.n >= 2 and all(tuple(w.shape) == (KO.RH, KO.RH) for w in ws[1:-1]) and ws[0].shape[1] == KO.RH
              and ws[0].shape[0] % 4 == 0 and 4 <= ws[0].shape[0] and 1 <= self.n - 1 <= 4)
        ver = {"mm": 0, "fused": 1, "fused2": 2}[hidden]
        if ver == 2 and ok and ws[0].shape[0] > 32:
            ver = 1
        if ver == 1 and ok and ws[0].shape[0] > 64:
            ok = False
        self.ver = ver if ok else 0
        self.fused_requested = ver > 0
        self.has_scale = scale is not None
        sc = scale.detach().cpu().to(torch.float64) if self.has_scale else torch.ones(ws[0].shape[0], dtype=torch.float64)
        self.register_buffer("scale", sc.clone())
        if self.ver:
            self.register_buffer("w0", ws[0].clone().contiguous())
            self.register_buffer("w0s", (sc[:, None] * ws[0]).contiguous())
            self.register_buffer("wh", torch.stack(ws[1:-1]).contiguous() if self.n > 2
                                 else torch.zeros((0, KO.RH, KO.RH), dtype=torch.float64))
            KO.load_radial()
        else:
            for name in ("w0", "w0s", "wh"):
                self.register_buffer(name, torch.zeros(1, dtype=torch.float64))
        self.dx_lt = dx == "lt"
        self.lt_cfg = str(lt_cfg)
        self.lt_min_rows = int(lt_min_rows)
        if self.dx_lt:
            KO.load_radial()
            if self.triton_last:
                from . import radial_triton  # noqa: F401

    def _last(self, a: Tensor) -> Tensor:
        w = self.layers[self.n - 1].w
        if self.dx_lt and a.shape[0] >= self.lt_min_rows:
            return torch.ops.racev2.radial_last_lt(a, w, self.triton_last, self.lt_cfg)
        if self.triton_last:
            return torch.ops.race_v2_torch.radial_last(a, w, self.w_last_t)
        return a @ w

    def _hidden_mm(self, x: Tensor) -> Tensor:
        for i in range(self.n - 1):
            x = self.layers[i](x)
            x = x * torch.sigmoid(x)
        return x

    def forward(self, x: Tensor) -> Tensor:
        if self.ver:
            return self._last(torch.ops.racev2.radial_hidden_fwd(x, self.w0, self.wh, self.ver)[0])
        return self._last(self._hidden_mm(x))

    def hidden_scaled(self, x: Tensor) -> Tensor:
        """the hidden part for the unscaled basis x -> a [E, 64]"""
        if self.ver:
            return torch.ops.racev2.radial_hidden_fwd(x, self.w0s, self.wh, self.ver)[0]
        if self.has_scale:
            x = x * self.scale
        return self._hidden_mm(x)

    def forward_scaled(self, x: Tensor) -> Tensor:
        return self._last(self.hidden_scaled(x))


class ConvKL(nn.Module):
    """What one layer needs on the kernel-layout path beyond its ConvTS (conv): linears on blocks with folded scales, the
    library names of the kernels, the tables of the species-indexed skip, the readout weight."""

    def __init__(self, layer, conv, opts: dict):
        super().__init__()
        from .edge_tp_csr import load as load_seg  # noqa: F401  (conv.tp.csr_lib is loaded by RACEv2Script)
        if not (conv.bilinear and conv.fast):
            raise NotImplementedError("kernel layout: update 'bilinear' with the fast node path is assumed")
        hid = layer.output_irreps
        self.mul = int(hid[0][0])
        self.d: List[int] = [2 * l + 1 for _, l, _ in hid]
        if self.d != [1, 3, 5, 7] or any(m != self.mul for m, _, _ in hid):
            raise NotImplementedError(f"kernel layout: hidden irreps {hid} (4 degrees l = 0..3, one multiplicity)")
        self.dim = sum(self.mul * d for d in self.d)
        hid_lp = [(l, p) for _, l, p in hid]
        tp = layer.tp
        tp_lp = [(l, p) for _, l, p in tp.irreps_out]
        tp_d = [d for _, _, _, d in tp._out_sl]
        self.c_tp = int(tp._out_sl[0][2])
        self.l0 = len(tp._in_sl) == 1                       # layer 0: scalar input, 'l0' kernel (output l-major already)
        self.seg_m = _fold(SegLinearTS(layer.linear_m, tp_lp, tp_d, self.c_tp, "block"))
        x_lp, x_d = [], []
        for nb, (entries, d3) in enumerate(layer.xprod.blocks):
            for _ in entries:
                x_lp.append((layer.xprod.irreps_out[nb][1], layer.xprod.irreps_out[nb][2])); x_d.append(d3)
        self.seg_2 = _fold(SegLinearTS(layer.linear_2, x_lp, x_d, self.mul, "channel"))
        b_lp, b_d = [], []
        for nb, (entries, d3) in enumerate(layer.blprod.blocks):
            for _ in entries:
                b_lp.append((layer.blprod.irreps_out[nb][1], layer.blprod.irreps_out[nb][2])); b_d.append(d3)
        gain = float(layer.bl_gain.detach().cpu().to(torch.float64).reshape(-1)[0])
        self.seg_bl = _fold(SegLinearTS(layer.linear_bl, b_lp, b_d, int(layer.bl_half), "channel"), gain)
        for seg in (self.seg_m, self.seg_2, self.seg_bl):
            if seg.run_d != self.d or seg.run_out != [0, 1, 2, 3]:
                raise NotImplementedError(f"kernel layout: runs {seg.run_d} -> {seg.run_out}")
        if self.l0:
            self.seg_1 = nn.Identity()
        else:
            if [(l, p) for _, l, p in layer.input_irreps] != hid_lp:
                raise NotImplementedError("kernel layout: a layer with other input irreps than the hidden ones")
            self.seg_1 = _fold(SegLinearTS(layer.linear_1, hid_lp, self.d, int(layer.input_irreps[0][0]), "block"))
            if self.seg_1.run_out != [0, 1, 2, 3] or self.seg_1.mo != self.c_tp:
                raise NotImplementedError("kernel layout: linear_1 blocks")
        # kernels
        self.tp_ls = ""
        if not self.l0 and opts["tp_out"] == "lsplit":
            flt = [(self.c_tp, l, p) for _, l, p in layer.output_irreps]
            from .o3 import Irreps
            self.tp_ls = KO.load_edge_ls((str(tp.irreps_in), str(tp.sh_irreps), str(Irreps(flt))))
            L = KO._EL[self.tp_ls]
            if L["d3"] != self.d or L["k"] != self.seg_m.run_np or L["dims"]["C"] != self.c_tp:
                raise NotImplementedError(f"kernel layout: lsplit blocks {L['d3']} {L['k']} vs runs {self.seg_m.run_np}")
        self.tp_u = ""
        if opts.get("rows", "edge") == "shared":
            from .o3 import Irreps as _Irreps
            flt_u = _Irreps([(self.c_tp, l, p) for _, l, p in layer.output_irreps])
            self.tp_u = KU.load_edge_u((str(tp.irreps_in), str(tp.sh_irreps), str(flt_u)), "seg" if self.l0 else "lsplit")
            L = KU._UL[self.tp_u]
            if (self.l0 and L["OB"] != [sum(d * self.c_tp for d in self.d)]) or (not self.l0 and (
                    not self.tp_ls or L["OB"] != KO._EL[self.tp_ls]["OB"])):
                raise NotImplementedError("shared radial rows need the kernel layout with RACEV2_TORCH_EDGE_TP_OUT=lsplit")
        self.np_lib = ""
        if opts["prod"] == "ffi":
            self.np_lib = KO.load_node(layer.xprod)
            if KO.load_node(layer.blprod) != self.np_lib:
                raise NotImplementedError("kernel layout: the two node products have different paths")
            L = KO._NL[self.np_lib]
            if L["dims"] != self.d or L["k"] != self.seg_2.run_np or L["k"] != self.seg_bl.run_np:
                raise NotImplementedError(f"kernel layout: node product blocks {L['dims']} {L['k']}")
        # species-indexed skip: (instruction, input block, output block, mul_in, mul_out)
        sk = layer.skip
        self.skip_tab = [(k, int(i), int(o), int(sk.irreps_in[i][0]), int(sk.irreps_out[o][0]))
                         for k, (i, o, _, _, _) in enumerate(sk.instructions)]
        in_lp = [(l, p) for _, l, p in sk.irreps_in]
        for _, i, o, _, _ in self.skip_tab:
            if in_lp[i] != hid_lp[o] or (not self.l0 and i != o):
                raise NotImplementedError("kernel layout: skip instruction")
        if [(l, p) for _, l, p in sk.irreps_out] != hid_lp:
            raise NotImplementedError("kernel layout: skip output irreps")
        # readout1 reads the scalar block only
        r1 = layer.readout1
        if len(r1.instructions) != 1 or r1.instructions[0][0] != 0 or r1.irreps_in[0][1] != 0:
            raise NotImplementedError("kernel layout: readout1 is expected to read the 0e block only")
        w = r1._block_weight(0, None, False, torch.zeros(1, dtype=torch.float64)).detach().cpu().to(torch.float64)
        r1._wcache.clear()
        self.register_buffer("ro1_w", w.clone().contiguous())
        self.register_buffer("gamma_blocks", conv.node_fast.gamma_blocks.detach().clone())
        self.radial = RadialKL(conv.radial, opts["hidden"], opts["dx"], opts["lt_cfg"],
                               conv.radial_scale if conv.has_radial_scale else None, opts["lt_min_rows"])


class RACEv2KL(RACEv2Script):
    """RACEv2Script + the knobs of stage 2 (opts: OPTS; the racev2 adapter reads them from RACEV2_TORCH_* variables).
    layout 'e3nn': RACEv2Script.forward_static with the radial MLPs replaced by RadialKL (hidden / dx knobs);
    layout 'kernel': forward_static = energy_kl (module docstring). forward (uncompiled, a few atoms) is RACEv2Script's."""

    def __init__(self, model, node_fast_min: Optional[int] = None, radial_triton: bool = False, edge_tp: str = "cue",
                 opts: Optional[dict] = None):
        super().__init__(model, node_fast_min=node_fast_min, radial_triton=radial_triton, edge_tp=edge_tp)
        o = dict(OPTS)
        o.update(opts or {})
        if o["layout"] not in ("e3nn", "kernel") or o["prod"] not in ("ffi", "cue") or o["tp_out"] not in ("lsplit", "seg") \
                or o["hidden"] not in ("mm", "fused", "fused2") or o["dx"] not in ("mm", "lt"):
            raise ValueError(f"RACEv2KL: options {o}")
        self.opts = o
        self.kernel_layout = o["layout"] == "kernel"
        if o["radial_w"] not in ("keep", "remat", "auto", "1", "2", "3"):
            raise ValueError(f"RACEv2KL: radial_w {o['radial_w']!r}")
        # w_remat_n: the big layers 1 .. w_remat_n compute their radial weights again in the backward pass ('remat': all, a
        # number: that many, 'auto': set by set_edge_budget before the graph is compiled); w_remat: at least one
        rw = o["radial_w"]
        self.w_remat_n = 1000 if rw == "remat" else (int(rw) if rw.isdigit() else 0)
        self.w_remat = self.w_remat_n > 0
        if o["rows"] not in ("edge", "shared"):
            raise ValueError(f"RACEv2KL: rows {o['rows']!r}")
        self.rows_shared = self.kernel_layout and o["rows"] == "shared"
        self.u_atomic = bool(o["u_atomic"])
        self.sorted = bool(o["sort"])
        # the kernel layout runs above this many nodes (the threshold of RACEv2Script's fast node path: node_fast_min, the
        # adapter's RACEV2_TORCH_NODE_FAST_MIN, default 1536); at or below it forward_static is RACEv2Script's node path
        # (padded batched linears, dense node product), where the kernel layout was not measured
        self.kl_min = int(self.layers[0].fast_min) if len(self.layers) else 0
        self.prod_ffi = o["prod"] == "ffi"
        if self.kernel_layout:
            if not self.edge_tp_csr:
                raise ValueError("RACEV2_TORCH_NODE_LAYOUT=kernel needs the csr edge kernel (RACEV2_TORCH_EDGE_TP=csr)")
            if len(self.x_projs) != self.n_layers or len(self.x_readouts) != self.n_layers or len(self.f_readouts) != self.n_layers:
                raise NotImplementedError("kernel layout: one x projection / readout per layer is assumed")
            self.kl = nn.ModuleList([ConvKL(layer, conv, o) for layer, conv in zip(model.layers, self.layers)])
            l0 = model.layers[0]
            tp_lp = [(l, p) for _, l, p in l0.tp.irreps_out]
            tp_d = [d for _, _, _, d in l0.tp._out_sl]
            if not self.kl[0].l0 or tp_d != self.kl[0].d or any(k.l0 for k in list(self.kl)[1:]):
                raise NotImplementedError("kernel layout: layer 0 = the scalar-input layer with one path per degree")
            self.xproj_seg = nn.ModuleList([_fold(SegLinearTS(p, tp_lp, tp_d, int(l0.tp._out_sl[0][2]), "block"))
                                            for p in model.x_projs])
            for seg in self.xproj_seg:
                if seg.run_out != [0, 1, 2, 3] or seg.mo != self.kl[0].mul:
                    raise NotImplementedError("kernel layout: x projection blocks")
            for ro in list(self.x_readouts) + list(self.f_readouts):
                if ro.lin1.kb != 1 or ro.lin1.dmax != 1 or ro.norm.ns != ro.lin1.ms:
                    raise NotImplementedError("kernel layout: the readouts are expected to read the 0e block only")
        else:
            self.kl = nn.ModuleList()
            self.xproj_seg = nn.ModuleList()
        # radial MLPs of the e3nn-layout path (ConvTS calls conv.radial on the scaled basis)
        if o["hidden"] != "mm" or o["dx"] != "mm":
            for conv in self.layers:
                conv.radial = RadialKL(conv.radial, o["hidden"], o["dx"], o["lt_cfg"], None, o["lt_min_rows"])

    def set_edge_budget(self, n_edges: int, ref: Tensor, n_rows: Optional[int] = None) -> bool:
        """radial_w 'auto': how many big layers recompute their radial weights in the backward pass, for a call with n_edges
        edges (n_rows shared radial rows, None: one row per edge) on ref's device (called by the adapter when an edge / row
        bucket is made, i.e. before that shape is compiled): the fewest k with KEEP_BYTES_E E + KEEP_BYTES_U U - k W_BYTES_ROW U
        <= AUTO_FRACTION x device memory (float32 sizes; x itemsize / 4). -> True when the choice changed."""
        if self.opts["radial_w"] != "auto" or not self.kernel_layout:
            return False
        k = 0
        if ref.is_cuda:
            total = torch.cuda.get_device_properties(ref.device).total_memory
            u = float(n_edges if n_rows is None else n_rows)
            f = ref.element_size() / 4.0
            need = f * (KEEP_BYTES_E * float(n_edges) + KEEP_BYTES_U * u) - AUTO_FRACTION * total
            n_big = sum(1 for kl in self.kl if not kl.l0)
            if need > 0:
                # the compiled backward holds every saved tensor until it ends, and a recomputing layer needs w and dw at
                # once in its backward: k recomputed layers lower the peak by (k - 1) w only (k = 1 saves nothing; job
                # 22463: water 24,000 with 1 of 4 ran out of memory where keep fits)
                k = min(n_big, 1 + int(math.ceil(need / (f * W_BYTES_ROW * u))))
        changed = k != self.w_remat_n
        self.w_remat_n = k
        self.w_remat = k > 0
        return changed

    def remat_text(self) -> str:
        n_big = sum(1 for kl in self.kl if not kl.l0) if self.kernel_layout else 0
        if self.w_remat_n <= 0:
            return "kept"
        if self.w_remat_n >= n_big:
            return "recomputed in the backward pass"
        return f"recomputed in the backward pass for {self.w_remat_n} of {n_big} big layers"

    def describe(self) -> str:
        o = self.opts
        rad = [k.radial.ver for k in self.kl] if self.kernel_layout else [getattr(c.radial, "ver", 0) for c in self.layers]
        return (f"node layout {o['layout']}" + (f" (above {self.kl_min} nodes; edge TP out {o['tp_out']}, node product "
                                                 f"{o['prod']}, species-sorted nodes {int(self.sorted)})"
                                                 if self.kernel_layout else "")
                + f", radial hidden {o['hidden']} (kernel version per layer {rad}), radial dx {o['dx']}"
                + (f" (cuBLASLt cfg {o['lt_cfg']} from {o['lt_min_rows']} edges on)" if o['dx'] == 'lt' else "")
                + ", radial weights " + (o['radial_w'] if self.kernel_layout else 'keep')
                + (f", radial rows shared (backward {'atomic' if self.u_atomic else 'pair rows first'})" if self.rows_shared
                   else ", radial rows per edge")
                + (", kernel reference mode (RACEV2_TORCH_KERNEL_REF=1)" if KO.REF else ""))

    @torch.jit.unused
    def forward_static(self, positions: Tensor, species: Tensor, senders: Tensor, receivers: Tensor, shift: Tensor,
                       perm: Tensor, inv: Tensor, uniq, counts, uidx: Optional[Tensor] = None,
                       urep: Optional[Tensor] = None) -> Tensor:
        """uidx [E], urep [U] (int64; only with rows 'shared' above kl_min nodes): the shared radial rows of the edge list
        (kernel_ops_u.fill_rows), else None"""
        assert isinstance(uniq, tuple) and isinstance(counts, tuple)
        if not self.kernel_layout or positions.shape[0] <= self.kl_min:
            return self.energy(positions, species, senders, receivers, shift, perm, inv, uniq, counts, self.edge_tp_csr)
        if uidx is not None and not self.rows_shared:
            raise ValueError("uidx given, but the module was built without shared radial rows")
        return self.energy_kl(positions, species, senders, receivers, shift, perm, inv, uniq, counts, uidx, urep)

    def uses_rows(self, n_nodes: int) -> bool:
        """True when forward_static takes uidx / urep for an input with n_nodes nodes"""
        return self.rows_shared and n_nodes > self.kl_min

    def _pair_first(self, uidx: Tensor, urep: Tensor, ok: Tensor, receivers: Tensor, n: int):
        """The shared rows renumbered "pair rows first" (once per call, in the graph: counts by index_add, new numbers by two
        cumulative sums; no sort, no host synchronization; impl_jax4 race.py _pair_first): rows [0, P) are written by two
        (or more) segment edges or by none, rows [P, U) by exactly one. A segment edge: ok (a message) with a receiver in
        [0, n) (edge_tp_csr.build_segments). -> (uidx' int32 [E], urep' [U], P int32 [1])"""
        u = urep.shape[0]
        in_seg = ok & (receivers >= 0) & (receivers < n)
        cnt = torch.zeros(u, dtype=torch.int64, device=uidx.device).index_add(0, uidx, in_seg.to(torch.int64))
        single = cnt == 1
        n_single = torch.cumsum(single.to(torch.int64), 0)
        n_first = torch.cumsum((~single).to(torch.int64), 0)
        p_rows = n_first[u - 1]
        new_row = torch.where(single, p_rows + n_single - 1, n_first - 1)
        uidx2 = new_row.index_select(0, uidx).to(torch.int32)
        urep2 = torch.zeros_like(urep).scatter(0, new_row, urep)
        return uidx2, urep2, p_rows.reshape(1).to(torch.int32)

    # ------------------------------------------------------------------------------------------ pieces on blocks
    def _indexed(self, x: Tensor, w: Tensor, counts, perm: Tensor, inv: Tensor) -> Tensor:
        """species-indexed matrix product: x [N, d, mi] (rows = nodes), w [species present, mi, mo] -> [N, d, mo];
        sorted nodes: contiguous row ranges, else the rows gathered by species and back."""
        n, d, mi = x.shape[0], x.shape[1], x.shape[2]
        xs = x if self.sorted else x.index_select(0, perm)
        parts: List[Tensor] = []
        off = 0
        for s in range(len(counts)):
            cnt = counts[s]
            parts.append(torch.matmul(xs[off:off + cnt].reshape(cnt * d, mi), w[s]))
            off += cnt
        y = (parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)).view(n, d, w.shape[2])
        return y if self.sorted else y.index_select(0, inv)

    def _readout_kl(self, ro, x0: Tensor, perm: Tensor, inv: Tensor, uniq, counts) -> Tensor:
        """ReadoutTS on the scalar block x0 [N, n_scalars] (its indexed linear reads nothing else)"""
        if ro.use_norm:
            xc = x0 - torch.mean(x0, dim=-1, keepdim=True)
            x0 = xc * torch.rsqrt(torch.mean(xc * xc, dim=-1, keepdim=True) + 1e-6)
        xn = x0 * ro.inv_sqrt_n
        w = ro.lin1._weights_static(uniq)[:, 0, :ro.lin1.ms, :ro.lin1.mt]
        h = self._indexed(xn.unsqueeze(1), w, counts, perm, inv).squeeze(1)
        h = ro.lin2(h)
        h = h * torch.sigmoid(h) * ro.inv_c
        return ro.lin3(h)[:, 0]

    def _product(self, kl: ConvKL, conv, a: List[Tensor], b: List[Tensor]) -> List[Tensor]:
        if self.prod_ffi:
            return list(torch.ops.racev2.node_tp_fwd(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], kl.np_lib))
        n = a[0].shape[0]
        raw = conv.node_fast.xprod_raw.raw(torch.cat([t.reshape(n, -1) for t in a], dim=1),
                                           torch.cat([t.reshape(n, -1) for t in b], dim=1))
        return raw_blocks(kl.seg_2, raw)

    def _product_halves(self, kl: ConvKL, conv, z: List[Tensor]) -> List[Tensor]:
        if self.prod_ffi:
            return list(torch.ops.racev2.node_tp_fwdh(z[0], z[1], z[2], z[3], kl.np_lib))
        n = z[0].shape[0]
        h = kl.mul // 2
        raw = conv.node_fast.blprod_raw.raw(torch.cat([t[:, :, :h].reshape(n, -1) for t in z], dim=1),
                                            torch.cat([t[:, :, h:].reshape(n, -1) for t in z], dim=1))
        return raw_blocks(kl.seg_bl, raw)

    def _edge_seg(self, conv, w: Tensor, x: Tensor, sh: Tensor, segs: List[Tensor], senders: Tensor,
                  receivers: Tensor) -> Tensor:
        """the csr kernel with one output array (cue ir_mul layout); kernel reference mode: the cue polynomial"""
        if KO.REF:
            shape = torch.empty((x.shape[0], 0), device=x.device)
            return conv.tp.poly([w, x, sh], {1: senders}, {0: shape}, {0: receivers})[0]
        from .edge_tp_csr import edge_tp
        return edge_tp(conv.tp.csr_lib, w, x, sh, segs)

    def _aggregate_kl(self, i: int, h: List[Optional[Tensor]], sh: Tensor, radial_basis: Tensor,
                      segs: List[Tensor], senders: Tensor, receivers: Tensor, rows=None) -> List[Tensor]:
        """(1 / <N>) sum_j R(r_ij) (W_1 h_j (x) Y(r_ij)) as blocks [N, 2l+1, k_l * 64].
        rows (shared radial rows): (uidx int32 [E], p_rows int32 [1], rb_u [U, n_radial] = the radial basis of the rows)"""
        conv, kl = self.layers[i], self.kl[i]
        n = h[0].shape[0]
        if rows is not None:
            uidx, p_rows, rb_u = rows
            rad = kl.radial
            if kl.l0:
                x = conv.linear_1(h[0].reshape(n, -1))
                raw = torch.ops.racev2.edge_tp_sgu_fwd(rad.forward_scaled(rb_u), x, sh, segs[0], segs[1], segs[2], segs[3],
                                                       segs[4], segs[5], uidx, p_rows, kl.tp_u, conv.inv_avg, self.u_atomic)
                return [v.reshape(n, d, kl.c_tp) for v, d in zip(raw.split([d * kl.c_tp for d in kl.d], dim=1), kl.d)]
            xb = seg_apply(kl.seg_1, h)
            x = torch.cat([t.reshape(n, -1) for t in xb], dim=1)
            if 0 < i <= self.w_remat_n:
                o = torch.ops.racev2.edge_radial_lsu_fwd(
                    rad.hidden_scaled(rb_u), rad.layers[rad.n - 1].w, rad.w_last_t_any, x, sh, segs[0], segs[1], segs[2],
                    segs[3], segs[4], segs[5], uidx, p_rows, kl.tp_u, conv.inv_avg, rad.triton_last,
                    rad.lt_cfg if (rad.dx_lt and rb_u.shape[0] >= rad.lt_min_rows) else "", self.u_atomic)
            else:
                o = torch.ops.racev2.edge_tp_lsu_fwd(rad.forward_scaled(rb_u), x, sh, segs[0], segs[1], segs[2], segs[3],
                                                     segs[4], segs[5], uidx, p_rows, kl.tp_u, conv.inv_avg, self.u_atomic)
            return [o[q].view(n, kl.d[q], -1) for q in range(4)]
        if 0 < i <= self.w_remat_n and kl.tp_ls:
            # the last radial layer inside the edge op: w [E, 1472] is not kept for the backward pass
            xb = seg_apply(kl.seg_1, h)
            x = torch.cat([t.reshape(n, -1) for t in xb], dim=1)
            rad = kl.radial
            o = torch.ops.racev2.edge_radial_ls_fwd(rad.hidden_scaled(radial_basis), rad.layers[rad.n - 1].w, rad.w_last_t_any,
                                                    x, sh, segs[0], segs[1], segs[2], segs[3], segs[4], segs[5], kl.tp_ls,
                                                    conv.inv_avg, rad.triton_last,
                                                    rad.lt_cfg if (rad.dx_lt and sh.shape[0] >= rad.lt_min_rows) else "")
            return [o[q].view(n, kl.d[q], -1) for q in range(4)]
        w = kl.radial.forward_scaled(radial_basis)
        if kl.l0:
            x = conv.linear_1(h[0].reshape(n, -1))
            raw = self._edge_seg(conv, w, x, sh, segs, senders, receivers) * conv.inv_avg
            return [v.reshape(n, d, kl.c_tp) for v, d in zip(raw.split([d * kl.c_tp for d in kl.d], dim=1), kl.d)]
        xb = seg_apply(kl.seg_1, h)
        x = torch.cat([t.reshape(n, -1) for t in xb], dim=1)
        if kl.tp_ls:
            o = torch.ops.racev2.edge_tp_ls_fwd(w, x, sh, segs[0], segs[1], segs[2], segs[3], segs[4], segs[5], kl.tp_ls,
                                                conv.inv_avg)
            return [o[q].view(n, kl.d[q], -1) for q in range(4)]
        return raw_blocks(kl.seg_m, self._edge_seg(conv, w, x, sh, segs, senders, receivers) * conv.inv_avg)

    def _layer_kl(self, i: int, h: List[Optional[Tensor]], xf: List[Tensor], agg: List[Tensor],
                  prev: Optional[List[Tensor]], perm: Tensor, inv: Tensor, uniq, counts):
        """ConvTS.forward on blocks -> (readout energy [N], new feature blocks)"""
        conv, kl = self.layers[i], self.kl[i]
        n = agg[0].shape[0]
        m = seg_apply(kl.seg_m, agg)
        delta = seg_apply(kl.seg_2, self._product(kl, conv, m, xf))
        wsk = conv.skip._weights_static(uniq)
        for k, bi, bo, mi, mo in kl.skip_tab:
            delta[bo] = delta[bo] + self._indexed(h[bi], wsk[:, k, :mi, :mo], counts, perm, inv)
        ss = torch.zeros(n, dtype=agg[0].dtype, device=agg[0].device)
        for k in range(4):
            ss = ss + torch.sum(delta[k] * delta[k], dim=(1, 2))
        rms = torch.rsqrt(ss / float(kl.dim) + 1e-6).view(n, 1, 1)
        z = [t * rms for t in delta]
        bl = seg_apply(kl.seg_bl, self._product_halves(kl, conv, z))          # bl_gain folded into the weights
        new: List[Tensor] = []
        for k in range(4):
            t = (delta[k] + bl[k]) * kl.gamma_blocks[k]
            if prev is not None and conv.chebyshev:
                t = 2.0 * t - prev[k]
            new.append(t)
        e = torch.matmul(new[0].reshape(n, kl.mul), kl.ro1_w) + conv.readout1.bias
        e = e * torch.sigmoid(e) * conv.inv_c
        return conv.readout(e)[:, 0], new

    # ---------------------------------------------------------------------------------------------- whole call
    def energy_kl(self, positions: Tensor, species: Tensor, senders: Tensor, receivers: Tensor, shift: Tensor,
                  perm: Tensor, inv: Tensor, uniq, counts, uidx: Optional[Tensor] = None,
                  urep: Optional[Tensor] = None) -> Tensor:
        """RACEv2Script.energy(..., csr=True) with the layers on per-degree blocks (the edge-feature part is its code)."""
        if self.sorted:
            # nodes renumbered in species order: new index of node j = inv[j]
            positions = positions.index_select(0, perm)
            species = species.index_select(0, perm)
            senders = inv.index_select(0, senders)
            receivers = inv.index_select(0, receivers)
        n = positions.shape[0]
        dtype = positions.dtype
        r = positions.index_select(0, senders) - positions.index_select(0, receivers) + shift
        r_c = max(self.cutoff, 1.0)
        r2 = torch.sum(r * r, dim=-1)
        ok = r2 > 0.0
        r_norm = torch.where(ok, torch.sqrt(torch.where(ok, r2, torch.ones_like(r2))), torch.zeros_like(r2))
        x = r_norm[:, None]
        wn = torch.linspace(1.0, float(self.n_radial), self.n_radial, dtype=dtype, device=positions.device) * math.pi
        xs = torch.where(x == 0.0, torch.ones_like(x), x)
        bessel = (2.0 / r_c) * torch.where(x == 0.0, (wn / r_c).expand(x.shape[0], -1), torch.sin(wn * xs / r_c) / xs)
        env_r = self.envelope(r_norm, r_c)
        radial_basis = bessel * env_r[:, None]
        sh = self.sph(r)
        sp_i = species.index_select(0, receivers)
        sp_j = species.index_select(0, senders)
        env_c = self.envelope(r_norm, self.cutoff)
        if self.radial_shells:
            rho_i = self.shell_radii.index_select(0, sp_i)
            rho_j = self.shell_radii.index_select(0, sp_j)
            denom = rho_i[:, :, None] + rho_j[:, None, :]
            present = (rho_i[:, :, None] > 0.0) & (rho_j[:, None, :] > 0.0)
            env = torch.where(present, torch.exp(-r_norm[:, None, None] / torch.where(present, denom, torch.ones_like(denom))),
                              torch.zeros_like(denom))
            env = env.reshape(r.shape[0], self.n_shells * self.n_shells) * env_c[:, None]
            radial_basis = torch.cat([radial_basis, env], dim=-1)
        edge_ok = ok.to(dtype)
        segs = self._segments(senders, receivers, ok, n)
        radial_basis = radial_basis * edge_ok[:, None]
        sh = sh * edge_ok[:, None]
        s_core = torch.ones_like(r_norm)
        if self.has_core:
            r_in = self.core_r_in[sp_i, sp_j]
            t = torch.clamp((r_norm - r_in + self.core_width) / self.core_width, 0.0, 1.0)
            s_core = t ** 5 * (126.0 - 420.0 * t + 540.0 * t ** 2 - 315.0 * t ** 3 + 70.0 * t ** 4)
            radial_basis = radial_basis * s_core[:, None]
        onehot = torch.nn.functional.one_hot(species, self.n_species).to(dtype)
        emb = self.embedding(onehot)
        total = torch.zeros(n, dtype=dtype, device=positions.device)
        if self.pair_repulsion:
            xi, xj = self.uff_table[sp_i, 0], self.uff_table[sp_j, 0]
            di, dj = self.uff_table[sp_i, 1], self.uff_table[sp_j, 1]
            zi, zj = self.uff_table[sp_i, 2], self.uff_table[sp_j, 2]
            x_ij = torch.sqrt(xi * xj)
            d_ij = torch.sqrt(di * dj)
            z_ij = torch.sqrt(zi * zj)
            e_edge = self.rep_scale * d_ij * (6.0 / (z_ij - 6.0)) * torch.exp(z_ij * (1.0 - r_norm / x_ij)) * env_c
            if self.has_rep_switch:
                r_sw = self.rep_switch * (self.species_radii[sp_i] + self.species_radii[sp_j])
                e_edge = e_edge * torch.sigmoid((r_norm - r_sw) / self.rep_switch_width)
            e_edge = torch.where(ok, e_edge, torch.zeros_like(e_edge))
            total = total + 0.5 * torch.zeros(n, dtype=dtype, device=positions.device).index_add(0, receivers, e_edge)
        hill = self.x_hill.index_select(2, species)                 # [layers, 2, N]
        # ---- layers on blocks. h: feature blocks [N, 2l+1, mul] (layer 0: the scalar embedding only)
        h: List[Optional[Tensor]] = [emb.view(n, 1, -1), None, None, None]
        rows = None
        if uidx is not None:
            # shared radial rows: renumbered pair-first, their radial basis gathered once for all layers (the backward sums
            # the layers' [U, n_radial] cotangents and scatters once)
            u32, urep2, p_rows = self._pair_first(uidx, urep, ok, receivers, n)
            rows = (u32, p_rows, radial_basis.index_select(0, urep2))
        agg0 = self._aggregate_kl(0, h, sh, radial_basis, segs, senders, receivers, rows)     # atomic basis A_i = layer 0's own message (once)
        hist: List[List[Optional[Tensor]]] = []
        for i in range(self.n_layers):
            conv = self.layers[i]
            hist.append(h)
            prev = hist[i - 1] if i >= 2 else None
            xp = seg_apply(self.xproj_seg[i], agg0)
            ms = torch.zeros(n, dtype=dtype, device=positions.device)
            for k in range(4):
                ms = ms + torch.sum(xp[k] * xp[k], dim=(1, 2))
            ms = ms / float(self.kl[i].dim) + 1e-6
            g = 2.0 * torch.sigmoid(hill[i, 0] * 0.5 * torch.log(ms) + hill[i, 1])
            fac = (torch.rsqrt(ms) * g).view(n, 1, 1)
            xf = [t * fac for t in xp]
            e_f = self._readout_kl(self.f_readouts[i], h[0].reshape(n, -1), perm, inv, uniq, counts)
            agg = agg0 if i == 0 else self._aggregate_kl(i, h, sh, radial_basis, segs, senders, receivers, rows)
            e_node, h = self._layer_kl(i, h, xf, agg, prev, perm, inv, uniq, counts)
            e_x = self._readout_kl(self.x_readouts[i], xf[0].reshape(n, -1), perm, inv, uniq, counts)
            total = total + (e_node + e_x + e_f)
        node = total * self.scale + self.shift
        if self.has_core:
            z_i, z_j = self.species_z[sp_i], self.species_z[sp_j]
            rs = torch.where(ok, r_norm, torch.ones_like(r_norm))
            xz = rs / (0.46850 / (z_i ** 0.23 + z_j ** 0.23))
            phi = (0.18175 * torch.exp(-3.19980 * xz) + 0.50986 * torch.exp(-0.94229 * xz)
                   + 0.28022 * torch.exp(-0.40290 * xz) + 0.02817 * torch.exp(-0.20162 * xz))
            e_core = torch.where(ok, (1.0 - s_core) * (14.399645 * z_i * z_j / rs * phi), torch.zeros_like(r_norm))
            node = node + 0.5 * torch.zeros(n, dtype=dtype, device=positions.device).index_add(0, receivers, e_core)
        out = node + self.atom_energies.index_select(0, species)
        return out.index_select(0, inv) if self.sorted else out
