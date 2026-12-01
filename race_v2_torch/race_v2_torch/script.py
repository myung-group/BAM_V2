"""TorchScript form of RACEv2 (inference, energies of the nodes; forces by torch.autograd.grad outside).

``RACEv2Script(model)`` copies everything a loaded ``race_v2_torch.model.RACEv2`` needs for one force call into buffers
(folded block weights, column index tables of every layout change, constants) and evaluates it with tensor operators
only, so ``torch.jit.script`` compiles it: no dictionaries of intermediate arrays, no Python lists of species, no custom
autograd functions.  The numbers are those of the eager model (same operators in the same order up to the batching of
the linears).  Needs the cuEquivariance kernel (edge tensor product; node products too with node_product="cue").

What it does not have (use the eager model): edge chunks, recomputed layers (remat), layer exchange, training.
"""
import math
import os
from typing import List, Optional, Tuple

import torch
from torch import Tensor, nn

from . import o3
from .model import ChannelwiseProduct, EquivariantLinear, RACEv2, RACEXReadout, RACEConvolution
from .o3 import normalize_constant


def _long(values) -> Tensor:
    return torch.as_tensor(list(values), dtype=torch.long)


def _pad_max() -> int:
    """Largest number of nodes for the padded batched linears and the dense node product (read when the model is built):
    above it the linears run one matrix product per block on split views (cheaper backward pass, no padding) and the node
    products the cuEquivariance kernel.  Measured on a GH200: the padded form wins at 1,404 atoms and loses at 3,328."""
    return int(os.environ.get("RACEV2_TORCH_PAD_MAX", "2048"))


def _row_plan(lin: EquivariantLinear):
    """Per input block (in order): multiplicity, 2l+1, the instruction that reads it; per output block the instruction
    that writes it.  Only for a linear whose blocks map one to one in both directions."""
    blocks, oto_f, _, _ = lin._plan(False)
    _, oto_t, _, _ = lin._plan(True)
    ok = bool(oto_f and oto_t)
    k_of_in = [0] * len(lin.irreps_in)
    k_of_out = [0] * len(lin.irreps_out)
    for k, (i, o, _, _, _) in enumerate(lin.instructions):
        if ok:
            k_of_in[i], k_of_out[o] = k, k
    in_sizes = [mul * (2 * l + 1) for mul, l, _ in lin.irreps_in]
    k_mi = [b[1] for b in blocks]
    k_mo = [b[3] for b in blocks]
    k_d = [b[4] for b in blocks]
    return ok, in_sizes, k_of_in, k_of_out, k_mi, k_mo, k_d


# ------------------------------------------------------------------------------------------------------- linears
class LinearTS(nn.Module):
    """EquivariantLinear without species index: all blocks in one batched matrix product (rows (node, m), blocks padded
    to the largest 2l+1 and the largest multiplicities; padding reads column 0 and is multiplied by zero weights or
    never read back)."""

    def __init__(self, lin: EquivariantLinear):
        super().__init__()
        assert lin.num_indexed is None and len(lin.instructions) > 0
        blocks, one_to_one, _, dim_out = lin._plan(False)
        ref = torch.zeros(1, dtype=torch.float64)
        self.kb = len(blocks)
        self.ms = max(b[1] for b in blocks)
        self.mt = max(b[3] for b in blocks)
        self.dmax = max(b[4] for b in blocks)
        self.dim_out = int(dim_out)
        self.one_to_one = bool(one_to_one)
        kb, ms, mt, dmax = self.kb, self.ms, self.mt, self.dmax
        self.register_buffer("gi", _long((a + u * d + m) if (m < d and u < mk) else 0 for m in range(dmax)
                                         for (a, mk, _, _, d) in blocks for u in range(ms)))
        src, tgt = [], []
        for k, (_, _, c, mk, d) in enumerate(blocks):
            for w in range(mk):
                for m in range(d):
                    src.append((m * kb + k) * mt + w)
                    tgt.append(c + w * d + m)
        inv = [0] * dim_out
        for q, t in zip(src, tgt):
            inv[t] = q
        self.register_buffer("go", _long(inv))
        self.register_buffer("src", _long(src))
        self.register_buffer("tgt", _long(tgt))
        w = torch.zeros(kb, ms, mt, dtype=torch.float64)
        with torch.no_grad():
            for k in range(kb):
                wk = lin._block_weight(k, None, False, ref).detach().cpu()
                w[k, :wk.shape[0], :wk.shape[1]] = wk
        lin._wcache.clear()
        self.register_buffer("w", w)
        self.rows_ok, self.in_sizes, self.k_of_in, self.k_of_out, self.k_mi, self.k_mo, self.k_d = _row_plan(lin)
        self.pad_max = _pad_max()
        self.has_bias = len(lin.biases) > 0
        bias = torch.zeros(dim_out, dtype=torch.float64)
        for o, name in lin.biases:
            c, d = lin._out_slices[o]
            bias[c:d] = getattr(lin, name).detach().cpu().to(torch.float64)
        self.register_buffer("bias", bias)

    def forward(self, x: Tensor) -> Tensor:
        n = x.shape[0]
        if self.rows_ok and n > self.pad_max:
            # one matrix product per block on views of x: rows (node, m), [n, mul, d] -> [n * d, mul]
            parts = x.split(self.in_sizes, dim=1)
            ys: List[Tensor] = []
            for i in range(len(parts)):
                k = self.k_of_in[i]
                mi, mo, d = self.k_mi[k], self.k_mo[k], self.k_d[k]
                rows = parts[i].reshape(n, mi, d).transpose(1, 2).reshape(n * d, mi)
                ys.append((rows @ self.w[k, :mi, :mo]).reshape(n, d, mo).transpose(1, 2).reshape(n, mo * d))
            outs: List[Tensor] = []
            for o in range(len(self.k_of_out)):
                for i in range(len(parts)):
                    if self.k_of_in[i] == self.k_of_out[o]:
                        outs.append(ys[i])
            out = torch.cat(outs, dim=1)
            if self.has_bias:
                out = out + self.bias
            return out
        xg = x.index_select(1, self.gi).view(n, self.dmax, self.kb, self.ms).permute(2, 0, 1, 3)
        y = torch.bmm(xg.reshape(self.kb, n * self.dmax, self.ms), self.w)
        y = y.view(self.kb, n, self.dmax, self.mt).permute(1, 2, 0, 3).reshape(n, self.dmax * self.kb * self.mt)
        if self.one_to_one:
            out = y.index_select(1, self.go)
        else:
            out = torch.zeros((n, self.dim_out), dtype=x.dtype, device=x.device).index_add(1, self.tgt,
                                                                                         y.index_select(1, self.src))
        if self.has_bias:
            out = out + self.bias
        return out


class IndexedLinearTS(nn.Module):
    """EquivariantLinear with one weight per species, W[z] = sum_r coeff[z, r] basis[r] (index_rank; a free table is
    rank n_species with coeff = identity).  The nodes come sorted by species (perm / inv / uniq / counts of
    ``species_groups``): the weights of the species present are built per call, one batched product per species."""

    def __init__(self, lin: EquivariantLinear):
        super().__init__()
        assert lin.num_indexed is not None and len(lin.instructions) > 0 and not lin.biases
        blocks, one_to_one, _, dim_out = lin._plan(False)
        self.kb = len(blocks)
        self.ms = max(b[1] for b in blocks)
        self.mt = max(b[3] for b in blocks)
        self.dmax = max(b[4] for b in blocks)
        self.dim_out = int(dim_out)
        self.one_to_one = bool(one_to_one)
        kb, ms, mt, dmax = self.kb, self.ms, self.mt, self.dmax
        self.register_buffer("gi", _long((a + u * d + m) if (m < d and u < mk) else 0 for m in range(dmax)
                                         for (a, mk, _, _, d) in blocks for u in range(ms)))
        src, tgt = [], []
        for k, (_, _, c, mk, d) in enumerate(blocks):
            for w in range(mk):
                for m in range(d):
                    src.append((m * kb + k) * mt + w)
                    tgt.append(c + w * d + m)
        inv = [0] * dim_out
        for q, t in zip(src, tgt):
            inv[t] = q
        self.register_buffer("go", _long(inv))
        self.register_buffer("src", _long(src))
        self.register_buffer("tgt", _long(tgt))
        n_sp = int(lin.num_indexed)
        ranks = [(n_sp if rank is None else int(rank)) for (_, _, _, _, rank) in lin.instructions]
        rmax = max(ranks)
        basis = torch.zeros(kb, rmax, ms, mt, dtype=torch.float64)
        coeff = torch.zeros(kb, n_sp, rmax, dtype=torch.float64)
        for k, (i, o, name, pw, rank) in enumerate(lin.instructions):
            w = getattr(lin, name).detach().cpu().to(torch.float64)            # (rank or n_species, mi, mo)
            if rank is None:
                basis[k, :n_sp, :w.shape[1], :w.shape[2]] = pw * w
                coeff[k, :, :n_sp] = torch.eye(n_sp, dtype=torch.float64)
            else:
                c = getattr(lin, "coeff_" + name[len("weight_"):]).detach().cpu().to(torch.float64)
                basis[k, :w.shape[0], :w.shape[1], :w.shape[2]] = pw * (w.shape[0] ** -0.5) * w
                coeff[k, :, :w.shape[0]] = c
        self.register_buffer("basis", basis)
        self.register_buffer("coeff", coeff)
        self.rows_ok, self.in_sizes, self.k_of_in, self.k_of_out, self.k_mi, self.k_mo, self.k_d = _row_plan(lin)
        self.pad_max = _pad_max()

    def forward(self, x: Tensor, perm: Tensor, inv: Tensor, uniq: Tensor, counts: List[int]) -> Tensor:
        if not torch.jit.is_scripting():
            if isinstance(uniq, tuple):
                # static species groups (RACEv2Script.forward_static, the torch.compile path): the species present are Python
                # ints too, so the compiled graph has no host synchronization
                return self._grouped(x, perm, inv, self._weights_static(uniq), list(counts))
        w = torch.einsum("ksr,krab->skab", self.coeff.index_select(1, uniq), self.basis)     # [species present, kb, ms, mt]
        return self._grouped(x, perm, inv, w, counts)

    @torch.jit.unused
    def _weights_static(self, uniq: Tensor) -> Tensor:
        """The block weights of the species in the tuple uniq (Python ints), as forward builds them from uniq as a tensor."""
        coeff = torch.stack([self.coeff[:, int(s)] for s in uniq], dim=1)
        return torch.einsum("ksr,krab->skab", coeff, self.basis)

    def _grouped(self, x: Tensor, perm: Tensor, inv: Tensor, w: Tensor, counts: List[int]) -> Tensor:
        """x [n, dim_in] with the nodes sorted by species through perm / inv; w [species present, kb, ms, mt]; counts: nodes per
        species present (Python ints)."""
        n = x.shape[0]
        if self.rows_ok and n > self.pad_max:
            blocks = x.index_select(0, perm).split(self.in_sizes, dim=1)
            ys: List[Tensor] = []
            for i in range(len(blocks)):
                k = self.k_of_in[i]
                mi, mo, d = self.k_mi[k], self.k_mo[k], self.k_d[k]
                rows = blocks[i].reshape(n, mi, d).transpose(1, 2).reshape(n * d, mi)
                sub: List[Tensor] = []
                off = 0
                for s in range(len(counts)):
                    cnt = counts[s]
                    sub.append(rows[off * d:(off + cnt) * d] @ w[s, k, :mi, :mo])
                    off += cnt
                ys.append(torch.cat(sub, dim=0).reshape(n, d, mo).transpose(1, 2).reshape(n, mo * d))
            outs: List[Tensor] = []
            for o in range(len(self.k_of_out)):
                for i in range(len(blocks)):
                    if self.k_of_in[i] == self.k_of_out[o]:
                        outs.append(ys[i])
            return torch.cat(outs, dim=1).index_select(0, inv)
        xg = x.index_select(0, perm).index_select(1, self.gi).view(n, self.dmax, self.kb, self.ms).permute(2, 0, 1, 3)
        xg = xg.reshape(self.kb, n * self.dmax, self.ms)
        parts: List[Tensor] = []
        off = 0
        for s in range(len(counts)):
            cnt = counts[s]
            parts.append(torch.bmm(xg[:, off * self.dmax:(off + cnt) * self.dmax], w[s]))
            off += cnt
        y = torch.cat(parts, dim=1)
        y = y.view(self.kb, n, self.dmax, self.mt).permute(1, 2, 0, 3).reshape(n, self.dmax * self.kb * self.mt)
        if self.one_to_one:
            out = y.index_select(1, self.go)
        else:
            out = torch.zeros((n, self.dim_out), dtype=x.dtype, device=x.device).index_add(1, self.tgt,
                                                                                         y.index_select(1, self.src))
        return out.index_select(0, inv)


class SegLinearTS(nn.Module):
    """A bias-free EquivariantLinear without species index applied to path segments in the kernel layout: raw [n, sum of
    (2l+1) * channels], one contiguous segment (2l+1, channels) per tensor-product path, the paths of an irrep next to each
    other.  The input is never assembled in the e3nn layout: the segments of an irrep, [n, n_paths, 2l+1, channels], become
    the rows [n * (2l+1), n_paths * channels] of ONE matrix product per irrep (one copy of the block), with the block
    weight rows in the same (path, channel) order; low-rank blocks are applied as two products, (x @ U) @ V.
    order 'block': the input channels of an irrep are its segments one after the other (edge kernel output); 'channel':
    input channel = channel * n_paths + path (channelwise product).  -> [n, 2l+1, mul_out] per output block.
    (A product per segment needs no copy of more than a segment either, but it is ~70 small kernels per linear instead of
    ~12, and at a few thousand atoms the launches cost more than the copies save: measured 99 -> 137 ms at 3,328 atoms.)"""

    def __init__(self, lin: EquivariantLinear, seg_lp, seg_d, channels: int, order: str):
        super().__init__()
        assert lin.num_indexed is None and not lin.biases and order in ("block", "channel")
        c = int(channels)
        self.c = c
        n_out = len(lin.irreps_out)
        mos = {mo for mo, _, _ in lin.irreps_out}
        assert len(mos) == 1
        self.mo = int(mos.pop())
        inst_of_in = {}
        for k, (i, o, name, pw, rank) in enumerate(lin.instructions):
            assert i not in inst_of_in, "one instruction per input block is assumed"
            inst_of_in[i] = k
        in_lp = [(l, p) for _, l, p in lin.irreps_in]
        # runs of consecutive segments with the same irrep
        runs = []
        for lp, d in zip(seg_lp, seg_d):
            if runs and runs[-1][0] == lp:
                runs[-1][2] += 1
            else:
                assert all(r[0] != lp for r in runs), "the segments of an irrep must be consecutive"
                runs.append([lp, int(d), 1])
        self.run_sizes: List[int] = [r[1] * r[2] * c for r in runs]
        self.run_np: List[int] = [r[2] for r in runs]
        self.run_d: List[int] = [r[1] for r in runs]
        run_out, ws, vs = [], {}, {}
        out_r, has_v, scale = [0] * n_out, [False] * n_out, [1.0] * n_out
        for lp, d, n_paths in runs:
            if lp not in in_lp or in_lp.index(lp) not in inst_of_in:
                run_out.append(-1)
                continue
            i_, o, name, pw, rank = lin.instructions[inst_of_in[in_lp.index(lp)]]
            w = getattr(lin, name).detach().cpu().to(torch.float64)                 # U (mul_in, r) or W (mul_in, mul_out)
            assert w.shape[0] == n_paths * c, (w.shape, n_paths, c)
            assert o not in ws, "one run per output block is assumed"
            # rows in (path, channel) order
            ws[o] = w.clone() if order == "block" else torch.cat([w[q::n_paths] for q in range(n_paths)], dim=0)
            run_out.append(o)
            out_r[o] = int(w.shape[1])
            if lin._low[name]:
                v = getattr(lin, "lowv_" + name[len("weight_"):]).detach().cpu().to(torch.float64)
                vs[o] = v
                has_v[o] = True
                scale[o] = float(pw) * (v.shape[0] ** -0.5)
            else:
                scale[o] = float(pw)
        kmax = max([w.shape[0] for w in ws.values()] + [1])
        rmax = max(out_r + [1])
        ust = torch.zeros(n_out, kmax, rmax, dtype=torch.float64)
        for o, w in ws.items():
            ust[o, :w.shape[0], :w.shape[1]] = w
        vst = torch.zeros(n_out, rmax, self.mo, dtype=torch.float64)
        for o, v in vs.items():
            vst[o, :v.shape[0], :] = v
        self.register_buffer("us", ust)
        self.register_buffer("vs", vst)
        self.run_out: List[int] = run_out
        self.out_r: List[int] = out_r
        self.has_v: List[bool] = has_v
        self.scale: List[float] = scale
        self.out_d: List[int] = [2 * l + 1 for _, l, _ in lin.irreps_out]

    def forward(self, raw: Tensor) -> List[Tensor]:
        n = raw.shape[0]
        blocks = raw.split(self.run_sizes, dim=1)
        outs: List[Tensor] = []
        for o in range(len(self.out_d)):
            outs.append(torch.zeros((0,), dtype=raw.dtype, device=raw.device))
        done: List[bool] = [False] * len(self.out_d)
        for q in range(len(self.run_out)):
            o = self.run_out[q]
            if o >= 0:
                d = self.run_d[q]
                k = self.run_np[q] * self.c
                r = self.out_r[o]
                x = blocks[q].view(n, self.run_np[q], d, self.c).permute(0, 2, 1, 3).reshape(n * d, k)
                h = torch.matmul(x, self.us[o, :k, :r])
                if self.has_v[o]:
                    h = torch.matmul(h, self.vs[o, :r, :])
                outs[o] = (h * self.scale[o]).view(n, d, self.mo)
                done[o] = True
        for o in range(len(self.out_d)):
            if not done[o]:
                outs[o] = torch.zeros((n, self.out_d[o], self.mo), dtype=raw.dtype, device=raw.device)
        return outs


def species_groups(species: Tensor):
    """Stable sort of the nodes by species: perm, its inverse, the species present and how many nodes each has."""
    perm = torch.argsort(species, stable=True)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.shape[0], device=species.device)
    uniq, counts = torch.unique_consecutive(species.index_select(0, perm), return_counts=True)
    return perm, inv, uniq, counts


# ----------------------------------------------------------------------------------------------- small pieces
class _Mat(nn.Module):
    def __init__(self, w: Tensor):
        super().__init__()
        self.register_buffer("w", w.detach().cpu().to(torch.float64).clone())

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.w


class RadialTS(nn.Module):
    """RadialMLP: Dense -> silu -> ... -> Dense.  triton_last: the last (largest) Dense as the Triton kernel of radial_triton.py
    (forward; backward torch.mm on a stored W^T), for the torch.compile path only (not TorchScript)."""

    def __init__(self, mlp, triton_last: bool = False):
        super().__init__()
        self.layers = nn.ModuleList([_Mat(layer.weights) for layer in mlp.layers])
        self.n = len(self.layers)
        self.triton_last = bool(triton_last)
        if self.triton_last:
            from . import radial_triton  # noqa: F401  (registers the op race_v2_torch::radial_last)
            self.register_buffer("w_last_t", self.layers[self.n - 1].w.t().contiguous().clone())
        else:
            self.register_buffer("w_last_t", torch.zeros(1, dtype=torch.float64))

    def forward(self, x: Tensor) -> Tensor:
        for i, layer in enumerate(self.layers):
            if i < self.n - 1:
                x = layer(x)
                x = x * torch.sigmoid(x)
            elif self.triton_last:
                x = self._last_triton(x)
            else:
                x = layer(x)
        return x

    @torch.jit.unused
    def _last_triton(self, x: Tensor) -> Tensor:
        return torch.ops.race_v2_torch.radial_last(x, self.layers[self.n - 1].w, self.w_last_t)


class _ShStep(nn.Module):
    def __init__(self, l1: int, l2: int, cg):
        super().__init__()
        self.l1, self.l2 = int(l1), int(l2)
        self.register_buffer("cg", torch.as_tensor(cg, dtype=torch.float64))

    def forward(self, ys: List[Tensor]) -> Tensor:
        return torch.einsum("ni,nj,ijk->nk", ys[self.l1], ys[self.l2], self.cg)


class SphericalHarmonicsTS(nn.Module):
    """o3.SphericalHarmonics (e3nn-jax recursion, 'component' normalisation), Y^0..Y^lmax concatenated."""

    def __init__(self, lmax: int):
        super().__init__()
        self.lmax = int(lmax)
        steps = o3._sh_recursion(self.lmax)
        assert [s[0] for s in steps] == list(range(2, self.lmax + 1))
        self.steps = nn.ModuleList([_ShStep(l1, l2, cg) for _, l1, l2, cg in steps])

    def forward(self, vec: Tensor) -> Tensor:
        r2 = torch.sum(vec ** 2, dim=-1, keepdim=True)
        r2 = torch.where(r2 == 0.0, torch.ones_like(r2), r2)
        x = vec / torch.sqrt(r2)
        ys: List[Tensor] = [torch.ones_like(x[:, :1])]
        if self.lmax >= 1:
            ys.append(math.sqrt(3.0) * x)
        for step in self.steps:
            ys.append(step(ys))
        return torch.cat(ys, dim=-1)


class SepNormTS(nn.Module):
    """separated_layer_norm for irreps that start with one 0e block (the rest non-scalar, or nothing)."""

    def __init__(self, irreps):
        super().__init__()
        scal = [k for k, (mul, l, p) in enumerate(irreps) if l == 0 and p == 1]
        if scal != [0]:
            raise NotImplementedError(f"separated layer norm of {irreps}: one 0e block first is assumed")
        self.ns = int(irreps.slices()[0][1])
        self.nv = int(irreps.dim) - self.ns

    def forward(self, x: Tensor) -> Tensor:
        eps = 1e-6
        if self.nv == 0:
            xc = x - torch.mean(x, dim=-1, keepdim=True)
            return xc * torch.rsqrt(torch.mean(xc * xc, dim=-1, keepdim=True) + eps)
        xs, xv = x.split([self.ns, self.nv], dim=1)
        xc = xs - torch.mean(xs, dim=-1, keepdim=True)
        return torch.cat([xc * torch.rsqrt(torch.mean(xc * xc, dim=-1, keepdim=True) + eps),
                          xv * torch.rsqrt(torch.mean(xv * xv, dim=-1, keepdim=True) + eps)], dim=-1)


class ReadoutTS(nn.Module):
    """RACEXReadout: separated layer norm / sqrt(<N>) -> indexed linear -> linear (+b) -> normalised silu -> linear (+b)."""

    def __init__(self, ro: RACEXReadout):
        super().__init__()
        self.norm = SepNormTS(ro.x_irreps)
        self.use_norm = ro.x_irreps.dim > 1
        self.inv_sqrt_n = 1.0 / math.sqrt(ro.avg_n_neighbors)
        self.lin1 = IndexedLinearTS(ro.x_readout1)
        self.lin2 = LinearTS(ro.x_readout2)
        self.lin3 = LinearTS(ro.x_readout3)
        self.inv_c = 1.0 / normalize_constant('silu')

    def forward(self, x: Tensor, perm: Tensor, inv: Tensor, uniq: Tensor, counts: List[int]) -> Tensor:
        xn = (self.norm(x) if self.use_norm else x) * self.inv_sqrt_n
        h = self.lin2(self.lin1(xn, perm, inv, uniq, counts))
        h = h * torch.sigmoid(h) * self.inv_c
        return self.lin3(h)[:, 0]


class EdgeProductTS(nn.Module):
    """CueEdgeTensorProduct: mul_ir -> ir_mul gather, fused kernel (gather at the senders, product, sum onto the receivers), gather back."""

    def __init__(self, tp):
        super().__init__()
        self.poly = tp.poly
        self.register_buffer("gi", _long(a + u * d + i for a, b, m, d in tp._in_sl for i in range(d) for u in range(m)))
        self.register_buffer("go", _long(a + i * m + u for a, b, m, d in tp._out_sl for u in range(m) for i in range(d)))
        self.csr_lib = ""          # RACEv2Script(edge_tp='csr'): hash of the receiver-CSR kernel library (edge_tp_csr.py)

    @torch.jit.unused
    def _csr(self, x: Tensor, sh: Tensor, w: Tensor, segs: List[Tensor]) -> Tensor:
        """RACEV2_TORCH_EDGE_TP=csr (torch.compile path): the receiver-CSR kernel, the same layouts as the cue call"""
        from .edge_tp_csr import edge_tp
        return edge_tp(self.csr_lib, w, x.index_select(1, self.gi), sh, segs)

    def forward(self, x: Tensor, sh: Tensor, w: Tensor, senders: Tensor, receivers: Tensor, n_nodes: int,
                segs: Optional[List[Tensor]] = None) -> Tensor:
        if segs is not None:
            return self._csr(x, sh, w, segs).index_select(1, self.go)
        shape = torch.empty((n_nodes, 0), device=x.device)
        out = self.poly([w, x.index_select(1, self.gi), sh], {1: senders}, {0: shape}, {0: receivers})
        return out[0].index_select(1, self.go)

    @torch.jit.export
    def raw(self, x: Tensor, sh: Tensor, w: Tensor, senders: Tensor, receivers: Tensor, n_nodes: int,
            segs: Optional[List[Tensor]] = None) -> Tensor:
        """The kernel's own output layout: one segment (2l+1, channels) per path, no gather back."""
        if segs is not None:
            return self._csr(x, sh, w, segs)
        shape = torch.empty((n_nodes, 0), device=x.device)
        out = self.poly([w, x.index_select(1, self.gi), sh], {1: senders}, {0: shape}, {0: receivers})
        return out[0]


class NodeProductCue(nn.Module):
    """ChannelwiseProduct m_i (x) x_i (all CG paths, channelwise) as one cuEquivariance polynomial a[iu] b[ju] -> C[ku]:
    the sparse CG coefficients are applied by the kernel, nothing of size channels x D x D is kept for the backward pass."""

    def __init__(self, cw: ChannelwiseProduct):
        super().__init__()
        import cuequivariance as cue
        import cuequivariance_torch as cuet
        mul = cw.mul
        dims = [(b - a) // mul for a, b in cw._sl]
        d = cue.SegmentedTensorProduct.from_subscripts("iu,ju,ku+ijk")
        for dim in dims:
            d.add_segment(0, (dim, mul))
            d.add_segment(1, (dim, mul))
        go, seg_off, blk_off = [], 0, 0
        for entries, d3 in cw.blocks:
            n_paths = len(entries)
            offs = []
            for i1, i2, name in entries:
                seg = d.add_segment(2, (d3, mul))
                d.add_path(i1, i2, seg, c=getattr(cw, name).detach().cpu().numpy())
                offs.append(seg_off)
                seg_off += d3 * mul
            # block layout (n, c, n_paths * d3), channel-major
            go += [offs[p] + i * mul + u for u in range(mul) for p in range(n_paths) for i in range(d3)]
            blk_off += mul * n_paths * d3
        poly = cue.SegmentedPolynomial.eval_last_operand(d)
        self.poly = cuet.SegmentedPolynomial(poly, method="uniform_1d")
        self.register_buffer("gi", _long(a + u * dim + i for (a, b), dim in zip(cw._sl, dims) for i in range(dim)
                                         for u in range(mul)))
        self.register_buffer("go", _long(go))

    def forward(self, m: Tensor, x: Tensor) -> Tensor:
        out = self.poly([m.index_select(1, self.gi), x.index_select(1, self.gi)])
        return out[0].index_select(1, self.go)

    @torch.jit.export
    def raw(self, a: Tensor, b: Tensor) -> Tensor:
        """Inputs and output in the kernel layout ((2l+1, channels) per block / per path segment)."""
        out = self.poly([a, b])
        return out[0]


class NodeProductDense(nn.Module):
    """The same product as (outer product per channel) @ one matrix of all CG paths (keeps the outer products for the
    backward pass: more memory than NodeProductCue)."""

    def __init__(self, cw: ChannelwiseProduct):
        super().__init__()
        c = cw.mul
        self.c = int(c)
        w = cw._fused_matrix().detach().cpu().to(torch.float64)
        self.q = int(w.shape[1])
        self.register_buffer("w", w.clone())
        self.register_buffer("gi", _long(a + u * ((b - a) // c) + i for u in range(c) for a, b in cw._sl
                                         for i in range((b - a) // c)))
        idx, q = [], 0
        for entries, d3 in cw.blocks:
            width = len(entries) * d3
            idx += [u * self.q + q + j for u in range(c) for j in range(width)]
            q += width
        self.register_buffer("go", _long(idx))

    def forward(self, m: Tensor, x: Tensor) -> Tensor:
        n = m.shape[0]
        mc = m.index_select(1, self.gi).view(n, self.c, -1)
        xc = x.index_select(1, self.gi).view(n, self.c, -1)
        y = (mc.unsqueeze(-1) * xc.unsqueeze(-2)).reshape(n, self.c, -1) @ self.w
        return y.reshape(n, self.c * self.q).index_select(1, self.go)


class NodeProductAuto(nn.Module):
    """Dense form up to pad_max nodes (fewer operator calls), the cuEquivariance kernel above (less work and memory)."""

    def __init__(self, cw: ChannelwiseProduct):
        super().__init__()
        self.dense = NodeProductDense(cw)
        self.cue = NodeProductCue(cw)
        self.pad_max = _pad_max()

    def forward(self, m: Tensor, x: Tensor) -> Tensor:
        if m.shape[0] > self.pad_max:
            return self.cue(m, x)
        return self.dense(m, x)


def _node_product(cw: ChannelwiseProduct, kind: str) -> nn.Module:
    if kind == "auto":
        return NodeProductAuto(cw)
    return NodeProductCue(cw) if kind == "cue" else NodeProductDense(cw)


class NodeFastTS(nn.Module):
    """The node-wise part of a RACEConvolution (update bilinear) from the edge kernel's raw output to the scaled increment,
    with the big arrays (kernel output, channel products) kept in the kernel layout:
        raw (aggregated message, kernel layout, already / <N>), x_feats, skip (both e3nn layout) -> delta (e3nn layout).
    No parameters of its own: built from an eager layer, used by ConvTS and (lazily, above pad_max nodes) by the eager model."""

    def __init__(self, layer: RACEConvolution):
        super().__init__()
        assert layer.update == 'bilinear'
        hid = layer.output_irreps
        mul = hid[0][0]
        self.hmul = int(mul)
        self.chunk_sizes: List[int] = [m * (2 * l + 1) for m, l, _ in hid]
        self.chunk_d: List[int] = [2 * l + 1 for _, l, _ in hid]
        sl = hid.slices()
        self.register_buffer("x_gi", _long(a + u * (2 * l + 1) + i for (a, b), (m, l, _) in zip(sl, hid) for i in range(2 * l + 1) for u in range(m)))
        self.register_buffer("x_go", _long(a + i * m + u for (a, b), (m, l, _) in zip(sl, hid) for u in range(m) for i in range(2 * l + 1)))
        tp_lp = [(l, p) for _, l, p in layer.tp.irreps_out]
        tp_d = [d for _, _, _, d in layer.tp._out_sl]
        self.seg_m = SegLinearTS(layer.linear_m, tp_lp, tp_d, layer.tp._out_sl[0][2], "block")
        x_lp, x_d = [], []
        for nb, (entries, d3) in enumerate(layer.xprod.blocks):
            for _ in entries:
                x_lp.append((layer.xprod.irreps_out[nb][1], layer.xprod.irreps_out[nb][2])); x_d.append(d3)
        self.xprod_raw = NodeProductCue(layer.xprod)
        self.seg_2 = SegLinearTS(layer.linear_2, x_lp, x_d, mul, "channel")
        b_lp, b_d = [], []
        for nb, (entries, d3) in enumerate(layer.blprod.blocks):
            for _ in entries:
                b_lp.append((layer.blprod.irreps_out[nb][1], layer.blprod.irreps_out[nb][2])); b_d.append(d3)
        self.blprod_raw = NodeProductCue(layer.blprod)
        self.seg_bl = SegLinearTS(layer.linear_bl, b_lp, b_d, layer.bl_half, "channel")
        self.bl_h = int(layer.bl_half)
        self.register_buffer("bl_gain", layer.bl_gain.detach().cpu().to(torch.float64).clone())
        gb = (layer.gamma.detach().cpu().to(torch.float64).reshape(len(hid), mul) if layer.gamma is not None
              else torch.ones(len(hid), mul, dtype=torch.float64))
        self.register_buffer("gamma_blocks", gb.clone())

    def forward(self, raw: Tensor, x_feats: Tensor, skip: Tensor) -> Tensor:
        n = raw.shape[0]
        m = self.seg_m(raw)
        a = torch.cat([c.reshape(n, -1) for c in m], dim=1)
        delta = self.seg_2(self.xprod_raw.raw(a, x_feats.index_select(1, self.x_gi)))
        sk = skip.index_select(1, self.x_gi).split(self.chunk_sizes, dim=1)
        ss = torch.zeros(n, dtype=raw.dtype, device=raw.device)
        for k in range(len(delta)):
            delta[k] = delta[k] + sk[k].reshape(n, self.chunk_d[k], self.hmul)
            ss = ss + torch.sum(delta[k] * delta[k], dim=(1, 2))
        total = 0
        for sz in self.chunk_sizes:
            total += sz
        rms = torch.rsqrt(ss / float(total) + 1e-6).view(n, 1, 1)
        h = self.bl_h
        za = torch.cat([(c[:, :, :h] * rms).reshape(n, -1) for c in delta], dim=1)
        zb = torch.cat([(c[:, :, h:] * rms).reshape(n, -1) for c in delta], dim=1)
        bl = self.seg_bl(self.blprod_raw.raw(za, zb))
        flat: List[Tensor] = []
        for k in range(len(delta)):
            flat.append(((delta[k] + self.bl_gain * bl[k]) * self.gamma_blocks[k]).reshape(n, -1))
        return torch.cat(flat, dim=1).index_select(1, self.x_go)


# ------------------------------------------------------------------------------------------------------ one layer
class ConvTS(nn.Module):
    """RACEConvolution (x_mode basis, message_norm avg, update linear / bilinear, residual chebyshev, readout gated)."""

    def __init__(self, layer: RACEConvolution, node_product: str, fast_min: Optional[int] = None,
                 radial_triton: bool = False):
        super().__init__()
        self.inv_avg = 1.0 / layer.avg_n_neighbors
        self.has_radial_scale = layer.radial_scale is not None
        n_r = layer.radial_mlp.layers[0].weights.shape[0]
        self.register_buffer("radial_scale", layer.radial_scale_t.detach().cpu().to(torch.float64).clone()
                             if self.has_radial_scale else torch.ones(n_r, dtype=torch.float64))
        self.linear_1 = LinearTS(layer.linear_1)
        self.radial = RadialTS(layer.radial_mlp, triton_last=radial_triton)
        self.tp = EdgeProductTS(layer.tp)
        self.linear_m = LinearTS(layer.linear_m)
        self.xprod = _node_product(layer.xprod, node_product)
        self.linear_2 = LinearTS(layer.linear_2)
        self.skip = IndexedLinearTS(layer.skip)
        self.bilinear = layer.update == 'bilinear'
        out_sl = layer.output_irreps.slices()
        if self.bilinear:
            h = layer.bl_half
            self.blprod = _node_product(layer.blprod, node_product)
            self.linear_bl = LinearTS(layer.linear_bl)
            self.register_buffer("bl_gain", layer.bl_gain.detach().cpu().to(torch.float64).clone())
            ia = [a + u * ((b - a) // (2 * h)) + i for a, b in out_sl for u in range(h) for i in range((b - a) // (2 * h))]
            ib = [a + (u + h) * ((b - a) // (2 * h)) + i for a, b in out_sl for u in range(h) for i in range((b - a) // (2 * h))]
        else:
            self.blprod = nn.Identity()
            self.linear_bl = nn.Identity()
            self.register_buffer("bl_gain", torch.zeros(1, dtype=torch.float64))
            ia, ib = [0], [0]
        self.register_buffer("ia", _long(ia))
        self.register_buffer("ib", _long(ib))
        self.has_gamma = layer.gamma is not None
        if self.has_gamma:
            g = layer.gamma.detach().cpu().to(torch.float64)
            ig = [ch for ch, l in zip(range(g.shape[0]), [l for mul, l, _ in layer.output_irreps for _ in range(mul)])
                  for _ in range(2 * l + 1)]
            self.register_buffer("gamma", g[_long(ig)].clone())
        else:
            self.register_buffer("gamma", torch.ones(1, dtype=torch.float64))
        # fast node path (above pad_max nodes): the big arrays stay in the kernel layout, the linears read the path segments
        self.fast = self.bilinear and os.environ.get("RACEV2_TORCH_NODE_FAST", "1") == "1"
        self.pad_max = _pad_max()
        # read when the model is built. Measured in dsMD (float32, off -> on): TorchScript 3,328 atoms 99 -> 116 ms (slower),
        # 6,500 atoms 158 -> 147, 17,836 atoms 395 -> 338; torch.compile (with its host syncs, before the static species groups)
        # 3,328 atoms 93 -> 106 (slower), 17,836 atoms 322 -> 306. fast_min (RACEv2Script node_fast_min): the caller's threshold
        # instead of the environment (the racev2 adapter's torch.compile path has its own default, 1536: without host syncs the
        # fast path wins from ~2,000 nodes on)
        self.fast_min = int(os.environ.get("RACEV2_TORCH_NODE_FAST_MIN", "4096")) if fast_min is None else int(fast_min)
        if self.fast:
            self.node_fast = NodeFastTS(layer)
        else:
            self.node_fast = nn.Identity()
        self.chebyshev = layer.input_irreps == layer.output_irreps
        self.readout1 = LinearTS(layer.readout1)
        self.readout = LinearTS(layer.readout)
        self.inv_c = 1.0 / normalize_constant('silu')

    def aggregate(self, features: Tensor, sh: Tensor, radial_basis: Tensor, senders: Tensor, receivers: Tensor,
                  segs: Optional[List[Tensor]] = None) -> Tensor:
        if self.has_radial_scale:
            radial_basis = radial_basis * self.radial_scale
        node_in = self.linear_1(features)
        return self.tp(node_in, sh, self.radial(radial_basis), senders, receivers, features.shape[0], segs) * self.inv_avg

    def aggregate_shared(self, features: Tensor, sh: Tensor, radial_basis: Tensor, senders: Tensor,
                         receivers: Tensor, segs: Optional[List[Tensor]] = None) -> Tuple[Tensor, Tensor]:
        """The aggregate of this layer for the input features, once, in the two layouts its users read:
        (e3nn layout = aggregate(...), the layout forward reads for the same input: the kernel's raw layout on the fast node
        path, else the same tensor). Layer 0 with the species embedding as input: the first is the atomic basis A_i, the
        second the layer's own message (forward(..., agg=...)), so the edge kernel, the radial MLP and their backward run
        once instead of twice. The same numbers: the gather to the e3nn layout and the 1/<N> scaling commute."""
        n = features.shape[0]
        if self.fast and n > self.fast_min:
            if self.has_radial_scale:
                radial_basis = radial_basis * self.radial_scale
            raw = self.tp.raw(self.linear_1(features), sh, self.radial(radial_basis), senders, receivers, n,
                              segs) * self.inv_avg
            return raw.index_select(1, self.tp.go), raw
        a = self.aggregate(features, sh, radial_basis, senders, receivers, segs)
        return a, a

    def delta_fast(self, features: Tensor, x_feats: Tensor, perm: Tensor, inv: Tensor, uniq: Tensor, counts: List[int],
                   sh: Tensor, radial_basis: Tensor, senders: Tensor, receivers: Tensor,
                   segs: Optional[List[Tensor]] = None) -> Tensor:
        """The scaled increment of the layer with the big arrays in the kernel layout (NodeFastTS)."""
        n = features.shape[0]
        if self.has_radial_scale:
            radial_basis = radial_basis * self.radial_scale
        raw = self.tp.raw(self.linear_1(features), sh, self.radial(radial_basis), senders, receivers, n, segs) * self.inv_avg
        return self.node_fast(raw, x_feats, self.skip(features, perm, inv, uniq, counts))

    def forward(self, features: Tensor, x_feats: Tensor, perm: Tensor, inv: Tensor, uniq: Tensor, counts: List[int],
                sh: Tensor, radial_basis: Tensor, senders: Tensor, receivers: Tensor, prev: Optional[Tensor],
                agg: Optional[Tensor] = None, segs: Optional[List[Tensor]] = None):
        """agg: the layer's aggregate of these features, already computed (aggregate_shared(...)[1]), or None."""
        n = features.shape[0]
        if self.fast and n > self.fast_min:
            if agg is None:
                delta = self.delta_fast(features, x_feats, perm, inv, uniq, counts, sh, radial_basis, senders, receivers,
                                        segs)
            else:
                delta = self.node_fast(agg, x_feats, self.skip(features, perm, inv, uniq, counts))
        else:
            if agg is None:
                m_in = self.aggregate(features, sh, radial_basis, senders, receivers, segs)
            else:
                m_in = agg
            m = self.linear_m(m_in)
            delta = self.linear_2(self.xprod(m, x_feats)) + self.skip(features, perm, inv, uniq, counts)
            if self.bilinear:
                zn = delta * torch.rsqrt(torch.mean(delta * delta, dim=-1, keepdim=True) + 1e-6)
                delta = delta + self.bl_gain * self.linear_bl(self.blprod(zn.index_select(1, self.ia), zn.index_select(1, self.ib)))
            if self.has_gamma:
                delta = delta * self.gamma
        if prev is not None and self.chebyshev:
            new_features = 2.0 * delta - prev
        else:
            new_features = delta
        e = self.readout1(new_features)
        e = e * torch.sigmoid(e) * self.inv_c
        return self.readout(e)[:, 0], new_features


# ---------------------------------------------------------------------------------------------------- whole model
class RACEv2Script(nn.Module):
    """forward(positions [N, 3], species [N] (index in the model's element list), senders [E], receivers [E],
    edge_vector_shift [E, 3]) -> node energies [N] including E0; the edge vector is x_sender - x_receiver + shift."""

    def __init__(self, model: RACEv2, node_product: str = "auto", node_fast_min: Optional[int] = None,
                 radial_triton: bool = False, edge_tp: str = "cue"):
        """node_fast_min: fast node path above this many nodes (default RACEV2_TORCH_NODE_FAST_MIN, else 4096).
        radial_triton: the last layer of every radial MLP as the Triton kernel of radial_triton.py (torch.compile path of the
        racev2 adapter, RACEV2_TORCH_RADIAL_TRITON=1; not for TorchScript).
        edge_tp: 'cue' (default) or 'csr': forward_static (the torch.compile path, racev2 adapter with RACEV2_TORCH_EDGE_TP=csr)
        computes the edge tensor products with the receiver-CSR CUDA kernels of edge_tp_csr.py (first derivatives only);
        forward (eager / TorchScript) always uses cue."""
        super().__init__()
        if model.tp_kernel != 'cue':
            raise ValueError("RACEv2Script needs the fused cuEquivariance edge kernel: model.use_tp_kernel('cue') first")
        if node_product not in ("auto", "cue", "dense"):
            raise ValueError("node_product: 'auto', 'cue' or 'dense'")
        self.cutoff = float(model.cutoff)
        self.n_layers = int(model.n_layers)
        self.n_species = int(model.n_species)
        self.n_radial = int(model.radial_basis_size)
        self.p = float(model.radial_polynomial_p)
        self.has_q = model.envelope_q is not None
        self.q = float(model.envelope_q) if self.has_q else 0.0
        f64 = torch.float64

        def buf(name, value, shape=(1,)):
            self.register_buffer(name, torch.zeros(shape, dtype=f64) if value is None
                                 else value.detach().cpu().to(f64).clone())
        buf("atom_energies", model.atom_energies)
        self.radial_shells = bool(model.radial_shells)
        self.n_shells = int(model.n_shells) if self.radial_shells else 0
        buf("shell_radii", model.species_shell_radii if self.radial_shells else None)
        self.pair_repulsion = bool(model.pair_repulsion)
        self.rep_scale = float(model.pair_repulsion_scale)
        self.has_rep_switch = model.pair_repulsion_switch is not None
        self.rep_switch = float(model.pair_repulsion_switch) if self.has_rep_switch else 0.0
        self.rep_switch_width = float(model.pair_repulsion_switch_width)
        buf("uff_table", model.uff_table if self.pair_repulsion else None, (1, 3))
        buf("species_radii", model.species_radii if self.pair_repulsion else None)
        self.has_core = model.core_r_in is not None
        self.core_width = float(model.core_width)
        buf("core_r_in", model.core_r_in if self.has_core else None, (1, 1))
        buf("species_z", model.species_z_f)
        buf("x_hill", model.x_hill)
        buf("scale", model.scale.reshape(1))
        buf("shift", model.shift.reshape(1))
        self.embedding = LinearTS(model.species_embedding)
        self.sph = SphericalHarmonicsTS(model.lmax)
        self.layers = nn.ModuleList([ConvTS(layer, node_product, node_fast_min, radial_triton) for layer in model.layers])
        self.x_readouts = nn.ModuleList([ReadoutTS(r) for r in model.x_readouts])
        self.f_readouts = nn.ModuleList([ReadoutTS(r) for r in model.f_readouts])
        self.x_projs = nn.ModuleList([LinearTS(p) for p in model.x_projs])
        if edge_tp not in ("cue", "csr"):
            raise ValueError(f"edge_tp: 'cue' or 'csr', got {edge_tp!r}")
        self.edge_tp_csr = edge_tp == "csr"
        if self.edge_tp_csr:
            from .edge_tp_csr import load
            for layer, conv in zip(model.layers, self.layers):
                tp = layer.tp
                mul = [m for m, _, _ in tp.irreps_in][0]
                flt = o3.Irreps([(mul, l, p) for _, l, p in layer.output_irreps])
                conv.tp.csr_lib = load((str(tp.irreps_in), str(tp.sh_irreps), str(flt)))

    def envelope(self, x: Tensor, r_max: float) -> Tensor:
        if not self.has_q:          # polynomial cutoff
            p = self.p
            d = x / r_max
            out = 1.0 - ((p + 1.0) * (p + 2.0) / 2.0) * torch.pow(d, p) + p * (p + 2.0) * torch.pow(d, p + 1.0) \
                - (p * (p + 1.0) / 2.0) * torch.pow(d, p + 2.0)
            return out * (d < 1.0).to(x.dtype)
        d = x / r_max
        inside = d < 1.0
        base = torch.where(inside, 1.0 - torch.pow(torch.where(inside, d, torch.zeros_like(d)), self.p), torch.zeros_like(d))
        return torch.pow(base, self.q) * inside.to(x.dtype)

    def forward(self, positions: Tensor, species: Tensor, senders: Tensor, receivers: Tensor, shift: Tensor) -> Tensor:
        perm, inv, uniq, counts = species_groups(species)
        # the node counts per species to the host once, before any work is queued (the species-indexed linears slice with them)
        cnts: List[int] = counts.tolist()
        return self.energy(positions, species, senders, receivers, shift, perm, inv, uniq, cnts)

    @torch.jit.unused
    def forward_static(self, positions: Tensor, species: Tensor, senders: Tensor, receivers: Tensor, shift: Tensor,
                       perm: Tensor, inv: Tensor, uniq: Tensor, counts: List[int]) -> Tensor:
        """forward with the species groups given (the torch.compile path, racev2 adapter with RACEV2_TORCH_COMPILE=1): perm / inv
        (stable sort of the nodes by species, on the device) and, as TUPLES of Python ints, the species present (uniq: a tuple,
        not the tensor of forward) and the number of nodes of each. The compiled graph then has no host synchronization
        (species_groups needs unique_consecutive and the counts on the host), and it is specialised on those ints, so the caller
        keeps them fixed (padding nodes)."""
        assert isinstance(uniq, tuple) and isinstance(counts, tuple)
        return self.energy(positions, species, senders, receivers, shift, perm, inv, uniq, counts, self.edge_tp_csr)

    @torch.jit.unused
    def _segments(self, senders: Tensor, receivers: Tensor, ok: Tensor, n: int) -> List[Tensor]:
        """receiver segments of the edge list for the csr kernels of all layers (edge_tp_csr.build_segments)"""
        from .edge_tp_csr import build_segments
        return build_segments(senders, receivers, ok, n)

    def energy(self, positions: Tensor, species: Tensor, senders: Tensor, receivers: Tensor, shift: Tensor,
               perm: Tensor, inv: Tensor, uniq: Tensor, counts: List[int], csr: bool = False) -> Tensor:
        n = positions.shape[0]
        dtype = positions.dtype
        r = positions.index_select(0, senders) - positions.index_select(0, receivers) + shift
        r_c = max(self.cutoff, 1.0)
        r2 = torch.sum(r * r, dim=-1)
        ok = r2 > 0.0
        r_norm = torch.where(ok, torch.sqrt(torch.where(ok, r2, torch.ones_like(r2))), torch.zeros_like(r2))
        # Bessel basis x envelope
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
        segs: Optional[List[Tensor]] = None
        if csr:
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
        features = self.embedding(onehot)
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
        # atomic basis A_i = layer 0's aggregate of the species embedding, which is also layer 0's own message: computed once
        # (aggregate_shared), so the edge kernel and the radial MLP of layer 0 and their backward run once, not twice
        atomic_basis = torch.zeros(1, dtype=dtype, device=positions.device)
        agg0: Optional[Tensor] = None
        for i, layer in enumerate(self.layers):
            if i == 0:
                a_i, own = layer.aggregate_shared(features, sh, radial_basis, senders, receivers, segs)
                atomic_basis = a_i
                agg0 = own
        hist: List[Tensor] = []
        for i, layer in enumerate(self.layers):
            hist.append(features)
            prev: Optional[Tensor] = None
            if i >= 2:
                prev = hist[i - 1]
            agg: Optional[Tensor] = None
            if i == 0:
                agg = agg0
            xp = atomic_basis
            for j, proj in enumerate(self.x_projs):
                if j == i:
                    xp = proj(atomic_basis)
            ms = torch.mean(xp * xp, dim=-1, keepdim=True) + 1e-6
            g = 2.0 * torch.sigmoid(hill[i, 0][:, None] * 0.5 * torch.log(ms) + hill[i, 1][:, None])
            x_feats = xp * torch.rsqrt(ms) * g
            e_f = total
            for j, ro in enumerate(self.f_readouts):
                if j == i:
                    e_f = ro(features, perm, inv, uniq, counts)
            e_node, features = layer(features, x_feats, perm, inv, uniq, counts, sh, radial_basis, senders, receivers, prev,
                                     agg, segs)
            e_x = total
            for j, ro in enumerate(self.x_readouts):
                if j == i:
                    e_x = ro(x_feats, perm, inv, uniq, counts)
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
        return node + self.atom_energies.index_select(0, species)
