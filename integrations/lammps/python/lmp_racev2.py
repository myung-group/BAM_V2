"""Helper for LAMMPS pair_style racev2/torch (pair_racev2_torch.cpp).

Builds the model folder exactly as dsMD does (mlip_convert.pytorch_runner.load) and calls PyTorchModel.run with DLPack
capsules (dsMD: PyTorchModelRunner.cpp), with dsMD's 3 warm-up calls on 2 atoms (LibTorchBackend::warm_up).
Inputs from LAMMPS are host memoryviews (no copies on the Python side except the transfers to / from the GPU).
"""
import json
import os
import sys
import time

import torch
from torch.utils.dlpack import to_dlpack

EV_TO_KCAL = 23.0605          # dsMD LibTorchBackend.cpp kEvToKcalPerMol (default of the pair style for units real)


class _CudaArray:
    def __init__(self, ptr, n):
        self.__cuda_array_interface__ = {"shape": (n,), "typestr": "<i4", "data": (int(ptr), False), "version": 3,
                                         "stream": None}


def _dev_int32(ptr, n, device):
    if n == 0:
        return torch.zeros(0, dtype=torch.int32, device=device)
    return torch.as_tensor(_CudaArray(ptr, n), device=device)


class Runner:
    def __init__(self, folder: str, device_index: int, order: str = "il128", energy_unit: float = EV_TO_KCAL):
        # the torch.compile path of the racev2 adapter (the fast one) unless the user chose otherwise (RACEV2_TORCH_COMPILE=0: eager)
        os.environ.setdefault("RACEV2_TORCH_COMPILE", "1")
        self.unit = float(energy_unit)                            # eV -> LAMMPS energy unit (pair style: real or metal)
        exe = os.path.basename(sys.executable or "")
        if not exe.startswith("python"):
            # embedded in LAMMPS, sys.executable is the lmp binary; torch inductor starts its compile workers with it
            for root in (os.environ.get("CONDA_PREFIX"), sys.prefix, sys.base_prefix):
                cand = [os.path.join(root, "bin", n) for n in ("python", "python3")] if root else []
                cand = [c for c in cand if os.path.exists(c)]
                if cand:
                    sys.executable = cand[0]
                    break
        # as dsMD LibTorchBackend.cpp fix_cueq_kernel_choice(): CUEQUIVARIANCE_OPS_U1D_ALGOS=0 unless the user set it, before
        # cuEquivariance is loaded (otherwise it times dozens of kernel variants for every new edge count, i.e. every MD step).
        # Set with putenv after start-up, like dsMD's setenv, so the adapter sees it as the program default (not a user setting)
        # and applies the same rule (kept below 100 edges per node, removed for its one-time tuning above).
        # LMP_RACEV2_CUE_DEFAULT=0: leave the environment alone (behaviour of the first version of this helper).
        if os.environ.get("LMP_RACEV2_CUE_DEFAULT", "1") == "1" and "CUEQUIVARIANCE_OPS_U1D_ALGOS" not in os.environ:
            os.environ["CUEQUIVARIANCE_OPS_U1D_ALGOS"] = "0"
        from mlip_convert.pytorch_runner import load
        meta = json.load(open(os.path.join(folder, "metadata.json")))
        if not meta.get("edge_shifts"):
            raise ValueError("lmp_racev2: model folder without edge shifts")
        self.dtype = torch.float32 if meta["dtype"] == "float32" else torch.float64
        self.cutoff = float(meta["cutoff"])
        self.dev = torch.device("cuda", int(device_index))
        torch.cuda.set_device(self.dev)
        self.model = load(folder, int(device_index))
        if order == "center":
            self.block = 0
        elif order.startswith("il"):
            self.block = int(order[2:])
        else:
            raise ValueError(f"lmp_racev2: order {order}: il<B> or center")
        self.timing = os.environ.get("LMP_RACEV2_TIMING", "0") == "1"
        self.t = {"h2d": 0.0, "edges": 0.0, "model": 0.0, "d2h": 0.0, "graph": 0.0}
        self.calls = 0
        self.nvtx = os.environ.get("LMP_RACEV2_NVTX", "0") == "1"
        self._warm_up(meta["elements"][0])
        self.pi = None
        # LMP_RACEV2_ORDER_PRE=1 (default): the il<B> order is applied to the candidates once per neighbor build (rank of a
        # candidate inside its center) and the per-step selection keeps that order (stable compaction): no per-step argsort /
        # bincount. 0: per-step il<B> over the selected edges (as before).
        self.order_pre = os.environ.get("LMP_RACEV2_ORDER_PRE", "1") == "1"
        self.ordered = False
        # LMP_RACEV2_GC_FREEZE=1: after the 3rd step (shapes compiled) collect once and gc.freeze() the surviving objects, so
        # that Python's cyclic GC does not re-scan the large torch.compile / inductor object graph during the MD loop
        self.gc_freeze = os.environ.get("LMP_RACEV2_GC_FREEZE", "0") == "1"

    def _run(self, pos, z, ei, sh, n_owned):
        out = self.model.run(to_dlpack(pos.contiguous()), to_dlpack(z.contiguous()), to_dlpack(ei.contiguous()),
                             to_dlpack(sh.contiguous()), int(n_owned))
        return [torch.from_dlpack(c) for c in out]

    def _warm_up(self, z0):
        pos = torch.zeros((2, 3), dtype=self.dtype, device=self.dev)
        pos[1, 0] = 0.5 * self.cutoff
        z = torch.full((2,), int(z0), dtype=torch.int64, device=self.dev)
        ei = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64, device=self.dev)
        sh = torch.zeros((2, 3), dtype=self.dtype, device=self.dev)
        with torch.no_grad():
            for _ in range(3):
                self._run(pos, z, ei, sh, 1)
        torch.cuda.synchronize(self.dev)

    def set_graph(self, pi, pj, us, z, npairs, nlocal, h):
        t0 = time.perf_counter()
        d = self.dev
        self.pi = torch.frombuffer(pi, dtype=torch.int32, count=npairs).to(d).long() if npairs else torch.zeros(0, dtype=torch.long, device=d)
        self.pj = torch.frombuffer(pj, dtype=torch.int32, count=npairs).to(d).long() if npairs else torch.zeros(0, dtype=torch.long, device=d)
        u = torch.frombuffer(us, dtype=torch.int8, count=3 * npairs).to(d).view(npairs, 3).double() if npairs else \
            torch.zeros((0, 3), dtype=torch.float64, device=d)
        # LAMMPS h = (xx, yy, zz, yz, xz, xy): a = (xx, 0, 0), b = (xy, yy, 0), c = (xz, yz, zz)
        H = torch.tensor([[h[0], 0.0, 0.0], [h[5], h[1], 0.0], [h[4], h[3], h[2]]], dtype=torch.float64, device=d)
        self.shift = u @ H                                        # exact lattice vectors (integer x box)
        self.z = torch.frombuffer(z, dtype=torch.int32, count=nlocal).to(d).long()
        self.nlocal = nlocal
        self._preorder()
        if self.timing:
            torch.cuda.synchronize(d)
        self.t["graph"] += time.perf_counter() - t0

    def set_atoms(self, xall, owner, img, z, nall, nlocal, h, cutn, cand=(0, 0, 0, 0)):
        """GPU neighbor search (pair style option, LMP_RACEV2_GPU_NEIGH=1): local + ghost positions (nall x 3 f64), owner (local
        index of each atom, int32), integer image of each atom relative to its owner (int8 x 3), atomic numbers of the local atoms.
        Candidates = (i local, j any) with |x_j - x_i|^2 <= cutn^2 (cutoff + skin, as LAMMPS' full list), from a cell list
        (cell edge >= cutn); order: center-major, 27 neighbor cells in (dx, dy, dz) order, ascending j inside a cell.
        Stored as (center i, owner of j, shift = image of j . h): the same per-step arrays as set_graph."""
        t0 = time.perf_counter()
        d = self.dev
        X = torch.frombuffer(xall, dtype=torch.float64, count=3 * nall).view(nall, 3).to(d)
        own = torch.frombuffer(owner, dtype=torch.int32, count=nall).to(d).long()
        im = torch.frombuffer(img, dtype=torch.int8, count=3 * nall).to(d).view(nall, 3).double()
        H = torch.tensor([[h[0], 0.0, 0.0], [h[5], h[1], 0.0], [h[4], h[3], h[2]]], dtype=torch.float64, device=d)
        if cand[0]:
            # candidates already built by the pair style's CUDA cell list (librv2lmpdev, same order rule as below): device
            # pointers of int32 (centre, neighbour) arrays, copied into torch tensors here
            n = int(cand[3])
            ci = _dev_int32(cand[1], n, d).long()
            jj = _dev_int32(cand[2], n, d).long()
            self.pi, self.pj = ci, own[jj]
            self.shift = im[jj] @ H
            self.z = torch.frombuffer(z, dtype=torch.int32, count=nlocal).to(d).long()
            self.nlocal = nlocal
            self._preorder()
            if self.timing:
                torch.cuda.synchronize(d)
            self.t["graph"] += time.perf_counter() - t0
            return
        lo = X.min(0).values
        ext = X.max(0).values - lo
        nc = torch.clamp((ext / cutn).floor(), 1, 1024).long()
        size = torch.maximum(ext / nc, torch.full_like(ext, cutn))
        ncl = [int(v) for v in nc.tolist()]                                   # host sync (build steps only)
        c3 = torch.minimum(((X - lo) / size).floor().long(), nc - 1).clamp_(min=0)
        cid = (c3[:, 0] * ncl[1] + c3[:, 1]) * ncl[2] + c3[:, 2]
        ncell = ncl[0] * ncl[1] * ncl[2]
        cid_s, order = torch.sort(cid, stable=True)                           # ascending atom index inside a cell
        counts = torch.bincount(cid_s, minlength=ncell)
        start = torch.cumsum(counts, 0) - counts
        mc = int(counts.max())
        offs = torch.tensor([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)], device=d)
        cutnsq = cutn * cutn
        pis, pjs = [], []
        chunk = max(1, int(1e7 // (27 * max(mc, 1))))
        slot = torch.arange(mc, device=d)
        for a in range(0, nlocal, chunk):
            b = min(nlocal, a + chunk)
            ci = torch.arange(a, b, device=d)
            nb = c3[a:b, None, :] + offs[None]                                # (n, 27, 3)
            ok = ((nb >= 0) & (nb < nc)).all(2)
            nbid = ((nb[..., 0] * ncl[1] + nb[..., 1]) * ncl[2] + nb[..., 2]).clamp_(0, ncell - 1)
            cnt = torch.where(ok, counts[nbid], 0)                            # (n, 27)
            valid = slot[None, None, :] < cnt[..., None]                      # (n, 27, mc)
            pos = (start[nbid][..., None] + slot[None, None, :]).clamp_(max=nall - 1)
            j = order[pos]
            dv = X[j] - X[ci][:, None, None, :]
            r2 = dv[..., 0] * dv[..., 0] + dv[..., 1] * dv[..., 1] + dv[..., 2] * dv[..., 2]
            keep = valid & (j != ci[:, None, None]) & (r2 <= cutnsq)
            ii, oo, kk = torch.nonzero(keep, as_tuple=True)                   # row-major: center, cell slot, atom
            pis.append(ii + a)
            pjs.append(j[ii, oo, kk])
        self.pi = torch.cat(pis)
        jj = torch.cat(pjs)
        self.pj = own[jj]
        self.shift = im[jj] @ H                                               # exact lattice vectors (integer x box)
        self.z = torch.frombuffer(z, dtype=torch.int32, count=nlocal).to(d).long()
        self.nlocal = nlocal
        self._preorder()
        if self.timing:
            torch.cuda.synchronize(d)
        self.t["graph"] += time.perf_counter() - t0

    def _preorder(self):
        self.ordered = False
        if not (self.order_pre and self.block > 0 and self.pi.numel()):
            return
        B = self.block
        ei = self.pi
        counts = torch.bincount(ei, minlength=self.nlocal)
        start = torch.cumsum(counts, 0) - counts
        rank = torch.arange(ei.numel(), device=ei.device) - start[ei]       # candidates are center-major
        key = ((ei // B) * (1 << 20) + rank) * B + (ei % B)
        perm = torch.argsort(key)
        self.pi, self.pj, self.shift = self.pi[perm], self.pj[perm], self.shift[perm]
        self.ordered = True

    def _edges(self, x):
        vec = x[self.pj] - x[self.pi] + self.shift
        keep = (vec * vec).sum(1) < self.cutoff * self.cutoff     # dsMD EdgeBuilder: r^2 < cutoff^2 (double)
        sel = torch.nonzero(keep).squeeze(1)                      # ascending: centers non-decreasing (center-major)
        ei, ej = self.pi[sel], self.pj[sel]
        sh = self.shift[sel]
        if self.block > 0 and sel.numel() and not self.ordered:
            B = self.block
            counts = torch.bincount(ei, minlength=self.nlocal)
            start = torch.cumsum(counts, 0) - counts
            rank = torch.arange(ei.numel(), device=ei.device) - start[ei]
            key = ((ei // B) * (1 << 20) + rank) * B + (ei % B)  # block, then round robin over the block's centers
            perm = torch.argsort(key)
            ei, ej, sh = ei[perm], ej[perm], sh[perm]
        return torch.stack([ei, ej]), sh

    def _gc_step(self):
        if self.gc_freeze and self.calls == 3:
            import gc
            gc.collect()
            gc.freeze()

    def compute(self, x_mv, f_mv, nlocal, need):
        self._gc_step()
        tm = self.timing
        d = self.dev
        nv = self.nvtx
        if nv: torch.cuda.nvtx.range_push("lmp_h2d_edges")
        t0 = time.perf_counter()
        xh = torch.frombuffer(x_mv, dtype=torch.float64, count=3 * nlocal).view(nlocal, 3)
        x = xh.to(d)
        if tm:
            torch.cuda.synchronize(d); t1 = time.perf_counter(); self.t["h2d"] += t1 - t0; t0 = t1
        with torch.no_grad():
            ei, sh = self._edges(x)
        if tm:
            torch.cuda.synchronize(d); t1 = time.perf_counter(); self.t["edges"] += t1 - t0; t0 = t1
        if nv: torch.cuda.nvtx.range_pop()
        with torch.no_grad():
            energy, _, forces, virial = self._run(x.to(self.dtype), self.z, ei, sh.to(self.dtype), nlocal)
            if nv: torch.cuda.nvtx.range_push("lmp_d2h")
            fh = (forces.to(torch.float64) * self.unit).cpu()
        if tm:
            t1 = time.perf_counter(); self.t["model"] += t1 - t0; t0 = t1
        torch.frombuffer(f_mv, dtype=torch.float64, count=3 * nlocal).view(nlocal, 3).add_(fh)
        if nv: torch.cuda.nvtx.range_pop()
        self.calls += 1
        self.last_edges = ei.shape[1]
        if tm:
            self.t["d2h"] += time.perf_counter() - t0
        if not need:
            return None
        w = (virial.reshape(-1).to(torch.float64) * self.unit).cpu().tolist()
        if len(w) == 1:
            w = [w[0] / 3.0] * 3
        return (float(energy.item()) * self.unit, w[0], w[1], w[2])

    def launch(self, x_mv, nlocal):
        """Asynchronous step (fix race/sync): as compute() without energy / virial, but returns once the model's kernels and
        the force copy into a pinned host buffer are queued; finish() waits for them and adds the forces."""
        self._gc_step()
        d = self.dev
        xh = torch.frombuffer(x_mv, dtype=torch.float64, count=3 * nlocal).view(nlocal, 3)
        x = xh.to(d)
        with torch.no_grad():
            ei, sh = self._edges(x)
            energy, _, forces, virial = self._run(x.to(self.dtype), self.z, ei, sh.to(self.dtype), nlocal)
            if getattr(self, "pin", None) is None or self.pin.shape[0] != nlocal:
                self.pin = torch.empty((nlocal, 3), dtype=torch.float64, pin_memory=True)
                self.ev = torch.cuda.Event()
            self.pin.copy_(forces.to(torch.float64) * self.unit, non_blocking=True)
            self.ev.record()
        self.calls += 1
        self.last_edges = ei.shape[1]

    def finish(self, f_mv, nlocal):
        self.ev.synchronize()
        torch.frombuffer(f_mv, dtype=torch.float64, count=3 * nlocal).view(nlocal, 3).add_(self.pin)

    # ---- direct call (LMP_RACEV2_DIRECT=1): the pair style calls PyTorchModel.run itself from C++, with no Python frame of this
    # helper below it -- the way dsMD's PyTorchModelRunner.cpp calls it.  prepare() -> capsules, C++ -> model.run, after()
    def model_run(self):
        torch.set_grad_enabled(False)      # as dsMD's torch::NoGradGuard around the call (the model enables grad inside)
        return self.model.run

    def prepare(self, x_mv, nlocal):
        self._gc_step()
        d = self.dev
        xh = torch.frombuffer(x_mv, dtype=torch.float64, count=3 * nlocal).view(nlocal, 3)
        x = xh.to(d)
        ei, sh = self._edges(x)
        pos, sh = x.to(self.dtype).contiguous(), sh.to(self.dtype).contiguous()
        ei = ei.contiguous()
        self._keep = (pos, ei, sh)
        self.calls += 1
        self.last_edges = ei.shape[1]
        return (to_dlpack(pos), to_dlpack(self.z), to_dlpack(ei), to_dlpack(sh))

    def after(self, out, f_mv, nlocal, need, queue_only):
        energy, _, forces, virial = [torch.from_dlpack(c) for c in out]
        self._keep = None
        if queue_only:     # asynchronous step (fix race/sync): finish() adds the forces
            if getattr(self, "pin", None) is None or self.pin.shape[0] != nlocal:
                self.pin = torch.empty((nlocal, 3), dtype=torch.float64, pin_memory=True)
                self.ev = torch.cuda.Event()
            self.pin.copy_(forces.to(torch.float64) * self.unit, non_blocking=True)
            self.ev.record()
            return None
        fh = (forces.to(torch.float64) * self.unit).cpu()
        torch.frombuffer(f_mv, dtype=torch.float64, count=3 * nlocal).view(nlocal, 3).add_(fh)
        if not need:
            return None
        w = (virial.reshape(-1).to(torch.float64) * self.unit).cpu().tolist()
        if len(w) == 1:
            w = [w[0] / 3.0] * 3
        return (float(energy.item()) * self.unit, w[0], w[1], w[2])

    def report(self):
        try:
            if self.calls:
                msg = f"[lmp_racev2] {self.calls} calls, last {self.last_edges} edges"
                if self.timing:
                    msg += " | " + " ".join(f"{k} {1e3 * v / self.calls:.2f}" for k, v in self.t.items()) + " ms/call"
                sys.stderr.write(msg + "\n")
        except Exception:
            pass
