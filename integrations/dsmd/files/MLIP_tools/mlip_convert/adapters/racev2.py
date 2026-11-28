"""RACE v2 (myung-group/BAM_V2), PyTorch port race_v2_torch: the adapter of the converter (PyTorch mode).

The model file is what `python -m race_v2_torch.convert --ckpt <race_v2 checkpoint .pkl> --out model.pt` writes. The port is
plain Python (dictionaries of intermediate arrays, per-species loops), so it is converted with --backend pytorch only.

Input the adapter builds for the port (race_v2_torch.model.RACEv2):
      receivers = edge_index[0], senders = edge_index[1]: the port's edge vector is x_sender - x_receiver (+ image), which is the
                  MD's pos[edge_index[1]] - pos[edge_index[0]] + shift with the receiver in row 0
      r_feat = r_dist = that vector (the port keeps two copies only to reproduce the rounding of the JAX model)
Output: the node energies of RACEv2.run_layers + the per-element E0 of the training config, per atom.

--accel e3nn  the port's own edge tensor product (plain PyTorch); edge chunks (use_edge_chunks) when the edges do not fit
--accel cueq  one fused cuEquivariance kernel per layer (RACEv2.use_tp_kernel('cue')): the fast path
Core exclusion: on, as the port's ASE calculator (the table stored in the model file, else the table of the v2.1 training data).
Layer exchange (--layer-exchange, forward_layered): the only per-node array a RACE v2 layer reads at its senders is the layer input
h_i (the atomic basis A_i, the x features, the Chebyshev history, the readouts, pair repulsion and ZBL are all read at the
receiver), so the ghost layer is one cutoff deep and h_i of the ghosts comes from dsmd::halo_exchange before every layer i >= 1
(h_0 is the species embedding, which a ghost computes itself). Every node-wise operation runs on the owned rows only.
"""
from pathlib import Path
from typing import Dict, Optional

import torch
from torch import Tensor

from .base import MLIPAdapter

# fast node path of the torch.compile path (RACEv2Script node_fast_min) above this many nodes when RACEV2_TORCH_NODE_FAST_MIN is
# not set. Measured in dsMD (float32, 1 GH200; ms/step, other path -> fast path): LPSC 416 atoms 23.9 -> 50.5, Cu 864
# 35.8 -> 42.2, LPSC 1,404 42.4 -> 50.0 (slower: the fast path costs ~45-50 ms up to ~2,000 nodes), Cu 2,048 75.8 -> 51.8,
# water 3,000 81.4 -> 79.7, LPSC 3,328 66.0 -> 61.9 (faster). The eager / TorchScript default (4096) was set when the compiled
# graph still had host syncs.
_COMPILE_NODE_FAST_MIN = 1536
# RACEV2_TORCH_CUE_TUNE=auto: cuEquivariance chooses its kernels itself from this many edges per node on (water, 143: faster;
# LPSC, 68: no gain, dsMD's fixed choice kept)
_CUE_TUNE_MIN_DEGREE = 100
_U1D = "CUEQUIVARIANCE_OPS_U1D_ALGOS"
# defaults of the stage-2 knobs of the torch.compile path (RACEV2_TORCH_NODE_LAYOUT, RACEV2_TORCH_RADIAL_HIDDEN,
# RACEV2_TORCH_RADIAL_DX; see RACEv2Adapter.__init__)
# Defaults since snapshot 92c (job 22439: f64 gates PASS; float32 dsMD, 2 rounds, old -> kernel -> + fused2 -> + lt: water 12,000
# 215.8 -> 189.5 -> 181.2 -> 179.9 ms/step, LPSC 17,836 200.8 -> 158.3 -> 152.4 -> 150.2; measured with RACEV2_TORCH_NODE_SORT=1,
# the default is 0 since 92c). Old values: e3nn, mm, mm.
_KL_DEFAULTS = dict(layout="kernel", hidden="fused2", dx="lt", radial_w="auto", rows="auto")
# RACEV2_TORCH_RADIAL_ROWS=auto: shared radial rows when at most this fraction of the edges needs a row of its own
# (RACEV2_TORCH_ROWS_AUTO_MAX; water 0.72, one species 0.5, no same-species pair 1.0)
_ROWS_AUTO_MAX = 0.95
# ... and only from this many edges (per rank) on (RACEV2_TORCH_ROWS_MIN_EDGES): below it the compiled call is bound by the CPU's
# kernel launches and the ~200 more kernels per step of the shared rows cost more than the smaller radial MLP saves (job 22463:
# LPSC 3,328 atoms, 228 k edges, 37.95 -> 48.53 ms/step, GPU busy 31.2 -> 30.9 ms; water 3,000, 428 k edges: 50.60 -> 49.60)
# 92g: raised to 1,000,000 (job 22467, 1 round, DEF(400 k) / shared / per edge: LPSC 6,500 (~450 k edges) 62.00 / 63.57 /
# 58.45, water 3,000 (428 k) 49.14 / 48.79 / 48.08; LPSC 11,232 (786 k) shared -0.8 ms in job 22456 = noise; gains from LPSC 17,836 on)
_ROWS_MIN_EDGES = 1000000
_ROW_HEADROOM = 1.02
# RACEV2_TORCH_NODE_ORDER (see RACEv2Adapter._edge_node_order): default edge since snapshot 92f (job 22463, f32 ms/step, 2 rounds:
# water 12,000 165.18 -> 162.59, LPSC 17,836 144.63 -> 145.12; atoms in a random order 182.76 -> 162.75 and 157.79 -> 145.55)
_NODE_ORDER_DEFAULT = "edge"


def _set_at_launch(name: str) -> bool:
    """True when the variable was in the environment the process started with, i.e. the user's own setting: dsMD sets its
    defaults later with setenv, which /proc/self/environ (the start-up environment) does not show. True when it cannot tell."""
    try:
        with open("/proc/self/environ", "rb") as f:
            return any(v.startswith(name.encode() + b"=") for v in f.read().split(b"\0"))
    except OSError:
        return True


def _pool_keep(device_index: int) -> str:
    """Release threshold of the device's default (= current) CUDA memory pool -> UINT64_MAX, through the driver API: memory that
    cuEquivariance frees with cudaFreeAsync (the index-sort buffers of its CSR forward plan, allocated at every call) stays
    mapped in the pool instead of being returned at every synchronization; its planner then keeps the CSR plan. Process-wide,
    changes no numbers. -> a short report (return codes)."""
    import ctypes
    cu = ctypes.CDLL("libcuda.so.1")
    rc = [cu.cuInit(0)]
    dev = ctypes.c_int()
    rc.append(cu.cuDeviceGet(ctypes.byref(dev), int(device_index)))
    v = ctypes.c_uint64(0xFFFFFFFFFFFFFFFF)
    for getter in (cu.cuDeviceGetDefaultMemPool, cu.cuDeviceGetMemPool):
        p = ctypes.c_void_p()
        rc.append(getter(ctypes.byref(p), dev))
        rc.append(cu.cuMemPoolSetAttribute(p, 4, ctypes.byref(v)))      # 4 = CU_MEMPOOL_ATTR_RELEASE_THRESHOLD
    return "ok" if not any(rc) else f"driver return codes {rc}"


def _note(msg: str) -> None:
    import sys
    sys.stderr.write(f"[racev2] {msg}\n")
    sys.stderr.flush()


class _HostCounts:
    """RACEV2_TORCH_ASYNC_COUNTS: the species counts of a call (n_species int64) copied to page-locked host memory without
    waiting (cudaMemcpyAsync + an event), read after the model's work is queued; by then the copy, queued before that work, is
    done, so the wait does not stall the GPU. The buffer comes from the driver (cuMemHostAlloc) and is never freed: a torch pinned
    buffer still alive when dsMD tears down CUDA at exit makes the process abort in its destructor (job 22358)."""

    def __init__(self, buf: Tensor):
        self.buf = buf
        self.ev = torch.cuda.Event()

    @staticmethod
    def make(n: int):
        """-> _HostCounts, or None (with a note) when no page-locked buffer can be made."""
        try:
            import ctypes
            cu = ctypes.CDLL("libcuda.so.1")
            p = ctypes.c_void_p()
            rc = cu.cuMemHostAlloc(ctypes.byref(p), ctypes.c_size_t(8 * n), ctypes.c_uint(1))   # 1 = CU_MEMHOSTALLOC_PORTABLE
            if rc != 0 or not p.value:
                raise RuntimeError(f"cuMemHostAlloc returned {rc}")
            return _HostCounts(torch.frombuffer((ctypes.c_int64 * n).from_address(p.value), dtype=torch.int64))
        except Exception as err:  # noqa: BLE001
            _note(f"RACEV2_TORCH_ASYNC_COUNTS: no page-locked host buffer ({err}); the counts are read with a synchronization")
            return None

    def start(self, counts: Tensor) -> None:
        self.buf.copy_(counts, non_blocking=True)
        self.ev.record()

    def get(self):
        self.ev.synchronize()
        return self.buf.tolist()


class _Groups:
    """A node reservation of the compiled graph: the species present (uniq) and the nodes reserved for each (reserved), as
    Python ints (the graph is specialised on them) and on the device (for the padding species, _Groups.fill)."""

    def __init__(self, uniq, reserved, device):
        self.uniq, self.reserved = uniq, reserved
        self.n_pad = sum(reserved)
        self.uniq_t = torch.tensor(uniq, dtype=torch.int64, device=device)
        self.reserved_t = torch.tensor(reserved, dtype=torch.int64, device=device)

    def fill(self, counts: Tensor, k: int) -> Tensor:
        """Species of the k padding nodes computed on the device from the counts (no host value needed): reserved - count copies
        of every species present, in the order of uniq (the list the blocking path builds on the host). Counts that do not fit
        the reservation give some other in-range species, never an index error; the caller then discards the result."""
        deficit = torch.clamp(self.reserved_t - counts.index_select(0, self.uniq_t), min=0)
        idx = torch.searchsorted(torch.cumsum(deficit, 0), torch.arange(k, dtype=torch.int64, device=counts.device), right=True)
        return self.uniq_t.index_select(0, torch.clamp(idx, max=len(self.uniq) - 1))


def load_racev2_model(model_path: str, accel: str = "e3nn", core_exclusion: bool = True) -> torch.nn.Module:
    try:
        from race_v2_torch.model import RACEv2
        from race_v2_torch.calculator import DEFAULT_CORE_EXCLUSION
    except ImportError as error:
        raise ValueError("converting a RACE v2 model needs the race_v2_torch package (git clone "
                         "https://github.com/myung-group/BAM_V2 and put <BAM_V2>/race_v2_torch on PYTHONPATH): "
                         f"{error}") from error
    model = RACEv2.load(model_path)
    if core_exclusion and model.core_r_in is None:
        model.set_core_exclusion(DEFAULT_CORE_EXCLUSION)
    elif not core_exclusion:
        model.set_core_exclusion(None)
    return model


class RACEv2Adapter(MLIPAdapter):
    model_family = "racev2"
    supports_shifts = True
    scriptable = False          # race_v2_torch is not TorchScript: --backend pytorch
    supports_layer_exchange = True
    edge_receiver_row = 0       # the messages of edge (edge_index[0], edge_index[1]) are summed onto edge_index[0]
    edge_chunk = 4096           # edges per chunk of the plain edge tensor product when use_edge_chunks is on
    # torch.compile path (_atom_energy_compiled): inputs with fewer atoms run uncompiled (dsMD's warm-up calls have 2 atoms);
    # edge bucket of the first call ceil(edges * headroom / align) * align, 1 % above the count on one rank (the edge count of an
    # MD run moves by a few 0.1 %), 3 % on several ranks; every later bucket (a call with more edges than the bucket) 3 %; a
    # species' node reservation grows by 3 % when it is exceeded
    _COMPILE_MIN_ATOMS = 16
    _EDGE_HEADROOM_ONE = 1.01
    _EDGE_HEADROOM_MULTI = 1.03
    _EDGE_GROWTH = 1.03
    _NODE_HEADROOM = 1.03

    def __init__(self, model: torch.nn.Module, model_name: str = "racev2", accel: str = "e3nn"):
        super().__init__([int(z) for z in model.atomic_numbers])
        if accel not in ("e3nn", "cueq"):
            raise ValueError(f"--accel {accel}: the racev2 adapter has e3nn (plain PyTorch) and cueq")
        self.accel = accel
        self.model = model
        self.model_name = model_name
        self.cutoff = float(model.cutoff)
        self.num_layers = int(model.n_layers)
        import os
        self._use_compile = accel == "cueq" and os.environ.get("RACEV2_TORCH_COMPILE", "0") == "1"
        # dsMD fixes cuEquivariance's kernel choice (CUEQUIVARIANCE_OPS_U1D_ALGOS=0) because the problem size of a rank changes
        # at every neighbor rebuild and cuEquivariance would time its kernel variants again each time. The compiled path has
        # static shapes (edge buckets, node reservations), so cuEquivariance can time them once per shape and pick its CSR
        # forward plan. RACEV2_TORCH_CUE_TUNE (compiled path only; the variable is changed at the first compiled call, never for
        # dsMD's warm-up calls, the uncompiled small inputs or the layer-exchange path, and never when the user set it):
        #   auto (default)  remove dsMD's 0 when the input has at least _CUE_TUNE_MIN_DEGREE edges per node
        #   1               remove dsMD's 0
        #   0               keep it
        # libcue_ops reads the variable for every new problem shape, so removing it at the first compiled call takes effect.
        # Measured in dsMD (float32, 1 GH200, ms/step, own vs fixed choice): water 3,000 atoms 79.4-82.0 vs 83.0-84.2, water
        # 12,000 280.4 vs 290.1, Cu 2,048 52.2 vs 55.8, LPSC 6,500 95.0 vs 96.4, LPSC 1,404 43.1 vs 43.6, LPSC 3,328 57.4-61.9
        # vs 57.7-58.8 (the own choice is timing-based and varies from run to run); auto: water 3,000 79.95, 12,000 281.0
        self._cue_tune = os.environ.get("RACEV2_TORCH_CUE_TUNE", "auto") or "auto"
        if self._cue_tune not in ("auto", "1", "0"):
            raise ValueError(f"RACEV2_TORCH_CUE_TUNE={self._cue_tune}: auto, 1 or 0")
        if not self._use_compile:
            self._cue_tune = "0"
        if accel == "cueq":
            model.use_tp_kernel("cue")
        # RACEV2_TORCH_REMAT=1 (read when dsMD builds the model): every layer is computed again in the backward pass instead of
        # keeping its intermediate arrays: about half the GPU memory, slower
        model.remat_layers = os.environ.get("RACEV2_TORCH_REMAT", "0") == "1"
        # Edge chunks: the edges of every aggregation in pieces (radial MLP -> kernel -> sum), each recomputed in the backward
        # pass, so the radial weights (E x n_weights, the largest array) exist for one piece at a time. With the fused cue kernel
        # a piece is large (the kernel is one launch per piece); RACEV2_TORCH_EDGE_CHUNK=<edges per piece> switches it on from
        # the start, otherwise pytorch_runner.py switches it on when a step runs out of GPU memory.
        if accel == "cueq":
            self.edge_chunk = 131072
        self._compiled = None
        self._core = None
        self._e_pad = 0
        # more than one MPI rank: the ghosts change at every neighbor rebuild, so the node reservation and the edge bucket get
        # more headroom at once
        world = 1
        for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE"):
            if os.environ.get(key, "").isdigit():
                world = max(world, int(os.environ[key]))
        self._multi_rank = world > 1
        # torch.compile path (see _atom_energy_compiled), read when dsMD builds the model: RACEV2_TORCH_CUE_TUNE (above),
        # RACEV2_TORCH_POOL_KEEP (1, default: _pool_keep() before the first call), RACEV2_TORCH_NODE_FAST_MIN (fast node path
        # above this many nodes, default _COMPILE_NODE_FAST_MIN)
        self._pad_rows = (None, None)          # ((e_pad, n), padding rows of the bucket)
        self._pool_keep_todo = os.environ.get("RACEV2_TORCH_POOL_KEEP", "1") == "1"
        fast_min = os.environ.get("RACEV2_TORCH_NODE_FAST_MIN", "").strip()
        self._compile_fast_min = int(fast_min) if fast_min else _COMPILE_NODE_FAST_MIN
        self._caps: Dict[int, int] = {}        # species index -> nodes reserved for it in the compiled graph
        self._filler = (None, None)            # (deficit per species present, padding species on the device)
        # knobs of the torch.compile path (read when dsMD builds the model; see _atom_energy_compiled). Default ON in the
        # compiled path only (eager, layer exchange, TorchScript and training never use them):
        #   RACEV2_TORCH_RADIAL_TRITON    1 (default): the last layer of every radial MLP as a Triton kernel
        #                                 (race_v2_torch/radial_triton.py); 0: torch matmul
        # opt-in knobs of the torch.compile path:
        #   RACEV2_TORCH_ASYNC_COUNTS=1   no host synchronization in the call: the species counts come to the host asynchronously
        #                                 and are checked after the model's work is queued (_HostCounts)
        #   RACEV2_TORCH_CUDA_GRAPH=1     forward and backward of the compiled call as two CUDA graphs (torch.cuda.
        #                                 make_graphed_callables), captured again when the edge bucket or the reservation changes
        rt = (os.environ.get("RACEV2_TORCH_RADIAL_TRITON", "1") or "1").strip()
        if rt not in ("0", "1"):
            raise ValueError(f"RACEV2_TORCH_RADIAL_TRITON={rt}: 1 (default) or 0")
        self._radial_triton = self._use_compile and rt == "1"
        self._async_counts = os.environ.get("RACEV2_TORCH_ASYNC_COUNTS", "0") == "1"
        self._graph_mode = self._use_compile and os.environ.get("RACEV2_TORCH_CUDA_GRAPH", "0") == "1"
        # default ON in the compiled path only (like RACEV2_TORCH_RADIAL_TRITON):
        #   RACEV2_TORCH_EDGE_TP          csr (default): edge tensor products of the compiled call by the receiver-CSR CUDA
        #                                 kernels (race_v2_torch/edge_tp_csr.py; first derivatives only = inference forces);
        #                                 cue (or 0): cuEquivariance. The other paths always use cuEquivariance.
        et = (os.environ.get("RACEV2_TORCH_EDGE_TP", "csr") or "csr").strip()
        et = {"0": "cue", "1": "csr"}.get(et, et)
        if et not in ("cue", "csr"):
            raise ValueError(f"RACEV2_TORCH_EDGE_TP={et}: csr (default) or cue")
        self._edge_tp = et if self._use_compile else "cue"
        if self._use_compile and os.environ.get("OMPI_COMM_WORLD_RANK", os.environ.get("PMI_RANK", "0")) in ("", "0"):
            _note(f"torch.compile path: edge TP {self._edge_tp} ("
                  + ("receiver-CSR CUDA kernel, default; RACEV2_TORCH_EDGE_TP=cue for cuEquivariance"
                     if self._edge_tp == "csr" else "cuEquivariance; default csr")
                  + "), radial MLP last layer "
                  + ("Triton (default; RACEV2_TORCH_RADIAL_TRITON=0 for torch matmul)" if self._radial_triton
                     else "torch matmul (RACEV2_TORCH_RADIAL_TRITON=0; default Triton)"))
        # stage 2 (compiled path only; race_v2_torch/script_kl.py, kernel_ops.py; the port of the JAX node-side / radial work):
        #   RACEV2_TORCH_NODE_LAYOUT     e3nn: RACEv2Script's node path (NodeFastTS) | kernel: the layers on per-degree
        #                                blocks [N, 2l+1, channels] (RACEv2KL.energy_kl) above RACEV2_TORCH_NODE_FAST_MIN nodes
        #                                (default 1536; at or below it the e3nn path); needs RACEV2_TORCH_EDGE_TP=csr
        #   RACEV2_TORCH_EDGE_TP_OUT     (kernel layout) lsplit: the csr edge kernel writes one array per output degree | seg
        #   RACEV2_TORCH_NODE_PROD       (kernel layout) ffi: node_tp CUDA kernel for the two node products | cue
        #   RACEV2_TORCH_NODE_SORT       (kernel layout) 0 (default): species-indexed linears on rows gathered by species |
        #                                1: the whole call on species-sorted nodes (no gathers; gated, but no gain: job 22439
        #                                water 12,000 189.5 vs 188.8 ms with 0, LPSC 17,836 158.3 vs 157.9)
        #   RACEV2_TORCH_RADIAL_HIDDEN   mm: torch matmul + silu per hidden radial layer | fused, fused2: one CUDA kernel
        #   RACEV2_TORCH_RADIAL_DX       mm: torch.mm for the last radial layer's input gradient | lt: cuBLASLt, fixed algorithm
        #                                (RACEV2_TORCH_LT_CFG 'id,tile,stages,splitk,reduction,swizzle,custom') from
        #                                RACEV2_TORCH_LT_MIN_ROWS edges on (default script_kl.LT_MIN_ROWS = 1,000,000; below it
        #                                torch.mm: the gain was measured at 1.25 M and 1.75 M edges only)
        #   RACEV2_TORCH_RADIAL_W        (kernel layout) keep: the radial weights [E, 1472] of every layer are kept for the
        #                                backward pass | remat: recomputed there (one more last-layer product per layer; about
        #                                half the GPU memory) | 1, 2, 3: remat in that many of the 4 big layers | auto: remat in
        #                                as few big layers as needed to fit the GPU (script_kl.set_edge_budget: KEEP_BYTES_E /
        #                                KEEP_BYTES_U / W_BYTES_ROW / AUTO_FRACTION; decided per edge / row bucket; 92e2)
        # Defaults: _KL_DEFAULTS. With every knob at its old value (RACEV2_TORCH_NODE_LAYOUT=e3nn RACEV2_TORCH_RADIAL_HIDDEN=mm
        # RACEV2_TORCH_RADIAL_DX=mm) the module is RACEv2Script itself (snapshot 84a behaviour).
        def knob(name, default, allowed):
            v = (os.environ.get(name, default) or default).strip().lower()
            if v not in allowed:
                raise ValueError(f"{name}={v}: one of {allowed} (default {default})")
            return v
        self._kl = dict(layout=knob("RACEV2_TORCH_NODE_LAYOUT", _KL_DEFAULTS["layout"], ("e3nn", "kernel")),
                        tp_out=knob("RACEV2_TORCH_EDGE_TP_OUT", "lsplit", ("lsplit", "seg")),
                        prod=knob("RACEV2_TORCH_NODE_PROD", "ffi", ("ffi", "cue")),
                        sort=knob("RACEV2_TORCH_NODE_SORT", "0", ("0", "1")) == "1",
                        hidden=knob("RACEV2_TORCH_RADIAL_HIDDEN", _KL_DEFAULTS["hidden"], ("mm", "fused", "fused2")),
                        dx=knob("RACEV2_TORCH_RADIAL_DX", _KL_DEFAULTS["dx"], ("mm", "lt")),
                        radial_w=knob("RACEV2_TORCH_RADIAL_W", _KL_DEFAULTS["radial_w"], ("keep", "remat", "auto", "1", "2", "3")))
        #   RACEV2_TORCH_RADIAL_ROWS     (kernel layout, lsplit) edge: one radial row per edge | shared: the edges i <- j and
        #                                j <- i of one species share a row ("J2": race_v2_torch/kernel_ops_u.py; the pairing is
        #                                made here on the device, _shared_rows) | auto: shared when at most
        #                                RACEV2_TORCH_ROWS_AUTO_MAX (0.95) of the edges need a row of their own and the first
        #                                compiled call has at least RACEV2_TORCH_ROWS_MIN_EDGES (1000000) edges
        #   RACEV2_TORCH_U_BWD           (shared rows) pfirst: pair-rows-first backward kernel | atomic
        #   RACEV2_TORCH_PAIR_CACHE      (shared rows) 1: the pairing is kept while the edge list is unchanged | 0: every call
        rows = knob("RACEV2_TORCH_RADIAL_ROWS", _KL_DEFAULTS["rows"], ("edge", "shared", "auto"))
        self._rows_mode = rows if (self._use_compile and self._kl["layout"] == "kernel" and self._kl["tp_out"] == "lsplit"
                                   and self._edge_tp == "csr") else "edge"
        if rows == "shared" and self._rows_mode != "shared" and self._use_compile:
            raise ValueError("RACEV2_TORCH_RADIAL_ROWS=shared needs RACEV2_TORCH_NODE_LAYOUT=kernel, RACEV2_TORCH_EDGE_TP_OUT=lsplit "
                             "and RACEV2_TORCH_EDGE_TP=csr")
        self._kl["rows"] = "edge" if self._rows_mode == "edge" else "shared"
        self._kl["u_atomic"] = knob("RACEV2_TORCH_U_BWD", "pfirst", ("pfirst", "atomic")) == "atomic"
        self._pair_cache = knob("RACEV2_TORCH_PAIR_CACHE", "1", ("0", "1")) == "1"
        auto_max = os.environ.get("RACEV2_TORCH_ROWS_AUTO_MAX", "").strip()
        self._rows_auto_max = float(auto_max) if auto_max else _ROWS_AUTO_MAX
        min_e = os.environ.get("RACEV2_TORCH_ROWS_MIN_EDGES", "").strip()
        self._rows_min_edges = int(min_e) if min_e else _ROWS_MIN_EDGES
        self._rows_cache = None                # pairing of the last edge list (edge_index copy, uidx, urep, row count)
        self._u_pad = 0                        # row bucket of the compiled graph
        #   RACEV2_TORCH_NODE_ORDER      edge: the compiled call runs on the nodes renumbered by their first receiving edge
        #                                (_edge_node_order; impl_jax5 BAM_NODE_ORDER=edge) | 0: dsMD's atom order
        self._node_order = self._use_compile and knob("RACEV2_TORCH_NODE_ORDER", _NODE_ORDER_DEFAULT, ("edge", "0")) == "edge"
        self._order_note = os.environ.get("OMPI_COMM_WORLD_RANK", os.environ.get("PMI_RANK", "0")) in ("", "0")
        if os.environ.get("RACEV2_TORCH_LT_CFG", "").strip():
            self._kl["lt_cfg"] = os.environ["RACEV2_TORCH_LT_CFG"].strip()
        lt_min = os.environ.get("RACEV2_TORCH_LT_MIN_ROWS", "").strip()
        self._kl["lt_min_rows"] = int(lt_min) if lt_min else 1000000         # = race_v2_torch.script_kl.LT_MIN_ROWS
        if self._kl["layout"] == "kernel" and self._edge_tp != "csr":
            if self._use_compile and "RACEV2_TORCH_NODE_LAYOUT" in os.environ:
                raise ValueError("RACEV2_TORCH_NODE_LAYOUT=kernel needs RACEV2_TORCH_EDGE_TP=csr")
            self._kl["layout"] = "e3nn"
        self._kl_on = self._use_compile and (self._kl["layout"], self._kl["hidden"], self._kl["dx"]) != ("e3nn", "mm", "mm")
        self._host = None                      # _HostCounts (RACEV2_TORCH_ASYNC_COUNTS), made at the first compiled call
        self._groups = None                    # _Groups of the reservation in use
        self._graph = None                     # (key, graphed callable) of RACEV2_TORCH_CUDA_GRAPH
        self._captures = 0
        self._knobs_todo = True
        env_chunk = int(os.environ.get("RACEV2_TORCH_EDGE_CHUNK", "0") or 0)
        if env_chunk > 0:
            self.edge_chunk = env_chunk
            model.edge_chunk = env_chunk

    def package_versions(self) -> Dict[str, Optional[str]]:
        return {"race_v2_torch": "format %d" % int(self.model.hp.get("format_version", 0) or 0)}

    @property
    def reference_elements(self):
        if 1 in self.elements and 8 in self.elements:
            return [8, 1]
        return self.elements[:2]

    @property
    def reference_ghost_depth(self) -> float:
        """Ghost depth of the reference structure (reference.json): two cutoffs instead of ghost_cutoff (num_layers = 5 cutoffs,
        35 A: about 14,000 atoms at the reference density, more edges than a 16 GB GPU holds with the plain kernel). The
        reference numbers are therefore those of this truncated structure, the same in the converter's check and in dsMD; they
        are not the energies the owned atoms would have in the infinite crystal."""
        return 2.0 * self.cutoff

    # ---- GPU memory (pytorch_runner.py): the plain kernel materialises the per-edge messages of every layer
    @property
    def uses_edge_chunks(self) -> bool:
        return int(self.model.edge_chunk) > 0

    def use_edge_chunks(self, on: bool) -> None:
        self.model.edge_chunk = int(self.edge_chunk) if on else 0

    def edge_memory(self, pos: Tensor, species: Tensor, edge_index: Tensor, edge_shift: Tensor) -> float:
        """Bytes of GPU memory per edge of one force call without edge chunks (measured on rattled fcc Cu, cutoff 7 A, 5 layers
        of 128 channels: plain kernel 10.75 GB for 14,470 edges in float64, cue kernel 7.40 GB for 66,970)."""
        if self.accel == "cueq" or edge_index.shape[1] < 64:
            return 0.0          # no estimate for the fused kernel: its chunks are switched on by an out-of-memory step or the environment
        return 93.0e3 * pos.element_size()

    def _cue_choice(self, n: int, e: int) -> None:
        """At the first compiled call (RACEV2_TORCH_CUE_TUNE, see __init__): remove dsMD's CUEQUIVARIANCE_OPS_U1D_ALGOS=0 so that
        cuEquivariance times its kernels once for the static shapes, unless the user set the variable."""
        import os
        mode, self._cue_tune = self._cue_tune, "0"
        if os.environ.get(_U1D) != "0":
            return
        if mode == "auto" and e < _CUE_TUNE_MIN_DEGREE * n:
            _note(f"torch.compile path: {_U1D}=0 kept (RACEV2_TORCH_CUE_TUNE=auto: {e / n:.0f} edges per node)")
        elif _set_at_launch(_U1D):
            _note(f"torch.compile path: {_U1D}=0 kept (set by the user)")
        else:
            del os.environ[_U1D]
            _note(f"torch.compile path: dsMD's {_U1D}=0 removed (RACEV2_TORCH_CUE_TUNE={mode}"
                  + (f": {e / n:.0f} edges per node" if mode == "auto" else "") + "; 0 keeps it)")

    def _script_core(self, pos: Tensor) -> torch.nn.Module:
        if self._core is None:
            if self._kl_on:
                from race_v2_torch.script_kl import RACEv2KL
                core = RACEv2KL(self.model, node_fast_min=self._compile_fast_min, radial_triton=self._radial_triton,
                                edge_tp=self._edge_tp, opts=self._kl)
                _note("torch.compile path: " + core.describe())
            else:
                from race_v2_torch.script import RACEv2Script
                core = RACEv2Script(self.model, node_fast_min=self._compile_fast_min, radial_triton=self._radial_triton,
                                    edge_tp=self._edge_tp)
                if self._use_compile:
                    _note("torch.compile path: node layout e3nn, radial hidden mm, radial dx mm (stage-2 knobs off)")
            self._core = core.to(device=pos.device, dtype=pos.dtype).eval()
        return self._core

    def _start_counts(self, species: Tensor) -> Tensor:
        """Nodes of every model species (n_species integers on the device; read on the host after the edge padding is queued)."""
        n_sp = int(self.model.n_species)
        return torch.zeros(n_sp, dtype=torch.int64, device=species.device).index_add_(0, species, torch.ones_like(species))

    def _reserve(self, counts):
        """Nodes reserved per species in the compiled graph (they only grow; exact at the first call on a single rank, with
        headroom after that and from the start on several ranks) -> (species present, reserved nodes, padding nodes) per
        reserved species, as tuples of Python ints."""
        import math
        caps = self._caps
        if any(c > caps.get(s, 0) for s, c in enumerate(counts)):
            exact = not caps and not self._multi_rank
            for s, c in enumerate(counts):
                if c > caps.get(s, 0):
                    caps[s] = c if exact else int(math.ceil(c * self._NODE_HEADROOM / 8.0)) * 8
        uniq = tuple(sorted(s for s, c in caps.items() if c > 0))
        reserved = tuple(caps[s] for s in uniq)
        return uniq, reserved, tuple(caps[s] - counts[s] for s in uniq)

    def _atom_energy_compiled(self, pos: Tensor, species: Tensor, edge_index: Tensor, edge_shift: Tensor) -> Tensor:
        """RACEV2_TORCH_COMPILE=1 (cueq, read when dsMD builds the model): the energy function as race_v2_torch.script.RACEv2Script
        (forward_static) compiled once per shape by torch.compile (inductor, dynamic=False; forward and backward), with nothing
        in the compiled graph that waits for the GPU:
          - species groups from here: the stable sort of the nodes by species (perm / inv, on the device) and, as Python ints,
            the species present and their node counts. The counts come to the host once per call (n_species integers; dsMD
            has just synchronized for its edge count, so the GPU has only the last edge kernel to finish, which the model waits
            for anyway). Inside, the graph slices the sorted nodes with those ints (no unique_consecutive, no int(tensor)).
          - static shapes: the edge list is padded to a bucket (1 % above the first edge count on one rank, 3 % on several
            ranks and above every later count that does not fit; multiple of 64 to 1024, see _EDGE_*); padding edge k is the
            self-edge of atom k mod n with a zero vector, which the model masks (zero radial functions and spherical harmonics,
            zero pair terms: they add exact zeros); spread over the rows, they do not pile up as atomics on one row. The node
            counts per species are padded to a reservation with padding nodes (no edges, position 0, energies dropped): none on
            a single rank, where the counts never change; on several ranks the ghosts change at every neighbor rebuild, and the
            reservation (+3 %) keeps the shapes, and the ints the graph is specialised on, the same until it is exceeded.
        A new edge bucket or reservation compiles once (about half a minute). Inputs with fewer than _COMPILE_MIN_ATOMS atoms
        (dsMD's warm-up: 2 atoms) run uncompiled, so the first real step compiles the real shapes.
        Default on (see __init__): RACEV2_TORCH_EDGE_TP=csr (edge_tp_csr.py), RACEV2_TORCH_RADIAL_TRITON=1 (radial_triton.py).
        Opt-in (stage A of the torch speed work, see __init__): RACEV2_TORCH_ASYNC_COUNTS (_compiled_async: no host
        synchronization in the call), RACEV2_TORCH_CUDA_GRAPH (_graphed)."""
        import math
        n, e = pos.shape[0], edge_index.shape[1]
        if self._pool_keep_todo:
            self._pool_keep_todo = False
            _note(f"torch.compile path: CUDA default memory pool kept (release threshold max): {_pool_keep(pos.device.index or 0)}")
        if self._knobs_todo:
            self._knobs_todo = False
            try:
                import cuequivariance_ops_torch as cot
                ver = f"{cot.__version__} ({Path(cot.__file__).parent})"
            except Exception as err:  # noqa: BLE001
                ver = f"? ({err})"
            _note(f"torch.compile path: cuEquivariance {ver}; RADIAL_TRITON={int(self._radial_triton)} "
                  f"ASYNC_COUNTS={int(self._async_counts)} CUDA_GRAPH={int(self._graph_mode)} EDGE_TP={self._edge_tp}")
        core = self._script_core(pos)
        if n < self._COMPILE_MIN_ATOMS:
            return core(pos, species, edge_index[1], edge_index[0], edge_shift)
        if self._compiled is None:
            from torch._dynamo import config as cfg
            limit = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
            setattr(cfg, limit, max(int(getattr(cfg, limit)), 64))
            self._compiled = torch.compile(core.forward_static, dynamic=False)
        if self._cue_tune != "0":
            self._cue_choice(n, e)
        counts = self._start_counts(species)
        if self._async_counts and self._host is None:
            self._host = _HostCounts.make(counts.shape[0])
            if self._host is None:
                self._async_counts = False
        if self._host is not None:
            self._host.start(counts)
        new_bucket = e > self._e_pad
        if new_bucket:
            grow = self._e_pad > 0
            head = self._EDGE_GROWTH if grow else (self._EDGE_HEADROOM_MULTI if self._multi_rank else self._EDGE_HEADROOM_ONE)
            a = min(1024, max(64, 1 << max(0, math.ceil(math.log2(e / 1024.0)))))
            self._e_pad = int(math.ceil(e * head / a)) * a
            if grow:
                _note(f"{e} edges: new edge bucket {self._e_pad} (compiled once)")
            if self._kl_on and n >= self._COMPILE_MIN_ATOMS:
                # RACEV2_TORCH_RADIAL_W=auto: keep or recompute the radial weights for this bucket (before it is compiled)
                if core.set_edge_budget(self._e_pad, pos) or (not grow and core.opts["radial_w"] == "auto"):
                    _note(f"torch.compile path: radial weights {core.remat_text()} "
                          f"for {self._e_pad} edges (RACEV2_TORCH_RADIAL_W=auto)")
        pad = self._e_pad - e
        if self._pad_rows[0] != (self._e_pad, n):
            rows = torch.remainder(torch.arange(self._e_pad, dtype=edge_index.dtype, device=edge_index.device), n)
            self._pad_rows = ((self._e_pad, n), rows)
        zi = self._pad_rows[1][:pad]
        senders = torch.cat([edge_index[1], zi])
        receivers = torch.cat([edge_index[0], zi])
        shift = torch.cat([edge_shift, torch.zeros((pad, 3), dtype=edge_shift.dtype, device=edge_shift.device)])
        if self._host is not None:
            return self._compiled_async(pos, species, senders, receivers, shift, counts, not new_bucket)
        # the one host synchronization of a call (default; RACEV2_TORCH_ASYNC_COUNTS=1 removes it)
        rows = None
        if self._rows_mode != "edge" and not self._graph_mode and core.uses_rows(n):
            counts_list, rows = self._shared_rows(pos, species, edge_index, edge_shift, counts, core)
        else:
            counts_list = counts.tolist()
        uniq, reserved, deficit = self._reserve(counts_list)
        n_pad = sum(reserved)
        if n_pad > n:
            if self._filler[0] != (uniq, deficit):
                fill = [s for s, d in zip(uniq, deficit) for _ in range(d)]
                self._filler = ((uniq, deficit), torch.tensor(fill, dtype=species.dtype, device=species.device))
            species = torch.cat([species, self._filler[1]])
            pos = torch.cat([pos, torch.zeros((n_pad - n, 3), dtype=pos.dtype, device=pos.device)])
        inv_o = None
        if self._node_order and not self._graph_mode:
            if self._order_note:
                self._order_note = False
                _note("torch.compile path: nodes renumbered by their first receiving edge (RACEV2_TORCH_NODE_ORDER=edge)")
            pos, species, senders, receivers, inv_o = self._edge_node_order(pos, species, senders, receivers)
        perm = torch.argsort(species, stable=True)
        inv = torch.empty_like(perm).scatter_(0, perm, torch.arange(n_pad, dtype=perm.dtype, device=perm.device))
        out = self._static_call(pos, species, senders, receivers, shift, perm, inv, uniq, reserved, rows)
        if inv_o is not None:
            out = out.index_select(0, inv_o)           # node energies back to dsMD's atom order
        return out[:n] if n_pad > n else out

    @staticmethod
    def _edge_node_order(pos: Tensor, species: Tensor, senders: Tensor, receivers: Tensor):
        """RACEV2_TORCH_NODE_ORDER=edge (the torch form of impl_jax5's BAM_NODE_ORDER=edge): the call runs on the nodes renumbered
        by the position of their first receiving edge in the edge list (dsMD's edge orders walk the centers in cell order, so
        this is a spatial order whatever the atom order of the MD is). The receiver-CSR edge kernels handle row b in block b:
        consecutive blocks then gather / add nearby sender rows (L2 locality). A pure relabelling on the device (no host
        synchronization): nodes without a receiving edge (filler nodes, ghosts) keep their order after the others; edges keep
        their positions (the shared radial rows, which are per edge, are unchanged). -> (pos, species, senders, receivers of the
        renumbered nodes, inv: renumbered row of every original node)."""
        n_all, e_all = pos.shape[0], receivers.shape[0]
        dev = pos.device
        key = torch.arange(e_all, e_all + n_all, dtype=torch.int64, device=dev)
        key = key.scatter_reduce(0, receivers.long(), torch.arange(e_all, dtype=torch.int64, device=dev), reduce="amin",
                                 include_self=True)
        order = torch.argsort(key)                     # keys are distinct (one receiver per edge position)
        inv = torch.empty_like(order).scatter_(0, order, torch.arange(n_all, dtype=order.dtype, device=dev))
        inv_e = inv.to(senders.dtype)
        return (pos.index_select(0, order), species.index_select(0, order), inv_e.index_select(0, senders),
                inv_e.index_select(0, receivers), inv)

    def _shared_rows(self, pos: Tensor, species: Tensor, edge_index: Tensor, edge_shift: Tensor, counts: Tensor, core):
        """RACEV2_TORCH_RADIAL_ROWS=shared / auto: (species counts on the host, (uidx [e_pad], urep [u_pad]) or None).
        The pairing (kernel_ops_u.pair_edges: a sort and a few comparisons on the device) is kept while the edge list is the
        same: a flag "edge_index differs from the kept one" travels to the host with the species counts, in the call's one
        host synchronization. When the list changed (a neighbor rebuild) the edges are paired again and the number of rows
        comes to the host (one more synchronization, at rebuilds only); it must fit the row bucket u_pad (static shape of the
        compiled graph: first count + 2 %, +3 % when exceeded; a new bucket compiles once). Padding edges take padding rows."""
        import math
        from race_v2_torch import kernel_ops_u as KU
        e, n = edge_index.shape[1], pos.shape[0]
        c = self._rows_cache
        if c is None and self._rows_mode == "auto" and e < self._rows_min_edges:
            self._rows_mode = "edge"
            _note(f"torch.compile path: radial rows per edge ({e} edges < {self._rows_min_edges}; RACEV2_TORCH_RADIAL_ROWS=auto, "
                  f"RACEV2_TORCH_ROWS_MIN_EDGES)")
            return counts.tolist(), None
        changed = True
        if self._pair_cache and c is not None and c["key"] == (e, n, self._e_pad):
            flag = (edge_index != c["ei"]).any().to(counts.dtype).reshape(1)
            vals = torch.cat([counts, flag]).tolist()
            counts_list, changed = vals[:-1], bool(vals[-1])
        else:
            counts_list = counts.tolist()
        if changed:
            partner, rep, row, u_t = KU.pair_edges(pos, species, edge_index[0], edge_index[1], edge_shift)
            u = int(u_t)                                   # host synchronization (only when the edge list changed)
            first = c is None
            if first and self._rows_mode == "auto" and u > self._rows_auto_max * e:
                self._rows_mode = "edge"
                _note(f"torch.compile path: radial rows per edge ({u} rows for {e} edges = {u / max(e, 1):.3f} > "
                      f"{self._rows_auto_max}; RACEV2_TORCH_RADIAL_ROWS=auto)")
                return counts_list, None
            if u > self._u_pad:
                grow = self._u_pad > 0
                a = min(1024, max(64, 1 << max(0, math.ceil(math.log2(max(u, 1) / 1024.0)))))
                self._u_pad = int(math.ceil(u * (self._EDGE_GROWTH if grow else max(_ROW_HEADROOM, self._EDGE_HEADROOM_MULTI
                                                                                    if self._multi_rank else 0.0)) / a)) * a
                if grow:
                    _note(f"{u} shared radial rows: new row bucket {self._u_pad} (compiled once)")
                if core.set_edge_budget(self._e_pad, pos, self._u_pad):
                    _note(f"torch.compile path: radial weights {core.remat_text()} "
                          f"for {self._e_pad} edges / {self._u_pad} shared rows (RACEV2_TORCH_RADIAL_W=auto)")
            if first:
                _note(f"torch.compile path: shared radial rows: {u} rows for {e} edges ({u / max(e, 1):.3f}), row bucket "
                      f"{self._u_pad}, backward {'atomic' if self._kl['u_atomic'] else 'pair rows first'}, pairing "
                      f"{'kept while the edge list is unchanged' if self._pair_cache else 'at every call'}")
            uidx, urep = KU.fill_rows(partner, rep, row, u, self._e_pad, self._u_pad)
            c = self._rows_cache = dict(key=(e, n, self._e_pad), ei=edge_index.clone() if self._pair_cache else None,
                                        uidx=uidx, urep=urep, u=u, pairings=(0 if c is None else c["pairings"]) + 1)
        return counts_list, (c["uidx"], c["urep"])

    def _compiled_async(self, pos: Tensor, species: Tensor, senders: Tensor, receivers: Tensor, shift: Tensor,
                        counts: Tensor, speculate: bool) -> Tensor:
        """RACEV2_TORCH_ASYNC_COUNTS=1: the call with the reservation in use (padding species from the counts on the device), queued
        while the counts travel to the host; then the counts are checked against the reservation. They fit at every call of a
        single-rank run (the species counts never change) and on several ranks until a rebuild exceeds the reservation: then
        the queued result (computed with padding that does not match the atoms) is dropped, never returned, and the call is
        made again with the grown reservation, as the blocking path does at once. The same numbers as the blocking path.
        speculate False (a new edge bucket, which compiles anyway): the counts are waited for first."""
        n = pos.shape[0]
        grp = self._groups
        if speculate and grp is not None and grp.n_pad >= n:
            out = self._run_groups(pos, species, senders, receivers, shift, counts, grp)
            cnt = self._host.get()
            if all(c <= self._caps.get(s, 0) for s, c in enumerate(cnt)):
                return out
            del out
        else:
            cnt = self._host.get()
        uniq, reserved, _ = self._reserve(cnt)
        grp = self._groups = _Groups(uniq, reserved, species.device)
        return self._run_groups(pos, species, senders, receivers, shift, counts, grp)

    def _run_groups(self, pos: Tensor, species: Tensor, senders: Tensor, receivers: Tensor, shift: Tensor, counts: Tensor,
                    grp: "_Groups") -> Tensor:
        n = pos.shape[0]
        n_pad = grp.n_pad
        if n_pad > n:
            species = torch.cat([species, grp.fill(counts, n_pad - n).to(species.dtype)])
            pos = torch.cat([pos, torch.zeros((n_pad - n, 3), dtype=pos.dtype, device=pos.device)])
        perm = torch.argsort(species, stable=True)
        inv = torch.empty_like(perm).scatter_(0, perm, torch.arange(n_pad, dtype=perm.dtype, device=perm.device))
        out = self._static_call(pos, species, senders, receivers, shift, perm, inv, grp.uniq, grp.reserved)
        return out[:n] if n_pad > n else out

    def _static_call(self, pos: Tensor, species: Tensor, senders: Tensor, receivers: Tensor, shift: Tensor, perm: Tensor,
                     inv: Tensor, uniq, reserved, rows=None) -> Tensor:
        if rows is not None:
            return self._compiled(pos, species, senders, receivers, shift, perm, inv, uniq, reserved, rows[0], rows[1])
        if self._graph_mode:
            out = self._graphed((pos, species, senders, receivers, shift, perm, inv), uniq, reserved)
            if out is not None:
                return out
        return self._compiled(pos, species, senders, receivers, shift, perm, inv, uniq, reserved)

    def _graphed(self, tensors, uniq, reserved) -> Optional[Tensor]:
        """RACEV2_TORCH_CUDA_GRAPH=1: the compiled call (forward, and its backward when autograd asks for the forces) replayed as
        two CUDA graphs made by torch.cuda.make_graphed_callables: static input buffers (the call's tensors are copied in),
        3 warm-up calls first (torch.compile, cuEquivariance's kernel timing, the Triton radial kernel's tuning happen there,
        not in the capture), forward and backward graphs in one private memory pool. Captured again when the shapes or the
        reservation change (the previous graphs are freed first). The same kernels as the compiled call, so the same numbers.
        -> None (compiled call) without autograd or when the capture failed (graph mode is then off for the process)."""
        if not (torch.is_grad_enabled() and tensors[0].requires_grad):
            return None
        key = (tuple(tuple(t.shape) for t in tensors), uniq, reserved, tensors[0].dtype, tensors[4].requires_grad)
        g = self._graph
        if g is None or g[0] != key:
            import gc
            import time
            self._graph = g = None
            gc.collect()
            torch.cuda.empty_cache()
            compiled = self._compiled

            def call(*t):
                return compiled(*t, uniq, reserved)
            sample = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in tensors)
            t0 = time.time()
            try:
                graphed = torch.cuda.make_graphed_callables(call, sample, num_warmup_iters=3, allow_unused_input=True)
            except Exception as err:  # noqa: BLE001
                self._graph_mode = False
                del sample
                gc.collect()
                try:
                    torch.cuda.synchronize()
                except Exception:  # noqa: BLE001
                    pass
                torch.cuda.empty_cache()
                msg = " | ".join(str(err).strip().splitlines()[:2])[:400]
                _note(f"CUDA graph: capture failed, graph mode off for this run: {type(err).__name__}: {msg}")
                return None
            self._captures += 1
            _note(f"CUDA graph {self._captures}: captured in {time.time() - t0:.1f} s ({tensors[0].shape[0]} nodes, "
                  f"{tensors[2].shape[0]} edges, reservation {dict(zip(uniq, reserved))}); "
                  f"GPU memory reserved {torch.cuda.memory_reserved() / 2**30:.1f} GB")
            self._graph = g = (key, graphed)
        return g[1](*tensors)

    def _atom_energy(self, pos: Tensor, species: Tensor, edge_index: Tensor, edge_shift: Tensor) -> Tensor:
        if self._use_compile:
            return self._atom_energy_compiled(pos, species, edge_index, edge_shift)
        model = self.model
        receivers, senders = edge_index[0], edge_index[1]
        r = pos[senders] - pos[receivers] + edge_shift
        ctx = model.prelude(species, senders, receivers, r, r)
        out = model.run_layers(ctx)
        return out["node_energies"].reshape(-1) + model.atom_energies.to(pos.dtype)[species]

    def forward(self, pos: Tensor, species: Tensor, edge_index: Tensor) -> Tensor:
        return self._atom_energy(pos, species, edge_index, torch.zeros((edge_index.shape[1], 3), dtype=pos.dtype, device=pos.device))

    def forward_with_shifts(self, pos: Tensor, species: Tensor, edge_index: Tensor, edge_shift: Tensor) -> Tensor:
        return self._atom_energy(pos, species, edge_index, edge_shift)

    # ---- layer exchange: RACEConvolution.forward / RACEv2.layer_step / RACEv2.finalize with the node-wise work on the owned rows
    def _layer_owned(self, i: int, h_all: Tensor, x_feats: Tensor, sp: Tensor, groups, sh: Tensor, radial_basis: Tensor,
                     senders: Tensor, receivers: Tensor, prev: Optional[Tensor], n_owned: int):
        """Interaction layer i for the owned atoms: h_all [N, F] (owned rows, then the ghosts' rows from the exchange), x_feats,
        sp, groups and prev of the owned atoms; receivers < n_owned. -> (energy of the layer's readout [n_owned], h_new [n_owned, F])."""
        layer = self.model.layers[i]
        rb = radial_basis
        if layer.radial_scale is not None:
            rb = rb * layer.radial_scale_t.to(rb.dtype)[None, :]
        node_in = layer.linear_1(h_all)                       # every row: the senders include ghosts
        chunk = int(self.model.edge_chunk)
        e = senders.shape[0]
        fast = layer.use_node_fast(n_owned)        # the big arrays in the kernel layout (race_v2_torch.script.NodeFastTS)

        def kernel(r_, y_, s_, t_, h_):
            if fast:
                return layer.tp(h_, y_, layer.radial_mlp(r_), s_, t_, n_owned, raw=True)
            return layer.tp(h_, y_, layer.radial_mlp(r_), s_, t_, n_owned)
        if chunk and e > chunk:
            from torch.utils.checkpoint import checkpoint
            m = None
            for a in range(0, e, chunk):
                b = min(e, a + chunk)
                part = checkpoint(kernel, rb[a:b], sh[a:b], senders[a:b], receivers[a:b], node_in, use_reentrant=False)
                m = part if m is None else m + part
        else:
            m = kernel(rb, sh, senders, receivers, node_in)
        m = m / layer.avg_n_neighbors
        h_own = h_all[:n_owned]
        if fast:
            delta = layer.node_fast(m)(m, x_feats, layer.skip(h_own, sp, groups))
        else:
            m = layer.linear_m(m)
            prod = layer.xprod(m, x_feats)
            delta = layer.linear_2(prod) + layer.skip(h_own, sp, groups)
            delta = layer.update_delta(delta)          # bilinear term and layer scale (RACEConvolution.update_delta)
        if prev is not None and layer.input_irreps == layer.output_irreps:
            h_new = 2.0 * delta - prev
        else:
            h_new = delta
        en = layer.readout(layer.act(layer.readout1(h_new)))
        return en[:, 0], h_new

    def forward_layered(self, pos: Tensor, species: Tensor, edge_index: Tensor, edge_shift: Tensor, n_owned: int) -> Tensor:
        from race_v2_torch.model import SpeciesGroups, _zbl
        model = self.model
        n_all = pos.shape[0]
        n_ghost = n_all - n_owned
        receivers, senders = edge_index[0], edge_index[1]
        r = pos[senders] - pos[receivers] + edge_shift
        # edge features, the species embedding of every row (h_0, also for the ghosts), pair repulsion, atomic basis A_i
        ctx = model.prelude(species, senders, receivers, r, r)
        ctx.pop('agg0', None)          # layer 0's message for every row (RACEv2.layer_step): this path computes its own below
        sp = species[:n_owned]
        groups = SpeciesGroups(sp)
        a_basis = ctx['atomic_basis'][:n_owned]
        outputs = [o[:n_owned] for o in ctx['outputs']]       # pair repulsion of the owned atoms
        h_all = ctx['features']
        hist = []
        remat = bool(model.remat_layers) and pos.requires_grad
        for i in range(model.n_layers):
            if i >= 1:
                h_all = torch.ops.dsmd.halo_exchange(h_all, n_ghost)   # h_all here: the owned rows of the previous layer
            hist.append(h_all[:n_owned])
            prev = hist[i - 1] if i >= 2 else None
            # x features of layer i (RACEv2.x_features) for the owned rows
            x = model.x_projs[i](a_basis)
            ab = model.x_hill[i]
            ms = torch.mean(x * x, dim=-1, keepdim=True) + 1e-6
            g = 2.0 * torch.sigmoid(ab[0][sp][:, None] * 0.5 * torch.log(ms) + ab[1][sp][:, None])
            x_feats = x * torch.rsqrt(ms) * g
            e_f = model.f_readouts[i](sp, hist[i], groups)[:, 0]
            if remat:
                from torch.utils.checkpoint import checkpoint
                e_node, h_new = checkpoint(
                    lambda h_, x_, y_, rb_, pf_, i_=i: self._layer_owned(i_, h_, x_, sp, groups, y_, rb_, senders, receivers, pf_,
                                                                       n_owned),
                    h_all, x_feats, ctx['sh'], ctx['radial_basis'], prev, use_reentrant=False)
            else:
                e_node, h_new = self._layer_owned(i, h_all, x_feats, sp, groups, ctx['sh'], ctx['radial_basis'], senders,
                                                  receivers, prev, n_owned)
            e_x = model.x_readouts[i](sp, x_feats, groups)[:, 0]
            outputs.append(e_node + e_x + e_f)
            h_all = h_new
        node = torch.sum(torch.stack(outputs, dim=1), dim=-1) * model.scale + model.shift
        node = node.reshape(n_owned)
        s_core = ctx.get('s_core')
        if s_core is not None:
            r_norm = ctx['r_norm']
            z = model.species_z_f.to(r_norm.dtype)
            zi, zj = z[species[receivers]], z[species[senders]]
            rs = torch.where(r_norm > 0.0, r_norm, torch.ones_like(r_norm))
            e_core = torch.where(r_norm > 0.0, (1.0 - s_core) * _zbl(zi, zj, rs), torch.zeros_like(r_norm))
            node = node + 0.5 * torch.zeros(n_owned, dtype=r_norm.dtype, device=r_norm.device).index_add(0, receivers, e_core)
        atom = node + model.atom_energies.to(pos.dtype)[sp]
        return torch.cat([atom, torch.zeros(n_ghost, dtype=atom.dtype, device=atom.device)])


class RACEv2ScriptAdapter(MLIPAdapter):
    """RACE v2 as a TorchScript file (--backend torchscript, arch racev2_script): race_v2_torch.script.RACEv2Script, the model
    written with tensor operators only (cached index tables instead of per-irrep slices, batched linears, no dictionaries and
    no custom autograd functions). The same numbers as RACEv2Adapter. cueq only (the fused edge kernel). It has no edge
    chunks, no recomputed layers and no layer exchange: use arch racev2 (--backend pytorch) for those.

    Read at conversion: RACEV2_TORCH_PAD_MAX (default 2048 nodes: up to it the linears are one padded batched product and the
    node products dense, above it one product per block and the cuEquivariance kernel), RACEV2_TS_NODE_PRODUCT (auto | dense | cue)."""
    model_family = "racev2"
    supports_shifts = True
    scriptable = True
    supports_layer_exchange = False
    edge_receiver_row = 0

    def __init__(self, model: torch.nn.Module, model_name: str = "racev2", accel: str = "cueq"):
        super().__init__([int(z) for z in model.atomic_numbers])
        if accel != "cueq":
            raise ValueError("arch racev2_script needs --accel cueq (the fused cuEquivariance edge kernel)")
        import os
        from race_v2_torch.script import RACEv2Script
        self.accel = accel
        self.model_name = model_name
        self.cutoff = float(model.cutoff)
        self.num_layers = int(model.n_layers)
        self._format = int(model.hp.get("format_version", 0) or 0)
        model.use_tp_kernel("cue")
        self.core = RACEv2Script(model, node_product=os.environ.get("RACEV2_TS_NODE_PRODUCT", "auto"))

    @torch.jit.unused
    def package_versions(self) -> Dict[str, Optional[str]]:
        return {"race_v2_torch": "format %d" % self._format}

    @property
    def reference_elements(self):
        if 1 in self.elements and 8 in self.elements:
            return [8, 1]
        return self.elements[:2]

    @property
    def reference_ghost_depth(self) -> float:
        return 2.0 * self.cutoff          # as RACEv2Adapter: a truncated reference structure that fits a small GPU

    def forward(self, pos: Tensor, species: Tensor, edge_index: Tensor) -> Tensor:
        shift = torch.zeros((edge_index.shape[1], 3), dtype=pos.dtype, device=pos.device)
        return self.core(pos, species, edge_index[1], edge_index[0], shift)

    def forward_with_shifts(self, pos: Tensor, species: Tensor, edge_index: Tensor, edge_shift: Tensor) -> Tensor:
        return self.core(pos, species, edge_index[1], edge_index[0], edge_shift)


# Builders of the converter (ADAPTERS of __init__.py takes them with one line; same signature as the other _build_* there)
def _build_racev2(elements, cutoff, seed, model_path, head, dtype, accel, device) -> MLIPAdapter:
    if not model_path:
        raise ValueError("arch 'racev2' needs --model <race_v2_torch model file .pt (python -m race_v2_torch.convert)>")
    if elements or cutoff is not None or head:
        raise ValueError("arch 'racev2' takes its elements and cutoff from the model; do not pass --elements, --cutoff or --head")
    return RACEv2Adapter(load_racev2_model(model_path, accel=accel), model_name=Path(model_path).stem, accel=accel)


def _build_racev2_script(elements, cutoff, seed, model_path, head, dtype, accel, device) -> MLIPAdapter:
    if not model_path:
        raise ValueError("arch 'racev2_script' needs --model <race_v2_torch model file .pt (python -m race_v2_torch.convert)>")
    if elements or cutoff is not None or head:
        raise ValueError("arch 'racev2_script' takes its elements and cutoff from the model; do not pass --elements, --cutoff or --head")
    return RACEv2ScriptAdapter(load_racev2_model(model_path, accel=accel), model_name=Path(model_path).stem, accel=accel)


RACEV2_BUILDERS = {
    "racev2": _build_racev2,                 # RACE v2 (BAM_V2), the PyTorch port race_v2_torch: --backend pytorch only
    "racev2_script": _build_racev2_script,   # the same model as a TorchScript file (race_v2_torch.script): --backend torchscript
}
