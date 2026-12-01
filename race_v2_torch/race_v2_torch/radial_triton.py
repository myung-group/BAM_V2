"""Triton kernel for the last (largest) layer of the radial MLP on the torch.compile path (RACEv2Script radial_triton=True,
racev2 adapter RACEV2_TORCH_RADIAL_TRITON=1).

    y = h @ W        h [E, K] (K = 64, the last hidden layer after silu), W [K, n_w] (n_w = 1,472 or 256), y [E, n_w]

The forward runs a 2-D tiled Triton GEMM; the backward (dL/dh = dL/dy @ W^T) is torch.mm on a stored copy of W^T (the 'nn'
operand layout, faster than W.t()). No weight gradient: the weights are buffers of the inference module RACEv2Script.
Exactness: every dot uses input_precision="ieee" (FP32 FMA, no TF32 / tensor-core rounding); the result differs from cuBLAS
only by the order of the K = 64 partial sums (f32 rounding). float64 runs the same kernel in float64, so the float64 gate
checks the kernel's indexing. The launch configuration is chosen per (n_w, K, dtype, operand layout, power-of-two size class of
E) at the first call by timing the candidates (CUDA events, median of 7): that first call synchronizes the device, so a CUDA graph must be
captured after a warm-up call with the same shapes.

Origin: the 'bigtri' variant of an internal Triton GEMM prototype (tkern.py: _mm_kernel,
MM_FWD_CONFIGS, _run_tuned, mm, last_fwd, BigTriRadial); measured there in the compiled Python model (float32, TF32 off):
water 3,000 atoms 112.3 -> 109.7 ms per call, 12,000 atoms 332.5 -> 322.0. Changes: float64 too (accumulator in the output
dtype), the dtype and a power-of-two size class in the tuning key (63_gemm: M > 10^6), int64 offsets on both operands, op name
race_v2_torch::radial_last."""
import math
import os

import torch
import triton
import triton.language as tl

_INTERP = os.environ.get("TRITON_INTERPRET") == "1"
TUNE_LOG = {}
_BEST = {}


@triton.jit(do_not_specialize=["M"])
def _mm_kernel(a_ptr, b_ptr, c_ptr, M, N, K: tl.constexpr, sam, sak, sbk, sbn, scm,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr):
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(N, BN)
    width = GM * npn
    gid = pid // width
    first = gid * GM
    gsz = min(npm - first, GM)
    pm = first + (pid % width) % gsz
    pn = (pid % width) // gsz
    rm = (pm * BM + tl.arange(0, BM)).to(tl.int64)          # int64 offsets: E * n_w > 2^31
    rn = (pn * BN + tl.arange(0, BN)).to(tl.int64)
    rk = tl.arange(0, BK)
    mm = rm < M
    mn = rn < N
    acc = tl.zeros((BM, BN), dtype=c_ptr.dtype.element_ty)
    for k0 in range(0, K, BK):
        kk = k0 + rk
        a = tl.load(a_ptr + rm[:, None] * sam + kk[None, :] * sak, mask=mm[:, None] & (kk[None, :] < K), other=0.0)
        b = tl.load(b_ptr + kk[:, None] * sbk + rn[None, :] * sbn, mask=(kk[:, None] < K) & mn[None, :], other=0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee", out_dtype=c_ptr.dtype.element_ty)
    tl.store(c_ptr + rm[:, None] * scm + rn[None, :], acc, mask=mm[:, None] & mn[None, :])


def _cfg(**kw):
    return kw


# (BM, BN, BK, num_warps, num_stages, GM): the candidate list of 63_gemm (job 22349 winner first)
MM_FWD_CONFIGS = [_cfg(BM=bm, BN=bn, BK=bk, GM=gm, num_warps=w, num_stages=s)
                  for bm, bn, bk, w, s, gm in ((64, 128, 32, 4, 2, 8),
                                               (64, 64, 32, 4, 2, 1), (64, 64, 32, 4, 2, 8),
                                               (64, 64, 16, 2, 4, 1), (64, 64, 16, 2, 4, 8),
                                               (64, 64, 32, 4, 3, 8), (64, 64, 16, 4, 2, 8), (64, 64, 32, 2, 2, 8),
                                               (64, 128, 32, 4, 3, 8), (64, 128, 16, 4, 2, 8), (32, 64, 32, 2, 2, 8),
                                               (64, 64, 32, 2, 1, 8))]


def _run_tuned(key, configs, launch):
    if key not in _BEST:
        if _INTERP or not torch.cuda.is_available():
            _BEST[key] = configs[0]
        else:
            res = []
            for cfg in configs:
                try:
                    launch(cfg)
                    torch.cuda.synchronize()
                    ev = []
                    for _ in range(7):
                        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        s.record()
                        launch(cfg)
                        e.record()
                        ev.append((s, e))
                    torch.cuda.synchronize()
                    ts = sorted(s.elapsed_time(e) for s, e in ev)
                    res.append((ts[len(ts) // 2], cfg, ""))
                except Exception as ex:   # noqa: BLE001  (out of resources etc.)
                    res.append((math.inf, cfg, f"{type(ex).__name__}: {str(ex)[:120]}"))
            res.sort(key=lambda r: r[0])
            TUNE_LOG[str(key)] = [(r[0], r[1], r[2]) for r in res]
            if not math.isfinite(res[0][0]):
                raise RuntimeError(f"radial_triton {key}: no launch configuration ran: {res[0][2]}")
            _BEST[key] = res[0][1]
    launch(_BEST[key])


def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """C = a @ b, a [M, K], b [K, N] (any strides, same float dtype), C row-major [M, N]."""
    M, K = a.shape
    K2, N = b.shape
    assert K == K2 and a.dtype == b.dtype and a.dtype in (torch.float32, torch.float64), (a.shape, b.shape, a.dtype, b.dtype)
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    if M == 0:
        return c

    def launch(cfg):
        meta = {k: v for k, v in cfg.items() if k not in ("num_warps", "num_stages")}
        grid = (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
        _mm_kernel[grid](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0),
                         num_warps=cfg["num_warps"], num_stages=cfg["num_stages"], **meta)
    # size class: the power of two above M (dsMD's 2-atom warm-up calls must not choose the configuration of the real size)
    _run_tuned(("mm_fwd", N, K, str(a.dtype), a.stride(1) == 1, b.stride(1) == 1, max(M - 1, 1).bit_length()), MM_FWD_CONFIGS,
               launch)
    return c


@torch.library.custom_op("race_v2_torch::radial_last", mutates_args=())
def radial_last(h: torch.Tensor, w: torch.Tensor, w_t: torch.Tensor) -> torch.Tensor:
    """y = h @ w with the Triton kernel; w_t = w^T (contiguous) for the backward pass."""
    return mm(h.contiguous(), w)


@radial_last.register_fake
def _(h, w, w_t):
    return h.new_empty((h.shape[0], w.shape[1]))


def _setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[2])


def _backward(ctx, gy):
    w_t, = ctx.saved_tensors
    return torch.mm(gy, w_t), None, None


radial_last.register_autograd(_backward, setup_context=_setup)
