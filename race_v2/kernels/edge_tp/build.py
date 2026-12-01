"""Build of the edge_tp kernel library of one descriptor: gen.py -> edge_tp_<hash>.cu -> nvcc -> libracev2_edge_tp_<hash>.so,
cached by hash (descriptor + gen.py + common.cuh + ffi_shim.h + toolchain tag = compiler flags and the jaxlib version, whose
FFI headers the handlers are compiled against, or "no-ffi"; see gen.source_hash).  On a cache hit the nvcc version recorded
in the spec is compared with the current nvcc (when one is found): a different compiler rebuilds the library.

Compiler: nvcc (environment NVCC, else $CUDA_HOME/bin/nvcc, else nvcc on PATH; the kernels were developed with CUDA 12.8),
flags -O3 -arch=sm_90a -std=c++17, no fast math (IEEE division / sqrt, denormals kept; nvcc's default FMA contraction),
static cudart.  The library holds the kernels, their C ABI launchers rv2c_* and (default) the XLA FFI handlers (headers of
the installed jaxlib).  ffi=False / --no-ffi: built with -DRV2_NO_XLA_FFI, kernels + launchers only, no jaxlib needed
(a binding without JAX, e.g. a torch op; EDGE_TP_API.md); its hash differs (toolchain tag "no-ffi").  The FFI build also
holds the launchers, and neither library depends on JAX at run time (ldd: libstdc++ / libc only), so a non-JAX process
can load either.

Cache directory: environment BAM_EDGE_TP_CACHE, else $XDG_CACHE_HOME/race_v2/edge_tp, else ~/.cache/race_v2/edge_tp (on a
cluster with a small home file system set BAM_EDGE_TP_CACHE to a shared / scratch directory).  Files
per descriptor: edge_tp_<hash>.cu (generated source), libracev2_edge_tp_<hash>.so, libracev2_edge_tp_<hash>.json (spec:
target / launcher names, dims, descriptor digest, ptxas registers / spills, nvcc command and version).  Concurrent builds of
the same hash are serialized by a lock file; the library appears atomically (rename).  A build takes ~20-60 s on a compute
node (never on a login node).

Usage: python -m race_v2.kernels.edge_tp.build <irreps_in> <sh_irreps> <irreps_out> [--force] [--no-ffi]
       (also by file path without the race_v2 package / JAX: python .../race_v2/kernels/edge_tp/build.py ... --no-ffi)"""
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    from . import gen
except ImportError:            # run by file path (no package, e.g. an environment without JAX): the sibling module
    sys.path.insert(0, HERE)
    import gen                 # noqa: E402
FLAGS = ["-O3", "-arch=sm_90a", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", "-Xptxas", "-v", "--cudart", "static"]


def cache_dir():
    d = os.environ.get("BAM_EDGE_TP_CACHE")
    if not d:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        d = os.path.join(base, "race_v2", "edge_tp")
    os.makedirs(d, exist_ok=True)
    return d


def nvcc_path():
    cand = [os.environ.get("NVCC")]
    if os.environ.get("CUDA_HOME"):
        cand.append(os.path.join(os.environ["CUDA_HOME"], "bin", "nvcc"))
    cand.append(shutil.which("nvcc"))
    for c in cand:
        if c and os.path.exists(c):
            return c
    raise RuntimeError("edge_tp: nvcc not found (set NVCC or CUDA_HOME, or put nvcc on PATH; CUDA >= 12.8 for sm_90a); "
                       "or use BAM_EDGE_TP=cue")


def jax_ffi_include():
    import jaxlib
    return os.path.join(os.path.dirname(jaxlib.__file__), "include")


def flags(ffi=True):
    return FLAGS if ffi else FLAGS + ["-DRV2_NO_XLA_FFI"]


def toolchain_tag(ffi=True):
    """Part of the library hash: the nvcc flags and the jaxlib version (FFI headers / ABI of the handlers), or "no-ffi"."""
    if not ffi:
        return json.dumps({"flags": flags(False), "jaxlib": "no-ffi"}, sort_keys=True)
    try:
        import jaxlib
        jl = getattr(jaxlib, "__version__", None) or jaxlib.version.__version__
    except Exception:   # noqa: BLE001
        jl = "?"
    return json.dumps({"flags": FLAGS, "jaxlib": str(jl)}, sort_keys=True)


def nvcc_version(nvcc):
    ver = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout.strip().splitlines()
    return ver[-1] if ver else "?"


def ptxas_info(text):
    """-> {kernel: {regs, spill_stores, spill_loads, smem, stack}} from nvcc -Xptxas -v output."""
    res, cur = {}, None
    for line in text.splitlines():
        m = re.search(r"Compiling entry function '(\w+)'", line)
        if m:
            cur = m.group(1)
            res[cur] = {}
            continue
        if cur is None:
            continue
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m:
            res[cur].update(stack=int(m.group(1)), spill_stores=int(m.group(2)), spill_loads=int(m.group(3)))
        m = re.search(r"Used (\d+) registers", line)
        if m:
            res[cur]["regs"] = int(m.group(1))
            m2 = re.search(r"(\d+) bytes smem", line)
            if m2:
                res[cur]["smem"] = int(m2.group(1))
    return res


def paths_for(h, cdir=None):
    cdir = cdir or cache_dir()
    return (os.path.join(cdir, f"libracev2_edge_tp_{h}.so"), os.path.join(cdir, f"libracev2_edge_tp_{h}.json"),
            os.path.join(cdir, f"edge_tp_{h}.lock"))


def build(irreps_in, sh_irreps, irreps_out, force=False, log=None, ffi=True, olay="seg"):
    """-> (so path, spec dict).  Cached by hash; builds (nvcc) only when the library of this hash is missing.
    ffi=False: without the XLA FFI handlers (-DRV2_NO_XLA_FFI; kernels + C ABI launchers, no jaxlib headers).
    olay: output layout of the kernels (gen.olayout: 'seg' = one out array, 'lsplit' = one per output degree)."""
    key = (str(irreps_in), str(sh_irreps), str(irreps_out))
    dims, paths, kind = gen.descriptor(*key)
    tc = toolchain_tag(ffi)
    h = gen.source_hash(key, dims, paths, tc, olay)
    cdir = cache_dir()
    so, js, lock = paths_for(h, cdir)

    def cached():
        """the cached library when it exists and was built by the nvcc found now (no nvcc found: trust the cache)"""
        if force or not (os.path.exists(so) and os.path.exists(js)):
            return None
        spec = json.load(open(js))
        try:
            cur = nvcc_version(nvcc_path())
        except Exception:   # noqa: BLE001  (no compiler on this host: the cached library is the only option)
            cur = None
        if cur is not None and spec.get("nvcc_version") != cur:
            if log:
                log(f"edge_tp: {os.path.basename(so)} was built by {spec.get('nvcc_version')}, nvcc is now {cur}: rebuilding")
            return None
        spec["cached"] = True
        return spec
    spec = cached()
    if spec is not None:
        return so, spec
    with open(lock, "w") as fl:
        fcntl.flock(fl, fcntl.LOCK_EX)              # another process may be building the same library
        spec = cached()
        if spec is not None:
            return so, spec
        t0 = time.time()
        cu, spec = gen.generate(*key, cdir, toolchain=tc, olay=olay)
        assert spec["hash"] == h
        nvcc = nvcc_path()
        tmp = so + f".tmp{os.getpid()}"
        cmd = [nvcc] + flags(ffi) + ["-I", HERE] + (["-I", jax_ffi_include()] if ffi else []) + ["-o", tmp, cu]
        if log:
            log(f"edge_tp: building {os.path.basename(so)} ({kind}, {len(spec['kernels'])} kernels) with {nvcc} in {cdir}")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stdout[-20000:] + r.stderr[-20000:])
            raise RuntimeError(f"edge_tp: nvcc failed ({r.returncode}) for {cu}")
        info = ptxas_info(r.stdout + r.stderr)
        for k, v in spec["kernels"].items():
            v.update(info.get(k, {}))
        spec.update(cmd=" ".join(cmd), nvcc_version=nvcc_version(nvcc), build_s=round(time.time() - t0, 1),
                    so=os.path.basename(so), cu=os.path.basename(cu), ffi=bool(ffi))
        if not ffi:
            spec["targets"] = {}           # no XLA FFI handlers in this library (launchers only)
        os.replace(tmp, so)
        tmpj = js + f".tmp{os.getpid()}"
        json.dump(spec, open(tmpj, "w"), indent=1)
        os.replace(tmpj, js)
        spec["cached"] = False
        return so, spec


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    so, spec = build(*args[:3], force="--force" in sys.argv, log=print, ffi="--no-ffi" not in sys.argv,
                     olay=([a.split("=", 1)[1] for a in sys.argv if a.startswith("--olay=")] or ["seg"])[0])
    print(so, "cached" if spec.get("cached") else f"built in {spec['build_s']} s", spec.get("nvcc_version"))
    for k, v in spec["kernels"].items():
        print(f"  {k:44s} regs {v.get('regs')} spill st/ld {v.get('spill_stores')}/{v.get('spill_loads')} smem {v.get('smem')}")
