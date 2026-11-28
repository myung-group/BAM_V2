"""Build of the radial_mlp kernel library (radial_mlp.cu -> nvcc -> libracev2_radial_mlp_<hash>.so), cached by the hash of
(source, flags, jaxlib version, cuBLASLt directory) in $BAM_RADIAL_CACHE, else the edge_tp cache directory
($BAM_EDGE_TP_CACHE ...).  Same compiler policy as edge_tp/build.py (nvcc -O3 -arch=sm_90a, no fast math, static cudart);
links the cuBLASLt of the nvidia-cublas-cu12 wheel next to jaxlib (rpath to its directory: the library the PJRT plugin and
dsMD's LD_LIBRARY_PATH already load).
Usage: python -m race_v2.kernels.radial_mlp.build [--force] [--no-ffi]"""
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "radial_mlp.cu")
FLAGS = ["-O3", "-arch=sm_90a", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", "-Xptxas", "-v", "--cudart", "static"]
TARGETS = {dt: {"radial": {"fwd": f"racev2_rmlp_fwd_{dt}", "bwd": f"racev2_rmlp_bwd_{dt}", "fwd2": f"racev2_rmlp_fwd2_{dt}",
                            "bwd2": f"racev2_rmlp_bwd2_{dt}", "ltdx": f"racev2_ltdx_{dt}", "sgf": f"racev2_sgf_{dt}",
                            "sgdx": f"racev2_sgdx_{dt}", "sgdxg": f"racev2_sgdxg_{dt}"}} for dt in ("f32", "f64")}


def cache_dir():
    d = os.environ.get("BAM_RADIAL_CACHE")
    if not d:
        from race_v2.kernels.edge_tp import build as eb
        d = eb.cache_dir()
    os.makedirs(d, exist_ok=True)
    return d


def cublas_dir():
    import nvidia.cublas as m           # the wheel jaxlib uses (namespace package)
    return list(m.__path__)[0]


def build(force=False, log=None, ffi=True):
    from race_v2.kernels.edge_tp import build as eb
    nvcc = eb.nvcc_path()
    cb = cublas_dir()
    inc = [os.path.join(cb, "include")] + ([eb.jax_ffi_include()] if ffi else [])
    libdir = os.path.join(cb, "lib")
    flags = FLAGS + ([] if ffi else ["-DRV2_NO_XLA_FFI"])
    src = open(SRC, "rb").read() + open(os.path.join(HERE, "sgemm.cuh"), "rb").read()      # impl_jax7: + the SIMT GEMMs
    h = hashlib.sha256(src + json.dumps([flags, eb.toolchain_tag(ffi), cb]).encode()).hexdigest()[:12]
    cdir = cache_dir()
    so = os.path.join(cdir, f"libracev2_radial_mlp_{h}.so")
    js = so[:-3] + ".json"
    if not force and os.path.exists(so) and os.path.exists(js):
        spec = json.load(open(js))
        spec["cached"] = True
        return so, spec
    with open(os.path.join(cdir, f"radial_mlp_{h}.lock"), "w") as fl:
        fcntl.flock(fl, fcntl.LOCK_EX)
        if not force and os.path.exists(so) and os.path.exists(js):
            spec = json.load(open(js))
            spec["cached"] = True
            return so, spec
        t0 = time.time()
        tmp = so + f".tmp{os.getpid()}"
        cmd = ([nvcc] + flags + sum((["-I", d] for d in inc), []) + ["-o", tmp, SRC, "-L", libdir, "-l:libcublasLt.so.12",
               "-Xlinker", f"-rpath={libdir}"])
        if log:
            log(f"radial_mlp: building {os.path.basename(so)} with {nvcc}")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stdout[-20000:] + r.stderr[-20000:])
            raise RuntimeError(f"radial_mlp: nvcc failed ({r.returncode})")
        spec = dict(hash=h, kind="radial_mlp", targets=TARGETS if ffi else {}, kernels=eb.ptxas_info(r.stdout + r.stderr),
                    cmd=" ".join(cmd), nvcc_version=eb.nvcc_version(nvcc), build_s=round(time.time() - t0, 1),
                    so=os.path.basename(so), ffi=bool(ffi), gen_version="radial_mlp-1", descriptor_digest=h)
        os.replace(tmp, so)
        json.dump(spec, open(js + f".tmp{os.getpid()}", "w"), indent=1)
        os.replace(js + f".tmp{os.getpid()}", js)
        spec["cached"] = False
        return so, spec


if __name__ == "__main__":
    so, spec = build(force="--force" in sys.argv, log=print, ffi="--no-ffi" not in sys.argv)
    print(so, "cached" if spec.get("cached") else f"built in {spec['build_s']} s")
    for k, v in spec["kernels"].items():
        print(f"  {k[:90]:90s} regs {v.get('regs')} spill {v.get('spill_stores')}/{v.get('spill_loads')} smem {v.get('smem')}")
