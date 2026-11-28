"""Build of the kernel libraries of the torch.compile path (run on a GPU node with nvcc, never on a login node):

    python -m race_v2_torch.build_kernels [--force]

Sources: race_v2/kernels (the JAX path's tree; RACEV2_KERNELS), built WITHOUT the XLA FFI handlers (-DRV2_NO_XLA_FFI: kernels
+ C ABI launchers, called by ctypes from the torch ops; no jaxlib needed). Libraries go to RACEV2_KERNELS_CACHE (default
~/.cache/race_v2/torch_kernels; kernel_paths.py), never into the source tree:
  libracev2_edge_tp_<hash>.so    'big' descriptor (64x0e+64x1o+64x2e+64x3o), output layout lsplit  (kernel_ops.load_edge_ls,
                                 kernel_ops_u: shared radial rows)
  libracev2_edge_tp_<hash>.so    'big' descriptor, output layout seg       (edge_tp_csr.py: RACEv2Script's csr edge TP, the
                                 node path at or below RACEV2_TORCH_NODE_FAST_MIN nodes)
  libracev2_edge_tp_<hash>.so    layer 0 ('l0' descriptor, 64x0e input), seg (edge_tp_csr.py and the weight-index / pair-rows-
                                 first instances of kernel_ops_u)
  libracev2_node_tp_<hash>.so    channelwise node product (node_tp/gen.py), paths = the CG tensors of
                                 race_v2_torch.model.ChannelwiseProduct (kernel_ops.node_paths)
  libracev2_radial_mlp_<hash>.so fused hidden radial MLP + cuBLASLt dx (radial_mlp/radial_mlp.cu, C launchers rmlpc_*),
                                 linked to the cuBLASLt of the torch environment (nvidia.cublas wheel)
The seg libraries also go to RACEV2_EDGE_TP_CACHE when that is set to another directory. Every library is cached by the hash
of its source + flags (edge_tp/build.py, node_tp/gen.py); the edge kernels read BAM_EDGE_TP_PREFETCH (default 3) at build
time, as for the JAX path. nvcc: NVCC, else $CUDA_HOME/bin/nvcc, else PATH (developed with CUDA 12.8)."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

from .kernel_paths import edge_tp_cache, kernels_cache, kernels_root

BIG = ("64x0e+64x1o+64x2e+64x3o", "1x0e+1x1o+1x2e+1x3o", "64x0e+64x1o+64x2e+64x3o")
L0 = ("64x0e", "1x0e+1x1o+1x2e+1x3o", "64x0e+64x1o+64x2e+64x3o")


def _mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


def _show(spec, pick):
    for k, v in spec["kernels"].items():
        if pick(v):
            print(f"  {k:44s} regs {v.get('regs')} spill {v.get('spill_stores')}/{v.get('spill_loads')} smem {v.get('smem')}")


def build_edge(eb, key, olay, cdir, force):
    os.makedirs(cdir, exist_ok=True)
    os.environ["BAM_EDGE_TP_CACHE"] = cdir             # edge_tp/build.py reads its cache directory from here
    so, spec = eb.build(*key, force=force, log=print, ffi=False, olay=olay)
    print(f"edge_tp {'big' if key == BIG else 'l0'} {olay}:", so,
          "cached" if spec.get("cached") else f"built in {spec['build_s']} s", spec.get("nvcc_version"))
    return spec


def build_node(eb, ng, cache, force, kroot):
    from . import kernel_ops as KO
    dims, paths = KO.node_paths()
    dig = KO.node_digest(dims, paths)
    tc = eb.toolchain_tag(False)
    h = ng.source_hash(dims, paths, tc)
    nso = os.path.join(cache, f"libracev2_node_tp_{h}.so")
    njs = nso[:-3] + ".json"
    if force or not (os.path.exists(nso) and os.path.exists(njs)):
        t0 = time.time()
        cu, nspec = ng.generate(dims, paths, cache, toolchain=tc)
        assert nspec["hash"] == h
        nvcc = eb.nvcc_path()
        cmd = [nvcc] + eb.flags(False) + ["-I", os.path.join(kroot, "edge_tp"), "-o", nso + ".tmp", cu]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stdout[-20000:] + r.stderr[-20000:])
            raise SystemExit(f"node_tp: nvcc failed ({r.returncode})")
        info = eb.ptxas_info(r.stdout + r.stderr)
        for k, v in nspec["kernels"].items():
            v.update(info.get(k, {}))
        nspec.update(cmd=" ".join(cmd), nvcc_version=eb.nvcc_version(nvcc), build_s=round(time.time() - t0, 1),
                     so=os.path.basename(nso), cu=os.path.basename(cu), ffi=False, paths_digest=dig, targets={},
                     launchers={dt: {"fwd": f"rv2nc_fwd_{dt}_{h}", "bwd": f"rv2nc_bwd_{dt}_{h}"} for dt in ("f32", "f64")})
        os.replace(nso + ".tmp", nso)
        with open(njs, "w") as f:
            json.dump(nspec, f, indent=1)
        print("node_tp:", nso, f"built in {nspec['build_s']} s")
    else:
        with open(njs) as f:
            nspec = json.load(f)
        print("node_tp:", nso, "cached")
    _show(nspec, lambda v: True)


def build_radial(eb, cache, force, kroot):
    src = os.path.join(kroot, "radial_mlp", "radial_mlp.cu")
    import nvidia.cublas as _cb                          # the cuBLAS wheel torch uses
    cb = list(_cb.__path__)[0]
    flags = eb.flags(False)
    with open(src, "rb") as f:
        text = f.read()
    sgh = os.path.join(kroot, "radial_mlp", "sgemm.cuh")          # impl_jax7: SIMT GEMMs included by radial_mlp.cu
    if os.path.exists(sgh):
        with open(sgh, "rb") as f:
            text = text + f.read()
    h = hashlib.sha256(text + json.dumps([flags, cb]).encode()).hexdigest()[:12]
    rso = os.path.join(cache, f"libracev2_radial_mlp_{h}.so")
    rjs = rso[:-3] + ".json"
    if force or not (os.path.exists(rso) and os.path.exists(rjs)):
        t0 = time.time()
        nvcc = eb.nvcc_path()
        libdir = os.path.join(cb, "lib")
        cmd = [nvcc] + flags + ["-I", os.path.join(cb, "include"), "-o", rso + ".tmp", src, "-L", libdir,
                                "-l:libcublasLt.so.12", "-Xlinker", f"-rpath={libdir}"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stdout[-20000:] + r.stderr[-20000:])
            raise SystemExit(f"radial_mlp: nvcc failed ({r.returncode})")
        rspec = dict(hash=h, kind="radial_mlp", kernels=eb.ptxas_info(r.stdout + r.stderr), cmd=" ".join(cmd),
                     nvcc_version=eb.nvcc_version(nvcc), build_s=round(time.time() - t0, 1), so=os.path.basename(rso),
                     ffi=False, cublas=cb, src_md5=hashlib.md5(text).hexdigest())
        os.replace(rso + ".tmp", rso)
        with open(rjs, "w") as f:
            json.dump(rspec, f, indent=1)
        print("radial_mlp:", rso, f"built in {rspec['build_s']} s")
    else:
        print("radial_mlp:", rso, "cached")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    force = "--force" in argv
    kroot, cache, ecache = kernels_root(), kernels_cache(), edge_tp_cache()
    print("kernel sources:", kroot, "| libraries:", cache, "" if ecache == cache else f"| edge_tp_csr libraries: {ecache}")
    os.makedirs(cache, exist_ok=True)
    sys.path.insert(0, os.path.join(kroot, "edge_tp"))
    eb = _mod("racev2_edge_tp_build", os.path.join(kroot, "edge_tp", "build.py"))     # imports the sibling gen.py
    spec = build_edge(eb, BIG, "lsplit", cache, force)
    _show(spec, lambda v: not (v.get("widx") or v.get("mixed") or v.get("pfirst")))
    for cdir in dict.fromkeys((cache, ecache)):
        build_edge(eb, BIG, "seg", cdir, force)
        spec0 = build_edge(eb, L0, "seg", cdir, force)
    _show(spec0, lambda v: v.get("pfirst") or (v.get("widx") and not v.get("mixed") and v["kind"] == "fwd"))
    ng = _mod("racev2_node_tp_gen", os.path.join(kroot, "node_tp", "gen.py"))
    build_node(eb, ng, cache, force, kroot)
    build_radial(eb, cache, force, kroot)
    print("cache:", sorted(f for f in os.listdir(cache) if f.endswith(".so")))


if __name__ == "__main__":
    main()
