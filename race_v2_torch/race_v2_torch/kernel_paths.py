"""Where the custom CUDA kernels of the torch.compile path come from and where their libraries go.

Sources: ONE kernel source tree for the JAX and the torch path, race_v2/kernels/{edge_tp,node_tp,radial_mlp} of this
repository (the torch path builds the same generated kernels without the XLA FFI handlers and calls their C ABI launchers).
  RACEV2_KERNELS        kernel source root; default <repo>/race_v2/kernels (next to this package), else the kernels
                        directory of an installed race_v2 package
  RACEV2_EDGE_TP_SRC    edge_tp sources of edge_tp_csr.py (default $RACEV2_KERNELS/edge_tp)
Libraries (built on a GPU node by `python -m race_v2_torch.build_kernels`, never written into the source tree):
  RACEV2_KERNELS_CACHE  default $XDG_CACHE_HOME/race_v2/torch_kernels, else ~/.cache/race_v2/torch_kernels (kept apart from
                        the JAX cache $BAM_EDGE_TP_CACHE: the torch lookup wants exactly one radial_mlp library per directory)
  RACEV2_EDGE_TP_CACHE  libraries of edge_tp_csr.py (default $RACEV2_KERNELS_CACHE)"""
import importlib.util
import os

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def kernels_root() -> str:
    d = os.environ.get("RACEV2_KERNELS")
    if d:
        return d
    d = os.path.join(_REPO, "race_v2", "kernels")
    if os.path.isdir(d):
        return d
    try:                                    # an installed race_v2 (find_spec of a top-level package does not import it)
        spec = importlib.util.find_spec("race_v2")
    except (ImportError, ValueError):
        spec = None
    for loc in (spec.submodule_search_locations or []) if spec is not None else []:
        if os.path.isdir(os.path.join(loc, "kernels")):
            return os.path.join(loc, "kernels")
    return d


def kernels_cache() -> str:
    d = os.environ.get("RACEV2_KERNELS_CACHE")
    if d:
        return d
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "race_v2", "torch_kernels")


def edge_tp_src() -> str:
    return os.environ.get("RACEV2_EDGE_TP_SRC") or os.path.join(kernels_root(), "edge_tp")


def edge_tp_cache() -> str:
    return os.environ.get("RACEV2_EDGE_TP_CACHE") or kernels_cache()
