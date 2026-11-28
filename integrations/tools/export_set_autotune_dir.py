"""Points the GEMM autotune cache directory stored in an export's compile_options.pb at another directory (nothing else changes).

The export command stores XLA_FLAGS=--xla_gpu_per_fusion_autotune_cache_dir=<dir> as an absolute path in compile_options.pb.
After copying or moving an export, run this on the new copy so that dsMD / LAMMPS read (and fill) <new copy>/autotune_cache:

    python export_set_autotune_dir.py <export dir> [<autotune cache dir>]     (default: <export dir>/autotune_cache)

The old file is kept as compile_options.pb.orig. Needs the JAX environment that made the export (jaxlib's xla_client); no GPU:
run it with JAX_PLATFORMS=cpu."""
import os
import sys

from jax._src.lib import xla_client as xc

d = os.path.abspath(sys.argv[1])
at = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(d, "autotune_cache")
p = os.path.join(d, "compile_options.pb")
raw = open(p, "rb").read()
o = xc.CompileOptions.ParseFromString(raw)
old = o.executable_build_options.debug_options.xla_gpu_per_fusion_autotune_cache_dir
before = str(o.executable_build_options).split("\n")
o.executable_build_options.debug_options.xla_gpu_per_fusion_autotune_cache_dir = at
new = o.SerializeAsString()
after = str(xc.CompileOptions.ParseFromString(new).executable_build_options).split("\n")
changed = [(a, b) for a, b in zip(before, after) if a != b]
if old:      # an export made without the flag gets one new line; otherwise exactly one line may change
    assert len(before) == len(after) and len(changed) <= 1, "unexpected change of other compile options"
os.makedirs(at, exist_ok=True)
if not os.path.exists(p + ".orig"):
    open(p + ".orig", "wb").write(raw)
open(p, "wb").write(new)
print(f"{d}: autotune cache dir {old or '(none)'} -> {at}", flush=True)
os._exit(0)          # jaxlib's atexit handlers can hang without a GPU
