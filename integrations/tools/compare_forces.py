"""Compares the DSMD_MLIP_FORCE_DUMP files of runs against a reference run.
Usage: python compare_forces.py <ref_prefix> <prefix> [<prefix> ...]   (prefix = the DSMD_MLIP_FORCE_DUMP value; .rank* files)
Prints per run: atoms, energy (kcal/mol, sum over ranks), |dE|, max |dF|, rms |dF|, and n_owned / n_all of every rank."""
import glob
import sys

import numpy as np


def load(prefix):
    files = sorted(glob.glob(prefix + ".rank*"))
    if not files:
        return None
    gid, f, e, ranks = [], [], 0.0, []
    for fn in files:
        with open(fn) as fh:
            head = fh.readline().split()
            kv = dict(zip(head[1::2], head[2::2]))
            e += float(kv["energy_owned"])
            ranks.append((int(kv["n_owned"]), int(kv["n_all"])))
            data = np.loadtxt(fh, ndmin=2)
        if data.size:
            gid.append(data[:, 0].astype(int))
            f.append(data[:, 1:4])
    gid = np.concatenate(gid)
    f = np.concatenate(f)
    order = np.argsort(gid)
    return gid[order], f[order], e, ranks


args = sys.argv[1:]
tol_f, tol_e = None, None          # --tol-f <kcal/mol/A> --tol-e <relative>: exit 1 when exceeded
while args and args[0].startswith("--"):
    key, val = args[0], float(args[1])
    args = args[2:]
    if key == "--tol-f":
        tol_f = val
    elif key == "--tol-e":
        tol_e = val
sys.argv = [sys.argv[0]] + args
ref = load(sys.argv[1])
if ref is None:
    sys.exit(f"no dump files for the reference {sys.argv[1]}")
print(f"reference {sys.argv[1]}: {len(ref[0])} atoms, E = {ref[2]:.12f} kcal/mol, max|F| = {np.abs(ref[1]).max():.4e}, ranks {ref[3]}")
fail = False
for p in sys.argv[2:]:
    r = load(p)
    if r is None:
        print(f"{p}: MISSING")
        fail = True
        continue
    if len(r[0]) != len(ref[0]) or np.any(r[0] != ref[0]):
        print(f"{p}: atom ids differ ({len(r[0])} vs {len(ref[0])})")
        fail = True
        continue
    d = r[1] - ref[1]
    de_rel = abs(r[2] - ref[2]) / abs(ref[2])
    bad = (tol_f is not None and not np.abs(d).max() <= tol_f) or (tol_e is not None and not de_rel <= tol_e)
    fail |= bool(bad)
    print(f"{p}: E = {r[2]:.12f}  |dE| = {abs(r[2] - ref[2]):.3e} (rel {de_rel:.1e})  "
          f"max|dF| = {np.abs(d).max():.3e}  rms|dF| = {np.sqrt((d ** 2).mean()):.3e}  ranks (n_owned, n_all) {r[3]}"
          + ("  <-- OUT OF TOLERANCE" if bad else ""))
sys.exit(1 if fail else 0)
