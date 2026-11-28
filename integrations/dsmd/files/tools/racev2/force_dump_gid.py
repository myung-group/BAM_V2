"""Turns the force dumps of the RACE v2 backend wrapper (DSMD_MLIP_FORCE_DUMP=<prefix> -> <prefix>.xyzf.rank<r>, written by
src/racev2/EdgeOrderBackend.cpp: header line, then "x y z fx fy fz" of the owned atoms) into the "<gid> fx fy fz" files
<prefix>.rank<r> that the in-core dump wrote. The rows of ghost atoms (written after the owned ones) are copies: their forces
are added to the atom they copy, which is what the MD's reverse halo exchange does after the model call (and jobs/tools/compare_forces.py reads).

The backend layer does not know the MD's global atom ids, so the atoms are matched by position against the coordinate file of
the run (xyz; the global id is the 0-based atom index in that file): the dump is made at the first MLIP call that computes the
energy, before the atoms move. The MD may adjust the input positions before that call (e.g. constraints), so the reference
is the step-0 frame of the run's own trajectory (<output_prefix>_0.xyz next to input.yaml, atoms in global-id order, 6
decimals) when it exists, else coordinate_file. Positions are compared modulo the periodic box (box_x / box_y / box_z).

Usage: python force_dump_gid.py <prefix> <input.yaml> [--tol 1e-6]
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
from scipy.spatial import cKDTree


def read_yaml_keys(path):
    keys = {}
    for line in open(path):
        m = re.match(r'^\s*(\w+)\s*:\s*"?([^"#]*?)"?\s*(#.*)?$', line)
        if m:
            keys[m.group(1)] = m.group(2).strip()
    return keys


def wrap(p, box):
    p = np.mod(p, box)
    return np.where(p >= box, p - box, p)   # np.mod can round up to box itself


def read_xyz(path):
    with open(path) as f:
        n = int(f.readline().split()[0])
        f.readline()
        pos = np.array([[float(v) for v in f.readline().split()[-3:]] for _ in range(n)])   # [element] x y z
    return pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("input_yaml")
    ap.add_argument("--tol", type=float, default=None, help="A; default 1e-6 (coordinate_file) or 2e-6 (6-decimal trajectory)")
    a = ap.parse_args()
    keys = read_yaml_keys(a.input_yaml)
    box = np.array([float(keys["box_x"]), float(keys["box_y"]), float(keys["box_z"])])
    traj = os.path.join(os.path.dirname(os.path.abspath(a.input_yaml)), keys.get("output_prefix", "run") + "_0.xyz")
    coords = traj if os.path.exists(traj) else keys["coordinate_file"]
    if a.tol is None:
        a.tol = 2e-6 if coords == traj else 1e-6
    ref = wrap(read_xyz(coords), box)
    tree = cKDTree(ref, boxsize=box)
    files = sorted(glob.glob(a.prefix + ".xyzf.rank*"))
    if not files:
        sys.exit(f"no {a.prefix}.xyzf.rank* files")
    total = np.zeros((len(ref), 3))           # model forces summed over every copy of an atom (owned + ghosts, all ranks)
    owned = np.zeros(len(ref), dtype=int)
    per_rank, worst = [], 0.0
    for fn in files:
        rank = fn.rsplit(".rank", 1)[1]
        with open(fn) as fh:
            head = fh.readline()
            data = np.loadtxt(fh, ndmin=2)
        kv = dict(zip(head.split()[1::2], head.split()[2::2]))
        n_owned = int(kv["n_owned"])
        gid = np.zeros(0, dtype=int)
        if data.size:
            dist, gid = tree.query(wrap(data[:, 0:3], box))
            worst = max(worst, float(dist.max()))
            if dist.max() > a.tol:
                sys.exit(f"{fn}: an atom is {dist.max():.3e} A from every input position (tolerance {a.tol})")
            np.add.at(total, gid, data[:, 3:6])
            np.add.at(owned, gid[:n_owned], 1)
        per_rank.append((rank, kv, gid[:n_owned]))
    if np.any(owned > 1):
        sys.exit(f"{int((owned > 1).sum())} input atoms owned more than once")
    for rank, kv, gid in per_rank:
        with open(a.prefix + ".rank" + rank, "w") as fo:
            fo.write(f"# n_owned {kv['n_owned']} n_all {kv['n_all']} need_energy {kv['need_energy']} energy_owned {kv['energy_owned']}\n")
            for g in gid:
                f = total[g]
                fo.write(f"{g} {f[0]:.17g} {f[1]:.17g} {f[2]:.17g}\n")
    print(f"{a.prefix}: {len(files)} rank file(s), {int(owned.sum())} of {len(ref)} atoms owned, ghost forces folded onto them; "
          f"matched against {coords}, max distance {worst:.2e} A")

if __name__ == "__main__":
    main()
