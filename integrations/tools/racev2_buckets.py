"""Bucket sizes of a JAX export (python -m race_v2.export.lammps --buckets n_pad:e_pad:0:u_pad) for one system.

Usage: python racev2_buckets.py <structure> [--cutoff 7.0] [--margin 0.02]
  <structure>: any file ASE reads with its cell (extxyz, POSCAR, LAMMPS data via ase.io, ...), or a dsMD system prefix
               (<prefix>.xyz + <prefix>.box, the box line is 'L' or 'lx ly lz'; periodic in x, y, z)
Prints the atoms n, the edges e (ordered pairs i <- j with r < cutoff, periodic images included, the graph dsMD and LAMMPS
feed the model on one rank), the shared radial rows u (an edge i <- j and its reverse j <- i share a row when both atoms are
of one species; every other edge has a row of its own, the rule of the export and of the runtimes), the number of species,
and the --buckets / BAM_INDEXED_MAX_PRESENT values with the margin (default 2 %, as the measured exports: the edge count
changes as the atoms move; n_pad must be larger than n, the runtime needs one padding row). A step whose graph does not fit any
bucket stops the MD with 'racev2: no exported bucket fits ...': export again with larger or more buckets (one export may have
several; the smallest that fits is used).
Needs numpy and ase (both in the BAM_V2 environment); no GPU."""
import argparse
import os

import numpy as np


def load(path):
    from ase import Atoms
    if os.path.exists(path + ".box") and os.path.exists(path + ".xyz"):
        box = [float(v) for v in open(path + ".box").read().split()]
        box = box * 3 if len(box) == 1 else box
        lines = open(path + ".xyz").read().splitlines()
        n = int(lines[0])
        rows = [l.split() for l in lines[2:2 + n]]
        return Atoms([r[0] for r in rows], positions=[[float(v) for v in r[1:4]] for r in rows], cell=box, pbc=True)
    from ase.io import read
    return read(path)


def shared_rows(i, j, S, z):
    """number of radial rows: mutual pairs (i <- j with shift S, j <- i with -S) of one species share one row"""
    same = z[i] == z[j]
    if not same.any():
        return len(i)
    n = int(max(i.max(), j.max())) + 1
    K = int(np.abs(S).max()) + 1
    B = 2 * K + 1

    def code(a, b, s):
        return (((a * n + b) * B + (s[:, 0] + K)) * B + (s[:, 1] + K)) * B + (s[:, 2] + K)
    idx = np.nonzero(same)[0]
    fwd, rev = code(i[idx], j[idx], S[idx]), code(j[idx], i[idx], -S[idx])
    order = np.argsort(fwd, kind="stable")
    sk = fwd[order]
    p = np.minimum(np.searchsorted(sk, rev), len(sk) - 1)
    paired = int((sk[p] == rev).sum())          # edges whose reverse exists: they come in pairs
    return len(i) - paired // 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("structure")
    ap.add_argument("--cutoff", type=float, default=7.0, help="model cutoff in A (racev2_lammps_meta.txt 'cutoff'; nx1r: 7.0)")
    ap.add_argument("--margin", type=float, default=0.02, help="relative spare of n_pad, e_pad, u_pad (default 0.02)")
    a = ap.parse_args()
    from ase.neighborlist import neighbor_list
    atoms = load(a.structure)
    i, j, S = neighbor_list("ijS", atoms, a.cutoff)
    z = atoms.get_atomic_numbers()
    n, e = len(atoms), len(i)
    u = shared_rows(np.asarray(i, np.int64), np.asarray(j, np.int64), np.asarray(S, np.int64), z)
    species = sorted(set(z.tolist()))
    pad = lambda x: int(x * (1.0 + a.margin)) + 1
    print(f"{a.structure}: {n} atoms, {e} edges (cutoff {a.cutoff} A, {e / max(n, 1):.1f} per atom), {u} shared radial rows "
          f"({u / max(e, 1):.3f} of the edges), {len(species)} species {species}")
    print(f"BAM_INDEXED_MAX_PRESENT={len(species)} ... --buckets {pad(n)}:{pad(e)}:0:{pad(u)}")


if __name__ == "__main__":
    main()
