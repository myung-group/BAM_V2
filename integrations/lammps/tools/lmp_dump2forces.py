"""LAMMPS force dump (dump custom ... id fx fy fz, one frame, %.17g) + energy file -> the force dump format of dsMD
(DSMD_MLIP_FORCE_DUMP / dsMD's tools/racev2/force_dump_gid.py): <out>.rank0 with the header
'# n_owned N n_all N need_energy 1 energy_owned E' and one line 'gid fx fy fz' per atom, gid = id - 1.
Compare with ../../tools/compare_forces.py.

Usage: python lmp_dump2forces.py <dump> <energy file (one number, written by the example inputs in mode gate)> <out prefix>
       [--scale <factor>]   multiply forces and energy (e.g. 23.0605 / 23.060547830619 to compare a pair_style race run made
                            with the CODATA constant against dsMD; simpler: run it with RACEV2_EV_TO_KCAL=23.0605)"""
import sys

args = sys.argv[1:]
fac = 1.0
if "--scale" in args:
    k = args.index("--scale")
    fac = float(args[k + 1])
    del args[k:k + 2]
dump, efile, out = args[:3]
lines = open(dump).read().splitlines()
k = next(i for i, l in enumerate(lines) if l.startswith("ITEM: ATOMS"))
cols = lines[k].split()[2:]
n = int(lines[lines.index("ITEM: NUMBER OF ATOMS") + 1])
rows = sorted((l.split() for l in lines[k + 1:k + 1 + n]), key=lambda r: int(r[cols.index("id")]))
c = [cols.index(x) for x in ("id", "fx", "fy", "fz")]
e = float(open(efile).read().split()[-1]) * fac
with open(out + ".rank0", "w") as f:
    f.write(f"# n_owned {n} n_all {n} need_energy 1 energy_owned {e!r}\n")
    for r in rows:
        f.write(f"{int(r[c[0]]) - 1} {float(r[c[1]]) * fac!r} {float(r[c[2]]) * fac!r} {float(r[c[3]]) * fac!r}\n")
print(out + ".rank0", n, "atoms, E", e)
