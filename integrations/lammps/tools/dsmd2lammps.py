"""dsMD system (<prefix>.xyz / .top / .box) -> LAMMPS data file (atom_style atomic, box 0..L as dsMD).

Usage: python dsmd2lammps.py <system_prefix> <out.data>
Writes <out.data>, <out.data>.elements (element symbols per atom type: pair_coeff of pair_style race) and <out.data>.zlist
(atomic numbers per atom type: pair_coeff of pair_style racev2/torch). Atom ids = xyz order + 1, so a dsMD force dump gid is
id - 1; atom types in the order of the [ atomtypes ] section of the .top file."""
import sys

SYMBOLS = ("X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb "
           "Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl "
           "Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr").split()

pre, out = sys.argv[1], sys.argv[2]
box = [float(v) for v in open(pre + ".box").read().split()]
box = box * 3 if len(box) == 1 else box
lines = open(pre + ".xyz").read().splitlines()
n = int(lines[0])
atoms = [l.split() for l in lines[2:2 + n]]
types, mass, sec = [], {}, None
for line in open(pre + ".top"):
    s = line.split(";")[0].strip()
    if not s:
        continue
    if s.startswith("["):
        sec = s.strip("[] ").strip()
        continue
    if sec == "atomtypes":
        t = s.split()
        types.append(t[0])
        mass[t[0]] = t[1]
for a in atoms:
    if a[0] not in types:
        sys.exit(f"element {a[0]} of {pre}.xyz is not in the [ atomtypes ] of {pre}.top")
with open(out, "w") as f:
    f.write(f"{pre} (dsMD system)\n\n{n} atoms\n{len(types)} atom types\n\n")
    for d, L in zip("xyz", box):
        f.write(f"0.0 {L!r} {d}lo {d}hi\n")
    f.write("\nMasses\n\n")
    for k, t in enumerate(types):
        f.write(f"{k + 1} {mass[t]}  # {t}\n")
    f.write("\nAtoms # atomic\n\n")
    for i, a in enumerate(atoms):
        f.write(f"{i + 1} {types.index(a[0]) + 1} {a[1]} {a[2]} {a[3]}\n")
open(out + ".elements", "w").write(" ".join(types) + "\n")
open(out + ".zlist", "w").write(" ".join(str(SYMBOLS.index(t)) for t in types) + "\n")
print(out, n, "atoms, types", " ".join(types))
