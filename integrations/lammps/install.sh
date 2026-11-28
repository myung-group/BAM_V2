#!/usr/bin/env bash
# Installs the RACE v2 (BAM_V2) pair styles into a stock LAMMPS source tree. Only ADDS files to <lammps_src>/src (no existing
# LAMMPS file is edited; the top-level src/*.cpp are always compiled by the LAMMPS CMake build):
#   --jax    pair_style race         (JAX export through PJRT, C++ only):  pair_race.{h,cpp}, racev2_pjrt.{h,cpp},
#                                     third_party/pjrt_c_api{,_ffi_extension}.h
#   --torch  pair_style racev2/torch (race_v2_torch, torch.compile, embedded Python): pair_racev2_torch.{h,cpp}
#            needs -D PKG_PYTHON=ON; the Python side (python/lmp_racev2.py) stays in this kit and is found through PYTHONPATH
#   both     racev2_lmp_dev.h (+ the CUDA helper library librv2lmpdev.so, built from cuda/racev2_lmp_dev.cu by build.sh, not
#            by LAMMPS: GPU neighbour search, edge selection, model inputs, force scatter), and fix race/sync (optional
#            asynchronous force download): race_async.h, fix_race_sync.{h,cpp}
#   (default: both pair styles)
#
#   bash install.sh [--jax] [--torch] [--check] [--force] [--remove] <lammps_src>
#     --check   only report what would be done      --force   replace kit files that exist with other contents
#     --remove  delete the kit files again (only files equal to the kit's, unless --force; the shared files stay while the
#               other pair style is still installed)
#
# Tested with LAMMPS 22 Jul 2025 (stable_22Jul2025_update5), both pair styles in one binary. pair_style race needs
# Comm::forward_comm(Pair *, int size), which 29 Aug 2024 does not have. Safe to run again.
set -euo pipefail

KIT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
COMMON=$(cd "$KIT/../common/pjrt" && pwd)
JAX=0; TORCH=0; CHECK=0; FORCE=0; REMOVE=0; LMP=""
for a in "$@"; do
  case $a in
    --jax) JAX=1 ;; --torch) TORCH=1 ;; --check) CHECK=1 ;; --force) FORCE=1 ;; --remove) REMOVE=1 ;;
    -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
    -*) echo "install.sh: unknown option $a" >&2; exit 2 ;;
    *) LMP=$a ;;
  esac
done
[ -n "$LMP" ] || { echo "usage: bash install.sh [--jax] [--torch] [--check] [--force] [--remove] <lammps_src>" >&2; exit 2; }
[ $JAX = 0 ] && [ $TORCH = 0 ] && { JAX=1; TORCH=1; }
LMP=$(cd "$LMP" 2>/dev/null && pwd) || { echo "install.sh: $LMP is not a directory" >&2; exit 2; }
die() { echo "install.sh: $*" >&2; exit 1; }

# ---------------------------------------------------------------- is it a LAMMPS tree, and a version the pair styles build with?
for f in src/pair.h src/comm.h src/neighbor.h src/version.h cmake/CMakeLists.txt; do
  [ -f "$LMP/$f" ] || die "$LMP does not look like a LAMMPS source tree ($f missing; give the top directory with src/ and cmake/)"
done
VER=$(sed -n 's/.*LAMMPS_VERSION "\(.*\)".*/\1/p' "$LMP/src/version.h")
if [ $JAX = 1 ] && [ $REMOVE = 0 ] && ! grep -q "forward_comm(class Pair \*, int" "$LMP/src/comm.h"; then
  die "LAMMPS $VER: src/comm.h has no Comm::forward_comm(Pair *, int size), which pair_style race needs (per-layer halo
  exchange). Use LAMMPS 22 Jul 2025 or newer (tested: stable_22Jul2025_update5), or install only --torch. Nothing was written."
fi
if [ $TORCH = 1 ] && [ $REMOVE = 0 ] && ! grep -q "add_request(class Pair \*\|add_request(Pair \*" "$LMP/src/neighbor.h"; then
  die "LAMMPS $VER: src/neighbor.h has no Neighbor::add_request(Pair *, ...) (LAMMPS older than 2022). Nothing was written."
fi

# ---------------------------------------------------------------- files: <source in kit>|<destination under src/>
MAP=()
[ $JAX = 1 ] && MAP+=("$KIT/src/pair_race.h|pair_race.h" "$KIT/src/pair_race.cpp|pair_race.cpp"
                      "$COMMON/racev2_pjrt.h|racev2_pjrt.h" "$COMMON/racev2_pjrt.cpp|racev2_pjrt.cpp"
                      "$COMMON/third_party/pjrt_c_api.h|third_party/pjrt_c_api.h"
                      "$COMMON/third_party/pjrt_c_api_ffi_extension.h|third_party/pjrt_c_api_ffi_extension.h")
[ $TORCH = 1 ] && MAP+=("$KIT/src/pair_racev2_torch.h|pair_racev2_torch.h" "$KIT/src/pair_racev2_torch.cpp|pair_racev2_torch.cpp")
# shared by both pair styles; on --remove of one style they stay while the other one is installed
SHARED=("$KIT/src/racev2_lmp_dev.h|racev2_lmp_dev.h" "$KIT/src/race_async.h|race_async.h"
        "$KIT/src/fix_race_sync.h|fix_race_sync.h" "$KIT/src/fix_race_sync.cpp|fix_race_sync.cpp")
OTHER_LEFT=0
if [ $REMOVE = 1 ]; then
  [ $JAX = 0 ] && [ -f "$LMP/src/pair_race.cpp" ] && OTHER_LEFT=1
  [ $TORCH = 0 ] && [ -f "$LMP/src/pair_racev2_torch.cpp" ] && OTHER_LEFT=1
fi
[ $OTHER_LEFT = 0 ] && MAP+=("${SHARED[@]}")
for m in "${MAP[@]}"; do [ -f "${m%%|*}" ] || die "kit file ${m%%|*} missing (incomplete checkout?)"; done

NEW=0; SAME=0; DIFF=()
for m in "${MAP[@]}"; do
  d=$LMP/src/${m#*|}
  if [ ! -e "$d" ]; then NEW=$((NEW + 1)); elif cmp -s "${m%%|*}" "$d"; then SAME=$((SAME + 1)); else DIFF+=("src/${m#*|}"); fi
done
# a stock LAMMPS file with one of these names would be overwritten: never (they are not LAMMPS names; checked anyway)
for m in "${MAP[@]}"; do
  d=src/${m#*|}
  if [ -d "$LMP/.git" ] && (cd "$LMP" && git ls-files --error-unmatch "$d" > /dev/null 2>&1); then
    die "$d is a file of the LAMMPS repository itself; refusing to touch it"
  fi
done
echo "LAMMPS $VER: $LMP"
echo "  pair styles: $([ $JAX = 1 ] && echo -n 'race (JAX/PJRT) ')$([ $TORCH = 1 ] && echo -n 'racev2/torch')"

if [ $REMOVE = 1 ]; then
  [ ${#DIFF[@]} -gt 0 ] && [ $FORCE = 0 ] && { printf '  %s\n' "${DIFF[@]}" >&2; die "these differ from the kit; --force removes them too"; }
  echo "  remove: $((SAME + ${#DIFF[@]})) files"
  [ $CHECK = 1 ] && { echo "--check: nothing removed"; exit 0; }
  for m in "${MAP[@]}"; do rm -f "$LMP/src/${m#*|}"; done
  rmdir "$LMP/src/third_party" 2>/dev/null || true
  echo "removed"; exit 0
fi

if [ ${#DIFF[@]} -gt 0 ] && [ $FORCE = 0 ]; then
  printf '  %s\n' "${DIFF[@]}" >&2
  die "these files exist in $LMP/src with other contents (an older pair_style race, e.g. the former BAM_V2 lammps/ directory,
  or local edits). Nothing was written. Run with --force to replace them."
fi
echo "  files: ${#MAP[@]} (new $NEW, already equal $SAME, replaced ${#DIFF[@]})"
[ $CHECK = 1 ] && { echo "--check: nothing written"; exit 0; }
for m in "${MAP[@]}"; do
  d=$LMP/src/${m#*|}
  cmp -s "${m%%|*}" "$d" 2>/dev/null && continue
  mkdir -p "$(dirname "$d")"; cp "${m%%|*}" "$d"
done
for m in "${MAP[@]}"; do cmp -s "${m%%|*}" "$LMP/src/${m#*|}" || die "verify: src/${m#*|} differs from the kit"; done
echo "installed. Next: bash $KIT/build.sh $LMP <build_dir>  (or the cmake command in $KIT/README.md)"
[ $TORCH = 1 ] && echo "  (racev2/torch is in src/: the build needs -D PKG_PYTHON=ON)"
exit 0
