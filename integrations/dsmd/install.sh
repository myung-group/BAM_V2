#!/usr/bin/env bash
# Installs the RACE v2 (BAM_V2) integration into a stock DeepScaleMD (dsMD) source tree:
#   1. copies the added files (files/ of this kit + the PJRT runtime of ../common/pjrt) into the tree
#   2. applies dsmd_racev2.patch (15 lines in 4 existing files: 2 hooks in src/MLIPBackendFactory.cpp, 1 include() in
#      CMakeLists.txt, 1 import + 1 registry line in each of the 2 adapter packages of MLIP_tools)
#   3. checks the result
#
#   bash install.sh [--check] [--force] <dsmd_src>
#     --check   only report what would be done (nothing is written)
#     --force   overwrite added files that exist with other contents (e.g. an older copy of this kit)
#
# Tested on the upstream commit 8f22b59 of DeepScaleMD. Safe to run again: files that are already there and equal are left
# alone, an applied patch is detected and not applied twice. A tree where the patch neither applies nor is already applied
# (another dsMD version, local edits in the 4 files) is refused without writing anything.
set -euo pipefail

KIT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
COMMON=$(cd "$KIT/../common/pjrt" && pwd)
PATCH=$KIT/dsmd_racev2.patch
TESTED=8f22b59

CHECK=0; FORCE=0; SRC=""
for a in "$@"; do
  case $a in
    --check) CHECK=1 ;;
    --force) FORCE=1 ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    -*) echo "install.sh: unknown option $a" >&2; exit 2 ;;
    *) SRC=$a ;;
  esac
done
[ -n "$SRC" ] || { echo "usage: bash install.sh [--check] [--force] <dsmd_src>" >&2; exit 2; }
SRC=$(cd "$SRC" 2>/dev/null && pwd) || { echo "install.sh: $SRC is not a directory" >&2; exit 2; }

die() { echo "install.sh: $*" >&2; exit 1; }

# ---------------------------------------------------------------- is it a dsMD tree?
for f in CMakeLists.txt src/MLIPBackendFactory.cpp src/LibTorchBackend.cpp include/MLIPBackend.h \
         MLIP_tools/mlip_convert/adapters/__init__.py MLIP_tools/mlip_convert/pytorch_runner.py \
         MLIP_tools/mlip_python/adapters/__init__.py; do
  [ -f "$SRC/$f" ] || die "$SRC does not look like a DeepScaleMD source tree ($f missing)"
done
grep -q "project(.*DeepScaleMD\|deepscalemd" "$SRC/CMakeLists.txt" || die "$SRC/CMakeLists.txt is not the DeepScaleMD one"

# ---------------------------------------------------------------- the list of added files: <source in kit> <destination in tree>
MAP=()
while IFS= read -r f; do MAP+=("$KIT/files/$f|$f"); done < <(cd "$KIT/files" && find . -type f ! -path '*__pycache__*' | sed 's#^\./##' | sort)
MAP+=("$COMMON/racev2_pjrt.h|third_party/racev2/racev2_pjrt.h"
      "$COMMON/racev2_pjrt.cpp|third_party/racev2/racev2_pjrt.cpp"
      "$COMMON/README.md|third_party/racev2/README.md")
while IFS= read -r f; do MAP+=("$COMMON/third_party/$f|third_party/racev2/third_party/$f"); done \
  < <(cd "$COMMON/third_party" && find . -type f | sed 's#^\./##' | sort)

# ---------------------------------------------------------------- patch state (decided before anything is written)
# patch(1) when it is there (works the same inside or outside a git work tree), else git apply outside any repository
if command -v patch > /dev/null; then
  ptool() { (cd "$SRC" && patch -p1 -s -f "$@" < "$PATCH") > /dev/null 2>&1; }
  pcheck() { ptool --dry-run "$@"; }
  prev() { echo -R; }
elif command -v git > /dev/null; then
  ptool() { (cd "$SRC" && GIT_CEILING_DIRECTORIES=$(dirname "$SRC") git apply --unsafe-paths "$@" "$PATCH") > /dev/null 2>&1; }
  pcheck() { ptool --check "$@"; }
  prev() { echo --reverse; }
else
  die "needs patch(1) or git to apply $PATCH"
fi
if pcheck; then PSTATE=apply
elif pcheck $(prev); then PSTATE=done
else PSTATE=bad; fi
if [ $PSTATE = bad ]; then
  die "dsmd_racev2.patch neither applies to $SRC nor is it already applied.
  The kit was made for DeepScaleMD $TESTED; the 4 patched files (CMakeLists.txt, src/MLIPBackendFactory.cpp,
  MLIP_tools/mlip_convert/adapters/__init__.py, MLIP_tools/mlip_python/adapters/__init__.py) differ from that version.
  Nothing was written. Apply the 15 lines of $PATCH by hand (they are short and commented) and run this script again."
fi

# ---------------------------------------------------------------- added files: new / equal / different
NEW=0; SAME=0; DIFF=()
for m in "${MAP[@]}"; do
  s=${m%%|*}; d=$SRC/${m#*|}
  if [ ! -e "$d" ]; then NEW=$((NEW + 1))
  elif cmp -s "$s" "$d"; then SAME=$((SAME + 1))
  else DIFF+=("${m#*|}"); fi
done
if [ ${#DIFF[@]} -gt 0 ] && [ $FORCE = 0 ]; then
  printf '  %s\n' "${DIFF[@]}" >&2
  die "these files exist in $SRC with other contents (an older copy of the kit, or local edits). Nothing was written.
  Run with --force to replace them."
fi

echo "dsMD tree: $SRC"
echo "  added files: ${#MAP[@]} (new $NEW, already equal $SAME, replaced ${#DIFF[@]})"
echo "  patch: $([ $PSTATE = done ] && echo 'already applied' || echo 'to apply') (dsmd_racev2.patch, tested on $TESTED)"
[ $CHECK = 1 ] && { echo "--check: nothing written"; exit 0; }

# ---------------------------------------------------------------- write
for m in "${MAP[@]}"; do
  s=${m%%|*}; d=$SRC/${m#*|}
  cmp -s "$s" "$d" 2> /dev/null && continue
  mkdir -p "$(dirname "$d")"; cp "$s" "$d"
done
if [ $PSTATE = apply ]; then ptool || die "applying $PATCH failed (after the dry run passed?)"; fi

# ---------------------------------------------------------------- verify
grep -q "include(cmake/racev2.cmake)" "$SRC/CMakeLists.txt" || die "verify: CMakeLists.txt hook missing"
grep -q "racev2_hooks::create" "$SRC/src/MLIPBackendFactory.cpp" || die "verify: factory hook missing"
grep -q "RACEV2_BUILDERS" "$SRC/MLIP_tools/mlip_convert/adapters/__init__.py" || die "verify: mlip_convert registry missing"
grep -q "RACEV2_ADAPTERS" "$SRC/MLIP_tools/mlip_python/adapters/__init__.py" || die "verify: mlip_python registry missing"
for m in "${MAP[@]}"; do cmp -s "${m%%|*}" "$SRC/${m#*|}" || die "verify: ${m#*|} differs from the kit"; done
echo "installed. Build dsMD as usual with -DBACKEND=CUDA -DENABLE_LIBTORCH=ON (torch path) and -DENABLE_PJRT=ON (JAX path);"
echo "see $KIT/README.md"
