#!/usr/bin/env bash
# Builds LAMMPS with the RACE v2 pair styles that install.sh put into <lammps_src>/src (run install.sh first). Run it where
# nvcc, an MPI C++ compiler (optional) and CMake >= 3.16 are available; no GPU needed.
#
#   bash build.sh <lammps_src> <build_dir>
#
# Which pair styles are built follows what is installed in <lammps_src>/src (pair_race.cpp -> JAX, pair_racev2_torch.cpp ->
# torch). Environment (all optional):
#   CUDA_ARCH=90            GPU architecture of the CUDA helper library librv2lmpdev.so (both pair styles; 90 = H100 / GH200)
#   NVCC=<path>             default: nvcc on PATH (CUDA_HOME/bin/nvcc)
#   PYTHON=<python>         torch: the python of the environment with torch + race_v2_torch deps (PKG_PYTHON links its libpython)
#   MPICXX=<mpicxx>         default: mpicxx on PATH (BUILD_MPI=on); MPICXX=none builds without MPI
#   OPENMP=1                also the OPENMP package (threaded LAMMPS neighbour lists, -pk omp N; only used when the GPU
#                           neighbour search is off: RACEV2_LMP_GPU_NEIGH=0 / LMP_RACEV2_GPU_NEIGH=0, or mode halo / ghost)
#   JOBS=16                 parallel make jobs
#   CMAKE_EXTRA="..."       more -D options (other LAMMPS packages, ...)
# Result: <build_dir>/lmp_racev2 and <build_dir>/racev2/librv2lmpdev.so (found through the binary's rpath).
set -euo pipefail
KIT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LMP=$(cd "${1:?usage: build.sh <lammps_src> <build_dir>}" && pwd)
mkdir -p "${2:?usage: build.sh <lammps_src> <build_dir>}"; B=$(cd "$2" && pwd)
JAX=0; TORCH=0
[ -f "$LMP/src/pair_race.cpp" ] && cmp -s "$KIT/src/pair_race.cpp" "$LMP/src/pair_race.cpp" && JAX=1
[ -f "$LMP/src/pair_racev2_torch.cpp" ] && cmp -s "$KIT/src/pair_racev2_torch.cpp" "$LMP/src/pair_racev2_torch.cpp" && TORCH=1
[ $JAX = 1 ] || [ $TORCH = 1 ] || { echo "build.sh: no RACE v2 pair style in $LMP/src: run install.sh first" >&2; exit 1; }
if [ -f "$LMP/src/pair_race.cpp" ] && [ $JAX = 0 ]; then
  echo "build.sh: $LMP/src/pair_race.cpp is not the kit's version: run install.sh (--force) first" >&2; exit 1
fi
if [ -f "$LMP/src/pair_racev2_torch.cpp" ] && [ $TORCH = 0 ]; then
  echo "build.sh: $LMP/src/pair_racev2_torch.cpp is not the kit's version: run install.sh (--force) first" >&2; exit 1
fi
for f in racev2_lmp_dev.h race_async.h fix_race_sync.h fix_race_sync.cpp; do
  cmp -s "$KIT/src/$f" "$LMP/src/$f" || { echo "build.sh: $LMP/src/$f missing or not the kit's version: run install.sh first" >&2; exit 1; }
done
OPTS=(-D CMAKE_BUILD_TYPE=Release -D CMAKE_CXX_STANDARD=17 -D LAMMPS_MACHINE=racev2 -D BUILD_OMP=on -D BUILD_TESTING=off
      -D CMAKE_POLICY_VERSION_MINIMUM=3.5)
MPICXX=${MPICXX:-$(command -v mpicxx || echo none)}
if [ "$MPICXX" != none ]; then
  MPICC=${MPICC:-$(dirname "$MPICXX")/mpicc}
  OPTS+=(-D BUILD_MPI=on -D CMAKE_CXX_COMPILER="$MPICXX" -D CMAKE_C_COMPILER="$MPICC" -D MPI_CXX_COMPILER="$MPICXX")
else
  OPTS+=(-D BUILD_MPI=off)
fi
[ "${OPENMP:-0}" = 1 ] && OPTS+=(-D PKG_OPENMP=on)

# ---------------------------------------------------------------- the CUDA helper library (both pair styles)
NVCC=${NVCC:-$(command -v nvcc || echo "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc")}
[ -x "$NVCC" ] || { echo "build.sh: nvcc not found (set NVCC or CUDA_HOME)" >&2; exit 1; }
CUDA_ROOT=$(cd "$(dirname "$NVCC")/.." && pwd)
CUDA_LIB=$CUDA_ROOT/lib64; [ -d "$CUDA_LIB" ] || CUDA_LIB=$CUDA_ROOT/lib
mkdir -p "$B/racev2"
# -fmad=false: the neighbour search (r^2 <= (rc + skin)^2) and the edge selection r^2 < rc^2 are the host formulas bit
# for bit (same candidates as the LAMMPS list, same edges as the host path)
"$NVCC" -O3 -std=c++17 -arch=sm_${CUDA_ARCH:-90} -fmad=false -Xcompiler -fPIC -shared -I"$KIT/src" \
  -o "$B/racev2/librv2lmpdev.so" "$KIT/cuda/racev2_lmp_dev.cu" -lcudart
echo "built $B/racev2/librv2lmpdev.so"
# the helper library and the CUDA runtime are linked through CMAKE_CXX_STANDARD_LIBRARIES (no LAMMPS CMake file is edited)
OPTS+=(-D CMAKE_CXX_STANDARD_LIBRARIES="-L$B/racev2 -lrv2lmpdev -L$CUDA_LIB -lcudart -ldl"
       -D CMAKE_EXE_LINKER_FLAGS="-Wl,-rpath,$B/racev2 -Wl,-rpath,$CUDA_LIB")
if [ $TORCH = 1 ]; then
  PYTHON=${PYTHON:-$(command -v python3 || command -v python)}
  "$PYTHON" -c "import torch" 2>/dev/null || echo "build.sh: warning: $PYTHON cannot import torch (PYTHON= the torch environment's python)" >&2
  # WITH_CURL=off: the system libcurl / libldap can clash with the OpenSSL of a conda environment at link time
  OPTS+=(-D PKG_PYTHON=on -D Python_EXECUTABLE="$PYTHON" -D WITH_CURL=off)
fi
# shellcheck disable=SC2206
OPTS+=(${CMAKE_EXTRA:-})
echo "cmake -S $LMP/cmake -B $B ${OPTS[*]}"
cmake -S "$LMP/cmake" -B "$B" "${OPTS[@]}" > "$B/cmake.log" 2>&1 || { tail -30 "$B/cmake.log"; exit 1; }
cmake --build "$B" -j "${JOBS:-16}" > "$B/make.log" 2>&1 || { grep -n -i -B2 -A6 "error" "$B/make.log" | head -60; exit 1; }
ls -la "$B/lmp_racev2"
"$B/lmp_racev2" -h 2>/dev/null | grep -E -o "racev2/torch|\brace\b|race/sync" | sort -u | sed 's/^/style compiled in: /' || true
