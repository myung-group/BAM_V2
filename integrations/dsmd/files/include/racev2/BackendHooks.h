#ifndef RACEV2_BACKEND_HOOKS_H
#define RACEV2_BACKEND_HOOKS_H

// RACE v2 additions to the MLIP backend factory (src/MLIPBackendFactory.cpp calls these two functions; everything else of the
// RACE v2 integration lives in src/racev2, include/racev2 and third_party/racev2, built by cmake/racev2.cmake).
//   validate()  mlip_backend: pjrt (a JAX model exported as StableHLO, PjrtBackend). True: the backend is one of these and the
//               settings are valid (throws otherwise); false: not ours, the factory goes on with its own checks.
//   create()    every non-ASE backend (libtorch, pytorch, pjrt), with what the in-core benchmark patches did around it:
//                 DSMD_CUDA_POOL_KEEP (default 1): the release threshold of the device's CUDA memory pools is set to the
//                   maximum before the backend is created (memory freed with cudaFreeAsync stays in the pool; cuEquivariance's
//                   per-call index buffers then cost no re-mapping, and its planner keeps the faster CSR forward kernels)
//                 DSMD_JIT_OPTIMIZE=0: the TorchScript graph executor runs the saved graph as it is (no profiling re-optimisation
//                   whenever the edge count changes); LibTorch builds only
//                 the edge order (racev2/EdgeOrderBackend.h): cellpair for pjrt and for a libtorch / pytorch model of
//                   model_family racev2, the MD's own order for every other model; DSMD_EDGE_ORDER overrides; plus the debug
//                   switches DSMD_MLIP_FORCE_DUMP / DSMD_MLIP_TIMING. Without any of them the backend is returned unwrapped.

#include "MLIPBackend.h"

#include <memory>

namespace racev2_hooks {

bool validate(const MLIPConfig& cfg);
std::unique_ptr<MLIPBackend> create(const MLIPConfig& cfg);

}  // namespace racev2_hooks

#endif  // RACEV2_BACKEND_HOOKS_H
