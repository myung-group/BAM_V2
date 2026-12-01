#include "racev2/BackendHooks.h"

#include "LibTorchBackend.h"
#include "MLIPMetadata.h"
#include "racev2/EdgeOrderBackend.h"
#ifdef DSMD_WITH_PJRT
#include "PjrtBackend.h"
#endif

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

// src/racev2/TorchJitOptions.cpp (in dsmd_libtorch: it needs the LibTorch headers)
void racev2_torch_jit_options(bool verbose);

namespace racev2_hooks {
namespace {

std::string backend_of(const MLIPConfig& cfg) { return cfg.backend.empty() ? std::string("ase") : cfg.backend; }

// DSMD_CUDA_POOL_KEEP (default 1), once per process, before the backend loads the model and calls it the first time. Only where
// freed memory is kept changes, not what is computed. 0 leaves the pools as the CUDA runtime sets them.
void keep_cuda_pool_memory(bool verbose) {
    static bool done = false;
    if (done) return;
    done = true;
    const char* env = std::getenv("DSMD_CUDA_POOL_KEEP");
    if (env && std::string(env) == "0") return;
    int device = 0, supported = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device) != cudaSuccess || !supported) {
        (void)cudaGetLastError();
        return;
    }
    uint64_t threshold = UINT64_MAX;
    cudaMemPool_t pool = nullptr, current = nullptr;
    bool ok = cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess &&
              cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold) == cudaSuccess;
    if (ok && cudaDeviceGetMemPool(&current, device) == cudaSuccess && current != pool) {
        ok = cudaMemPoolSetAttribute(current, cudaMemPoolAttrReleaseThreshold, &threshold) == cudaSuccess;
    }
    if (!ok) (void)cudaGetLastError();
    if (verbose) {   // on stderr: the start-up std::cout is silenced
        std::cerr << "[dsMD] CUDA memory pool of device " << device << ": "
                  << (ok ? "freed memory kept for reuse (release threshold max; DSMD_CUDA_POOL_KEEP=0 turns this off)"
                         : "could not set the release threshold")
                  << std::endl;
    }
}

// The order a backend runs fastest with: cell pairs for the RACE v2 models (pjrt, or model_family racev2 of a converted folder)
racev2::EdgeOrderSpec default_order(const MLIPConfig& cfg) {
    racev2::EdgeOrderSpec spec;
    const std::string backend = backend_of(cfg);
    bool racev2_model = backend == "pjrt";
    if (!racev2_model && (backend == "libtorch" || backend == "pytorch")) {
        racev2_model = load_mlip_metadata(cfg.model_path).model_family == "racev2";
    }
    if (racev2_model) spec.order = racev2::EdgeOrder::CellPair;
    return spec;
}

}  // namespace

bool validate(const MLIPConfig& cfg) {
    if (backend_of(cfg) != "pjrt") return false;
#ifdef DSMD_WITH_PJRT
    if (cfg.model_path.empty()) {
        throw std::runtime_error("mlip_backend 'pjrt' requires mlip_model: <folder written by python -m race_v2.export.lammps>");
    }
    return true;
#else
    throw std::runtime_error("mlip_backend 'pjrt' needs a build with -DENABLE_PJRT=ON (and -DBACKEND=CUDA -DENABLE_LIBTORCH=ON)");
#endif
}

std::unique_ptr<MLIPBackend> create(const MLIPConfig& cfg) {
    keep_cuda_pool_memory(cfg.verbose);
    std::unique_ptr<MLIPBackend> backend;
#ifdef DSMD_WITH_PJRT
    if (backend_of(cfg) == "pjrt") backend = std::make_unique<PjrtBackend>(cfg);   // a JAX model exported as StableHLO
#endif
    if (!backend) {
        racev2_torch_jit_options(cfg.verbose);   // before the first TorchScript call
        backend = std::make_unique<LibTorchBackend>(cfg);
    }
    racev2::EdgeOrderSpec order = default_order(cfg);
    if (const char* env = std::getenv("DSMD_EDGE_ORDER"); env && *env) order = racev2::parse_edge_order(env);
    const bool debug = std::getenv("DSMD_MLIP_FORCE_DUMP") || std::getenv("DSMD_MLIP_TIMING");
    if (order.order == racev2::EdgeOrder::Center && !debug) return backend;
    return std::make_unique<racev2::EdgeOrderBackend>(std::move(backend), order, cfg.verbose);
}

}  // namespace racev2_hooks
