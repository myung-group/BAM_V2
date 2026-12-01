// RACE v2 addition, part of dsmd_libtorch (needs the LibTorch headers): process-wide TorchScript settings, applied by
// racev2_hooks::create() before LibTorchBackend loads a model.
#include <torch/csrc/jit/runtime/graph_executor.h>

#include <cstdlib>
#include <iostream>
#include <string>

// DSMD_JIT_OPTIMIZE=0: the TorchScript graph executor runs the saved graph as it is. By default it profiles the first calls and
// specialises the graph to the tensor shapes it saw; in MD the number of edges changes at every neighbor-list update, and a model
// with many operators (RACE v2 as TorchScript: about 14,000 per call) is then profiled and optimised again for about a second
// each time. Global for the process.
void racev2_torch_jit_options(bool verbose) {
    const char* jit = std::getenv("DSMD_JIT_OPTIMIZE");
    if (jit && std::string(jit) == "0") {
        torch::jit::setGraphExecutorOptimize(false);
        if (verbose) std::cerr << "[MLIP] DSMD_JIT_OPTIMIZE=0: TorchScript graph optimisation (profiling executor) off" << std::endl;
    }
}
