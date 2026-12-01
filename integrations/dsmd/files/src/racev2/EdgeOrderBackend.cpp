#include "racev2/EdgeOrderBackend.h"

#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace racev2 {

EdgeOrderBackend::EdgeOrderBackend(std::unique_ptr<MLIPBackend> inner, EdgeOrderSpec order, bool verbose)
    : inner_(std::move(inner)), order_(order), verbose_(verbose) {
    if (!inner_) throw std::invalid_argument("racev2::EdgeOrderBackend: no backend to wrap");
    if (const char* dump = std::getenv("DSMD_MLIP_FORCE_DUMP")) dump_prefix_ = dump;
    timing_ = std::getenv("DSMD_MLIP_TIMING") != nullptr;
}

void EdgeOrderBackend::compute(const MLIPInputs& in, MLIPOutputs& out) {
    const bool reorder = order_.order != EdgeOrder::Center && !in.host_memory && in.n_edges > 0 && in.d_edge_index;
    if (verbose_ && !reported_) {
        std::cerr << "[racev2] edge order " << edge_order_name(order_)
                  << (order_.order == EdgeOrder::Center ? " (as built by the MD)"
                      : order_.order == EdgeOrder::CellPair ? " (reordered on the device in the backend layer: cell pairs of its own grid)"
                                                            : " (reordered on the device in the backend layer)")
                  << "; DSMD_EDGE_ORDER overrides" << std::endl;
        reported_ = true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    MLIPInputs run = in;
    if (reorder) {
        reorder_.reorder(order_, in.d_edge_index, in.d_edge_shift, in.d_x, in.d_y, in.d_z, in.n_all, in.n_edges, inner_->cutoff(),
                         in.stream);
        run.d_edge_index = reorder_.edge_index();
        run.d_edge_shift = in.d_edge_shift ? reorder_.edge_shift() : nullptr;
    }
    if (timing_ && !in.host_memory) cudaStreamSynchronize(in.stream);
    const auto t1 = std::chrono::steady_clock::now();
    inner_->compute(run, out);
    if (timing_) {
        if (!in.host_memory) cudaStreamSynchronize(in.stream);
        const auto t2 = std::chrono::steady_clock::now();
        if (n_timed_ >= 0) {
            t_reorder_ += std::chrono::duration<double>(t1 - t0).count();
            t_backend_ += std::chrono::duration<double>(t2 - t1).count();
        }
        if (++n_timed_ > 0 && n_timed_ % 20 == 0) {
            std::fprintf(stderr, "[MLIP] timing over %ld calls: edge reorder %.3f ms, backend %.3f ms per call\n", n_timed_,
                         1e3 * t_reorder_ / n_timed_, 1e3 * t_backend_ / n_timed_);
        }
    }
    if (!dump_prefix_.empty() && !dumped_ && out.need_energy) dump_forces(in, out);
}

// Debug: positions and model forces of all n_all atoms the model saw at the first call that computes the energy (owned atoms
// first). The MD gives the forces of this call in out.d_f* (zeroed by MLIPStep, so they are the model's own). The forces on
// ghost atoms reach their owners only after this call (the MD's reverse halo exchange), so the ghost rows are written too and
// tools/racev2/force_dump_gid.py adds them to the atoms they copy. In the replicated step (several ranks, no ghosts, no halo
// transport) every rank computes all atoms: rank 0 writes them with the whole energy.
void EdgeOrderBackend::dump_forces(const MLIPInputs& in, const MLIPOutputs& out) {
    dumped_ = true;
    int rank = 0, size = 1, init = 0;
    MPI_Initialized(&init);
    if (init) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
    }
    const bool replicated = size > 1 && !in.halo && in.n_owned == in.n_all;
    if (replicated && rank != 0) return;
    const size_t n = static_cast<size_t>(in.n_all);
    std::vector<double> v[6];
    const double* src[6] = {in.d_x, in.d_y, in.d_z, out.d_fx, out.d_fy, out.d_fz};
    if (!in.host_memory) cudaStreamSynchronize(in.stream);
    for (int k = 0; k < 6; ++k) {
        v[k].resize(n);
        if (n == 0) continue;
        if (in.host_memory) {
            std::copy(src[k], src[k] + n, v[k].begin());
        } else if (cudaMemcpy(v[k].data(), src[k], n * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "[MLIP] DSMD_MLIP_FORCE_DUMP: copy to the host failed\n");
            return;
        }
    }
    const std::string name = dump_prefix_ + ".xyzf.rank" + std::to_string(rank);
    FILE* f = std::fopen(name.c_str(), "w");
    if (!f) {
        std::fprintf(stderr, "[MLIP] DSMD_MLIP_FORCE_DUMP: cannot write %s\n", name.c_str());
        return;
    }
    std::fprintf(f, "# n_owned %lld n_all %lld need_energy %d energy_owned %.17g replicated %d\n", static_cast<long long>(in.n_owned),
                 static_cast<long long>(in.n_all), out.need_energy ? 1 : 0, out.energy, replicated ? 1 : 0);
    for (size_t i = 0; i < n; ++i) {
        std::fprintf(f, "%.17g %.17g %.17g %.17g %.17g %.17g\n", v[0][i], v[1][i], v[2][i], v[3][i], v[4][i], v[5][i]);
    }
    std::fclose(f);
    std::fprintf(stderr, "[MLIP] force dump: %lld owned + %lld ghost atoms -> %s\n", static_cast<long long>(in.n_owned),
                 static_cast<long long>(in.n_all - in.n_owned), name.c_str());
}

}  // namespace racev2
