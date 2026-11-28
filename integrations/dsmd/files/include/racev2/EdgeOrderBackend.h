#ifndef RACEV2_EDGE_ORDER_BACKEND_H
#define RACEV2_EDGE_ORDER_BACKEND_H

// RACE v2 addition: a wrapper around any MLIP backend that does, inside the backend layer, what the in-core benchmark patches
// did in EdgeBuilder / MLIPStep / md_simulation.cpp:
//   - edge order: the MD's edge list (grouped by center) is reordered on the device before the model sees it
//     (racev2/EdgeReorder.cuh: cellpair or il<B>); DSMD_EDGE_ORDER=center|cellpair|il<B> overrides the backend's default
//   - DSMD_MLIP_FORCE_DUMP=<prefix>: at the first call that computes the energy, the positions and model forces (kcal/mol/A,
//     %.17g) of all atoms the model saw (owned first, then ghosts) and this rank's owned energy go to <prefix>.xyzf.rank<r> (tools/racev2/force_dump_gid.py turns that
//     into the "<gid> fx fy fz" files of jobs/tools/compare_forces.py: atoms matched by position, ghost forces added to owners)
//   - DSMD_MLIP_TIMING=1: every 20 calls, the time of the reorder and of the wrapped backend's compute (first call left out)
// Every other question is passed to the wrapped backend unchanged.

#include "MLIPBackend.h"
#include "racev2/EdgeReorder.cuh"

#include <memory>
#include <string>

namespace racev2 {

class EdgeOrderBackend : public MLIPBackend {
public:
    EdgeOrderBackend(std::unique_ptr<MLIPBackend> inner, EdgeOrderSpec order, bool verbose);

    void compute(const MLIPInputs& in, MLIPOutputs& out) override;
    double cutoff() const override { return inner_->cutoff(); }
    double ghost_cutoff() const override { return inner_->ghost_cutoff(); }
    bool uses_edge_shifts() const override { return inner_->uses_edge_shifts(); }
    bool gives_virial_diagonal() const override { return inner_->gives_virial_diagonal(); }
    int edge_receiver_row() const override { return inner_->edge_receiver_row(); }
    bool exchanges_layers() const override { return inner_->exchanges_layers(); }
    bool needs_whole_system() const override { return inner_->needs_whole_system(); }
    const MLIPKspaceSettings* kspace_settings() const override { return inner_->kspace_settings(); }

private:
    void dump_forces(const MLIPInputs& in, const MLIPOutputs& out);
    std::unique_ptr<MLIPBackend> inner_;
    EdgeOrderSpec order_;
    EdgeReorder reorder_;
    bool verbose_ = false;
    bool reported_ = false;
    std::string dump_prefix_;
    bool dumped_ = false;
    bool timing_ = false;
    long n_timed_ = -1;
    double t_reorder_ = 0.0, t_backend_ = 0.0;
};

}  // namespace racev2

#endif  // RACEV2_EDGE_ORDER_BACKEND_H
