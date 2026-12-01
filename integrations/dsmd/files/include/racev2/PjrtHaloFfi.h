#ifndef MLIP_PJRT_HALO_FFI_H
#define MLIP_PJRT_HALO_FFI_H
// The XLA FFI handlers `dsmd_halo_forward` / `dsmd_halo_reverse`: the halo exchange of a JAX model that was exported with
// BAM_HALO_FFI=1 (race_v2/models/race.py _halo_exchange). The exchange is an operation INSIDE the compiled XLA program, so the
// model stays one program (no per-layer functions): XLA calls the handler with the device buffer of the node features, and
// the handler runs the MD's halo exchange (MLIPHaloTransport) on it.
//   forward: out := in, then ghost rows of out := the owners' rows
//   reverse: out := in, then ghost rows added to the owners' rows and zeroed (the VJP of forward)
// The rows are [0, n_owned) owned, [n_owned, n_all) ghosts, then padding; the counts and the transport of the current step
// are set by PjrtBackend around the model call. No LibTorch, no PJRT types here.
#include "MLIPHaloTransport.h"

struct PjrtHaloContext {
    MLIPHaloTransport* halo = nullptr;   // nullptr: no ghosts expected (one rank)
    int64_t n_owned = 0;
    int64_t n_all = 0;
};
void set_pjrt_halo_context(const PjrtHaloContext* context);   // nullptr clears it
double pjrt_halo_seconds();          // time spent in the handlers since the last reset
long pjrt_halo_calls();
void reset_pjrt_halo_timer();
void* pjrt_halo_forward_handler();   // XLA_FFI_Handler* to register with the PJRT plugin (platform "CUDA")
void* pjrt_halo_reverse_handler();
#endif // MLIP_PJRT_HALO_FFI_H
