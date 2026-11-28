#include "PjrtBackend.h"

#include "racev2_pjrt.h"
#include "PjrtHaloFfi.h"
#ifdef USE_CUDA
#include "PjrtDeviceIo.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

namespace {

// 1 eV in kcal/mol: the same value as LibTorchBackend.cpp and MLIP_tools/mlip_python/mlip_interface.py
constexpr double kEvToKcalPerMol = 23.0605;

#ifdef USE_CUDA
void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("PjrtBackend: ") + what + ": " + cudaGetErrorString(status));
    }
}
#endif

template <typename T>
void to_host(const T* src, std::vector<T>& dst, size_t count, bool host_memory) {
    dst.resize(count);
    if (count == 0) return;
    if (host_memory) {
        std::copy(src, src + count, dst.begin());
        return;
    }
#ifdef USE_CUDA
    check(cudaMemcpy(dst.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost), "copy to the host");
#else
    throw std::runtime_error("PjrtBackend: device memory in a build without CUDA");
#endif
}

// dst[0, count) += add[0, count), dst on the device (or the host)
void add_to(double* dst, const std::vector<double>& add, std::vector<double>& scratch, size_t count, bool host_memory) {
    if (count == 0) return;
    if (host_memory) {
        for (size_t i = 0; i < count; ++i) dst[i] += add[i];
        return;
    }
#ifdef USE_CUDA
    scratch.resize(count);
    check(cudaMemcpy(scratch.data(), dst, count * sizeof(double), cudaMemcpyDeviceToHost), "copy the forces to the host");
    for (size_t i = 0; i < count; ++i) scratch[i] += add[i];
    check(cudaMemcpy(dst, scratch.data(), count * sizeof(double), cudaMemcpyHostToDevice), "copy the forces to the device");
#endif
}

}  // namespace

PjrtBackend::PjrtBackend(const MLIPConfig& cfg) : verbose_(cfg.verbose) {
    if (cfg.model_path.empty()) {
        throw std::runtime_error("mlip_backend 'pjrt' requires mlip_model: <folder written by python -m race_v2.export.lammps>");
    }
    const char* plugin = std::getenv("DSMD_PJRT_PLUGIN");
    if (!plugin || !*plugin) {
        throw std::runtime_error(
            "mlip_backend 'pjrt': set the environment variable DSMD_PJRT_PLUGIN to xla_cuda_plugin.so of the jaxlib the model "
            "was exported with (<site-packages>/jax_plugins/xla_cuda12/xla_cuda_plugin.so), and put <site-packages>/nvidia/*/lib "
            "first on LD_LIBRARY_PATH");
    }
    int device = 0;
#ifdef USE_CUDA
    cudaGetDevice(&device);
#endif
    model_ = std::make_unique<racev2::Model>(plugin, cfg.model_path, device, cfg.verbose);

    const std::vector<int>& elements = model_->atomic_numbers();
    if (cfg.type_to_z.empty()) {
        throw std::runtime_error("PjrtBackend: the element of every MD atom type is required (mlip_elements / mlip_type_to_z)");
    }
    for (size_t type = 0; type < cfg.type_to_z.size(); ++type) {
        const auto it = std::find(elements.begin(), elements.end(), cfg.type_to_z[type]);
        if (it == elements.end()) {
            throw std::runtime_error("PjrtBackend: MD atom type " + std::to_string(type) + " maps to atomic number " +
                                     std::to_string(cfg.type_to_z[type]) + ", which the model does not support");
        }
        type_to_species_.push_back(static_cast<int>(it - elements.begin()));
    }
    for (double e0 : model_->atom_energy0()) e0_md_.push_back(e0 * kEvToKcalPerMol);
    if (model_->max_species() > 0) {
        // the export evaluates its species-indexed linears for the species present only, up to max_species of them
        std::vector<int> distinct = type_to_species_;     // the padding rows of a bucket take the species of atom 0: no extra species
        std::sort(distinct.begin(), distinct.end());
        distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
        if (static_cast<int>(distinct.size()) > model_->max_species()) {
            throw std::runtime_error("PjrtBackend: the model was exported for at most " + std::to_string(model_->max_species()) +
                                     " elements in a system (BAM_INDEXED_MAX_PRESENT), this system has " +
                                     std::to_string(distinct.size()) + ": export it again with a larger bound");
        }
    }
    const char* lx = std::getenv("DSMD_PJRT_LAYER_EXCHANGE");
    layer_exchange_ = model_->has_staged() && !(lx && std::string(lx) == "0");
    halo_ffi_ = model_->has_halo_ffi();
    if (halo_ffi_) {
        // the exchange is an operation of the compiled program: the model is one program and always runs with ghosts one cutoff deep
        model_->register_ffi("dsmd_halo_forward", pjrt_halo_forward_handler());
        model_->register_ffi("dsmd_halo_reverse", pjrt_halo_reverse_handler());
        layer_exchange_ = true;
    }
    const char* dio = std::getenv("DSMD_PJRT_DEVICE_IO");
    device_io_ = !(dio && std::string(dio) == "0");
    const char* hh = std::getenv("DSMD_PJRT_HALO_HOST");   // 1: node features through host memory (the first version)
    halo_on_host_ = hh && std::string(hh) == "1";
    if (verbose_) {
        std::cout << "PjrtBackend: RACE v2 model " << cfg.model_path << ", cutoff " << model_->cutoff() << " A, "
                  << model_->n_layers() << " layers, " << (model_->float32() ? "float32" : "float64") << ", layer exchange "
                  << (halo_ffi_ ? "on (halo exchange inside the compiled program)" : layer_exchange_ ? "on (ghosts one cutoff deep)" :
                      model_->has_staged() ? "off (DSMD_PJRT_LAYER_EXCHANGE=0)" : "off (export has no staged functions)")
                  << std::endl;
        if (model_->has_shared_rows()) {
            std::cerr << "PjrtBackend: shared radial rows (buckets with u_pad): the edges i <- j and j <- i of one species share one row"
                      << (model_->pair_edges() ? "" : "; pairing OFF (RACEV2_PAIR_EDGES=0): every edge a row of its own") << std::endl;
        }
        if (model_->edge_tp_csr()) {
            std::cerr << "PjrtBackend: edge tensor products by the custom csr kernels of the export (" << model_->edge_tp_targets()
                      << " FFI targets)" << std::endl;
        }
    }
}

PjrtBackend::~PjrtBackend() {
    // DSMD_PJRT_TIMING=1: where the time of compute() went (host staging against the model call)
    if (std::getenv("DSMD_PJRT_TIMING") && n_calls_ > 0) {
        std::cerr << "PjrtBackend timing over " << n_calls_ << " calls: download + edge vectors " << 1e3 * t_in_ / n_calls_
                  << " ms, model " << 1e3 * t_model_ / n_calls_ << " ms (of which halo exchange " << 1e3 * t_halo_ / n_calls_
                  << " ms), forces + upload " << 1e3 * t_out_ / n_calls_ << " ms per call" << std::endl;
        if (edges_sum_ > 0.0) {
            std::cerr << "PjrtBackend shared radial rows: " << 100.0 * rows_sum_ / edges_sum_ << " % of the edges on average, pairing "
                      << 1e3 * t_pair_ / n_calls_ << " ms per call (device path; part of download + edge vectors)" << std::endl;
        }
    }
#ifdef USE_CUDA
    delete pairs_;
    if (d_halo_) cudaFree(d_halo_);
    if (d_type_to_species_) cudaFree(d_type_to_species_);
    if (d_e0_) cudaFree(d_e0_);
    if (d_virial_) cudaFree(d_virial_);
#endif
}

void PjrtBackend::note_rows(int64_t rows, size_t n_edges) {
    rows_sum_ += static_cast<double>(rows);
    edges_sum_ += static_cast<double>(n_edges);
    if (verbose_ && !rows_reported_) {
        std::cerr << "PjrtBackend: shared radial rows: " << rows << " rows for " << n_edges << " edges ("
                  << (n_edges ? 100.0 * static_cast<double>(rows) / static_cast<double>(n_edges) : 0.0) << " %) on rank 0" << std::endl;
        rows_reported_ = true;
    }
}

double PjrtBackend::cutoff() const { return model_->cutoff(); }
double PjrtBackend::ghost_cutoff() const {
    return layer_exchange_ ? model_->cutoff() : model_->cutoff() * model_->n_layers();
}

// rows [0, n) of the host array h [n_pad, width]: forward = ghost rows := owners' rows; reverse = ghost rows added to the
// owners (owned rows hold the sums), then the ghost rows are zeroed (they are copies, their cotangent now lives at the owner).
// The MD's transport works on device memory, so the rows go through a device scratch buffer.
void PjrtBackend::halo(const MLIPInputs& in, std::vector<double>& h, int width, size_t n, size_t n_owned, bool reverse) {
    const size_t n_ghost = n - n_owned;
    if (n_ghost == 0) return;
    if (!in.halo) throw std::runtime_error("PjrtBackend: ghost atoms with layer exchange but the MD gave no halo transport");
    const auto t0 = std::chrono::steady_clock::now();
    const size_t bytes = n * static_cast<size_t>(width) * sizeof(double);
    MLIPHaloBuffer b;
    b.n_owned = static_cast<int64_t>(n_owned);
    b.n_ghost = static_cast<int64_t>(n_ghost);
    b.width = width;
    b.element_bytes = sizeof(double);
    if (in.host_memory) {
        b.data = h.data();
        b.on_device = false;
        reverse ? in.halo->reverse(b) : in.halo->forward(b);
    } else {
#ifdef USE_CUDA
        if (bytes > d_halo_bytes_) {
            if (d_halo_) check(cudaFree(d_halo_), "free the halo buffer");
            check(cudaMalloc(&d_halo_, bytes), "allocate the halo buffer");
            d_halo_bytes_ = bytes;
        }
        cudaStream_t stream = in.stream;
        check(cudaMemcpyAsync(d_halo_, h.data(), bytes, cudaMemcpyHostToDevice, stream), "upload the node features");
        b.data = d_halo_;
        b.on_device = true;
        b.stream = stream;
        reverse ? in.halo->reverse(b) : in.halo->forward(b);
        const size_t back = (reverse ? n_owned : n) * static_cast<size_t>(width) * sizeof(double);
        check(cudaMemcpyAsync(h.data(), d_halo_, back, cudaMemcpyDeviceToHost, stream), "download the node features");
        check(cudaStreamSynchronize(stream), "synchronize the halo exchange");
#else
        throw std::runtime_error("PjrtBackend: device memory in a build without CUDA");
#endif
    }
    if (reverse) std::fill(h.begin() + n_owned * width, h.begin() + n * width, 0.0);
    t_halo_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

#ifdef USE_CUDA
// The same exchange on a device array (a PJRT buffer of the model: rows of `width` values of `elem_bytes` bytes), in place.
void PjrtBackend::halo_device(const MLIPInputs& in, void* data, int width, int elem_bytes, size_t n, size_t n_owned, bool reverse) {
    const size_t n_ghost = n - n_owned;
    if (n_ghost == 0) return;
    if (!in.halo) throw std::runtime_error("PjrtBackend: ghost atoms with layer exchange but the MD gave no halo transport");
    if (!data) throw std::runtime_error("PjrtBackend: no device pointer for the node features");
    const auto t0 = std::chrono::steady_clock::now();
    MLIPHaloBuffer b;
    b.data = data;
    b.n_owned = static_cast<int64_t>(n_owned);
    b.n_ghost = static_cast<int64_t>(n_ghost);
    b.width = width;
    b.element_bytes = elem_bytes;
    b.on_device = true;
    b.stream = in.stream;
    if (reverse) {
        in.halo->reverse(b);
        const size_t row = static_cast<size_t>(width) * elem_bytes;
        check(cudaMemsetAsync(static_cast<char*>(data) + n_owned * row, 0, n_ghost * row, in.stream), "zero the ghost cotangents");
    } else {
        in.halo->forward(b);
    }
    check(cudaStreamSynchronize(in.stream), "synchronize the halo exchange");   // the model runs on its own stream next
    t_halo_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
#endif

// The staged evaluation with halo exchange (BAM_V2 race_v2/export/lammps.py staged_energy_forces): returns e_local (eV) and
// leaves dE_local/drvec of the real edges in dEdr_.
double PjrtBackend::compute_staged(const MLIPInputs& in, size_t n, size_t n_owned, size_t n_edges) {
    racev2::Model& m = *model_;
    const int L = m.n_layers();
    const std::vector<int>& dims = m.staged_dims();
    m.staged_begin(static_cast<int>(n), static_cast<int>(n_edges), static_cast<int>(n_owned), species_.data(),
                   receivers_.data(), senders_.data(), rvec_.data());
#ifdef USE_CUDA
    if (!in.host_memory && !halo_on_host_) {
        // device-resident: the feature arrays stay in the PJRT buffers; the MD's halo exchange reads and writes them in place
        const int eb = m.staged_elem_bytes();
        double e_dev = m.staged_prelude_dev();
        halo_device(in, m.staged_h_ptr(0), dims[0], eb, n, n_owned, false);
        for (int i = 0; i < L; ++i) {
            e_dev += m.staged_layer_dev(i);
            if (i + 1 < L) halo_device(in, m.staged_h_ptr(i + 1), dims[i + 1], eb, n, n_owned, false);
        }
        for (int i = L - 1; i >= 0; --i) {
            m.staged_layer_vjp_dev(i);
            if (i > 0) halo_device(in, m.staged_ct_ptr(), dims[i], eb, n, n_owned, true);
        }
        m.staged_finish(dEdr_);
        return e_dev;
    }
#endif
    double e = m.staged_prelude(h_cur_);
    halo(in, h_cur_, dims[0], n, n_owned, false);
    for (int i = 0; i < L; ++i) {
        e += m.staged_layer(i, h_cur_.data(), h_next_);
        if (i + 1 < L) halo(in, h_next_, dims[i + 1], n, n_owned, false);   // h_L feeds no layer
        std::swap(h_cur_, h_next_);
    }
    // backward: the last output feeds nothing (zero cotangent); layer i gives the cotangent of its input h_i (plus the
    // Chebyshev term of layer i+1, added on the device), which goes back to the owners before layer i-1 uses it
    h_cur_.assign(static_cast<size_t>(m.staged_n_pad()) * dims[L], 0.0);
    for (int i = L - 1; i >= 0; --i) {
        m.staged_layer_vjp(i, h_cur_.data(), h_next_);
        if (i > 0) halo(in, h_next_, dims[i], n, n_owned, true);   // h_0's cotangent is not used (prelude_vjp takes ct_a, ct_rvec)
        std::swap(h_cur_, h_next_);
    }
    m.staged_finish(dEdr_);
    return e;
}

#ifdef USE_CUDA
// The whole call on the device: MD arrays -> model input arrays (kernels), model, dE/dr -> MD force arrays (kernel). Only the
// energy, the three virial sums and (when the energy is asked for) the atom types go to the host.
void PjrtBackend::compute_device(const MLIPInputs& in, MLIPOutputs& out, size_t n, size_t n_owned, size_t n_edges) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!d_virial_) {
        check(cudaMalloc(&d_type_to_species_, type_to_species_.size() * sizeof(int)), "allocate the species table");
        check(cudaMalloc(&d_e0_, e0_md_.size() * sizeof(double)), "allocate the E0 table");
        check(cudaMalloc(&d_virial_, 3 * sizeof(double)), "allocate the virial sums");
        check(cudaMemcpy(d_type_to_species_, type_to_species_.data(), type_to_species_.size() * sizeof(int), cudaMemcpyHostToDevice),
              "copy the species table");
        check(cudaMemcpy(d_e0_, e0_md_.data(), e0_md_.size() * sizeof(double), cudaMemcpyHostToDevice), "copy the E0 table");
    }
    const bool f32 = model_->float32();
    int64_t rows = 0;
    if (model_->has_shared_rows()) {
        // shared radial rows: pair the edges (the bucket must fit the number of rows too)
        const auto tp = std::chrono::steady_clock::now();
        if (!pairs_) pairs_ = new PjrtEdgePairs();
        rows = pairs_->pair(in.d_x, in.d_y, in.d_z, in.d_type, in.d_edge_index, in.d_edge_shift, d_type_to_species_,
                            static_cast<int>(type_to_species_.size()), n, n_edges, model_->pair_edges(), in.stream);
        t_pair_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
        note_rows(rows, n_edges);
    }
    const racev2::Model::DeviceArrays d = model_->device_inputs(static_cast<int>(n), static_cast<int>(n_edges), static_cast<int>(n_owned),
                                                                static_cast<int>(rows));
    int* species = static_cast<int*>(d.species);
    int* receivers = static_cast<int*>(d.receivers);
    int* senders = static_cast<int*>(d.senders);
    pjrt_fill_inputs(in.d_x, in.d_y, in.d_z, in.d_type, in.d_edge_index, in.d_edge_shift, d_type_to_species_,
                     static_cast<int>(type_to_species_.size()), n, n_edges, static_cast<size_t>(d.n_pad),
                     static_cast<size_t>(d.e_pad), species, receivers, senders, d.rvec, f32, in.stream);
    if (d.u_pad > 0) {
        if (!pairs_) throw std::runtime_error("PjrtBackend: a bucket with shared radial rows but no pairing");
        pairs_->fill(static_cast<int*>(d.uidx), static_cast<int*>(d.urep), static_cast<size_t>(d.e_pad), static_cast<size_t>(d.u_pad),
                     in.stream);
    }
    check(cudaStreamSynchronize(in.stream), "synchronize the input kernels");   // the model runs on its own stream

    const auto t1 = std::chrono::steady_clock::now();
    void* d_e_atom = nullptr;
    void* d_dEdr = nullptr;
    double e_local = 0.0;
    if (halo_ffi_) {
        PjrtHaloContext context;
        context.halo = in.halo;
        context.n_owned = static_cast<int64_t>(n_owned);
        context.n_all = static_cast<int64_t>(n);
        set_pjrt_halo_context(&context);
        const double halo0 = pjrt_halo_seconds();
        try {
            e_local = model_->device_execute(static_cast<int>(n), static_cast<int>(n_edges), static_cast<int>(n_owned), &d_e_atom, &d_dEdr,
                                            static_cast<int>(rows));
        } catch (...) {
            set_pjrt_halo_context(nullptr);
            throw;
        }
        set_pjrt_halo_context(nullptr);
        t_halo_ += pjrt_halo_seconds() - halo0;
    } else {
        e_local = model_->device_execute(static_cast<int>(n), static_cast<int>(n_edges), static_cast<int>(n_owned), &d_e_atom, &d_dEdr,
                                            static_cast<int>(rows));
    }

    const auto t2 = std::chrono::steady_clock::now();
    pjrt_scatter_forces(d_dEdr, d.rvec, receivers, senders, n_edges, kEvToKcalPerMol, out.d_fx, out.d_fy, out.d_fz, d_virial_, f32,
                        in.stream);
    if (out.d_atom_energy) {
        pjrt_atom_energies(d_e_atom, species, d_e0_, n, n_owned, halo_ffi_, kEvToKcalPerMol, out.d_atom_energy, f32, in.stream);
    }
    if (out.need_energy) {
        double w[3] = {0.0, 0.0, 0.0};
        check(cudaMemcpyAsync(w, d_virial_, 3 * sizeof(double), cudaMemcpyDeviceToHost, in.stream), "copy the virial sums");
        check(cudaStreamSynchronize(in.stream), "synchronize the force kernel");
        to_host(in.d_type, type_, n_owned, false);
        double energy = e_local * kEvToKcalPerMol;
        for (size_t i = 0; i < n_owned; ++i) {
            const int type = type_[i];
            if (type < 0 || static_cast<size_t>(type) >= type_to_species_.size()) {
                throw std::runtime_error("PjrtBackend: atom type " + std::to_string(type) + " has no element");
            }
            energy += e0_md_[type_to_species_[type]];
        }
        out.energy = energy;
        for (int a = 0; a < 3; ++a) out.virial_diag[a] = w[a];
        out.virial = w[0] + w[1] + w[2];
        out.has_virial = true;
        out.has_virial_diag = true;
    } else {
        check(cudaStreamSynchronize(in.stream), "synchronize the force kernel");   // the model arrays are reused by the next call
    }
    const auto t3 = std::chrono::steady_clock::now();
    t_in_ += std::chrono::duration<double>(t1 - t0).count();
    t_model_ += std::chrono::duration<double>(t2 - t1).count();
    t_out_ += std::chrono::duration<double>(t3 - t2).count();
    ++n_calls_;
}
#endif

void PjrtBackend::compute(const MLIPInputs& in, MLIPOutputs& out) {
    const size_t n = static_cast<size_t>(in.n_all);
    const size_t n_owned = static_cast<size_t>(in.n_owned);
    const size_t n_edges = static_cast<size_t>(in.n_edges);
    if (n == 0) {
        if (out.need_energy) out.energy = 0.0;
        return;
    }
#ifdef USE_CUDA
    // the MD kernels that produced the positions and the edge list run on this stream
    if (!in.host_memory && in.stream) check(cudaStreamSynchronize(in.stream), "synchronize the MD stream");
#endif
#ifdef USE_CUDA
    if (device_io_ && !in.host_memory && (halo_ffi_ || !layer_exchange_)) {
        compute_device(in, out, n, n_owned, n_edges);
        return;
    }
#endif
    const auto t0 = std::chrono::steady_clock::now();
    to_host(in.d_x, x_, n, in.host_memory);
    to_host(in.d_y, y_, n, in.host_memory);
    to_host(in.d_z, z_, n, in.host_memory);
    to_host(in.d_type, type_, n, in.host_memory);
    to_host(in.d_edge_index, edge_index_, 2 * n_edges, in.host_memory);
    if (in.d_edge_shift) to_host(in.d_edge_shift, shift_, 3 * n_edges, in.host_memory);
    else shift_.assign(3 * n_edges, 0.0);

    species_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const int type = type_[i];
        if (type < 0 || static_cast<size_t>(type) >= type_to_species_.size()) {
            throw std::runtime_error("PjrtBackend: atom type " + std::to_string(type) + " has no element");
        }
        species_[i] = type_to_species_[type];
    }
    // edge e: receiver = row 0, sender = row 1, r_e = x_sender - x_receiver + shift_e (the vector the model was trained on)
    receivers_.resize(n_edges);
    senders_.resize(n_edges);
    rvec_.resize(3 * n_edges);
    for (size_t e = 0; e < n_edges; ++e) {
        const int64_t r = edge_index_[e], s = edge_index_[n_edges + e];
        receivers_[e] = static_cast<int>(r);
        senders_[e] = static_cast<int>(s);
        rvec_[3 * e + 0] = x_[s] - x_[r] + shift_[3 * e + 0];
        rvec_[3 * e + 1] = y_[s] - y_[r] + shift_[3 * e + 1];
        rvec_[3 * e + 2] = z_[s] - z_[r] + shift_[3 * e + 2];
    }

    const auto t1 = std::chrono::steady_clock::now();
    double e_local = 0.0;
    if (halo_ffi_) {
        PjrtHaloContext context;
        context.halo = in.halo;
        context.n_owned = static_cast<int64_t>(n_owned);
        context.n_all = static_cast<int64_t>(n);
        set_pjrt_halo_context(&context);
        const double halo0 = pjrt_halo_seconds();
        try {
            e_local = model_->compute(static_cast<int>(n), static_cast<int>(n_edges), static_cast<int>(n_owned), species_.data(),
                                      receivers_.data(), senders_.data(), rvec_.data(), e_atom_, dEdr_);
        } catch (...) {
            set_pjrt_halo_context(nullptr);
            throw;
        }
        set_pjrt_halo_context(nullptr);
        t_halo_ += pjrt_halo_seconds() - halo0;
        for (size_t i = n_owned; i < n; ++i) e_atom_[i] = 0.0;   // ghost rows: not this rank's atoms
    } else if (layer_exchange_) {
        e_local = compute_staged(in, n, n_owned, n_edges);
        // the staged functions give the energy of the owned atoms, not per atom: e_atom_ spreads it evenly over them
        e_atom_.assign(n, 0.0);
        for (size_t i = 0; i < n_owned; ++i) e_atom_[i] = e_local / static_cast<double>(n_owned);
    } else {
        e_local = model_->compute(static_cast<int>(n), static_cast<int>(n_edges), static_cast<int>(n_owned), species_.data(),
                                  receivers_.data(), senders_.data(), rvec_.data(), e_atom_, dEdr_);
    }

    if (model_->has_shared_rows() && (halo_ffi_ || !layer_exchange_)) note_rows(model_->last_rows(), n_edges);   // paired in Model::compute
    const auto t2 = std::chrono::steady_clock::now();
    // F_i += g, F_j -= g (F = -dE/dx with r = x_j - x_i); W_aa = -sum_e r_ea g_ea
    fx_.assign(n, 0.0);
    fy_.assign(n, 0.0);
    fz_.assign(n, 0.0);
    double w[3] = {0.0, 0.0, 0.0};
    for (size_t e = 0; e < n_edges; ++e) {
        const double gx = dEdr_[3 * e + 0] * kEvToKcalPerMol, gy = dEdr_[3 * e + 1] * kEvToKcalPerMol,
                     gz = dEdr_[3 * e + 2] * kEvToKcalPerMol;
        const int r = receivers_[e], s = senders_[e];
        fx_[r] += gx; fy_[r] += gy; fz_[r] += gz;
        fx_[s] -= gx; fy_[s] -= gy; fz_[s] -= gz;
        w[0] -= rvec_[3 * e + 0] * gx;
        w[1] -= rvec_[3 * e + 1] * gy;
        w[2] -= rvec_[3 * e + 2] * gz;
    }
    add_to(out.d_fx, fx_, x_, n, in.host_memory);
    add_to(out.d_fy, fy_, y_, n, in.host_memory);
    add_to(out.d_fz, fz_, z_, n, in.host_memory);

    if (out.d_atom_energy) {
        std::vector<double>& ea = x_;   // scratch
        ea.resize(n);
        for (size_t i = 0; i < n; ++i) ea[i] = e_atom_[i] * kEvToKcalPerMol + e0_md_[species_[i]];
        if (in.host_memory) {
            std::copy(ea.begin(), ea.end(), out.d_atom_energy);
        } else {
#ifdef USE_CUDA
            check(cudaMemcpy(out.d_atom_energy, ea.data(), n * sizeof(double), cudaMemcpyHostToDevice), "copy the atom energies");
#endif
        }
    }
    const auto t3 = std::chrono::steady_clock::now();
    t_in_ += std::chrono::duration<double>(t1 - t0).count();
    t_model_ += std::chrono::duration<double>(t2 - t1).count();
    t_out_ += std::chrono::duration<double>(t3 - t2).count();
    ++n_calls_;
    if (out.need_energy) {
        double energy = e_local * kEvToKcalPerMol;
        for (size_t i = 0; i < n_owned; ++i) energy += e0_md_[species_[i]];
        out.energy = energy;
        for (int a = 0; a < 3; ++a) out.virial_diag[a] = w[a];
        out.virial = w[0] + w[1] + w[2];
        out.has_virial = true;
        out.has_virial_diag = true;
    }
}
