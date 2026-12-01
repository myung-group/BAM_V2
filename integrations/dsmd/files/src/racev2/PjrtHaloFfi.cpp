#include "PjrtHaloFfi.h"

#include <atomic>
#include <chrono>
#include <exception>
#include <string>

#include <cuda_runtime.h>

#include "xla/ffi/api/ffi.h"

namespace {

PjrtHaloContext g_context;
std::atomic<long> g_calls{0};
std::atomic<long long> g_nanoseconds{0};

xla::ffi::Error exchange(cudaStream_t stream, xla::ffi::AnyBuffer in, xla::ffi::Result<xla::ffi::AnyBuffer> out, bool reverse) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto dims = in.dimensions();
    if (dims.size() != 2) return xla::ffi::Error::InvalidArgument("dsmd_halo: the node features must be [rows, width]");
    const size_t bytes = in.size_bytes();
    const size_t count = in.element_count();
    if (count == 0) return xla::ffi::Error::Success();
    const int elem = static_cast<int>(bytes / count);
    const int64_t rows = dims[0], width = dims[1];
    void* dst = out->untyped_data();
    if (dst != in.untyped_data()) {
        if (cudaMemcpyAsync(dst, in.untyped_data(), bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
            return xla::ffi::Error::Internal("dsmd_halo: device copy failed");
    }
    const PjrtHaloContext c = g_context;
    const int64_t n_ghost = c.n_all - c.n_owned;
    if (n_ghost > 0) {
        if (!c.halo) return xla::ffi::Error::Internal("dsmd_halo: ghost atoms but no halo transport (set by PjrtBackend)");
        if (c.n_all > rows) return xla::ffi::Error::Internal("dsmd_halo: more atoms than rows of the node features");
        MLIPHaloBuffer b;
        b.data = dst;
        b.n_owned = c.n_owned;
        b.n_ghost = n_ghost;
        b.width = width;
        b.element_bytes = elem;
        b.on_device = true;
        b.stream = stream;
        try {
            if (reverse) {
                c.halo->reverse(b);
                const size_t row = static_cast<size_t>(width) * elem;
                if (cudaMemsetAsync(static_cast<char*>(dst) + c.n_owned * row, 0, n_ghost * row, stream) != cudaSuccess)
                    return xla::ffi::Error::Internal("dsmd_halo: zeroing the ghost cotangents failed");
            } else {
                c.halo->forward(b);
            }
        } catch (const std::exception& error) {
            return xla::ffi::Error::Internal(std::string("dsmd_halo: ") + error.what());
        }
    }
    g_nanoseconds += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    ++g_calls;
    return xla::ffi::Error::Success();
}

xla::ffi::Error forward_impl(cudaStream_t stream, xla::ffi::AnyBuffer in, xla::ffi::Result<xla::ffi::AnyBuffer> out) {
    return exchange(stream, in, out, false);
}
xla::ffi::Error reverse_impl(cudaStream_t stream, xla::ffi::AnyBuffer in, xla::ffi::Result<xla::ffi::AnyBuffer> out) {
    return exchange(stream, in, out, true);
}

XLA_FFI_DEFINE_HANDLER(kForward, forward_impl,
                       xla::ffi::Ffi::Bind().Ctx<xla::ffi::PlatformStream<cudaStream_t>>().Arg<xla::ffi::AnyBuffer>().Ret<xla::ffi::AnyBuffer>());
XLA_FFI_DEFINE_HANDLER(kReverse, reverse_impl,
                       xla::ffi::Ffi::Bind().Ctx<xla::ffi::PlatformStream<cudaStream_t>>().Arg<xla::ffi::AnyBuffer>().Ret<xla::ffi::AnyBuffer>());

}  // namespace

void set_pjrt_halo_context(const PjrtHaloContext* context) { g_context = context ? *context : PjrtHaloContext{}; }
double pjrt_halo_seconds() { return 1e-9 * static_cast<double>(g_nanoseconds.load()); }
long pjrt_halo_calls() { return g_calls.load(); }
void reset_pjrt_halo_timer() { g_nanoseconds = 0; g_calls = 0; }
void* pjrt_halo_forward_handler() { return reinterpret_cast<void*>(kForward); }
void* pjrt_halo_reverse_handler() { return reinterpret_cast<void*>(kReverse); }
