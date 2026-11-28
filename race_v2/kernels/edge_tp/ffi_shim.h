// race_v2.kernels.edge_tp: XLA FFI glue shared by the generated handlers (included by edge_tp_<hash>.cu unless it is
// compiled with -DRV2_NO_XLA_FFI).
// Handlers are kCmdBufferCompatible: no allocation, no host synchronization, no device value read on the host; each one
// validates its XLA buffers on the host (shapes / element counts / 16-byte alignment of the vector-loaded arrays / int32
// index range; a mismatch returns an InvalidArgument error instead of reading out of range) and then calls the C ABI
// launcher rv2c_<kernel> of the same file, which issues the stream work (memsets, the kernel, the unsegmented-row kernel).
// The VALUES of the index arrays (device data) are checked by the kernels themselves (device guard, common.cuh RV2_FAIL).
#pragma once
#include <climits>
#include <cstdint>
#include <string>
#include "xla/ffi/api/ffi.h"
namespace ffi = xla::ffi;

#define RV2_REQUIRE(cond, msg) \
  do { if (!(cond)) return ffi::Error::InvalidArgument(std::string("racev2 edge_tp ") + __func__ + ": " + (msg)); } while (0)

// a buffer with no elements may have any (or a null) pointer
static inline bool rv2_aligned16(const void* p, size_t n_elem) {
  return n_elem == 0 || (reinterpret_cast<uintptr_t>(p) % 16u) == 0;
}
template <typename B> static inline bool rv2_rank2(const B& b, int64_t d1) {
  return b.dimensions().size() == 2 && b.dimensions()[1] == d1;
}
template <typename B> static inline int64_t rv2_dim0(const B& b) { return b.dimensions()[0]; }

// launcher return code (common.cuh RV2C_*) -> FFI status
static inline ffi::Error rv2_ffi_status(int rc, const char* who) {
  if (rc == RV2C_OK) return ffi::Error::Success();
  if (rc > 0) return ffi::Error::Internal(std::string("racev2 edge_tp ") + who + ": " + rv2c_strerror(rc));
  return ffi::Error::InvalidArgument(std::string("racev2 edge_tp ") + who + ": " + rv2c_strerror(rc));
}
