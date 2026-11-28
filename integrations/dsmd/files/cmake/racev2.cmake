# RACE v2 (BAM_V2) integration: included by CMakeLists.txt after the LibTorch backend (BACKEND=CUDA), so the targets
# deepscalemd and dsmd_libtorch exist when ENABLE_LIBTORCH is on. Everything it builds is in added files:
#   src/racev2, include/racev2   backend hooks (pool keep, TorchScript options, edge order in the backend layer, debug dumps),
#                                the PJRT backend (mlip_backend: pjrt) and its device I/O / halo FFI
#   third_party/racev2           the PJRT runtime of BAM_V2's lammps/ directory (racev2_pjrt.*) and the PJRT / XLA FFI headers
# The only hooks in existing files: this include() in CMakeLists.txt and two calls in src/MLIPBackendFactory.cpp.
option(ENABLE_PJRT
       "Build the PJRT MLIP backend (mlip_backend: pjrt, JAX models exported as StableHLO); needs ENABLE_LIBTORCH" OFF)
set(_racev2_root "${CMAKE_CURRENT_LIST_DIR}/..")

if(ENABLE_LIBTORCH)
    # The backend hooks wrap the backends of the MD-side edge list (MLIPStep), which is built with LibTorch only.
    target_sources(deepscalemd PRIVATE
        ${_racev2_root}/src/racev2/BackendHooks.cpp
        ${_racev2_root}/src/racev2/EdgeOrderBackend.cpp
        ${_racev2_root}/src/racev2/EdgeReorder.cu)
    target_sources(dsmd_libtorch PRIVATE ${_racev2_root}/src/racev2/TorchJitOptions.cpp)
    target_include_directories(deepscalemd PRIVATE "${_racev2_root}/include/racev2")
    target_compile_definitions(deepscalemd PRIVATE DSMD_WITH_RACEV2)
    message(STATUS "DeepScaleMD: RACE v2 backend hooks enabled (cmake/racev2.cmake)")

    # PJRT backend: a JAX model exported as StableHLO, run through the PJRT C API of jaxlib's CUDA plugin (dlopen at run
    # time: nothing of JAX is linked).
    if(ENABLE_PJRT)
        target_sources(deepscalemd PRIVATE
            ${_racev2_root}/src/racev2/PjrtBackend.cpp
            ${_racev2_root}/src/racev2/PjrtHaloFfi.cpp
            ${_racev2_root}/src/racev2/PjrtDeviceIo.cu
            ${_racev2_root}/third_party/racev2/racev2_pjrt.cpp)
        target_include_directories(deepscalemd PRIVATE "${_racev2_root}/third_party/racev2"
                                   "${_racev2_root}/third_party/racev2/third_party")   # xla/ffi/api (jaxlib)
        target_compile_definitions(deepscalemd PRIVATE DSMD_WITH_PJRT)
        target_link_libraries(deepscalemd PRIVATE ${CMAKE_DL_LIBS})
        message(STATUS "DeepScaleMD: PJRT MLIP backend enabled (mlip_backend: pjrt)")
    endif()
elseif(ENABLE_PJRT)
    message(FATAL_ERROR "ENABLE_PJRT needs -DENABLE_LIBTORCH=ON (the MD-side edge list is built with it)")
endif()
