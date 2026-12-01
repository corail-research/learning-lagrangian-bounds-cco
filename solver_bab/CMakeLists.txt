# solver_bab: Gecode B&B with Lagrangian bounds (MKP, CCPO).
# Included from the root CMakeLists (sld_generic_core, ortools and OpenMP are defined there).
# The MKP and CCPO targets are added in the dedicated sections below.

# ── Gecode ────────────────────────────────────────────────────────────────────
set(GECODE_PREFIX "${EXTERNAL_DIR}/gecode" CACHE PATH "Préfixe d'installation Gecode 6.2")
set(GECODE_INCLUDE_DIRS "${GECODE_PREFIX}/include")
# --disable-new-dtags: RPATH rather than RUNPATH, so that the indirect dependencies of Gecode
# (libgecodeminimodel -> libgecodefloat, libgecodeset) are found without LD_LIBRARY_PATH.
set(GECODE_LINK_FLAGS
    -L${GECODE_PREFIX}/lib -Wl,-rpath,${GECODE_PREFIX}/lib -Wl,--disable-new-dtags
    -lgecodeint -lgecodekernel -lgecodesupport -lgecodesearch -lgecodeminimodel
)

# ── LibTorch (GNN inference inside the B&B) ───────────────────────────────────
# Standalone LibTorch distribution (not the pip package) linked directly, without
# find_package(Torch), whose CMake requires protobuf/CUDA even for CPU.
# -DGNN_DEVICE=cpu (default): external/libtorch; =cuda: external/libtorch-cuda.
# With the CUDA version, the device (cpu or cuda) remains a run-time parameter.
set(GNN_DEVICE "cpu" CACHE STRING "Distribution LibTorch liée : cpu ou cuda")
set_property(CACHE GNN_DEVICE PROPERTY STRINGS cpu cuda)

if(GNN_DEVICE STREQUAL "cuda")
    set(LIBTORCH_PREFIX "${EXTERNAL_DIR}/libtorch-cuda" CACHE PATH "Préfixe LibTorch")
    # LibTorch >= 2.13 no longer ships cuBLAS/cuDNN/NCCL/NVSHMEM: they come from the
    # cluster modules (module load cuda/12.6 cudnn/9.10 before configuring).
    # --allow-shlib-undefined tolerates symbols that are never called (multi-GPU NVSHMEM).
    set(LIBTORCH_LINK_FLAGS
        -L${LIBTORCH_PREFIX}/lib -Wl,-rpath,${LIBTORCH_PREFIX}/lib
        -Wl,--no-as-needed -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -Wl,--as-needed
        -Wl,--allow-shlib-undefined
    )
    # Some LibTorch headers include cuda_runtime_api.h; EBROOTCUDA is set
    # by the cuda module (CUDA_HOME is not).
    if(DEFINED ENV{EBROOTCUDA})
        set(LIBTORCH_INCLUDE_DIRS_EXTRA "$ENV{EBROOTCUDA}/targets/x86_64-linux/include")
        list(APPEND LIBTORCH_LINK_FLAGS
            -L$ENV{EBROOTCUDA}/targets/x86_64-linux/lib -Wl,-rpath,$ENV{EBROOTCUDA}/targets/x86_64-linux/lib
            -L$ENV{EBROOTCUDA}/extras/CUPTI/lib64 -Wl,-rpath,$ENV{EBROOTCUDA}/extras/CUPTI/lib64
        )
    endif()
else()
    set(LIBTORCH_PREFIX "${EXTERNAL_DIR}/libtorch" CACHE PATH "Préfixe LibTorch")
    set(LIBTORCH_LINK_FLAGS
        -L${LIBTORCH_PREFIX}/lib -Wl,-rpath,${LIBTORCH_PREFIX}/lib
        -ltorch -ltorch_cpu -lc10
    )
endif()
set(LIBTORCH_INCLUDE_DIRS
    "${LIBTORCH_PREFIX}/include"
    "${LIBTORCH_PREFIX}/include/torch/csrc/api/include"
    ${LIBTORCH_INCLUDE_DIRS_EXTRA}
)

# ── NVSHMEM stub (required by libtorch_cuda 2.13 on a cluster without NVSHMEM) ──
# Built in the build folder; env/setup_gpu_env.sh adds it to LD_LIBRARY_PATH.
if(GNN_DEVICE STREQUAL "cuda")
    add_library(nvshmem_host SHARED nvshmem_stub/nvshmem_stub.c)
    set_target_properties(nvshmem_host PROPERTIES
        OUTPUT_NAME nvshmem_host SOVERSION 3
        LINK_FLAGS "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/nvshmem_stub/nvshmem_stub.map")
endif()

# ══ MKP ═══════════════════════════════════════════════════════════════════════
# mkp_bab_core: Gecode B&B engine (REF / SLD / DLD / single-node GNN), batched
# engines (gnn_batched SLD and DLD) and native GNN backends (TorchScript).
add_library(mkp_bab_core STATIC
    mkp/gecode_bab.cpp
    mkp/gecode_bab_gnn_batched.cpp
    mkp/gecode_bab_dld_gnn_batched.cpp
    mkp/gnn_sd_edit_native.cpp
    mkp/gnn_sd_edit_native_batched.cpp
    mkp/gnn_dld_sd_edit_native.cpp
    mkp/gnn_dld_sd_edit_native_batched.cpp
    mkp/bnb_solver.cpp                      # ζ_i (exact B&B / surrogate), called by the GNN backends
)
target_include_directories(mkp_bab_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/mkp
    ${GECODE_INCLUDE_DIRS}
    ${LIBTORCH_INCLUDE_DIRS}
)
target_compile_definitions(mkp_bab_core PUBLIC _GLIBCXX_USE_CXX11_ABI=1)
target_compile_options(mkp_bab_core PRIVATE -O3 -march=native)
target_link_libraries(mkp_bab_core PUBLIC
    sld_generic_core ortools::ortools OpenMP::OpenMP_CXX
    ${LIBTORCH_LINK_FLAGS} ${GECODE_LINK_FLAGS}
)

# bab_mkp_gecode: main CLI (modes ref, sld, dld, gnn, gnn_root, gnn_root_dld,
# gnn_batched, gnn_batched_dld; GNN_ZERO_LAMBDA=1 -> λ = 0 ablation in gnn_batched).
add_executable(bab_mkp_gecode mkp/main_gecode.cpp)
target_compile_options(bab_mkp_gecode PRIVATE -O3 -march=native)
target_link_libraries(bab_mkp_gecode PRIVATE mkp_bab_core)

# bab_mkp_gecode_dld_gnn_batched: CLI dedicated to DLD + batched GNN.
add_executable(bab_mkp_gecode_dld_gnn_batched mkp/main_bab_dld_gnn_batched.cpp)
target_compile_options(bab_mkp_gecode_dld_gnn_batched PRIVATE -O3 -march=native)
target_link_libraries(bab_mkp_gecode_dld_gnn_batched PRIVATE mkp_bab_core)

# bab_mkp_gecode_base_collect: basic Gecode B&B + node collection (GNN data).
add_executable(bab_mkp_gecode_base_collect
    mkp/main_collect_gecode_base.cpp
    mkp/collect_gecode_base.cpp
)
target_compile_options(bab_mkp_gecode_base_collect PRIVATE -O3 -march=native)
target_link_libraries(bab_mkp_gecode_base_collect PRIVATE mkp_bab_core)

# ══ CCPO ══════════════════════════════════════════════════════════════════════
# ccpo_bab_core: CCPO Gecode B&B (REF / SLD / FEAS, see gecode_bab_ccpo.hpp) and
# batched driver (GNN or λ = 0, see gecode_bab_ccpo_gnn_batched.hpp).
add_library(ccpo_bab_core STATIC
    ccpo/gecode_bab_ccpo.cpp
    ccpo/gecode_bab_ccpo_gnn_batched.cpp
)
target_include_directories(ccpo_bab_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/ccpo ${GECODE_INCLUDE_DIRS})
target_compile_options(ccpo_bab_core PRIVATE -O3 -march=native)
target_link_libraries(ccpo_bab_core PUBLIC ccpo_bound OpenMP::OpenMP_CXX ${GECODE_LINK_FLAGS})

# ccpo_gnn_native: inference of the CCPO GNN (LibTorch, graph built in C++).
# Compiled without the Gecode headers (see ccpo_gnn_backend_batch.hpp).
add_library(ccpo_gnn_native STATIC ccpo/gnn_ccpo_native_batched.cpp)
target_include_directories(ccpo_gnn_native PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/ccpo PRIVATE ${LIBTORCH_INCLUDE_DIRS})
target_compile_options(ccpo_gnn_native PRIVATE -O3 -march=native)
target_link_libraries(ccpo_gnn_native PUBLIC OpenMP::OpenMP_CXX ${LIBTORCH_LINK_FLAGS})

# bab_ccpo: CLI of the CCPO campaign (modes ref, sld, feas, gnn_zero, gnn).
add_executable(bab_ccpo ccpo/main_gecode_ccpo.cpp)
target_compile_definitions(bab_ccpo PRIVATE CCPO_WITH_TORCH CCPO_WITH_SCIP)
target_compile_options(bab_ccpo PRIVATE -O3 -march=native)
target_link_libraries(bab_ccpo PRIVATE ccpo_bab_core ccpo_gnn_native ccpo_scip_zeta)

# bab_ccpo_rootcmp: bound at the root, one GNN forward vs subgradient (t*).
add_executable(bab_ccpo_rootcmp ccpo/main_root_compare_ccpo.cpp)
target_compile_definitions(bab_ccpo_rootcmp PRIVATE CCPO_WITH_TORCH CCPO_WITH_SCIP)
target_compile_options(bab_ccpo_rootcmp PRIVATE -O3 -march=native)
target_link_libraries(bab_ccpo_rootcmp PRIVATE ccpo_bab_core ccpo_gnn_native ccpo_scip_zeta)

# bab_ccpo_collect: REF B&B + node collection (training data of the CCPO GNN).
add_executable(bab_ccpo_collect ccpo/main_collect_gecode_ccpo.cpp)
target_compile_options(bab_ccpo_collect PRIVATE -O3 -march=native)
target_link_libraries(bab_ccpo_collect PRIVATE ccpo_bab_core)

# ccpo_graph.so: graph of the CCPO GNN built in C++, called from Python (ctypes) to
# check the correspondence with gnn/ccpo/ccpo_graph.py (gnn/ccpo/test_correspondence.py).
add_library(ccpo_graph SHARED ccpo/ccpo_graph_bind.cpp)
target_include_directories(ccpo_graph PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ccpo)
target_compile_options(ccpo_graph PRIVATE -O3 -march=native)
set_target_properties(ccpo_graph PROPERTIES PREFIX "" SUFFIX ".so" CXX_EXTENSIONS OFF)

# Same dialect as the compilation of the CCPO campaign (-std=c++17, without GNU extensions).
set_target_properties(bab_ccpo bab_ccpo_rootcmp bab_ccpo_collect ccpo_bab_core ccpo_gnn_native
    PROPERTIES CXX_EXTENSIONS OFF)
