cmake_minimum_required(VERSION 3.14)
project(learning_bounds_cccp CXX C)

# Builds all the C++ of the repository at once:
#   cmake -S . -B build -DGNN_DEVICE=cuda   (or cpu, the default)
#   cmake --build build -j
#
# Third-party libraries expected under external/ (see README); each prefix
# can be overridden: -DGECODE_PREFIX=... -DLIBTORCH_PREFIX=... -DCMAKE_PREFIX_PATH=<ortools>

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(EXTERNAL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external" CACHE PATH "Bibliothèques tierces")
list(APPEND CMAKE_PREFIX_PATH "${EXTERNAL_DIR}/ortools")

find_package(ortools CONFIG REQUIRED)
find_package(OpenMP REQUIRED)

add_subdirectory(solver_generic)   # sld_generic_core library (SLD / DLD bounds)
add_subdirectory(solver_bab)       # B&B Gecode (MKP, CCPO)
