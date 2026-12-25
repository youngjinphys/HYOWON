cmake_minimum_required(VERSION 3.20)

option(
    HYOWON_ENABLE_OPENMP
    "Enable OpenMP CPU acceleration"
    ON)
set(
    HYOWON_OPENMP_ROOT
    ""
    CACHE PATH
    "Optional OpenMP installation prefix containing include/omp.h and lib/libomp")
set(
    HYOWON_FFTW_ROOT
    ""
    CACHE PATH
    "Optional coherent FFTW installation prefix for headers, base/threads libraries, and FFTW-MPI")

project(HYOWON VERSION 0.2.0 LANGUAGES CXX C)
set(HYOWON_RELEASE_STAGE "Release")

# Source provenance is refreshed before the executables build; see
# cmake/capture_source_provenance.cmake and cmake/project.cmake. Git metadata
# is optional: a source archive reports "unbound" for the commit, tree and state.
find_package(Git QUIET)

# Installed programs find HDF5 and FFTW in the directories they were linked from.
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON CACHE BOOL "Keep the library directories in installed programs")

if(HYOWON_ENABLE_OPENMP)
    # Apple Clang has no OpenMP of its own, so a given root is the only choice.
    if(NOT (HYOWON_OPENMP_ROOT AND CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang"))
        find_package(OpenMP QUIET COMPONENTS CXX)
    endif()
    if(APPLE AND NOT OpenMP_CXX_FOUND)
        include("${CMAKE_CURRENT_LIST_DIR}/cmake/apple_openmp.cmake")
    endif()
    if(NOT OpenMP_CXX_FOUND)
        message(FATAL_ERROR
            "OpenMP acceleration was requested but the C++ compiler/runtime probe failed. On macOS install libomp or set HYOWON_OPENMP_ROOT to a directory with include/omp.h and lib/libomp. For a serial CPU build, configure a fresh build directory with HYOWON_ENABLE_OPENMP=OFF.")
    endif()
endif()

if(HYOWON_FFTW_ROOT)
    list(PREPEND CMAKE_PREFIX_PATH "${HYOWON_FFTW_ROOT}")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/cmake/project.cmake")

# Numerical reducers and exact-boundary predicates depend on the IEEE-754
# evaluation order, in every target that links hyowon_core.
target_compile_options(hyowon_core PUBLIC
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>>:-fno-fast-math;-fno-unsafe-math-optimizations;-fno-associative-math;-fno-finite-math-only;-ffp-contract=off>
)

option(HYOWON_BUILD_TESTING "Build the tests" OFF)
if(HYOWON_BUILD_TESTING)
    enable_testing()
    add_subdirectory(tests)
endif()
