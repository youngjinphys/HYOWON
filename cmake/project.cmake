set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the build type." FORCE)
endif()

set(HYOWON_GENERATED_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${HYOWON_GENERATED_INCLUDE_DIR}/hyowon")
include(GNUInstallDirs)
# Render once for IDE indexing and again before each executable build. The
# capture script only rewrites the header when its contents change.
set(HYOWON_BUILD_INFO_HEADER "${HYOWON_GENERATED_INCLUDE_DIR}/hyowon/build_info.hpp")
set(HYOWON_SOURCE_PROVENANCE_COMMAND
    "${CMAKE_COMMAND}"
    "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
    "-DTEMPLATE=${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_info.hpp.in"
    "-DOUTPUT=${HYOWON_BUILD_INFO_HEADER}"
    "-DPROJECT_VERSION=${PROJECT_VERSION}"
    "-DHYOWON_RELEASE_STAGE=${HYOWON_RELEASE_STAGE}"
    "-DGIT_EXECUTABLE=${GIT_EXECUTABLE}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/capture_source_provenance.cmake")
execute_process(
    COMMAND ${HYOWON_SOURCE_PROVENANCE_COMMAND}
    RESULT_VARIABLE HYOWON_SOURCE_PROVENANCE_RESULT)
if(NOT HYOWON_SOURCE_PROVENANCE_RESULT STREQUAL "0")
    message(FATAL_ERROR "Source provenance capture failed at configure")
endif()
add_custom_target(hyowon_source_provenance
    COMMAND ${HYOWON_SOURCE_PROVENANCE_COMMAND}
    BYPRODUCTS "${HYOWON_BUILD_INFO_HEADER}"
    COMMENT "Capturing source provenance for build_info.hpp"
    VERBATIM)

option(
    HYOWON_ENABLE_FFTW_THREADS
    "Enable FFTW threaded plans using the OpenMP host-thread policy"
    ${HYOWON_ENABLE_OPENMP})
option(HYOWON_ENABLE_MPI "Enable MPI distributed runtime" OFF)
option(HYOWON_ENABLE_FFTW_MPI "Enable FFTW-MPI distributed FFT backend" OFF)
option(
    HYOWON_FFTW_MPI_LOADER_PROBE
    "Check at configure time that the selected HDF5 and FFTW-MPI libraries load together (Linux)"
    ON)
option(HYOWON_BUILD_ANALYZER "Build snapshot-analysis library and hyowon_analyze executable" ON)

set(HDF5_NO_FIND_PACKAGE_CONFIG_FILE TRUE)
find_package(HDF5 MODULE COMPONENTS C REQUIRED)

unset(FFTW3_INCLUDE_DIR CACHE)
unset(FFTW3_LIBRARY CACHE)

if(HYOWON_FFTW_ROOT)
    set(HYOWON_FFTW_INCLUDE_HINTS
        "${HYOWON_FFTW_ROOT}/include")
    set(HYOWON_FFTW_LIBRARY_HINTS
        "${HYOWON_FFTW_ROOT}/lib"
        "${HYOWON_FFTW_ROOT}/lib64")
    if(CMAKE_LIBRARY_ARCHITECTURE)
        list(APPEND HYOWON_FFTW_LIBRARY_HINTS
            "${HYOWON_FFTW_ROOT}/lib/${CMAKE_LIBRARY_ARCHITECTURE}")
    endif()
    find_path(FFTW3_INCLUDE_DIR fftw3.h
        PATHS ${HYOWON_FFTW_INCLUDE_HINTS}
        NO_DEFAULT_PATH REQUIRED)
    find_library(FFTW3_LIBRARY NAMES fftw3
        PATHS ${HYOWON_FFTW_LIBRARY_HINTS}
        NO_DEFAULT_PATH REQUIRED)
else()
    find_path(FFTW3_INCLUDE_DIR fftw3.h REQUIRED)
    find_library(FFTW3_LIBRARY NAMES fftw3 REQUIRED)
endif()

get_filename_component(
    HYOWON_FFTW_LIBRARY_REALPATH "${FFTW3_LIBRARY}" REALPATH)
get_filename_component(
    HYOWON_FFTW_LIBRARY_DIR
    "${HYOWON_FFTW_LIBRARY_REALPATH}"
    DIRECTORY)
message(STATUS "FFTW include provider: ${FFTW3_INCLUDE_DIR}")
message(STATUS "FFTW base library: ${FFTW3_LIBRARY}")
message(STATUS "FFTW base provider directory: ${HYOWON_FFTW_LIBRARY_DIR}")

if(HYOWON_ENABLE_FFTW_THREADS AND HYOWON_ENABLE_OPENMP)
    unset(FFTW3_THREADS_LIBRARY CACHE)
    unset(HYOWON_FFTW_COMBINED_THREADS CACHE)
    find_library(FFTW3_THREADS_LIBRARY NAMES fftw3_threads
        PATHS "${HYOWON_FFTW_LIBRARY_DIR}"
        NO_DEFAULT_PATH)
    if(NOT FFTW3_THREADS_LIBRARY)
        include(CheckLibraryExists)
        include(CMakePushCheckState)
        cmake_push_check_state()
        if(UNIX AND HYOWON_FFTW_LIBRARY_REALPATH MATCHES "\\.a$")
            list(APPEND CMAKE_REQUIRED_LIBRARIES m pthread)
        endif()
        check_library_exists(
            "${FFTW3_LIBRARY}"
            fftw_init_threads
            ""
            HYOWON_FFTW_COMBINED_THREADS)
        cmake_pop_check_state()
        if(HYOWON_FFTW_COMBINED_THREADS)
            set(FFTW3_THREADS_LIBRARY "${FFTW3_LIBRARY}")
        endif()
    endif()
endif()

if(HYOWON_ENABLE_FFTW_THREADS)
    if(NOT HYOWON_ENABLE_OPENMP)
        message(FATAL_ERROR
            "HYOWON_ENABLE_FFTW_THREADS=ON requires HYOWON_ENABLE_OPENMP=ON. Enable OpenMP or explicitly disable FFTW threads.")
    endif()
    if(NOT FFTW3_THREADS_LIBRARY)
        message(FATAL_ERROR
            "Threaded FFTW was enabled, but a coherent libfftw3_threads provider was not found beside the selected base FFTW library. Install one coherent FFTW family or set HYOWON_FFTW_ROOT.")
    endif()
    message(STATUS "FFTW threads library: ${FFTW3_THREADS_LIBRARY}")
endif()

if(HYOWON_ENABLE_MPI)
    find_package(MPI REQUIRED COMPONENTS CXX)
endif()

if(HYOWON_ENABLE_FFTW_MPI)
    if(NOT HYOWON_ENABLE_MPI)
        message(FATAL_ERROR "HYOWON_ENABLE_FFTW_MPI requires HYOWON_ENABLE_MPI=ON")
    endif()
    unset(FFTW3_MPI_INCLUDE_DIR CACHE)
    unset(FFTW3_MPI_LIBRARY CACHE)
    find_path(FFTW3_MPI_INCLUDE_DIR fftw3-mpi.h
        PATHS "${FFTW3_INCLUDE_DIR}"
        NO_DEFAULT_PATH REQUIRED)
    find_library(FFTW3_MPI_LIBRARY NAMES fftw3_mpi
        PATHS "${HYOWON_FFTW_LIBRARY_DIR}"
        NO_DEFAULT_PATH REQUIRED)
    message(STATUS "FFTW-MPI include provider: ${FFTW3_MPI_INCLUDE_DIR}")
    message(STATUS "FFTW-MPI library: ${FFTW3_MPI_LIBRARY}")
endif()

# Dependent FFTW archives precede their providers. The core link and the loader
# probe below use this order.
set(_hyowon_fft_runtime_libraries)
if(HYOWON_ENABLE_FFTW_MPI)
    list(APPEND _hyowon_fft_runtime_libraries ${FFTW3_MPI_LIBRARY})
endif()
if(HYOWON_ENABLE_FFTW_THREADS)
    list(APPEND _hyowon_fft_runtime_libraries ${FFTW3_THREADS_LIBRARY})
endif()
list(APPEND _hyowon_fft_runtime_libraries ${FFTW3_LIBRARY})
list(REMOVE_DUPLICATES _hyowon_fft_runtime_libraries)
if(HYOWON_ENABLE_OPENMP)
    list(APPEND _hyowon_fft_runtime_libraries OpenMP::OpenMP_CXX)
endif()
if(HYOWON_ENABLE_MPI)
    list(APPEND _hyowon_fft_runtime_libraries MPI::MPI_CXX)
endif()

if(HYOWON_ENABLE_FFTW_MPI)
    # Compatible link-time paths do not guarantee that the runtime loader can
    # resolve the libraries together: e.g. an HDF5 runpath can make the loader
    # take an FFTW library with the same SONAME from another prefix, which may
    # lack symbols that FFTW-MPI needs. The probe links the libraries hyowon
    # links and runs with immediate binding. It fails only when they cannot be
    # loaded or resolved together. A loadable library taken from an unexpected
    # path is not detected: a copy of the same library earlier in a runpath passes.
    if(HYOWON_FFTW_MPI_LOADER_PROBE
        AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CROSSCOMPILING
        AND FFTW3_MPI_LIBRARY MATCHES "\\.so(\\.|$)")
        set(_fftw_probe "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/hyowon_fftw_mpi_probe")
        set(_fftw_probe_definitions)
        if(HYOWON_ENABLE_FFTW_THREADS)
            set(_fftw_probe_definitions -DHYOWON_PROBE_FFTW_THREADS=1)
        endif()
        try_compile(_fftw_probe_built "${_fftw_probe}_build"
            "${CMAKE_CURRENT_LIST_DIR}/fftw_mpi_loader_probe.cpp"
            CMAKE_FLAGS "-DINCLUDE_DIRECTORIES:STRING=${FFTW3_MPI_INCLUDE_DIR};${HDF5_INCLUDE_DIRS}"
            COMPILE_DEFINITIONS ${_fftw_probe_definitions}
            LINK_LIBRARIES ${HDF5_LIBRARIES} ${_hyowon_fft_runtime_libraries}
            COPY_FILE "${_fftw_probe}"
            OUTPUT_VARIABLE _fftw_probe_build_log)
        if(NOT _fftw_probe_built)
            message(FATAL_ERROR "Cannot link selected HDF5/FFTW-MPI providers: ${_fftw_probe_build_log}")
        endif()
        execute_process(COMMAND "${CMAKE_COMMAND}" -E env LD_BIND_NOW=1 "${_fftw_probe}"
            RESULT_VARIABLE _fftw_probe_status ERROR_VARIABLE _fftw_probe_error)
        if(NOT _fftw_probe_status STREQUAL "0")
            message(FATAL_ERROR
                "Cannot load selected HDF5/FFTW-MPI providers together: ${_fftw_probe_error}"
                " Select compatible HDF5_ROOT and HYOWON_FFTW_ROOT prefixes in a fresh build directory. "
                "Check runtime library search paths (RUNPATH, LD_LIBRARY_PATH) for an incompatible "
                "FFTW library with the same name. If this host cannot run programs linked against "
                "the selected MPI (the build is for other nodes), configure with "
                "-DHYOWON_FFTW_MPI_LOADER_PROBE=OFF.")
        endif()
    endif()
endif()

option(HYOWON_FETCH_TOMLPLUSPLUS "Fetch the pinned toml++ if not installed" ON)
if(NOT FETCHCONTENT_SOURCE_DIR_TOMLPLUSPLUS)
    find_package(tomlplusplus 3.5 CONFIG QUIET)
endif()
if(NOT TARGET tomlplusplus::tomlplusplus)
    if(NOT FETCHCONTENT_SOURCE_DIR_TOMLPLUSPLUS AND NOT HYOWON_FETCH_TOMLPLUSPLUS)
        message(FATAL_ERROR "Install toml++ 3.5 or supply -DFETCHCONTENT_SOURCE_DIR_TOMLPLUSPLUS=/path/to/source")
    endif()
    include(FetchContent)
    FetchContent_Declare(tomlplusplus
        GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git
        GIT_TAG 2a9b0e63044640a395b332620f55a31b0468c055)
    FetchContent_MakeAvailable(tomlplusplus)
endif()

# Analysis-only snapshot/catalog adapters are excluded from the simulation core.
set(HYOWON_ANALYSIS_IO_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/src/io/analysis_snapshot_reader.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/io/fof_analysis_catalog.cpp")
# Glob only the source tree, even when a checkout path contains wildcards.
# Partition relative names so a parent named src/analysis cannot hide the core.
string(REGEX REPLACE "([][?*])" "[\\1]" _hyowon_source_glob "${CMAKE_CURRENT_SOURCE_DIR}")
file(GLOB_RECURSE HYOWON_LIBRARY_SOURCES CONFIGURE_DEPENDS
    RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_hyowon_source_glob}/src/*.cpp")
set(HYOWON_ANALYSIS_SOURCES ${HYOWON_LIBRARY_SOURCES})
list(FILTER HYOWON_ANALYSIS_SOURCES INCLUDE REGEX "^src/(analysis|halo)/")
list(REMOVE_ITEM HYOWON_LIBRARY_SOURCES ${HYOWON_ANALYSIS_SOURCES})
list(TRANSFORM HYOWON_LIBRARY_SOURCES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")
list(REMOVE_ITEM HYOWON_LIBRARY_SOURCES ${HYOWON_ANALYSIS_IO_SOURCES})
list(SORT HYOWON_LIBRARY_SOURCES)

add_library(hyowon_core STATIC)
target_sources(hyowon_core PRIVATE ${HYOWON_LIBRARY_SOURCES})

target_compile_options(hyowon_core PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>>:-Wall;-Wextra;-Wpedantic>
)

target_include_directories(hyowon_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    ${HDF5_INCLUDE_DIRS}
    ${FFTW3_INCLUDE_DIR}
)

# A static archive must come before the libraries it uses.
target_link_libraries(hyowon_core
    PUBLIC
        ${HDF5_LIBRARIES}
        ${_hyowon_fft_runtime_libraries}
        tomlplusplus::tomlplusplus
    PRIVATE
        ${CMAKE_DL_LIBS}
)

if(HYOWON_ENABLE_OPENMP)
    target_compile_definitions(hyowon_core PUBLIC HYOWON_HAS_OPENMP=1)
    message(STATUS "OpenMP enabled: ${OpenMP_CXX_LIBRARIES}")
endif()

if(HYOWON_ENABLE_FFTW_THREADS)
    target_compile_definitions(hyowon_core PUBLIC HYOWON_HAS_FFTW_THREADS=1)
    message(STATUS "FFTW threaded plans enabled")
endif()

if(HYOWON_ENABLE_MPI)
    target_compile_definitions(hyowon_core PUBLIC HYOWON_HAS_MPI=1)
    message(STATUS "MPI distributed runtime enabled")
endif()

if(HYOWON_ENABLE_FFTW_MPI)
    target_include_directories(hyowon_core PUBLIC ${FFTW3_MPI_INCLUDE_DIR})
    target_compile_definitions(hyowon_core PUBLIC HYOWON_HAS_FFTW_MPI=1)
    message(STATUS "FFTW-MPI distributed FFT backend enabled")
endif()

add_executable(hyowon app/hyowon.cpp)
add_dependencies(hyowon hyowon_source_provenance)
target_include_directories(hyowon PRIVATE
    "${HYOWON_GENERATED_INCLUDE_DIR}")
target_link_libraries(hyowon PRIVATE hyowon_core)

add_executable(hyowon_make_ic app/hyowon_make_ic.cpp)
add_dependencies(hyowon_make_ic hyowon_source_provenance)
target_include_directories(hyowon_make_ic PRIVATE
    "${HYOWON_GENERATED_INCLUDE_DIR}")
target_link_libraries(hyowon_make_ic PRIVATE hyowon_core)

if(HYOWON_BUILD_ANALYZER)
    # Exact intrinsic periodic centers use header-only integer arithmetic.
    find_path(HYOWON_BOOST_INCLUDE_DIR boost/multiprecision/cpp_int.hpp REQUIRED)
    list(TRANSFORM HYOWON_ANALYSIS_SOURCES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")
    list(APPEND HYOWON_ANALYSIS_SOURCES ${HYOWON_ANALYSIS_IO_SOURCES})
    list(SORT HYOWON_ANALYSIS_SOURCES)

    add_library(hyowon_analysis STATIC)
    target_include_directories(hyowon_analysis SYSTEM PRIVATE "${HYOWON_BOOST_INCLUDE_DIR}")
    target_sources(hyowon_analysis PRIVATE ${HYOWON_ANALYSIS_SOURCES})
    target_compile_options(hyowon_analysis PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>>:-Wall;-Wextra;-Wpedantic>
    )
    target_link_libraries(hyowon_analysis PUBLIC hyowon_core)

    add_executable(hyowon_analyze
        app/hyowon_analyze.cpp
        app/nbody_analyze_pipeline.cpp
        app/nbody_analyze_field_stage.cpp
        app/nbody_analyze_halo_stage.cpp
        app/nbody_analyze_deblend_stage.cpp
        app/nbody_analyze_named_so_products.cpp
        app/nbody_analyze_pair_link_stage.cpp
        app/nbody_analyze_outputs.cpp)
    add_dependencies(hyowon_analyze hyowon_source_provenance)
    target_include_directories(hyowon_analyze PRIVATE
        "${HYOWON_GENERATED_INCLUDE_DIR}")
    target_link_libraries(hyowon_analyze PRIVATE hyowon_analysis)
endif()

install(TARGETS hyowon hyowon_make_ic
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
if(HYOWON_BUILD_ANALYZER)
    install(TARGETS hyowon_analyze
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
endif()
install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/README.md"
    "${CMAKE_CURRENT_SOURCE_DIR}/CHANGELOG.md"
    "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
    "${CMAKE_CURRENT_SOURCE_DIR}/CITATION.cff"
    "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_NOTICES.md"
    DESTINATION "${CMAKE_INSTALL_DOCDIR}")
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/examples"
    DESTINATION "${CMAKE_INSTALL_DOCDIR}")
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/docs/user_guide.md"
    DESTINATION "${CMAKE_INSTALL_DOCDIR}/docs")
