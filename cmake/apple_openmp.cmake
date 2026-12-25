# Apple Clang ships no OpenMP runtime and does not look into Homebrew's keg-only
# libomp. Give FindOpenMP the header and the library of one installation: that in
# HYOWON_OPENMP_ROOT or, if this is not set, Homebrew's. It must probe them at
# every configure. So drop what an earlier probe left in the cache or a toolchain
# file has set, and pass both in ordinary variables, which leave nothing there.
foreach(hyowon_openmp_result IN ITEMS
        OpenMP_CXX_FLAGS OpenMP_CXX_LIB_NAMES OpenMP_CXX_INCLUDE_DIR OpenMP_libomp_LIBRARY)
    unset(${hyowon_openmp_result})
    unset(${hyowon_openmp_result} CACHE)
endforeach()
if(HYOWON_OPENMP_ROOT)
    set(hyowon_openmp_roots "${HYOWON_OPENMP_ROOT}")
else()
    execute_process(COMMAND brew --prefix libomp OUTPUT_VARIABLE hyowon_openmp_roots
        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET TIMEOUT 10)
    list(APPEND hyowon_openmp_roots /opt/homebrew/opt/libomp /usr/local/opt/libomp)
endif()
foreach(hyowon_openmp_root IN LISTS hyowon_openmp_roots)
    find_library(hyowon_libomp omp PATHS "${hyowon_openmp_root}/lib" NO_DEFAULT_PATH)
    if(hyowon_libomp AND EXISTS "${hyowon_openmp_root}/include/omp.h")
        set(OpenMP_CXX_INCLUDE_DIR "${hyowon_openmp_root}/include")
        set(OpenMP_libomp_LIBRARY "${hyowon_libomp}")
        find_package(OpenMP QUIET COMPONENTS CXX)
    endif()
    unset(hyowon_libomp CACHE)
    if(OpenMP_CXX_FOUND)
        break()
    endif()
endforeach()
# Without the flags the next configure also probes in its ordinary search.
unset(OpenMP_CXX_FLAGS CACHE)
