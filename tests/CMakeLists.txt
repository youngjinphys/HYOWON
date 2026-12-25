if(TARGET hyowon_analysis)
    add_executable(test_fof fof_membership.cpp)
    target_link_libraries(test_fof PRIVATE hyowon_analysis)
    add_test(NAME halo_catalogs COMMAND test_fof)

    add_executable(test_deblend deblend.cpp)
    target_link_libraries(test_deblend PRIVATE hyowon_analysis)
    add_test(NAME density_basin_merge COMMAND test_deblend)

    add_executable(test_halo_moments halo_moments.cpp)
    target_link_libraries(test_halo_moments PRIVATE hyowon_analysis)
    target_include_directories(test_halo_moments SYSTEM PRIVATE "${HYOWON_BOOST_INCLUDE_DIR}")
    add_test(NAME halo_bulk_moments COMMAND test_halo_moments)

    add_executable(test_so spherical_overdensity.cpp)
    target_link_libraries(test_so PRIVATE hyowon_analysis)
    add_test(NAME so_properties COMMAND test_so)
    set_tests_properties(so_properties PROPERTIES PROCESSORS 2)

    add_executable(test_tidal_inertia tidal_tensor_inertia.cpp)
    target_link_libraries(test_tidal_inertia PRIVATE hyowon_analysis)
    add_test(NAME tidal_tensor_inertia COMMAND test_tidal_inertia)

    add_executable(test_spectral spectral.cpp)
    target_link_libraries(test_spectral PRIVATE hyowon_analysis)
    add_test(NAME spectral_modes COMMAND test_spectral)
endif()

add_executable(test_numerics numerics.cpp)
target_link_libraries(test_numerics PRIVATE hyowon_core)
add_test(NAME numerical_contracts COMMAND test_numerics)

add_executable(test_thread_floating_point thread_floating_point.cpp)
target_link_libraries(test_thread_floating_point PRIVATE hyowon_core)
add_test(NAME thread_floating_point COMMAND test_thread_floating_point)

add_executable(test_short_range_force short_range_force.cpp)
target_link_libraries(test_short_range_force PRIVATE hyowon_core)
add_test(NAME short_range_force COMMAND test_short_range_force)

add_executable(test_octree_build_identity octree_build_identity.cpp)
target_link_libraries(test_octree_build_identity PRIVATE hyowon_core)
add_test(NAME octree_build_identity COMMAND test_octree_build_identity)
set_tests_properties(octree_build_identity PROPERTIES TIMEOUT 120)

add_executable(test_tree_second_moment tree_second_moment.cpp)
target_link_libraries(test_tree_second_moment PRIVATE hyowon_core)
add_test(NAME tree_second_moment COMMAND test_tree_second_moment)
set_tests_properties(tree_second_moment PROPERTIES TIMEOUT 60)

add_executable(test_snapshot_contract snapshot_contract.cpp)
target_link_libraries(test_snapshot_contract PRIVATE hyowon_core)
add_test(NAME snapshot_contract COMMAND test_snapshot_contract
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})

add_executable(test_treepm_total_force treepm_total_force.cpp)
target_link_libraries(test_treepm_total_force PRIVATE hyowon_core)
add_test(NAME treepm_total_force COMMAND ${CMAKE_COMMAND} -E env
    --unset=HYOWON_FFTW_WISDOM_DIRECTORY $<TARGET_FILE:test_treepm_total_force>)
set_tests_properties(treepm_total_force PROPERTIES TIMEOUT 60 PROCESSORS 4)

# Generated ICs. examples/quickstart_generate.toml names its spectrum relative
# to the source directory.
add_executable(test_lattice_lpt lattice_lpt.cpp)
target_link_libraries(test_lattice_lpt PRIVATE hyowon_core)
# An inherited wisdom directory would change the FFT plans; an empty value
# is refused rather than ignored, so the variable is removed.
add_test(NAME lattice_lpt COMMAND ${CMAKE_COMMAND} -E env
    --unset=HYOWON_FFTW_WISDOM_DIRECTORY $<TARGET_FILE:test_lattice_lpt>
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(lattice_lpt PROPERTIES TIMEOUT 60 PROCESSORS 1)

add_executable(test_ic_spectrum_endpoint ic_spectrum_endpoint.cpp)
target_link_libraries(test_ic_spectrum_endpoint PRIVATE hyowon_core)
add_test(NAME ic_spectrum_endpoint COMMAND ${CMAKE_COMMAND} -E env
    --unset=HYOWON_FFTW_WISDOM_DIRECTORY $<TARGET_FILE:test_ic_spectrum_endpoint>
    examples/quickstart_generate.toml
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/ic_spectrum_endpoint.dat
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/ic_spectrum_overshoot.dat
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(ic_spectrum_endpoint PROPERTIES TIMEOUT 60 PROCESSORS 1)

if(HYOWON_ENABLE_MPI)
    foreach(name IN ITEMS ids ghosts)
        add_executable(test_${name} mpi_${name}.cpp)
        target_link_libraries(test_${name} PRIVATE hyowon_core)
        add_test(NAME distributed_${name} COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}
            2 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_${name}> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(distributed_${name} PROPERTIES TIMEOUT 45 PROCESSORS 2)
    endforeach()
    add_test(NAME distributed_snapshot_contract COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}
        2 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_snapshot_contract> ${MPIEXEC_POSTFLAGS} --mpi)
    set_tests_properties(distributed_snapshot_contract PROPERTIES TIMEOUT 45 PROCESSORS 2)
    # A rank that works for longer than the wait of a failing rank: a healthy
    # job finishes, a failure is reported by all ranks in time or ends the job.
    add_executable(test_stage mpi_stage.cpp)
    target_link_libraries(test_stage PRIVATE hyowon_core)
    foreach(case IN ITEMS "healthy 1" "failing 60" "failing 1")
        string(REPLACE " " ";" arguments "${case}")
        string(REPLACE " " "_" name "distributed_stage_${case}")
        add_test(NAME ${name} COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
            ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_stage> ${MPIEXEC_POSTFLAGS} ${arguments})
        set_tests_properties(${name} PROPERTIES TIMEOUT 45 PROCESSORS 2)
    endforeach()
    set_tests_properties(distributed_stage_failing_1 PROPERTIES
        PASS_REGULAR_EXPRESSION "did not reach the agreement in time")
    set(launch ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS})
endif()

find_package(Python3 COMPONENTS Interpreter REQUIRED)
execute_process(COMMAND ${Python3_EXECUTABLE} -c "import h5py, numpy" RESULT_VARIABLE missing)
if(missing)
    message(FATAL_ERROR "HYOWON_BUILD_TESTING requires Python h5py and numpy")
endif()
add_test(NAME restart_and_identity COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/restart.py $<TARGET_FILE:hyowon> $<TARGET_FILE:hyowon_make_ic> ${launch})
set_tests_properties(restart_and_identity PROPERTIES TIMEOUT 120 PROCESSORS 2)
if(NOT HYOWON_ENABLE_MPI)
    # Some 50 short runs, each of which would also start MPI.
    add_test(NAME restart_identity_keys COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/restart_keys.py $<TARGET_FILE:hyowon> $<TARGET_FILE:hyowon_make_ic>)
    set_tests_properties(restart_identity_keys PROPERTIES TIMEOUT 120)
endif()
if(HYOWON_ENABLE_MPI)
    add_test(NAME distributed_matches_serial COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/mpi_serial.py $<TARGET_FILE:hyowon> $<TARGET_FILE:hyowon_make_ic>
        ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3 ${MPIEXEC_PREFLAGS})
    set_tests_properties(distributed_matches_serial PROPERTIES TIMEOUT 120 PROCESSORS 3)
endif()
add_test(NAME source_digest COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/source_digest.py ${PROJECT_SOURCE_DIR} ${CMAKE_COMMAND})

