# Script mode (cmake -P): observe SOURCE_DIR and render TEMPLATE into OUTPUT.
# The executable targets run this before compilation on every build. The
# header changes only when its rendered fields change, avoiding recompilation
# when the observed identity is unchanged.
#
# Inputs: SOURCE_DIR, TEMPLATE, OUTPUT, PROJECT_VERSION, HYOWON_RELEASE_STAGE;
# GIT_EXECUTABLE is optional. The recorded commit/tree identify HEAD, not the
# contents of uncommitted changes; the digest covers those. State is clean,
# dirty, status_unavailable, or unbound.

set(HYOWON_SOURCE_COMMIT "unbound")
set(HYOWON_SOURCE_TREE "unbound")
set(HYOWON_SOURCE_STATE "unbound")

if(DEFINED GIT_EXECUTABLE AND NOT "${GIT_EXECUTABLE}" STREQUAL ""
   AND EXISTS "${GIT_EXECUTABLE}" AND EXISTS "${SOURCE_DIR}/.git")
    # Remove repository-selecting environment variables so the observation is
    # about SOURCE_DIR, even when the caller is operating on another repository.
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse --local-env-vars
        RESULT_VARIABLE git_env_result
        OUTPUT_VARIABLE git_local_env
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(git_env_result STREQUAL "0")
        set(git_command "${CMAKE_COMMAND}" -E env)
        string(REPLACE "\n" ";" git_local_env "${git_local_env}")
        foreach(env_name IN LISTS git_local_env)
            string(STRIP "${env_name}" env_name)
            if(env_name MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
                list(APPEND git_command "--unset=${env_name}")
            endif()
        endforeach()
        list(APPEND git_command
            "GIT_OPTIONAL_LOCKS=0"
            "GIT_NO_REPLACE_OBJECTS=1"
            "${GIT_EXECUTABLE}" -C "${SOURCE_DIR}")
        execute_process(
            COMMAND ${git_command} rev-parse --show-toplevel
            RESULT_VARIABLE git_root_result
            OUTPUT_VARIABLE git_root
            ERROR_QUIET
            OUTPUT_STRIP_TRAILING_WHITESPACE)
        get_filename_component(source_root_real "${SOURCE_DIR}" REALPATH)
        get_filename_component(git_root_real "${git_root}" REALPATH)
        if(git_root_result STREQUAL "0" AND git_root_real STREQUAL source_root_real)
            execute_process(
                COMMAND ${git_command} rev-parse --verify "HEAD^{commit}"
                RESULT_VARIABLE git_commit_result
                OUTPUT_VARIABLE git_commit
                ERROR_QUIET
                OUTPUT_STRIP_TRAILING_WHITESPACE)
            if(git_commit_result STREQUAL "0" AND git_commit MATCHES "^[0-9a-fA-F]+$")
                execute_process(
                    COMMAND ${git_command} rev-parse --verify "${git_commit}^{tree}"
                    RESULT_VARIABLE git_tree_result
                    OUTPUT_VARIABLE git_tree
                    ERROR_QUIET
                    OUTPUT_STRIP_TRAILING_WHITESPACE)
                if(git_tree_result STREQUAL "0" AND git_tree MATCHES "^[0-9a-fA-F]+$")
                    string(TOLOWER "${git_commit}" HYOWON_SOURCE_COMMIT)
                    string(TOLOWER "${git_tree}" HYOWON_SOURCE_TREE)
                    set(HYOWON_SOURCE_STATE "status_unavailable")
                    execute_process(
                        COMMAND ${git_command} status --porcelain=v1 --untracked-files=all
                        RESULT_VARIABLE git_status_result
                        OUTPUT_VARIABLE git_status
                        ERROR_QUIET
                        OUTPUT_STRIP_TRAILING_WHITESPACE)
                    if(git_status_result STREQUAL "0")
                        if(git_status STREQUAL "")
                            set(HYOWON_SOURCE_STATE "clean")
                        else()
                            set(HYOWON_SOURCE_STATE "dirty")
                        endif()
                    endif()
                endif()
            endif()
        endif()
    endif()
endif()

# The digest of the program sources: SHA-256 over "name SHA-256" lines of the
# files below app, include and src, sorted by name, without dot files, dot
# directories and editor backups. Glob characters in the path must match
# themselves.
string(REGEX REPLACE "([][*?])" "[\\1]" source_glob "${SOURCE_DIR}")
file(GLOB_RECURSE program_sources RELATIVE "${SOURCE_DIR}"
    "${source_glob}/app/*" "${source_glob}/include/*" "${source_glob}/src/*")
list(FILTER program_sources EXCLUDE REGEX "(^|/)\\.|~$")
list(SORT program_sources)
if(NOT program_sources)
    message(FATAL_ERROR "capture_source_provenance.cmake: no program sources found")
endif()
set(HYOWON_SOURCE_DIGEST "")
foreach(name IN LISTS program_sources)
    file(SHA256 "${SOURCE_DIR}/${name}" digest)
    string(APPEND HYOWON_SOURCE_DIGEST "${name} ${digest}\n")
endforeach()
string(SHA256 HYOWON_SOURCE_DIGEST "${HYOWON_SOURCE_DIGEST}")

configure_file("${TEMPLATE}" "${OUTPUT}" @ONLY)
