cmake_minimum_required(VERSION 3.25)
if(POLICY CMP0207)
    cmake_policy(SET CMP0207 NEW)
endif()
include("${sowilo_runtime_config}")
list(REMOVE_DUPLICATES sowilo_runtime_directories)
get_filename_component(sowilo_runtime_destination "${sowilo_runtime_executable}" DIRECTORY)
# Parallel executable targets share an output directory. Serialize deployment.
file(LOCK "${sowilo_runtime_destination}/.sowilo-runtime.lock" GUARD PROCESS TIMEOUT 120)
# Scan away from previously deployed DLLs so a rebuild refreshes them from the
# selected dependency installation, including after a configuration change.
set(sowilo_runtime_probe "${sowilo_runtime_destination}/.sowilo-runtime/probe.exe")
file(MAKE_DIRECTORY "${sowilo_runtime_destination}/.sowilo-runtime")
file(COPY_FILE "${sowilo_runtime_executable}" "${sowilo_runtime_probe}" ONLY_IF_DIFFERENT)
file(GET_RUNTIME_DEPENDENCIES
    EXECUTABLES "${sowilo_runtime_probe}"
    DIRECTORIES ${sowilo_runtime_directories}
    RESOLVED_DEPENDENCIES_VAR sowilo_runtime_libraries
    UNRESOLVED_DEPENDENCIES_VAR sowilo_runtime_missing
    PRE_EXCLUDE_REGEXES "^api-ms-" "^ext-ms-"
    POST_EXCLUDE_REGEXES ".*[Ss][Yy][Ss][Tt][Ee][Mm]32/.*" ".*[Ss][Yy][Ss][Ww][Oo][Ww]64/.*")
file(REMOVE "${sowilo_runtime_probe}")
if(sowilo_runtime_missing)
    message(FATAL_ERROR "Missing runtime DLLs for ${sowilo_runtime_executable}: ${sowilo_runtime_missing}. Set SOWILO_RUNTIME_DLL_DIRS to their directories.")
endif()
foreach(library IN LISTS sowilo_runtime_libraries)
    get_filename_component(library_name "${library}" NAME)
    file(COPY_FILE "${library}" "${sowilo_runtime_destination}/${library_name}" ONLY_IF_DIFFERENT)
endforeach()
