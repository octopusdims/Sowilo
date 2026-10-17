# FindOpenVDB/FindTBB expose UNKNOWN imported libraries on Windows, so
# TARGET_RUNTIME_DLLS alone cannot deploy their DLLs or private dependencies.
set(SOWILO_RUNTIME_DLL_DIRS "" CACHE STRING "Extra directories for Windows runtime DLL deployment")
get_property(sowilo_runtime_imports DIRECTORY PROPERTY IMPORTED_TARGETS)
foreach(dependency IN ITEMS openvdb_shared TBB::tbb Blosc::blosc ZLIB::ZLIB)
    if(TARGET ${dependency})
        list(APPEND sowilo_runtime_imports ${dependency})
    endif()
endforeach()
set(sowilo_runtime_directories ${SOWILO_RUNTIME_DLL_DIRS})
foreach(dependency IN LISTS sowilo_runtime_imports)
    get_target_property(dependency_type ${dependency} TYPE)
    if(dependency_type MATCHES "^(SHARED|UNKNOWN)_LIBRARY$")
        list(APPEND sowilo_runtime_directories
            "$<TARGET_FILE_DIR:${dependency}>" "$<TARGET_FILE_DIR:${dependency}>/../bin")
    endif()
endforeach()
# Dependencies discovered inside a source-built OpenVDB subdirectory may not
# expose imported targets in this scope. Also search configured install prefixes.
foreach(prefix IN LISTS CMAKE_PREFIX_PATH)
    list(APPEND sowilo_runtime_directories "$<$<CONFIG:Debug>:${prefix}/debug/bin>" "${prefix}/bin")
endforeach()

get_filename_component(sowilo_linker_directory "${CMAKE_LINKER}" DIRECTORY)
find_program(sowilo_dumpbin NAMES dumpbin HINTS "${sowilo_linker_directory}" NO_CACHE)
if(sowilo_dumpbin)
    set(sowilo_runtime_tool dumpbin)
    set(sowilo_runtime_command "${sowilo_dumpbin}")
elseif(CMAKE_OBJDUMP)
    set(sowilo_runtime_tool objdump)
    set(sowilo_runtime_command "${CMAKE_OBJDUMP}")
else()
    message(FATAL_ERROR "Windows runtime deployment requires dumpbin or objdump")
endif()

file(GENERATE OUTPUT "${PROJECT_BINARY_DIR}/generated/runtime-$<CONFIG>.cmake" CONTENT
"set(sowilo_runtime_directories [==[${sowilo_runtime_directories}]==])
set(CMAKE_GET_RUNTIME_DEPENDENCIES_PLATFORM windows+pe)
set(CMAKE_GET_RUNTIME_DEPENDENCIES_TOOL ${sowilo_runtime_tool})
set(CMAKE_GET_RUNTIME_DEPENDENCIES_COMMAND [==[${sowilo_runtime_command}]==])
")

# add_custom_command(TARGET) only accepts targets of the calling directory, so
# every directory that defines executables calls this after its last one.
function(sowilo_deploy_runtime_dependencies)
    get_property(targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    foreach(target IN LISTS targets)
        get_target_property(target_type ${target} TYPE)
        if(target_type STREQUAL "EXECUTABLE")
            add_custom_command(TARGET ${target} POST_BUILD
                COMMAND "${CMAKE_COMMAND}"
                    "-Dsowilo_runtime_config=${PROJECT_BINARY_DIR}/generated/runtime-$<CONFIG>.cmake"
                    "-Dsowilo_runtime_executable=$<TARGET_FILE:${target}>"
                    -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/CopyRuntimeDependencies.cmake"
                VERBATIM)
        endif()
    endforeach()
endfunction()
