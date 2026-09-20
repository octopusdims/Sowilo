# NanoVDB is header-only; OpenVDB is needed only by the CPU .vdb importer.
option(SOWILO_ENABLE_OPENVDB "Enable OpenVDB 12.0.1 file import" ON)
option(SOWILO_BUILD_OPENVDB "Build the pinned OpenVDB core instead of using an installed library" OFF)
set(sowilo_openvdb_source "${PROJECT_SOURCE_DIR}/src/ext/openvdb")
if(NOT EXISTS "${sowilo_openvdb_source}/nanovdb/nanovdb/NanoVDB.h")
    message(FATAL_ERROR "Run git submodule update --init src/ext/openvdb to obtain NanoVDB 12.0.1")
endif()

# Backport the three read-only reduction ranges from OpenVDB v12.1.1:
# https://github.com/AcademySoftwareFoundation/openvdb/blob/v12.1.1/nanovdb/nanovdb/tools/CreateNanoGrid.h
# oneTBB's C++20 constraints require const ranges. Keep the pinned submodule
# unchanged and preserve the upstream header's copyright/license in this copy.
set(sowilo_nanovdb_converter "${sowilo_openvdb_source}/nanovdb/nanovdb/tools/CreateNanoGrid.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${sowilo_nanovdb_converter}")
file(READ "${sowilo_nanovdb_converter}" sowilo_nanovdb_converter_content)
string(REGEX MATCHALL "\\[&\\]\\(util::Range1D &r," sowilo_nanovdb_mutable_ranges "${sowilo_nanovdb_converter_content}")
list(LENGTH sowilo_nanovdb_mutable_ranges sowilo_nanovdb_mutable_range_count)
if(NOT sowilo_nanovdb_mutable_range_count EQUAL 3)
    message(FATAL_ERROR "NanoVDB reducer signatures changed; review the 12.0.1 const-range compatibility patch")
endif()
string(REPLACE "[&](util::Range1D &r," "[&](const util::Range1D &r,"
    sowilo_nanovdb_converter_content "${sowilo_nanovdb_converter_content}")
set(sowilo_nanovdb_compat "${CMAKE_CURRENT_BINARY_DIR}/generated/nanovdb-compat")
file(MAKE_DIRECTORY "${sowilo_nanovdb_compat}/nanovdb/tools")
file(CONFIGURE OUTPUT "${sowilo_nanovdb_compat}/nanovdb/tools/CreateNanoGrid.h"
    CONTENT "${sowilo_nanovdb_converter_content}" @ONLY)

add_library(sowilo_nanovdb INTERFACE)
target_include_directories(sowilo_nanovdb SYSTEM INTERFACE
    "${sowilo_nanovdb_compat}" "${sowilo_openvdb_source}/nanovdb")
# NanoVDB selects std::invoke_result via __cplusplus. MSVC otherwise reports
# 199711L even in C++23, selecting the removed std::result_of branch instead.
target_compile_options(sowilo_nanovdb INTERFACE
    "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/Zc:__cplusplus>")
if(SOWILO_ENABLE_OPENVDB)
    if(SOWILO_BUILD_OPENVDB)
        set(OPENVDB_BUILD_CORE ON CACHE BOOL "" FORCE)
        foreach(component BINARIES PYTHON_MODULE UNITTESTS DOCS HOUDINI_PLUGIN HOUDINI_ABITESTS MAYA_PLUGIN AX AX_UNITTESTS NANOVDB)
            set(OPENVDB_BUILD_${component} OFF CACHE BOOL "" FORCE)
        endforeach()
        set(USE_AX OFF CACHE BOOL "" FORCE)
        set(USE_NANOVDB OFF CACHE BOOL "" FORCE)
        set(OPENVDB_CORE_STATIC OFF CACHE BOOL "" FORCE)
        set(OPENVDB_CORE_SHARED ON CACHE BOOL "" FORCE)
        add_subdirectory("${sowilo_openvdb_source}" "${CMAKE_BINARY_DIR}/openvdb" EXCLUDE_FROM_ALL)
        add_library(OpenVDB::openvdb ALIAS openvdb_shared)
    else()
        list(PREPEND CMAKE_MODULE_PATH "${sowilo_openvdb_source}/cmake")
        find_package(OpenVDB 12.0.1 EXACT REQUIRED COMPONENTS openvdb)
    endif()
endif()
