# NanoVDB is header-only; OpenVDB is needed only by the CPU .vdb importer.
option(SOWILO_ENABLE_OPENVDB "Enable OpenVDB 12.0.1 file import" ON)
option(SOWILO_BUILD_OPENVDB "Build the pinned OpenVDB core instead of using an installed library" ON)
set(sowilo_openvdb_source "${PROJECT_SOURCE_DIR}/src/ext/openvdb")
if(NOT EXISTS "${sowilo_openvdb_source}/nanovdb/nanovdb/NanoVDB.h")
    message(FATAL_ERROR "Run git submodule update --init src/ext/openvdb to obtain NanoVDB 12.0.1")
endif()

add_library(sowilo_nanovdb INTERFACE)
target_include_directories(sowilo_nanovdb SYSTEM INTERFACE
    "${sowilo_openvdb_source}/nanovdb")
# NanoVDB selects std::invoke_result via __cplusplus. MSVC otherwise reports
# 199711L even in C++23, selecting the removed std::result_of branch instead.
target_compile_options(sowilo_nanovdb INTERFACE
    "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/Zc:__cplusplus>")
set(sowilo_nanovdb_compat "${CMAKE_CURRENT_BINARY_DIR}/generated/nanovdb-compat")
target_include_directories(sowilo_nanovdb SYSTEM BEFORE INTERFACE "${sowilo_nanovdb_compat}")
# The pinned named-grid raw probe leaves failbit set for compressed containers
# smaller than GridData, causing io::readGrid's fallback loop to never advance.
# Fix only that probe in a generated header; preserve the pinned source/license.
set(sowilo_nanovdb_handle "${sowilo_openvdb_source}/nanovdb/nanovdb/GridHandle.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${sowilo_nanovdb_handle}")
file(READ "${sowilo_nanovdb_handle}" sowilo_nanovdb_handle_content)
string(REPLACE "\r\n" "\n" sowilo_nanovdb_handle_content "${sowilo_nanovdb_handle_content}")
set(sowilo_raw_probe [=[    GridData data;
    is.read((char*)&data, byteSize);
    is.seekg(-byteSize, std::ios::cur);// rewind]=])
set(sowilo_checked_probe [=[    GridData data{};
    const auto start = is.tellg();
    is.read((char*)&data, byteSize);
    const bool complete = bool(is);
    is.clear();
    is.seekg(start);
    if (!complete) throw std::logic_error("Incomplete raw grid header; try container input");]=])
string(FIND "${sowilo_nanovdb_handle_content}" "${sowilo_raw_probe}" sowilo_raw_probe_at)
if(sowilo_raw_probe_at LESS 0)
    message(FATAL_ERROR "Pinned NanoVDB raw-grid probe changed; review the compatibility patch")
endif()
string(REPLACE "${sowilo_raw_probe}" "${sowilo_checked_probe}"
    sowilo_nanovdb_handle_content "${sowilo_nanovdb_handle_content}")
file(CONFIGURE OUTPUT "${sowilo_nanovdb_compat}/nanovdb/GridHandle.h"
    CONTENT "${sowilo_nanovdb_handle_content}" @ONLY)
if(SOWILO_ENABLE_OPENVDB)
    # Backport the three read-only reduction ranges from OpenVDB v12.1.1:
    # https://github.com/AcademySoftwareFoundation/openvdb/blob/v12.1.1/nanovdb/nanovdb/tools/CreateNanoGrid.h
    # oneTBB's C++20 constraints require const ranges. Keep the pinned submodule
    # unchanged and preserve the upstream header's copyright/license in this copy.
    set(sowilo_nanovdb_converter "${sowilo_openvdb_source}/nanovdb/nanovdb/tools/CreateNanoGrid.h")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${sowilo_nanovdb_converter}")
    file(READ "${sowilo_nanovdb_converter}" sowilo_nanovdb_converter_content)
    string(REPLACE "[&](util::Range1D &r," "[&](const util::Range1D &r,"
        sowilo_nanovdb_converter_content "${sowilo_nanovdb_converter_content}")
    file(MAKE_DIRECTORY "${sowilo_nanovdb_compat}/nanovdb/tools")
    file(CONFIGURE OUTPUT "${sowilo_nanovdb_compat}/nanovdb/tools/CreateNanoGrid.h"
        CONTENT "${sowilo_nanovdb_converter_content}" @ONLY)

    if(SOWILO_BUILD_OPENVDB)
        # Importers instantiate only the templates they use; avoid compiling
        # every upstream tool algorithm/type into the core library.
        set(USE_EXPLICIT_INSTANTIATION OFF CACHE BOOL "" FORCE)
        set(CONCURRENT_MALLOC None CACHE STRING "" FORCE)
        set(OPENVDB_USE_DELAYED_LOADING OFF CACHE BOOL "" FORCE)
        set(USE_BLOSC ON CACHE BOOL "" FORCE)
        set(USE_ZLIB ON CACHE BOOL "" FORCE)
        set(USE_EXR OFF CACHE BOOL "" FORCE)
        set(USE_IMATH_HALF OFF CACHE BOOL "" FORCE)
        set(USE_LOG4CPLUS OFF CACHE BOOL "" FORCE)
        set(OPENVDB_BUILD_CORE ON CACHE BOOL "" FORCE)
        foreach(component BINARIES PYTHON_MODULE UNITTESTS DOCS HOUDINI_PLUGIN HOUDINI_ABITESTS MAYA_PLUGIN AX AX_UNITTESTS NANOVDB)
            set(OPENVDB_BUILD_${component} OFF CACHE BOOL "" FORCE)
        endforeach()
        set(USE_AX OFF CACHE BOOL "" FORCE)
        set(USE_NANOVDB OFF CACHE BOOL "" FORCE)
        set(OPENVDB_ENABLE_UNINSTALL OFF CACHE BOOL "" FORCE)
        # The official Windows LLVM package uses /MT. Keep C++ allocations
        # inside the same CRT by linking a matching static OpenVDB core.
        if(MSVC AND CMAKE_MSVC_RUNTIME_LIBRARY MATCHES "^MultiThreaded" AND
           NOT CMAKE_MSVC_RUNTIME_LIBRARY MATCHES "DLL")
            set(OPENVDB_CORE_STATIC ON CACHE BOOL "" FORCE)
            set(OPENVDB_CORE_SHARED OFF CACHE BOOL "" FORCE)
            set(sowilo_openvdb_target openvdb_static)
        else()
            set(OPENVDB_CORE_STATIC OFF CACHE BOOL "" FORCE)
            set(OPENVDB_CORE_SHARED ON CACHE BOOL "" FORCE)
            set(sowilo_openvdb_target openvdb_shared)
        endif()
        block(SCOPE_FOR VARIABLES)
            list(PREPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake/packages")
            add_subdirectory("${sowilo_openvdb_source}" "${CMAKE_BINARY_DIR}/openvdb" EXCLUDE_FROM_ALL)
        endblock()
        add_library(OpenVDB::openvdb ALIAS ${sowilo_openvdb_target})
    else()
        block(SCOPE_FOR VARIABLES)
            list(PREPEND CMAKE_MODULE_PATH "${sowilo_openvdb_source}/cmake")
            find_package(OpenVDB 12.0.1 EXACT REQUIRED COMPONENTS openvdb)
        endblock()
    endif()
endif()
