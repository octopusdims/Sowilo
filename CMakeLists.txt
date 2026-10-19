cmake_minimum_required(VERSION 3.25)
project(Sowilo VERSION 0.1.0 LANGUAGES C CXX)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_compile_options("$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/bigobj>")

option(SOWILO_CPU_DESCRIPTIONS_ONLY "Build CPU descriptions and algorithms without runtime or loaders" OFF)
if(SOWILO_CPU_DESCRIPTIONS_ONLY)
    add_subdirectory(src)
    include(cmake/LayerManifest.cmake)
    return()
endif()

if(APPLE)
    include(CheckCXXSourceCompiles)
    check_cxx_source_compiles([=[
        #include <charconv>
        #include <thread>
        int main() {
            float value{};
            const char text[] = "1.5";
            auto result = std::from_chars(text, text + 3, value);
            std::jthread worker([] {});
            return static_cast<int>(result.ec);
        }
    ]=] SOWILO_APPLE_STDLIB_SUPPORTED)
    if(NOT SOWILO_APPLE_STDLIB_SUPPORTED)
        message(FATAL_ERROR "Sowilo requires Xcode 26+ and a macOS 26+ deployment target for std::jthread and floating-point std::from_chars. Select that toolchain and configure a new build directory.")
    endif()
endif()

option(SOWILO_BUILD_TESTS "Build Sowilo tests" ON)
set(sowilo_default_vulkan ON)
if(APPLE)
    set(sowilo_default_vulkan OFF)
endif()
option(SOWILO_ENABLE_VULKAN "Build the Vulkan renderer backend" ${sowilo_default_vulkan})
option(SOWILO_ENABLE_METAL "Build the Metal renderer backend" ${APPLE})
option(SOWILO_ENABLE_CPU "Build the LLVM CPU renderer backend" OFF)
option(SOWILO_BUILD_PREVIEW "Build progressive window presentation" ON)
option(SOWILO_FETCH_DEPENDENCIES "Download pinned missing dependencies" ON)

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/runes/CMakeLists.txt")
    message(FATAL_ERROR "Run git submodule update --init --recursive to obtain Runes")
endif()
set(sowilo_native_preview OFF)
if(SOWILO_BUILD_PREVIEW AND ((APPLE AND SOWILO_ENABLE_METAL) OR
                            (NOT APPLE AND (SOWILO_ENABLE_VULKAN OR SOWILO_ENABLE_CPU))))
    set(sowilo_native_preview ON)
endif()
set(RUNES_ENABLE_GUI ${sowilo_native_preview} CACHE BOOL "" FORCE)
set(RUNES_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(RUNES_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(RUNES_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(RUNES_ENABLE_GRAPHICS OFF CACHE BOOL "" FORCE)
set(RUNES_ENABLE_RAYTRACING ON CACHE BOOL "" FORCE)
set(RUNES_ENABLE_VULKAN ${SOWILO_ENABLE_VULKAN} CACHE BOOL "" FORCE)
set(RUNES_ENABLE_METAL ${SOWILO_ENABLE_METAL} CACHE BOOL "" FORCE)
set(RUNES_ENABLE_CPU ${SOWILO_ENABLE_CPU} CACHE BOOL "" FORCE)
set(RUNES_ENABLE_ALGORITHMS ON CACHE BOOL "" FORCE)
set(RUNES_FETCH_DEPENDENCIES ${SOWILO_FETCH_DEPENDENCIES} CACHE BOOL "" FORCE)
find_package(Threads REQUIRED)
include(cmake/BootstrapDependencies.cmake)
add_subdirectory(src/runes EXCLUDE_FROM_ALL)

include(cmake/Dependencies.cmake)
include(cmake/VolumeDependencies.cmake)
include(cmake/ImageDependencies.cmake)
if(WIN32)
    include(cmake/WindowsRuntime.cmake)
endif()

# Executables stay in the build root beside their deployed DLLs. Tests run
# there, and the documented tool invocations use those paths.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
add_subdirectory(src)
add_subdirectory(tools)
include(cmake/LayerManifest.cmake)
if(SOWILO_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

message(STATUS "Sowilo: Vulkan=${SOWILO_ENABLE_VULKAN}; Metal=${SOWILO_ENABLE_METAL}; CPU=${SOWILO_ENABLE_CPU}; preview=${SOWILO_BUILD_PREVIEW}; OpenVDB=${SOWILO_ENABLE_OPENVDB}; source OpenVDB=${SOWILO_BUILD_OPENVDB}; tests=${SOWILO_BUILD_TESTS}; fetch=${SOWILO_FETCH_DEPENDENCIES}")
message(STATUS "Build: cmake --build ${PROJECT_BINARY_DIR} --config Release --parallel 4")
message(STATUS "Host tests: ctest --test-dir ${PROJECT_BINARY_DIR} -C Release -L host --output-on-failure")
if(MSVC)
    message(STATUS "Sowilo MSVC runtime: ${CMAKE_MSVC_RUNTIME_LIBRARY}")
endif()
foreach(dependency IN ITEMS ZLIB::ZLIB TBB::tbb Blosc::blosc OpenVDB::openvdb
        glfw Vulkan::Headers volk::volk GPUOpen::VulkanMemoryAllocator
        SPIRV-Tools-static nlohmann_json::nlohmann_json sowilo_exr sowilo_stb)
    if(TARGET ${dependency})
        get_target_property(sowilo_dependency_imported ${dependency} IMPORTED)
        if(sowilo_dependency_imported)
            set(sowilo_dependency_origin "installed")
        else()
            set(sowilo_dependency_origin "source")
        endif()
        message(STATUS "Sowilo dependency: ${dependency} (${sowilo_dependency_origin})")
    endif()
endforeach()
