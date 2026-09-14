cmake_minimum_required(VERSION 3.25)
project(Sowilo VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SOWILO_BUILD_TESTS "Build Sowilo tests" ON)
option(SOWILO_ENABLE_VULKAN "Build the Vulkan renderer backend" ${WIN32})
option(SOWILO_ENABLE_METAL "Build the Metal renderer backend" ${APPLE})
option(SOWILO_BUILD_PREVIEW "Build progressive window presentation" ON)
option(SOWILO_FETCH_DEPENDENCIES "Download pinned missing dependencies" OFF)

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/runes/CMakeLists.txt")
    message(FATAL_ERROR "Run git submodule update --init --recursive to obtain Runes")
endif()
set(RUNES_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(RUNES_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(RUNES_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(RUNES_ENABLE_GRAPHICS OFF CACHE BOOL "" FORCE)
set(RUNES_ENABLE_VULKAN ${SOWILO_ENABLE_VULKAN} CACHE BOOL "" FORCE)
set(RUNES_ENABLE_METAL ${SOWILO_ENABLE_METAL} CACHE BOOL "" FORCE)
set(RUNES_FETCH_DEPENDENCIES ${SOWILO_FETCH_DEPENDENCIES} CACHE BOOL "" FORCE)
add_subdirectory(src/runes EXCLUDE_FROM_ALL)

include(cmake/Dependencies.cmake)
add_library(sowilo_core INTERFACE)
target_include_directories(sowilo_core INTERFACE src)
target_compile_features(sowilo_core INTERFACE cxx_std_23)
add_library(sowilo_scene STATIC
    src/scene/scene_file.cpp
    src/geometry/mesh.cpp
    src/geometry/obj_loader.cpp
    src/light/environment_image_loader.cpp)
target_link_libraries(sowilo_scene PUBLIC sowilo_core PRIVATE nlohmann_json::nlohmann_json)

include(cmake/ImageDependencies.cmake)
add_library(sowilo_film STATIC src/film/film.cpp)
target_link_libraries(sowilo_film PUBLIC sowilo_core PRIVATE sowilo_exr sowilo_stb)

find_package(Git REQUIRED)
execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse --short=12 HEAD
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/src/runes"
    OUTPUT_VARIABLE SOWILO_RUNES_REVISION OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)

add_executable(sowilo src/app/main.cpp)
target_link_libraries(sowilo PRIVATE Runes::Runtime sowilo_scene)
target_compile_definitions(sowilo PRIVATE
    SOWILO_VERSION="${PROJECT_VERSION}"
    SOWILO_RUNES_REVISION="${SOWILO_RUNES_REVISION}")
if(SOWILO_ENABLE_VULKAN)
    target_link_libraries(sowilo PRIVATE Runes::Vulkan)
    target_compile_definitions(sowilo PRIVATE SOWILO_HAS_VULKAN=1)
endif()
if(SOWILO_ENABLE_METAL)
    target_link_libraries(sowilo PRIVATE Runes::Metal)
    target_compile_definitions(sowilo PRIVATE SOWILO_HAS_METAL=1)
endif()

if(SOWILO_BUILD_TESTS)
    enable_testing()
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_executable(sowilo_scene_tests tests/scene_tests.cpp)
    target_link_libraries(sowilo_scene_tests PRIVATE sowilo_scene nlohmann_json::nlohmann_json)
    target_compile_definitions(sowilo_scene_tests PRIVATE SOWILO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME sowilo.scene COMMAND sowilo_scene_tests)
    add_executable(sowilo_film_tests tests/film_tests.cpp tests/image_decode.cpp)
    target_link_libraries(sowilo_film_tests PRIVATE sowilo_film sowilo_exr sowilo_stb)
    add_test(NAME sowilo.film COMMAND sowilo_film_tests)
    add_executable(sowilo_sampling_tests tests/sampling_tests.cpp)
    target_link_libraries(sowilo_sampling_tests PRIVATE sowilo_core Runes::Runtime Runes::Interpreter)
    add_test(NAME sowilo.sampling.interpreter COMMAND sowilo_sampling_tests interpreter)
    if(SOWILO_ENABLE_VULKAN)
        target_link_libraries(sowilo_sampling_tests PRIVATE Runes::Vulkan)
        target_compile_definitions(sowilo_sampling_tests PRIVATE SOWILO_TEST_VULKAN=1)
        add_test(NAME sowilo.sampling.vulkan COMMAND sowilo_sampling_tests vulkan)
    endif()
    add_test(NAME sowilo.cli.help COMMAND sowilo --help)
    add_test(NAME sowilo.cli.version COMMAND sowilo --version)
    add_test(NAME sowilo.cli.validate COMMAND sowilo --validate ${CMAKE_CURRENT_SOURCE_DIR}/scenes/cornell.json)
    add_test(NAME sowilo.cli.invalid COMMAND sowilo --unknown)
    set_tests_properties(sowilo.cli.invalid PROPERTIES WILL_FAIL TRUE)
endif()
