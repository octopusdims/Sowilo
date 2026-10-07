cmake_minimum_required(VERSION 3.25)
project(Sowilo VERSION 0.1.0 LANGUAGES C CXX)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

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
set(sowilo_native_preview OFF)
if(SOWILO_BUILD_PREVIEW AND ((APPLE AND SOWILO_ENABLE_METAL) OR
                            (NOT APPLE AND SOWILO_ENABLE_VULKAN)))
    set(sowilo_native_preview ON)
endif()
set(RUNES_ENABLE_WINDOW ${sowilo_native_preview} CACHE BOOL "" FORCE)
set(RUNES_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(RUNES_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(RUNES_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(RUNES_ENABLE_GRAPHICS OFF CACHE BOOL "" FORCE)
set(RUNES_ENABLE_RAYTRACING ON CACHE BOOL "" FORCE)
set(RUNES_ENABLE_VULKAN ${SOWILO_ENABLE_VULKAN} CACHE BOOL "" FORCE)
set(RUNES_ENABLE_METAL ${SOWILO_ENABLE_METAL} CACHE BOOL "" FORCE)
set(RUNES_FETCH_DEPENDENCIES ${SOWILO_FETCH_DEPENDENCIES} CACHE BOOL "" FORCE)
find_package(Threads REQUIRED)
add_subdirectory(src/runes EXCLUDE_FROM_ALL)

include(cmake/Dependencies.cmake)
add_library(sowilo_core INTERFACE)
target_include_directories(sowilo_core INTERFACE src)
target_compile_features(sowilo_core INTERFACE cxx_std_23)
# Without an override, numerical diagnostics follow NDEBUG, like Runes.
# Use -DSOWILO_ENABLE_NUMERICAL_CHECKS=ON/OFF to override any configuration.
if(DEFINED SOWILO_ENABLE_NUMERICAL_CHECKS)
    target_compile_definitions(sowilo_core INTERFACE
        SOWILO_ENABLE_NUMERICAL_CHECKS=$<BOOL:${SOWILO_ENABLE_NUMERICAL_CHECKS}>)
endif()
add_library(sowilo_device STATIC src/app/device.cpp)
target_link_libraries(sowilo_device PUBLIC sowilo_core Runes::Runtime)
if(SOWILO_ENABLE_VULKAN)
    target_link_libraries(sowilo_device PRIVATE Runes::Vulkan)
    target_compile_definitions(sowilo_device PRIVATE SOWILO_HAS_VULKAN=1)
endif()
if(SOWILO_ENABLE_METAL)
    target_link_libraries(sowilo_device PRIVATE Runes::Metal)
    target_compile_definitions(sowilo_device PRIVATE SOWILO_HAS_METAL=1)
endif()

add_library(sowilo_scene STATIC
    src/scene/scene_file.cpp
    src/geometry/mesh.cpp
    src/geometry/obj_loader.cpp
    src/geometry/ply_loader.cpp
    src/light/environment_image_loader.cpp)
target_link_libraries(sowilo_scene PUBLIC sowilo_core PRIVATE nlohmann_json::nlohmann_json Threads::Threads)

include(cmake/VolumeDependencies.cmake)
find_package(ZLIB REQUIRED)
add_library(sowilo_volume_data STATIC
    src/volume/majorant_tree.cpp
    src/volume/field_asset.cpp
    src/volume/field.cpp
    src/volume/density_grid.cpp)
target_link_libraries(sowilo_volume_data PUBLIC sowilo_core PRIVATE sowilo_nanovdb)
add_library(sowilo_volume_io STATIC src/volume/vdb/vdb_loader.cpp src/volume/vdb/nvdb_loader.cpp)
target_link_libraries(sowilo_volume_io PUBLIC sowilo_volume_data PRIVATE sowilo_nanovdb ZLIB::ZLIB)
target_compile_definitions(sowilo_volume_io PRIVATE NANOVDB_USE_ZIP)
target_compile_definitions(sowilo_volume_io PRIVATE SOWILO_HAS_OPENVDB=$<BOOL:${SOWILO_ENABLE_OPENVDB}>)
target_link_libraries(sowilo_scene PUBLIC sowilo_volume_data PRIVATE sowilo_volume_io)
if(SOWILO_ENABLE_OPENVDB)
    target_link_libraries(sowilo_volume_io PRIVATE OpenVDB::openvdb)
    target_compile_definitions(sowilo_volume_io PRIVATE NANOVDB_USE_OPENVDB NANOVDB_USE_TBB)
    add_executable(sowilo_volume_fixture tools/volume_fixture.cpp)
    target_link_libraries(sowilo_volume_fixture PRIVATE OpenVDB::openvdb)
endif()
add_library(sowilo_gpu_volumes STATIC src/volume/gpu_volumes.cpp src/volume/emitter_distribution.cpp
    src/volume/aggregate.cpp src/volume/volume_arena.cpp src/volume/runtime_volumes.cpp)
target_link_libraries(sowilo_gpu_volumes PUBLIC sowilo_core Runes::Runtime PRIVATE sowilo_volume_data)

include(cmake/ImageDependencies.cmake)
target_sources(sowilo_scene PRIVATE src/texture/image_loader.cpp)
target_link_libraries(sowilo_scene PRIVATE sowilo_exr sowilo_stb)
add_library(sowilo_film STATIC src/film/film.cpp src/film/response.cpp src/film/tone_mapping.cpp)
target_link_libraries(sowilo_film PUBLIC sowilo_core PRIVATE sowilo_exr sowilo_stb)
add_executable(sowilo_exr_read tools/exr_read.cpp)
target_link_libraries(sowilo_exr_read PRIVATE sowilo_exr)

add_library(sowilo_gpu_film STATIC src/film/gpu_film.cpp)
target_link_libraries(sowilo_gpu_film PUBLIC sowilo_film Runes::Runtime)
add_library(sowilo_display STATIC src/film/display.cpp)
target_link_libraries(sowilo_display PUBLIC sowilo_gpu_film)

add_library(sowilo_gpu_scene STATIC src/scene/gpu_scene.cpp)
target_link_libraries(sowilo_gpu_scene PUBLIC sowilo_core Runes::Runtime Runes::RayTracing)
add_library(sowilo_aov STATIC src/integrator/aov.cpp)
target_link_libraries(sowilo_aov PUBLIC sowilo_gpu_scene)
add_library(sowilo_environment STATIC src/light/environment_distribution.cpp)
target_link_libraries(sowilo_environment PUBLIC sowilo_core Runes::Runtime)
add_library(sowilo_sampler STATIC src/sampler/sampler.cpp)
target_link_libraries(sowilo_sampler PUBLIC sowilo_core Runes::Runtime)
add_library(sowilo_lights STATIC src/light/light_set.cpp src/light/light_sampler.cpp)
target_link_libraries(sowilo_lights PUBLIC sowilo_gpu_scene sowilo_environment)
add_library(sowilo_volume_guiding STATIC src/volume/direction_guide.cpp)
target_link_libraries(sowilo_volume_guiding PUBLIC sowilo_lights Runes::Runtime)
add_library(sowilo_gpu_materials STATIC src/surface/gpu_materials.cpp)
target_link_libraries(sowilo_gpu_materials PUBLIC sowilo_core Runes::Runtime)
add_library(sowilo_render_resources STATIC src/renderer/resources.cpp)
target_link_libraries(sowilo_render_resources PUBLIC sowilo_lights sowilo_sampler sowilo_film sowilo_gpu_volumes sowilo_gpu_materials sowilo_volume_guiding)
add_library(sowilo_integrator STATIC src/integrator/mega_path.cpp)
target_link_libraries(sowilo_integrator PUBLIC sowilo_gpu_scene sowilo_gpu_film sowilo_render_resources)
add_library(sowilo_options STATIC src/app/options.cpp)
target_link_libraries(sowilo_options PUBLIC sowilo_core)
add_library(sowilo_preview STATIC src/app/preview.cpp)
target_link_libraries(sowilo_preview PUBLIC sowilo_display)
if(sowilo_native_preview)
    target_link_libraries(sowilo_preview PRIVATE Runes::Window)
    target_compile_definitions(sowilo_preview PRIVATE SOWILO_PREVIEW_WINDOW=1)
endif()

find_package(Git REQUIRED)
set(sowilo_version_header "${CMAKE_CURRENT_BINARY_DIR}/generated/sowilo_version.hpp")
add_custom_target(sowilo_version
    COMMAND "${CMAKE_COMMAND}" "-DGIT=${GIT_EXECUTABLE}"
        "-DSOWILO_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}"
        "-DRUNES_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/src/runes"
        "-DOUTPUT=${sowilo_version_header}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/Version.cmake"
    BYPRODUCTS "${sowilo_version_header}" VERBATIM)

add_library(sowilo_render_session STATIC src/app/render_session.cpp)
target_link_libraries(sowilo_render_session PUBLIC sowilo_core)

add_library(sowilo_app_support STATIC src/app/run_log.cpp src/app/progress.cpp)
target_link_libraries(sowilo_app_support PUBLIC sowilo_core)
add_executable(sowilo src/app/main.cpp)
target_link_libraries(sowilo PRIVATE sowilo_app_support sowilo_device sowilo_render_session)
target_link_libraries(sowilo PRIVATE sowilo_scene sowilo_integrator sowilo_options sowilo_preview nlohmann_json::nlohmann_json)
add_dependencies(sowilo sowilo_version)
target_include_directories(sowilo PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_compile_definitions(sowilo PRIVATE
    SOWILO_VERSION="${PROJECT_VERSION}" SOWILO_PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(sowilo_transmittance_queries tools/transmittance_queries.cpp)
target_link_libraries(sowilo_transmittance_queries PRIVATE sowilo_volume_io sowilo_gpu_volumes
    sowilo_film sowilo_device sowilo_nanovdb nlohmann_json::nlohmann_json)
add_executable(sowilo_volume_sampling_moments tools/volume_sampling_moments.cpp)
target_link_libraries(sowilo_volume_sampling_moments PRIVATE sowilo_volume_data sowilo_gpu_volumes
    sowilo_device sowilo_nanovdb nlohmann_json::nlohmann_json)

if(SOWILO_BUILD_TESTS)
    enable_testing()
    # The descriptor uploader and DSL oracle are test-only. Production consumers
    # see only runtime tables and the CPU region/emission planners.
    add_library(sowilo_volume_reference STATIC tests/reference/gpu_volumes.cpp
        tests/reference/emitter_distribution.cpp tests/reference/field_sampling.cpp)
    target_include_directories(sowilo_volume_reference PUBLIC tests)
    target_link_libraries(sowilo_volume_reference PUBLIC sowilo_gpu_volumes PRIVATE sowilo_volume_data)
    # Each public volume header must compile without another header preceding it
    # or NanoVDB/OpenVDB include directories leaking in from a scene consumer.
    add_library(sowilo_volume_headers OBJECT)
    target_link_libraries(sowilo_volume_headers PRIVATE sowilo_core Runes::Runtime)
    foreach(header IN ITEMS volume/bounds volume/medium volume/density_grid volume/majorant_tree
            volume/field_asset volume/field volume/phase_descriptor volume/region_plan
            volume/aggregate volume/gpu_volume_tables volume/volume_arena volume/arena_nano_reader
            volume/ray_query_types volume/interval volume/phase_function volume/phase_closure volume/prepared_scattering_event volume/emitter_query_types
            volume/runtime_field volume/runtime_material volume/runtime_medium_query volume/runtime_traversal
            volume/runtime_phase volume/runtime_emitter_sampling volume/runtime_volumes
            volume/direct_strategy volume/direction_guide volume/direction_guide_sampling
            volume/guide_domain volume/guided_phase volume/guided_fluence
            volume/vdb/loaders volume/vdb/grid_data volume/vdb/nano_layout volume/vdb/nano_reader
            volume/medium_ray_query volume/segment_result volume/direct_sampling
            volume/region volume/gpu_volumes volume/blackbody volume/traversal
            volume/tracking_common volume/tracking_options volume/tracking_segment volume/residual_control volume/delta_tracking
            volume/optical_depth volume/ray_marching volume/power_series volume/unbiased_ray_marching
            volume/ratio_tracking volume/transmittance volume/residual_ratio_tracking volume/phase
            volume/emitter_distribution volume/emitter_sampling volume/emission_tracking
            volume/transmittance_function volume/functional_sampling volume/fluence volume/control_polynomial)
        string(REPLACE "/" "_" header_name "${header}")
        set(header_check "${CMAKE_CURRENT_BINARY_DIR}/generated/volume_headers/${header_name}.cpp")
        file(GENERATE OUTPUT "${header_check}" CONTENT "#include \"${header}.hpp\"\n")
        target_sources(sowilo_volume_headers PRIVATE "${header_check}")
    endforeach()
    add_executable(sowilo_volume_data_tests tests/volume_data_tests.cpp)
    target_link_libraries(sowilo_volume_data_tests PRIVATE sowilo_volume_io sowilo_nanovdb sowilo_device Runes::Interpreter ZLIB::ZLIB)
    target_compile_definitions(sowilo_volume_data_tests PRIVATE NANOVDB_USE_ZIP)
    target_compile_definitions(sowilo_volume_data_tests PRIVATE SOWILO_HAS_OPENVDB=$<BOOL:${SOWILO_ENABLE_OPENVDB}>)
    if(SOWILO_ENABLE_OPENVDB)
        target_link_libraries(sowilo_volume_data_tests PRIVATE OpenVDB::openvdb)
        target_compile_definitions(sowilo_volume_data_tests PRIVATE NANOVDB_USE_OPENVDB NANOVDB_USE_TBB)
    endif()
    add_test(NAME sowilo.volume_data.interpreter COMMAND sowilo_volume_data_tests interpreter)
    add_executable(sowilo_volume_field_tests tests/volume_field_tests.cpp)
    target_link_libraries(sowilo_volume_field_tests PRIVATE sowilo_volume_io sowilo_gpu_volumes sowilo_nanovdb
        sowilo_device Runes::Interpreter ZLIB::ZLIB)
    target_compile_definitions(sowilo_volume_field_tests PRIVATE NANOVDB_USE_ZIP)
    target_compile_definitions(sowilo_volume_field_tests PRIVATE SOWILO_HAS_OPENVDB=$<BOOL:${SOWILO_ENABLE_OPENVDB}>)
    if(SOWILO_ENABLE_OPENVDB)
        target_link_libraries(sowilo_volume_field_tests PRIVATE OpenVDB::openvdb)
    endif()
    add_test(NAME sowilo.volume_field.interpreter COMMAND sowilo_volume_field_tests interpreter)
    add_executable(sowilo_volume_material_tests tests/volume_material_tests.cpp)
    target_link_libraries(sowilo_volume_material_tests PRIVATE sowilo_gpu_volumes sowilo_volume_data sowilo_nanovdb
        sowilo_device Runes::Interpreter)
    add_test(NAME sowilo.volume_material.interpreter COMMAND sowilo_volume_material_tests interpreter)
    add_executable(sowilo_volume_phase_tests tests/volume_phase_tests.cpp)
    target_link_libraries(sowilo_volume_phase_tests PRIVATE sowilo_gpu_volumes sowilo_volume_data sowilo_nanovdb
        sowilo_device Runes::Interpreter)
    add_test(NAME sowilo.volume_phase.interpreter COMMAND sowilo_volume_phase_tests interpreter)
    add_executable(sowilo_volume_extinction_tests tests/volume_extinction_tests.cpp)
    target_link_libraries(sowilo_volume_extinction_tests PRIVATE sowilo_gpu_volumes sowilo_volume_data sowilo_nanovdb
        sowilo_device Runes::Interpreter)
    add_test(NAME sowilo.volume_extinction.interpreter COMMAND sowilo_volume_extinction_tests interpreter)
    # One frozen pre-fold reference and the actual production URM entry.
    # Link Interpreter for test_device, but register only focused Vulkan checks.
    add_executable(sowilo_volume_urm_fold_tests tests/volume_urm_fold_tests.cpp)
    target_link_libraries(sowilo_volume_urm_fold_tests PRIVATE sowilo_gpu_volumes sowilo_volume_data sowilo_nanovdb
        sowilo_device Runes::Interpreter)
    add_executable(sowilo_volume_extinction_capability_tests tests/volume_extinction_capability_tests.cpp)
    target_link_libraries(sowilo_volume_extinction_capability_tests PRIVATE sowilo_gpu_volumes sowilo_volume_data sowilo_nanovdb
        sowilo_device Runes::Interpreter)
    add_executable(sowilo_volume_transport_tests tests/volume_transport_tests.cpp)
    target_link_libraries(sowilo_volume_transport_tests PRIVATE sowilo_integrator sowilo_scene sowilo_nanovdb sowilo_device Runes::Interpreter)
    add_test(NAME sowilo.volume_transport.interpreter COMMAND sowilo_volume_transport_tests interpreter)
    add_executable(sowilo_volume_traversal_tests tests/volume_traversal_tests.cpp)
    target_link_libraries(sowilo_volume_traversal_tests PRIVATE sowilo_gpu_volumes sowilo_volume_data sowilo_nanovdb sowilo_device Runes::Interpreter)
    add_test(NAME sowilo.volume_traversal.interpreter COMMAND sowilo_volume_traversal_tests interpreter)
    add_executable(sowilo_volume_direct_tests tests/volume_direct_tests.cpp)
    target_link_libraries(sowilo_volume_direct_tests PRIVATE sowilo_integrator sowilo_scene sowilo_nanovdb sowilo_device Runes::Interpreter)
    add_test(NAME sowilo.volume_direct.interpreter COMMAND sowilo_volume_direct_tests interpreter)
    add_executable(sowilo_volume_direct_numeric_tests tests/volume_direct_numeric_tests.cpp)
    target_link_libraries(sowilo_volume_direct_numeric_tests PRIVATE sowilo_gpu_volumes sowilo_volume_data sowilo_device Runes::Interpreter)
    add_test(NAME sowilo.volume_direct_numeric.interpreter COMMAND sowilo_volume_direct_numeric_tests interpreter)
    add_executable(sowilo_volume_function_tests tests/volume_function_tests.cpp)
    target_link_libraries(sowilo_volume_function_tests PRIVATE sowilo_gpu_volumes sowilo_volume_data sowilo_nanovdb sowilo_device Runes::Interpreter)
    add_test(NAME sowilo.volume_function.interpreter COMMAND sowilo_volume_function_tests interpreter)
    add_executable(sowilo_volume_light_tests tests/volume_light_tests.cpp)
    target_link_libraries(sowilo_volume_light_tests PRIVATE sowilo_integrator sowilo_scene sowilo_nanovdb sowilo_device Runes::Interpreter)
    add_test(NAME sowilo.volume_light.interpreter COMMAND sowilo_volume_light_tests interpreter)
    foreach(suite IN ITEMS volume_aggregate volume_arena volume_runtime)
        add_executable(sowilo_${suite}_tests tests/${suite}_tests.cpp)
        target_link_libraries(sowilo_${suite}_tests PRIVATE sowilo_gpu_volumes sowilo_volume_data sowilo_nanovdb
            sowilo_device Runes::Interpreter)
        add_test(NAME sowilo.${suite}.interpreter COMMAND sowilo_${suite}_tests interpreter)
    endforeach()
    foreach(suite IN ITEMS volume_field volume_material volume_phase volume_extinction volume_transport
            volume_traversal volume_direct_numeric volume_light volume_runtime)
        target_link_libraries(sowilo_${suite}_tests PRIVATE sowilo_volume_reference)
    endforeach()
    # Preserve buildable compact targets and executable names while compiling
    # each runtime-only suite once. An ALIAS is not a command-line build target.
    foreach(suite IN ITEMS volume_extinction volume_transport volume_direct volume_function volume_light)
        set(test_target sowilo_${suite}_tests)
        get_target_property(test_sources ${test_target} SOURCES)
        get_target_property(test_libraries ${test_target} LINK_LIBRARIES)
        add_library(sowilo_${suite}_test_objects OBJECT ${test_sources})
        target_link_libraries(sowilo_${suite}_test_objects PRIVATE ${test_libraries})
        set_property(TARGET ${test_target} PROPERTY SOURCES
            "$<TARGET_OBJECTS:sowilo_${suite}_test_objects>")
        add_executable(sowilo_${suite}_compact_tests
            $<TARGET_OBJECTS:sowilo_${suite}_test_objects>)
        target_link_libraries(sowilo_${suite}_compact_tests PRIVATE ${test_libraries})
    endforeach()
    add_executable(sowilo_volume_direct_strategy_tests tests/volume_direct_strategy_tests.cpp)
    target_link_libraries(sowilo_volume_direct_strategy_tests PRIVATE sowilo_volume_guiding sowilo_volume_data sowilo_nanovdb)
    add_test(NAME sowilo.volume_direct_strategy COMMAND sowilo_volume_direct_strategy_tests)
    foreach(suite IN ITEMS volume_direction_guide volume_guided_phase)
        add_executable(sowilo_${suite}_tests tests/${suite}_tests.cpp)
        target_link_libraries(sowilo_${suite}_tests PRIVATE sowilo_volume_guiding sowilo_gpu_volumes
            sowilo_volume_data sowilo_nanovdb sowilo_device Runes::Interpreter)
        add_test(NAME sowilo.${suite}.interpreter COMMAND sowilo_${suite}_tests interpreter)
    endforeach()
    if(SOWILO_ENABLE_VULKAN)
        add_executable(sowilo_volume_guiding_replay_tests tests/volume_guiding_replay_tests.cpp)
        target_link_libraries(sowilo_volume_guiding_replay_tests PRIVATE
            sowilo_integrator sowilo_scene sowilo_nanovdb sowilo_device Runes::Interpreter)
    endif()
    add_executable(sowilo_texture_encoding_tests tests/texture_encoding_tests.cpp)
    target_link_libraries(sowilo_texture_encoding_tests PRIVATE sowilo_core)
    add_test(NAME sowilo.texture_encoding COMMAND sowilo_texture_encoding_tests)
    add_executable(sowilo_mip_rows_tests tests/mip_rows_tests.cpp)
    target_link_libraries(sowilo_mip_rows_tests PRIVATE sowilo_core)
    add_test(NAME sowilo.mip_rows COMMAND sowilo_mip_rows_tests)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_test(NAME sowilo.exr.color COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/exr_color_tests.py $<TARGET_FILE:sowilo_exr_read>)
    add_test(NAME sowilo.exr.comparison COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/exr_comparison_tests.py)
    add_test(NAME sowilo.baseline.contract COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/render_baseline_tests.py)
    add_test(NAME sowilo.benchmark.backend COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/benchmark_backend_tests.py)
    add_test(NAME sowilo.benchmark.volume_guiding COMMAND ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/benchmark_volume_guiding_tests.py)
    add_executable(sowilo_display_tests tests/display_tests.cpp)
    target_link_libraries(sowilo_display_tests PRIVATE sowilo_display sowilo_device Runes::Interpreter)
    add_test(NAME sowilo.display.interpreter COMMAND sowilo_display_tests interpreter)
    add_executable(sowilo_device_tests tests/device_tests.cpp)
    target_link_libraries(sowilo_device_tests PRIVATE sowilo_device Runes::Interpreter)
    add_test(NAME sowilo.device COMMAND sowilo_device_tests)
    add_executable(sowilo_render_session_tests tests/render_session_tests.cpp)
    target_link_libraries(sowilo_render_session_tests PRIVATE sowilo_render_session)
    add_test(NAME sowilo.render_session COMMAND sowilo_render_session_tests)
    add_executable(sowilo_options_tests tests/options_tests.cpp)
    target_link_libraries(sowilo_options_tests PRIVATE sowilo_options)
    add_test(NAME sowilo.options COMMAND sowilo_options_tests)
    add_executable(sowilo_app_support_tests tests/app_support_tests.cpp)
    target_link_libraries(sowilo_app_support_tests PRIVATE sowilo_app_support)
    add_test(NAME sowilo.app_support COMMAND sowilo_app_support_tests)
    add_executable(sowilo_preview_tests tests/preview_tests.cpp)
    target_link_libraries(sowilo_preview_tests PRIVATE sowilo_preview sowilo_device)
    if(SOWILO_BUILD_PREVIEW AND SOWILO_ENABLE_METAL AND APPLE)
        target_compile_definitions(sowilo_preview_tests PRIVATE SOWILO_TEST_PREVIEW_METAL=1)
    elseif(SOWILO_BUILD_PREVIEW AND SOWILO_ENABLE_VULKAN AND NOT APPLE)
        target_compile_definitions(sowilo_preview_tests PRIVATE SOWILO_TEST_PREVIEW_VULKAN=1)
    endif()
    add_test(NAME sowilo.preview COMMAND sowilo_preview_tests)
    set_tests_properties(sowilo.preview PROPERTIES TIMEOUT 15
        FAIL_REGULAR_EXPRESSION "Vulkan validation error:|SYNC-HAZARD")
    add_test(NAME sowilo.geometry.obj_repair COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/obj_repair_tests.py)
    add_executable(sowilo_scene_tests tests/scene_tests.cpp)
    target_link_libraries(sowilo_scene_tests PRIVATE sowilo_scene nlohmann_json::nlohmann_json sowilo_stb sowilo_exr
        sowilo_nanovdb ZLIB::ZLIB)
    target_compile_definitions(sowilo_scene_tests PRIVATE SOWILO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME sowilo.scene COMMAND sowilo_scene_tests)
    add_executable(sowilo_ply_tests tests/ply_tests.cpp)
    target_link_libraries(sowilo_ply_tests PRIVATE sowilo_scene nlohmann_json::nlohmann_json)
    target_compile_definitions(sowilo_ply_tests PRIVATE SOWILO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME sowilo.ply COMMAND sowilo_ply_tests)
    add_executable(sowilo_film_tests tests/film_tests.cpp tests/image_decode.cpp)
    target_link_libraries(sowilo_film_tests PRIVATE sowilo_film sowilo_exr sowilo_stb)
    add_test(NAME sowilo.film COMMAND sowilo_film_tests)
    add_executable(sowilo_film_response_tests tests/film_response_tests.cpp)
    target_link_libraries(sowilo_film_response_tests PRIVATE sowilo_film Runes::Interpreter sowilo_device)
    add_test(NAME sowilo.film_response.interpreter COMMAND sowilo_film_response_tests interpreter)
    add_executable(sowilo_numerical_diagnostics_tests tests/numerical_diagnostics_tests.cpp)
    target_link_libraries(sowilo_numerical_diagnostics_tests PRIVATE sowilo_core sowilo_device Runes::Interpreter)
    add_test(NAME sowilo.numerical_diagnostics.interpreter COMMAND sowilo_numerical_diagnostics_tests interpreter)
    add_executable(sowilo_camera_tests tests/camera_tests.cpp)
    target_link_libraries(sowilo_camera_tests PRIVATE sowilo_core Runes::Runtime Runes::Interpreter sowilo_device)
    add_test(NAME sowilo.camera.interpreter COMMAND sowilo_camera_tests interpreter)
    add_executable(sowilo_sampling_tests tests/sampling_tests.cpp)
    target_link_libraries(sowilo_sampling_tests PRIVATE sowilo_sampler Runes::Interpreter)
    add_test(NAME sowilo.sampling.interpreter COMMAND sowilo_sampling_tests interpreter)
    add_executable(sowilo_matte_tests tests/matte_tests.cpp)
    target_link_libraries(sowilo_matte_tests PRIVATE sowilo_core Runes::Runtime Runes::Interpreter)
    add_test(NAME sowilo.matte.interpreter COMMAND sowilo_matte_tests interpreter)
    add_executable(sowilo_bsdf_tests tests/bsdf_tests.cpp)
    target_link_libraries(sowilo_bsdf_tests PRIVATE sowilo_core Runes::Runtime Runes::Interpreter)
    add_test(NAME sowilo.bsdf.interpreter COMMAND sowilo_bsdf_tests interpreter)
    add_executable(sowilo_conductor_tests tests/conductor_tests.cpp)
    target_link_libraries(sowilo_conductor_tests PRIVATE sowilo_core Runes::Runtime Runes::Interpreter sowilo_device)
    add_test(NAME sowilo.conductor.interpreter COMMAND sowilo_conductor_tests interpreter)
    add_executable(sowilo_dielectric_tests tests/dielectric_tests.cpp)
    target_link_libraries(sowilo_dielectric_tests PRIVATE sowilo_core Runes::Runtime Runes::Interpreter sowilo_device)
    add_test(NAME sowilo.dielectric.interpreter COMMAND sowilo_dielectric_tests interpreter)
    add_executable(sowilo_coated_diffuse_tests tests/coated_diffuse_tests.cpp)
    target_link_libraries(sowilo_coated_diffuse_tests PRIVATE sowilo_core Runes::Runtime Runes::Interpreter sowilo_device)
    add_test(NAME sowilo.coated_diffuse.interpreter COMMAND sowilo_coated_diffuse_tests interpreter)
    add_executable(sowilo_coating_tests tests/coating_tests.cpp)
    target_link_libraries(sowilo_coating_tests PRIVATE sowilo_core Runes::Runtime Runes::Interpreter sowilo_device)
    add_test(NAME sowilo.coating.interpreter COMMAND sowilo_coating_tests interpreter)
    add_executable(sowilo_diffuse_transmission_tests tests/diffuse_transmission_tests.cpp)
    target_link_libraries(sowilo_diffuse_transmission_tests PRIVATE sowilo_core Runes::Runtime Runes::Interpreter sowilo_device)
    add_test(NAME sowilo.diffuse_transmission.interpreter COMMAND sowilo_diffuse_transmission_tests interpreter)
    add_executable(sowilo_checker_tests tests/checker_tests.cpp)
    target_link_libraries(sowilo_checker_tests PRIVATE sowilo_core Runes::Runtime Runes::Interpreter)
    add_test(NAME sowilo.checker.interpreter COMMAND sowilo_checker_tests interpreter)
    add_executable(sowilo_environment_tests tests/environment_tests.cpp)
    target_link_libraries(sowilo_environment_tests PRIVATE sowilo_environment Runes::Interpreter)
    add_test(NAME sowilo.environment.interpreter COMMAND sowilo_environment_tests interpreter)
    add_executable(sowilo_area_tests tests/area_tests.cpp)
    target_link_libraries(sowilo_area_tests PRIVATE sowilo_lights sowilo_sampler sowilo_scene Runes::Interpreter)
    add_test(NAME sowilo.area.interpreter COMMAND sowilo_area_tests interpreter)
    add_executable(sowilo_material_tests tests/material_tests.cpp)
    target_link_libraries(sowilo_material_tests PRIVATE sowilo_gpu_materials sowilo_gpu_scene Runes::Interpreter)
    add_test(NAME sowilo.material.interpreter COMMAND sowilo_material_tests interpreter)
    add_executable(sowilo_texture_graph_tests tests/texture_graph_tests.cpp)
    target_link_libraries(sowilo_texture_graph_tests PRIVATE sowilo_gpu_materials sowilo_gpu_scene sowilo_scene sowilo_device Runes::Interpreter nlohmann_json::nlohmann_json sowilo_stb)
    add_test(NAME sowilo.texture_graph.interpreter COMMAND sowilo_texture_graph_tests interpreter)
    add_executable(sowilo_surface_mapping_tests tests/surface_mapping_tests.cpp)
    target_link_libraries(sowilo_surface_mapping_tests PRIVATE sowilo_gpu_materials sowilo_gpu_scene sowilo_device Runes::Interpreter)
    add_test(NAME sowilo.surface_mapping.interpreter COMMAND sowilo_surface_mapping_tests interpreter)
    add_executable(sowilo_shared_geometry_tests tests/shared_geometry_tests.cpp)
    target_link_libraries(sowilo_shared_geometry_tests PRIVATE sowilo_lights sowilo_device Runes::Interpreter)
    add_test(NAME sowilo.shared_geometry.interpreter COMMAND sowilo_shared_geometry_tests interpreter)
    if(SOWILO_ENABLE_VULKAN OR SOWILO_ENABLE_METAL)
        add_executable(sowilo_aov_tests tests/aov_tests.cpp)
        target_link_libraries(sowilo_aov_tests PRIVATE sowilo_aov sowilo_scene sowilo_film Runes::Interpreter)
        target_compile_definitions(sowilo_aov_tests PRIVATE SOWILO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
        add_executable(sowilo_mega_path_tests tests/mega_path_tests.cpp)
        target_link_libraries(sowilo_mega_path_tests PRIVATE sowilo_integrator sowilo_scene Runes::Interpreter)
        target_compile_definitions(sowilo_mega_path_tests PRIVATE SOWILO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
        add_executable(sowilo_alpha_visibility_tests tests/alpha_visibility_tests.cpp)
        target_link_libraries(sowilo_alpha_visibility_tests PRIVATE sowilo_integrator sowilo_scene Runes::Interpreter)
        add_executable(sowilo_manifold_tests tests/manifold_tests.cpp)
        target_link_libraries(sowilo_manifold_tests PRIVATE sowilo_integrator sowilo_scene Runes::Interpreter)
        add_executable(sowilo_manifold_roots_tests tests/manifold_roots_tests.cpp)
        target_link_libraries(sowilo_manifold_roots_tests PRIVATE sowilo_integrator sowilo_scene Runes::Interpreter)
    endif()
    foreach(suite IN ITEMS sampling matte bsdf checker environment area material aov mega_path alpha_visibility manifold manifold_roots)
        if(TARGET sowilo_${suite}_tests)
            target_link_libraries(sowilo_${suite}_tests PRIVATE sowilo_device)
        endif()
    endforeach()
    foreach(sowilo_backend IN ITEMS Vulkan Metal)
        string(TOUPPER "${sowilo_backend}" sowilo_backend_upper)
        string(TOLOWER "${sowilo_backend}" sowilo_backend_name)
        if(SOWILO_ENABLE_${sowilo_backend_upper})
            add_test(NAME sowilo.display.${sowilo_backend_name}
                COMMAND sowilo_display_tests ${sowilo_backend_name})
            if(sowilo_backend STREQUAL "Vulkan")
                foreach(contract IN ITEMS low-taps endpoint-taps biased)
                    add_test(NAME sowilo.volume_urm_fold_${contract}.vulkan
                        COMMAND sowilo_volume_urm_fold_tests vulkan ${contract})
                    set_tests_properties(sowilo.volume_urm_fold_${contract}.vulkan PROPERTIES
                        TIMEOUT "$<IF:$<CONFIG:Debug>,1200,600>")
                endforeach()
                foreach(contract IN ITEMS proof functional-rrt functional-urm urm urm-prepared)
                    add_test(NAME sowilo.volume_extinction_capability_${contract}.vulkan
                        COMMAND sowilo_volume_extinction_capability_tests vulkan ${contract})
                    set_tests_properties(sowilo.volume_extinction_capability_${contract}.vulkan PROPERTIES
                        TIMEOUT "$<IF:$<CONFIG:Debug>,1200,600>")
                endforeach()
            endif()
            foreach(suite IN ITEMS volume_data volume_field volume_material volume_phase volume_traversal volume_direct_numeric film_response camera sampling matte bsdf conductor dielectric coated_diffuse coating diffuse_transmission checker environment area material texture_graph surface_mapping shared_geometry aov mega_path alpha_visibility manifold manifold_roots)
                add_test(NAME sowilo.${suite}.${sowilo_backend_name}
                    COMMAND sowilo_${suite}_tests ${sowilo_backend_name})
            endforeach()
            add_test(NAME sowilo.volume_transport.${sowilo_backend_name}
                COMMAND sowilo_volume_transport_tests ${sowilo_backend_name} transport)
            set_tests_properties(sowilo.volume_transport.${sowilo_backend_name} PROPERTIES
                TIMEOUT "$<IF:$<CONFIG:Debug>,600,300>")
            # These production renderer contracts retain their full checks in
            # individual tests, alongside every transport contract below.
            foreach(contract IN ITEMS urm_batch_publication renders mesh_boundaries absorption_primary)
                add_test(NAME sowilo.volume_transport_${contract}.${sowilo_backend_name}
                    COMMAND sowilo_volume_transport_tests ${sowilo_backend_name} ${contract})
                set_tests_properties(sowilo.volume_transport_${contract}.${sowilo_backend_name} PROPERTIES
                    TIMEOUT "$<IF:$<CONFIG:Debug>,600,300>")
            endforeach()
            foreach(suite IN ITEMS volume_light)
                add_test(NAME sowilo.${suite}.${sowilo_backend_name}
                    COMMAND sowilo_${suite}_tests ${sowilo_backend_name} core)
                set_tests_properties(sowilo.${suite}.${sowilo_backend_name} PROPERTIES
                    TIMEOUT "$<IF:$<CONFIG:Debug>,1200,600>")
            endforeach()
            # Bound each adapter's original direct core selectors separately.
            # The original test names keep rgb; production contracts below remain
            # registered once and retain their original arguments and budgets.
            foreach(suite IN ITEMS volume_direct volume_direct_compact)
                foreach(contract IN ITEMS rgb spot zero grid-overlap source degenerate split)
                    set(direct_core_test_name sowilo.${suite}_${contract}.${sowilo_backend_name})
                    if(contract STREQUAL "rgb")
                        set(direct_core_test_name sowilo.${suite}.${sowilo_backend_name})
                    endif()
                    add_test(NAME ${direct_core_test_name}
                        COMMAND sowilo_${suite}_tests ${sowilo_backend_name} ${contract})
                    # Both live core adapters currently use Release 600 / Debug
                    # 1200. Preserve those actual budgets for each selector.
                    set_tests_properties(${direct_core_test_name} PROPERTIES
                        TIMEOUT "$<IF:$<CONFIG:Debug>,1200,600>")
                endforeach()
            endforeach()
            foreach(contract IN ITEMS native-area native-interface native-multisource native-source native-replay-mis native-replay-collision)
                set(direct_test_name sowilo.volume_direct_${contract}.${sowilo_backend_name})
                if(contract STREQUAL "native-replay-mis")
                    set(direct_test_name sowilo.volume_direct_native-replay.${sowilo_backend_name})
                elseif(contract STREQUAL "native-replay-collision")
                    set(direct_test_name sowilo.volume_direct_native-replay_collision.${sowilo_backend_name})
                endif()
                add_test(NAME ${direct_test_name}
                    COMMAND sowilo_volume_direct_tests ${sowilo_backend_name} ${contract})
                set_tests_properties(${direct_test_name} PROPERTIES
                    TIMEOUT "$<IF:$<CONFIG:Debug>,1200,600>")
            endforeach()
            foreach(method_case RANGE 0 9)
                set(method_test_name sowilo.volume_direct_native-methods_${method_case}.${sowilo_backend_name})
                if(method_case EQUAL 0)
                    set(method_test_name sowilo.volume_direct_native-methods.${sowilo_backend_name})
                endif()
                add_test(NAME ${method_test_name}
                    COMMAND sowilo_volume_direct_tests ${sowilo_backend_name} native-methods 32768 ${method_case})
                set_tests_properties(${method_test_name} PROPERTIES
                    TIMEOUT "$<IF:$<CONFIG:Debug>,600,300>")
            endforeach()
            foreach(contract IN ITEMS boundary_thermal_material_proposal native_integration scattering_integration)
                add_test(NAME sowilo.volume_light_${contract}.${sowilo_backend_name}
                    COMMAND sowilo_volume_light_tests ${sowilo_backend_name} ${contract})
                set_tests_properties(sowilo.volume_light_${contract}.${sowilo_backend_name} PROPERTIES
                    TIMEOUT "$<IF:$<CONFIG:Debug>,600,300>")
            endforeach()
            set_tests_properties(sowilo.mega_path.${sowilo_backend_name} PROPERTIES TIMEOUT 180)
            foreach(suite IN ITEMS volume_direction_guide volume_guided_phase)
                add_test(NAME sowilo.${suite}.${sowilo_backend_name}
                    COMMAND sowilo_${suite}_tests ${sowilo_backend_name})
                set_tests_properties(sowilo.${suite}.${sowilo_backend_name} PROPERTIES TIMEOUT 400)
            endforeach()
            foreach(suite IN ITEMS volume_aggregate volume_arena)
                if(suite STREQUAL "volume_arena")
                    add_test(NAME sowilo.${suite}.${sowilo_backend_name}
                        COMMAND sowilo_${suite}_tests ${sowilo_backend_name} original)
                else()
                    add_test(NAME sowilo.${suite}.${sowilo_backend_name}
                        COMMAND sowilo_${suite}_tests ${sowilo_backend_name})
                endif()
                set_tests_properties(sowilo.${suite}.${sowilo_backend_name} PROPERTIES TIMEOUT 400)
            endforeach()
            foreach(contract IN ITEMS field-opcodes-color-single field-opcodes-color-dual field-opcodes-scalar)
                add_test(NAME sowilo.volume_arena_${contract}.${sowilo_backend_name}
                    COMMAND sowilo_volume_arena_tests ${sowilo_backend_name} ${contract})
                set_tests_properties(sowilo.volume_arena_${contract}.${sowilo_backend_name} PROPERTIES
                    TIMEOUT "$<IF:$<CONFIG:Debug>,800,400>")
            endforeach()
            foreach(contract IN ITEMS field-capacity-2 field-capacity-7 field-capacity-64)
                add_test(NAME sowilo.volume_arena_${contract}.${sowilo_backend_name}
                    COMMAND sowilo_volume_arena_tests ${sowilo_backend_name} ${contract})
                set_tests_properties(sowilo.volume_arena_${contract}.${sowilo_backend_name} PROPERTIES
                    TIMEOUT "$<IF:$<CONFIG:Debug>,800,400>")
            endforeach()
            foreach(contract IN ITEMS phase-capabilities-cached phase-capabilities-overflow phase-capabilities-dual)
                add_test(NAME sowilo.volume_runtime_${contract}.${sowilo_backend_name}
                    COMMAND sowilo_volume_runtime_tests ${sowilo_backend_name} ${contract})
                set_tests_properties(sowilo.volume_runtime_${contract}.${sowilo_backend_name} PROPERTIES
                    TIMEOUT "$<IF:$<CONFIG:Debug>,800,400>")
            endforeach()
            foreach(contract IN ITEMS region-capacity-1 region-capacity-7 region-capacity-64 region-capacity-96)
                add_test(NAME sowilo.volume_runtime_${contract}.${sowilo_backend_name}
                    COMMAND sowilo_volume_runtime_tests ${sowilo_backend_name} ${contract})
                set_tests_properties(sowilo.volume_runtime_${contract}.${sowilo_backend_name} PROPERTIES
                    TIMEOUT "$<IF:$<CONFIG:Debug>,800,400>")
            endforeach()
            foreach(contract IN ITEMS overflow-capabilities-7 overflow-capabilities-64 overflow-capabilities-96)
                add_test(NAME sowilo.volume_runtime_${contract}.${sowilo_backend_name}
                    COMMAND sowilo_volume_runtime_tests ${sowilo_backend_name} ${contract})
                set_tests_properties(sowilo.volume_runtime_${contract}.${sowilo_backend_name} PROPERTIES
                    TIMEOUT "$<IF:$<CONFIG:Debug>,800,400>")
            endforeach()
            # Keep independent runtime contracts bounded and individually visible.
            # The parity contract keeps the original native test name.
            foreach(contract IN ITEMS parity overflow constant scaling large-thin emitter phase geometry cursor-ownership query-roles query-cache query-cache-overflow)
                if(contract STREQUAL "phase")
                    foreach(phase_case RANGE 0 6)
                        set(phase_test_name sowilo.volume_runtime_phase_${phase_case}.${sowilo_backend_name})
                        if(phase_case EQUAL 0)
                            set(phase_test_name sowilo.volume_runtime_phase.${sowilo_backend_name})
                        endif()
                        add_test(NAME ${phase_test_name}
                            COMMAND sowilo_volume_runtime_tests ${sowilo_backend_name} phase ${phase_case})
                        set_tests_properties(${phase_test_name} PROPERTIES
                            TIMEOUT "$<IF:$<CONFIG:Debug>,800,400>")
                    endforeach()
                    continue()
                endif()
                set(runtime_test_name sowilo.volume_runtime_${contract}.${sowilo_backend_name})
                if(contract STREQUAL "parity")
                    set(runtime_test_name sowilo.volume_runtime.${sowilo_backend_name})
                endif()
                add_test(NAME ${runtime_test_name}
                    COMMAND sowilo_volume_runtime_tests ${sowilo_backend_name} ${contract})
                set_tests_properties(${runtime_test_name} PROPERTIES
                    TIMEOUT "$<IF:$<CONFIG:Debug>,800,400>")
            endforeach()
            foreach(suite IN ITEMS volume_light)
                set(compact_contract)
                if(suite STREQUAL "volume_transport" OR suite STREQUAL "volume_direct" OR suite STREQUAL "volume_light")
                    set(compact_contract core)
                endif()
                add_test(NAME sowilo.${suite}_compact.${sowilo_backend_name}
                    COMMAND sowilo_${suite}_compact_tests ${sowilo_backend_name} ${compact_contract})
                set_tests_properties(sowilo.${suite}_compact.${sowilo_backend_name} PROPERTIES
                    TIMEOUT "$<IF:$<CONFIG:Debug>,1200,600>")
            endforeach()
            # Every original transport core case remains individually registered
            # under its historical compact name, with the same workload and timeout.
            foreach(contract IN ITEMS transport residual_tracking poisson_cmf_orders loose_majorant_series
                    paper_series_statistics cmf_guiding voxel_aligned_controls urm_physical_endpoints
                    marching_common_shift optical_depth_reuse physical_optical_depth_range urm_tail_and_polynomial
                    urm_scratch_replay signed_collision_and_emission shadow_roulette paper_control
                    hg phase_mixture majorant_violation tracking_contracts
                    inactive_regions upload_contract traversal_intervals density_queries
                    volume_emission emission_independent_transport)
                set(compact_transport_test_name sowilo.volume_transport_compact_${contract}.${sowilo_backend_name})
                if(contract STREQUAL "transport")
                    set(compact_transport_test_name sowilo.volume_transport_compact.${sowilo_backend_name})
                endif()
                add_test(NAME ${compact_transport_test_name}
                    COMMAND sowilo_volume_transport_compact_tests ${sowilo_backend_name} ${contract})
                set_tests_properties(${compact_transport_test_name} PROPERTIES
                    TIMEOUT "$<IF:$<CONFIG:Debug>,1200,600>")
            endforeach()
            # Preserve every physical extinction contract and historical test name.
            # Keep the original test names for bounds; shadow methods retain
            # their original indices, controls, grid modes, seeds and samples.
            foreach(suite IN ITEMS volume_extinction volume_extinction_compact)
                foreach(contract IN ITEMS bounds shadows continuation underflow-source replay)
                    if(contract STREQUAL "shadows")
                        foreach(method_case RANGE 0 11)
                            add_test(NAME sowilo.${suite}_shadows_${method_case}.${sowilo_backend_name}
                                COMMAND sowilo_${suite}_tests ${sowilo_backend_name} shadows ${method_case})
                            set_tests_properties(sowilo.${suite}_shadows_${method_case}.${sowilo_backend_name} PROPERTIES
                                TIMEOUT "$<IF:$<CONFIG:Debug>,600,300>")
                        endforeach()
                        continue()
                    endif()
                    set(extinction_test_name sowilo.${suite}_${contract}.${sowilo_backend_name})
                    if(contract STREQUAL "bounds")
                        set(extinction_test_name sowilo.${suite}.${sowilo_backend_name})
                    endif()
                    add_test(NAME ${extinction_test_name}
                        COMMAND sowilo_${suite}_tests ${sowilo_backend_name} ${contract})
                    set_tests_properties(${extinction_test_name} PROPERTIES
                        TIMEOUT "$<IF:$<CONFIG:Debug>,1200,600>")
                endforeach()
            endforeach()
            foreach(suite IN ITEMS volume_function volume_function_compact)
                foreach(contract IN ITEMS tiny_proposal sampling_homogeneous sampling_grid sampling_source
                        sampling_without_emission sampling_settings sampling_continuous sampling_discontinuous
                        phase_position_homogeneous phase_position_grid trilinear_integral trilinear_integral_tiny
                        homogeneous_source estimator_guided_sampling functional_parameters
                        homogeneous_estimator_extension long_homogeneous_source)
                    # Complete and per-configuration invocations use the same runtime implementation.
                    # Each parameter configuration retains all six variants and their shared comparisons.
                    if(suite STREQUAL "volume_function_compact" AND contract STREQUAL "functional_parameters")
                        foreach(parameter_configuration RANGE 0 3)
                            set(parameter_test_name sowilo.volume_function_compact_functional_parameters_${parameter_configuration}.${sowilo_backend_name})
                            if(parameter_configuration EQUAL 0)
                                set(parameter_test_name sowilo.volume_function_compact_functional_parameters.${sowilo_backend_name})
                            endif()
                            add_test(NAME ${parameter_test_name}
                                COMMAND sowilo_volume_function_compact_tests ${sowilo_backend_name} ${contract} ${parameter_configuration})
                            set_tests_properties(${parameter_test_name} PROPERTIES
                                TIMEOUT "$<IF:$<CONFIG:Debug>,1200,600>")
                        endforeach()
                        continue()
                    endif()
                    # Complete and per-configuration invocations use the same runtime implementation.
                    # Each extension configuration retains the piece0 -> piece1 state and scratch contract.
                    if(suite STREQUAL "volume_function_compact" AND contract STREQUAL "homogeneous_estimator_extension")
                        foreach(extension_configuration RANGE 0 11)
                            set(extension_test_name sowilo.volume_function_compact_homogeneous_estimator_extension_${extension_configuration}.${sowilo_backend_name})
                            if(extension_configuration EQUAL 0)
                                set(extension_test_name sowilo.volume_function_compact_homogeneous-extension.${sowilo_backend_name})
                            endif()
                            add_test(NAME ${extension_test_name}
                                COMMAND sowilo_volume_function_compact_tests ${sowilo_backend_name} ${contract} ${extension_configuration})
                            set_tests_properties(${extension_test_name} PROPERTIES
                                TIMEOUT "$<IF:$<CONFIG:Debug>,1200,600>")
                        endforeach()
                        continue()
                    endif()
                    if(contract STREQUAL "estimator_guided_sampling")
                        foreach(guiding_configuration RANGE 0 5)
                            set(guiding_test_name sowilo.${suite}_estimator_guided_sampling_${guiding_configuration}.${sowilo_backend_name})
                            if(guiding_configuration EQUAL 0)
                                set(guiding_test_name sowilo.${suite}_guiding.${sowilo_backend_name})
                            endif()
                            add_test(NAME ${guiding_test_name}
                                COMMAND sowilo_${suite}_tests ${sowilo_backend_name} ${contract} ${guiding_configuration})
                            set_tests_properties(${guiding_test_name} PROPERTIES
                                TIMEOUT "$<IF:$<CONFIG:Debug>,1200,600>")
                        endforeach()
                        continue()
                    endif()
                    set(function_test_name sowilo.${suite}_${contract}.${sowilo_backend_name})
                    # Retain the five original CTest identities for one exact
                    # contract each; the remaining names are new registrations.
                    if(contract STREQUAL "tiny_proposal")
                        set(function_test_name sowilo.${suite}.${sowilo_backend_name})
                    elseif(contract STREQUAL "sampling_settings")
                        set(function_test_name sowilo.${suite}_controls.${sowilo_backend_name})
                    elseif(contract STREQUAL "phase_position_homogeneous")
                        set(function_test_name sowilo.${suite}_phase-source.${sowilo_backend_name})
                    elseif(contract STREQUAL "homogeneous_estimator_extension")
                        set(function_test_name sowilo.${suite}_homogeneous-extension.${sowilo_backend_name})
                    endif()
                    add_test(NAME ${function_test_name}
                        COMMAND sowilo_${suite}_tests ${sowilo_backend_name} ${contract})
                    set_tests_properties(${function_test_name} PROPERTIES
                        TIMEOUT "$<IF:$<CONFIG:Debug>,1200,600>")
                endforeach()
            endforeach()
            if(sowilo_backend STREQUAL "Vulkan")
                foreach(replay_case IN ITEMS collision-rrt mis-rrt functional-urm)
                    set(replay_test_name sowilo.volume_guiding_replay_functional.vulkan)
                    if(replay_case STREQUAL "collision-rrt")
                        set(replay_test_name sowilo.volume_guiding_replay.vulkan)
                    elseif(replay_case STREQUAL "mis-rrt")
                        set(replay_test_name sowilo.volume_guiding_replay_mis.vulkan)
                    endif()
                    add_test(NAME ${replay_test_name}
                        COMMAND sowilo_volume_guiding_replay_tests vulkan ${replay_case})
                    set_tests_properties(${replay_test_name} PROPERTIES
                        TIMEOUT "$<IF:$<CONFIG:Debug>,1200,600>"
                        FAIL_REGULAR_EXPRESSION "Vulkan validation error:|SYNC-HAZARD")
                endforeach()
                foreach(replay_case IN ITEMS collision-rrt functional-rrt mis-rrt functional-urm)
                    set(replay_test_name sowilo.volume_rayleigh_replay_${replay_case}.vulkan)
                    add_test(NAME ${replay_test_name}
                        COMMAND sowilo_volume_guiding_replay_tests vulkan rayleigh-${replay_case})
                    set_tests_properties(${replay_test_name} PROPERTIES
                        TIMEOUT "$<IF:$<CONFIG:Debug>,1200,600>"
                        FAIL_REGULAR_EXPRESSION "Vulkan validation error:|SYNC-HAZARD")
                endforeach()
            endif()
            if(sowilo_backend STREQUAL "Vulkan")
                add_test(NAME sowilo.volume_guiding_manifold.vulkan
                    COMMAND sowilo_manifold_tests vulkan volume-guiding)
                set_tests_properties(sowilo.volume_guiding_manifold.vulkan PROPERTIES
                    TIMEOUT "$<IF:$<CONFIG:Debug>,1200,600>"
                    FAIL_REGULAR_EXPRESSION "Vulkan validation error:|SYNC-HAZARD")
            endif()
            set(sowilo_cli_preview_argument)
            if(SOWILO_BUILD_PREVIEW AND
               ((sowilo_backend STREQUAL "Vulkan" AND NOT APPLE) OR
                (sowilo_backend STREQUAL "Metal" AND APPLE)))
                set(sowilo_cli_preview_argument preview)
            endif()
            add_test(NAME sowilo.cli.render.${sowilo_backend_name} COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_render_tests.py $<TARGET_FILE:sowilo>
                ${CMAKE_CURRENT_SOURCE_DIR}/scenes/cornell_box/scene.json ${sowilo_backend_name} ${sowilo_cli_preview_argument})
            set_tests_properties(sowilo.cli.render.${sowilo_backend_name} PROPERTIES TIMEOUT 400)
            if(SOWILO_ENABLE_OPENVDB)
                # Keep the complete CLI render comparisons in one process.
                # Six renders, plus two preview renders when requested; every
                # child process and the whole script have explicit deadlines.
                set(volume_cli_max_renders 6)
                if(sowilo_cli_preview_argument)
                    set(volume_cli_max_renders 8)
                endif()
                math(EXPR volume_cli_release_timeout "${volume_cli_max_renders} * 150 + 30 + 30 + 30")
                math(EXPR volume_cli_debug_timeout "${volume_cli_max_renders} * 300 + 60 + 60 + 60")
                add_test(NAME sowilo.volume_cli.${sowilo_backend_name} COMMAND ${Python3_EXECUTABLE} -B
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/volume_cli_tests.py $<TARGET_FILE:sowilo>
                    $<TARGET_FILE:sowilo_volume_fixture> ${CMAKE_CURRENT_SOURCE_DIR}/scenes/volumes/smoke.json
                    ${sowilo_backend_name} ${sowilo_cli_preview_argument}
                    --process-seconds "$<IF:$<CONFIG:Debug>,300,150>"
                    --fixture-seconds "$<IF:$<CONFIG:Debug>,60,30>"
                    --margin-seconds "$<IF:$<CONFIG:Debug>,60,30>")
                set_tests_properties(sowilo.volume_cli.${sowilo_backend_name} PROPERTIES
                    TIMEOUT "$<IF:$<CONFIG:Debug>,${volume_cli_debug_timeout},${volume_cli_release_timeout}>")
                set(sowilo_material_preview_argument)
                if(sowilo_cli_preview_argument)
                    set(sowilo_material_preview_argument --preview)
                endif()
                add_test(NAME sowilo.volume_material_cli.${sowilo_backend_name} COMMAND ${Python3_EXECUTABLE} -B
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/volume_material_cli_tests.py $<TARGET_FILE:sowilo>
                    $<TARGET_FILE:sowilo_volume_fixture> ${CMAKE_CURRENT_SOURCE_DIR}/scenes/volumes/spatial-smoke.json
                    ${sowilo_backend_name} ${sowilo_material_preview_argument}
                    --render-timeout-seconds "$<IF:$<CONFIG:Debug>,360,180>"
                    --fixture-timeout-seconds "$<IF:$<CONFIG:Debug>,60,30>"
                    --total-timeout-seconds "$<IF:$<CONFIG:Debug>,3000,1500>")
                set_tests_properties(sowilo.volume_material_cli.${sowilo_backend_name} PROPERTIES
                    TIMEOUT "$<IF:$<CONFIG:Debug>,3040,1520>")
                set(sowilo_coefficient_cli_renders_per_scene 9)
                if(sowilo_material_preview_argument)
                    set(sowilo_coefficient_cli_renders_per_scene 13)
                endif()
                # Two complete scenes, measured 210s per-render bound, scene
                # margins, one fixture, total margin, then 60s CTest overhead.
                # Debug follows the existing native 2x budget policy.
                math(EXPR sowilo_coefficient_cli_release_timeout
                    "2 * ${sowilo_coefficient_cli_renders_per_scene} * 210 + 2 * 60 + 60 + 60 + 60")
                math(EXPR sowilo_coefficient_cli_debug_timeout
                    "2 * ${sowilo_coefficient_cli_release_timeout}")
                add_test(NAME sowilo.volume_coefficient_cli.${sowilo_backend_name} COMMAND ${Python3_EXECUTABLE} -B
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/volume_coefficient_cli_tests.py $<TARGET_FILE:sowilo>
                    $<TARGET_FILE:sowilo_volume_fixture> ${CMAKE_CURRENT_SOURCE_DIR}/scenes/volumes/spatial-extinction.json
                    ${CMAKE_CURRENT_SOURCE_DIR}/scenes/volumes/dual-hg-smoke.json
                    ${sowilo_backend_name} ${sowilo_material_preview_argument}
                    --render-timeout-seconds "$<IF:$<CONFIG:Debug>,420,210>"
                    --fixture-timeout-seconds "$<IF:$<CONFIG:Debug>,120,60>"
                    --scene-margin-seconds "$<IF:$<CONFIG:Debug>,120,60>"
                    --total-margin-seconds "$<IF:$<CONFIG:Debug>,120,60>"
                    --output-directory "${CMAKE_CURRENT_BINARY_DIR}/volume-coefficient-cli-${sowilo_backend_name}-$<CONFIG>")
                set_tests_properties(sowilo.volume_coefficient_cli.${sowilo_backend_name} PROPERTIES
                    TIMEOUT "$<IF:$<CONFIG:Debug>,${sowilo_coefficient_cli_debug_timeout},${sowilo_coefficient_cli_release_timeout}>")
            endif()
            if(sowilo_backend STREQUAL "Vulkan")
                set(sowilo_guiding_preview_argument)
                if(sowilo_cli_preview_argument)
                    set(sowilo_guiding_preview_argument --preview)
                endif()
                add_test(NAME sowilo.volume_guiding_cli.vulkan COMMAND ${Python3_EXECUTABLE} -B
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/volume_guiding_cli_tests.py $<TARGET_FILE:sowilo>
                    vulkan ${sowilo_guiding_preview_argument}
                    --output-directory "${CMAKE_CURRENT_BINARY_DIR}/volume-guiding-cli-${sowilo_backend_name}-$<CONFIG>")
                set_tests_properties(sowilo.volume_guiding_cli.vulkan PROPERTIES TIMEOUT 1800)
                foreach(rayleigh_case IN ITEMS collision-rrt functional-rrt mis-rrt functional-urm)
                    set(rayleigh_cli_test_name sowilo.volume_rayleigh_cli_${rayleigh_case}.vulkan)
                    add_test(NAME ${rayleigh_cli_test_name} COMMAND ${Python3_EXECUTABLE} -B
                        ${CMAKE_CURRENT_SOURCE_DIR}/tests/volume_rayleigh_cli_tests.py $<TARGET_FILE:sowilo>
                        vulkan --mode ${rayleigh_case} ${sowilo_guiding_preview_argument}
                        --output-directory "${CMAKE_CURRENT_BINARY_DIR}/volume-rayleigh-cli-${rayleigh_case}-$<CONFIG>")
                    set_tests_properties(${rayleigh_cli_test_name} PROPERTIES TIMEOUT 600)
                endforeach()
            endif()
            add_test(NAME sowilo.cli.contract.${sowilo_backend_name} COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_contract_tests.py $<TARGET_FILE:sowilo>
                ${CMAKE_CURRENT_SOURCE_DIR}/scenes/cornell_box/scene.json ${sowilo_backend_name})
            set_tests_properties(sowilo.cli.contract.${sowilo_backend_name} PROPERTIES TIMEOUT 180)
            add_test(NAME sowilo.cli.cancel.${sowilo_backend_name} COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_cancel_tests.py $<TARGET_FILE:sowilo>
                ${CMAKE_CURRENT_SOURCE_DIR}/scenes/cornell_box/scene.json ${sowilo_backend_name})
            set_tests_properties(sowilo.cli.cancel.${sowilo_backend_name} PROPERTIES TIMEOUT 240)
        endif()
    endforeach()
    add_test(NAME sowilo.cli.help COMMAND sowilo --help)
    add_test(NAME sowilo.cli.version COMMAND sowilo --version)
    add_test(NAME sowilo.cli.validate COMMAND sowilo --validate ${CMAKE_CURRENT_SOURCE_DIR}/scenes/cornell_box/scene.json)
    add_test(NAME sowilo.cli.invalid COMMAND sowilo --unknown)
    set_tests_properties(sowilo.cli.invalid PROPERTIES WILL_FAIL TRUE)
    if(WIN32)
        # Verify deployment even when the build shell has dependency DLLs on PATH.
        set_tests_properties(sowilo.cli.help sowilo.cli.version sowilo.cli.validate PROPERTIES
            ENVIRONMENT "PATH=$ENV{SystemRoot}/System32")
    endif()
    get_property(sowilo_tests DIRECTORY PROPERTY TESTS)
    foreach(test_name IN LISTS sowilo_tests)
        if(test_name MATCHES "vulkan$")
            set_tests_properties(${test_name} PROPERTIES
                FAIL_REGULAR_EXPRESSION "Vulkan validation error:|SYNC-HAZARD")
        endif()
    endforeach()
endif()

if(WIN32)
    include(cmake/WindowsRuntime.cmake)
endif()
