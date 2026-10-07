add_library(sowilo_core INTERFACE)
target_include_directories(sowilo_core INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(sowilo_core INTERFACE cxx_std_23)
# Without an override, numerical diagnostics follow NDEBUG, like Runes.
# Use -DSOWILO_ENABLE_NUMERICAL_CHECKS=ON/OFF to override any configuration.
if(DEFINED SOWILO_ENABLE_NUMERICAL_CHECKS)
    target_compile_definitions(sowilo_core INTERFACE
        SOWILO_ENABLE_NUMERICAL_CHECKS=$<BOOL:${SOWILO_ENABLE_NUMERICAL_CHECKS}>)
endif()

add_library(sowilo_device STATIC app/device.cpp)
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
    scene/scene_file.cpp
    geometry/mesh.cpp
    geometry/obj_loader.cpp
    geometry/ply_loader.cpp
    light/environment_image_loader.cpp
    texture/image_loader.cpp)
target_link_libraries(sowilo_scene PUBLIC sowilo_core PRIVATE nlohmann_json::nlohmann_json Threads::Threads)
target_link_libraries(sowilo_scene PUBLIC sowilo_volume_data PRIVATE sowilo_volume_io sowilo_exr sowilo_stb)

add_library(sowilo_volume_data STATIC
    volume/majorant_tree.cpp
    volume/field_asset.cpp
    volume/field.cpp
    volume/density_grid.cpp)
target_link_libraries(sowilo_volume_data PUBLIC sowilo_core PRIVATE sowilo_nanovdb)
add_library(sowilo_volume_io STATIC volume/vdb/vdb_loader.cpp volume/vdb/nvdb_loader.cpp)
target_link_libraries(sowilo_volume_io PUBLIC sowilo_volume_data PRIVATE sowilo_nanovdb ZLIB::ZLIB)
target_compile_definitions(sowilo_volume_io PRIVATE
    NANOVDB_USE_ZIP SOWILO_HAS_OPENVDB=$<BOOL:${SOWILO_ENABLE_OPENVDB}>)
if(SOWILO_ENABLE_OPENVDB)
    target_link_libraries(sowilo_volume_io PRIVATE OpenVDB::openvdb)
    target_compile_definitions(sowilo_volume_io PRIVATE NANOVDB_USE_OPENVDB NANOVDB_USE_TBB)
endif()
add_library(sowilo_gpu_volumes STATIC volume/gpu_volumes.cpp volume/emitter_distribution.cpp
    volume/aggregate.cpp volume/volume_arena.cpp volume/runtime_volumes.cpp)
target_link_libraries(sowilo_gpu_volumes PUBLIC sowilo_core Runes::Runtime PRIVATE sowilo_volume_data)

add_library(sowilo_film STATIC film/film.cpp film/response.cpp film/tone_mapping.cpp)
target_link_libraries(sowilo_film PUBLIC sowilo_core PRIVATE sowilo_exr sowilo_stb)
add_library(sowilo_gpu_film STATIC film/gpu_film.cpp)
target_link_libraries(sowilo_gpu_film PUBLIC sowilo_film Runes::Runtime)
add_library(sowilo_display STATIC film/display.cpp)
target_link_libraries(sowilo_display PUBLIC sowilo_gpu_film)

add_library(sowilo_gpu_scene STATIC scene/gpu_scene.cpp)
target_link_libraries(sowilo_gpu_scene PUBLIC sowilo_core Runes::Runtime Runes::RayTracing)
add_library(sowilo_aov STATIC integrator/aov.cpp)
target_link_libraries(sowilo_aov PUBLIC sowilo_gpu_scene)
add_library(sowilo_environment STATIC light/environment_distribution.cpp)
target_link_libraries(sowilo_environment PUBLIC sowilo_core Runes::Runtime)
add_library(sowilo_sampler STATIC sampler/sampler.cpp)
target_link_libraries(sowilo_sampler PUBLIC sowilo_core Runes::Runtime)
add_library(sowilo_lights STATIC light/light_set.cpp light/light_sampler.cpp)
target_link_libraries(sowilo_lights PUBLIC sowilo_gpu_scene sowilo_environment)
add_library(sowilo_volume_guiding STATIC volume/direction_guide.cpp)
target_link_libraries(sowilo_volume_guiding PUBLIC sowilo_lights Runes::Runtime)
add_library(sowilo_gpu_materials STATIC surface/gpu_materials.cpp)
target_link_libraries(sowilo_gpu_materials PUBLIC sowilo_core Runes::Runtime)
add_library(sowilo_render_resources STATIC renderer/resources.cpp)
target_link_libraries(sowilo_render_resources PUBLIC sowilo_lights sowilo_sampler sowilo_film sowilo_gpu_volumes
    sowilo_gpu_materials sowilo_volume_guiding)
add_library(sowilo_integrator STATIC integrator/mega_path.cpp)
target_link_libraries(sowilo_integrator PUBLIC sowilo_gpu_scene sowilo_gpu_film sowilo_render_resources)

add_library(sowilo_options STATIC app/options.cpp)
target_link_libraries(sowilo_options PUBLIC sowilo_core)
add_library(sowilo_preview STATIC app/preview.cpp)
target_link_libraries(sowilo_preview PUBLIC sowilo_display)
if(sowilo_native_preview)
    target_link_libraries(sowilo_preview PRIVATE Runes::Window)
    target_compile_definitions(sowilo_preview PRIVATE SOWILO_PREVIEW_WINDOW=1)
endif()
add_library(sowilo_render_session STATIC app/render_session.cpp)
target_link_libraries(sowilo_render_session PUBLIC sowilo_core)
add_library(sowilo_app_support STATIC app/run_log.cpp app/progress.cpp)
target_link_libraries(sowilo_app_support PUBLIC sowilo_core)

set(sowilo_version_header "${PROJECT_BINARY_DIR}/generated/sowilo_version.hpp")
add_custom_target(sowilo_version
    COMMAND "${CMAKE_COMMAND}" "-DGIT=${GIT_EXECUTABLE}"
        "-DSOWILO_SOURCE=${PROJECT_SOURCE_DIR}"
        "-DRUNES_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/runes"
        "-DOUTPUT=${sowilo_version_header}" -P "${PROJECT_SOURCE_DIR}/cmake/Version.cmake"
    BYPRODUCTS "${sowilo_version_header}" VERBATIM)

add_executable(sowilo app/main.cpp)
target_link_libraries(sowilo PRIVATE sowilo_app_support sowilo_device sowilo_render_session
    sowilo_scene sowilo_integrator sowilo_options sowilo_preview nlohmann_json::nlohmann_json)
add_dependencies(sowilo sowilo_version)
target_include_directories(sowilo PRIVATE "${PROJECT_BINARY_DIR}/generated")
target_compile_definitions(sowilo PRIVATE
    SOWILO_VERSION="${PROJECT_VERSION}" SOWILO_PROJECT_ROOT="${PROJECT_SOURCE_DIR}")

if(WIN32)
    sowilo_deploy_runtime_dependencies()
endif()
