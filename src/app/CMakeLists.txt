add_library(sowilo_device STATIC device.cpp)
target_link_libraries(sowilo_device PUBLIC sowilo_core Runes::Runtime)
if(SOWILO_ENABLE_CPU)
    target_link_libraries(sowilo_device PRIVATE Runes::CPU)
    target_compile_definitions(sowilo_device PRIVATE SOWILO_HAS_CPU=1)
endif()
if(SOWILO_ENABLE_VULKAN)
    target_link_libraries(sowilo_device PRIVATE Runes::Vulkan)
    target_compile_definitions(sowilo_device PRIVATE SOWILO_HAS_VULKAN=1)
endif()
if(SOWILO_ENABLE_METAL)
    target_link_libraries(sowilo_device PRIVATE Runes::Metal)
    target_compile_definitions(sowilo_device PRIVATE SOWILO_HAS_METAL=1)
endif()

add_library(sowilo_film_output STATIC film_output.cpp)
target_link_libraries(sowilo_film_output PUBLIC sowilo_core)

add_library(sowilo_options STATIC options.cpp)
target_link_libraries(sowilo_options PUBLIC sowilo_core)

add_library(sowilo_preview STATIC preview.cpp)
target_link_libraries(sowilo_preview PUBLIC sowilo_display)
if(sowilo_native_preview)
    target_link_libraries(sowilo_preview PRIVATE Runes::GUI)
    target_compile_definitions(sowilo_preview PRIVATE SOWILO_PREVIEW_WINDOW=1)
endif()

add_library(sowilo_render_session STATIC render_loop.cpp)
target_link_libraries(sowilo_render_session PUBLIC sowilo_session_state)

add_library(sowilo_app_support STATIC run_log.cpp progress.cpp)
target_link_libraries(sowilo_app_support PUBLIC sowilo_core)

add_library(sowilo_render_record STATIC render_record.cpp)
target_link_libraries(sowilo_render_record PUBLIC sowilo_core nlohmann_json::nlohmann_json PRIVATE Runes::Runtime)

add_library(sowilo_render STATIC render.cpp)
target_link_libraries(sowilo_render PUBLIC sowilo_core
    PRIVATE sowilo_app_support sowilo_device sowilo_render_session sowilo_render_record
    sowilo_film_output sowilo_film_io sowilo_scene sowilo_path_renderer sowilo_preview)

set(sowilo_version_header "${PROJECT_BINARY_DIR}/generated/sowilo_version.hpp")
add_custom_target(sowilo_version
    COMMAND "${CMAKE_COMMAND}" "-DGIT=${GIT_EXECUTABLE}"
        "-DSOWILO_SOURCE=${PROJECT_SOURCE_DIR}"
        "-DRUNES_SOURCE=${PROJECT_SOURCE_DIR}/src/runes"
        "-DOUTPUT=${sowilo_version_header}" -P "${PROJECT_SOURCE_DIR}/cmake/Version.cmake"
    BYPRODUCTS "${sowilo_version_header}" VERBATIM)

add_executable(sowilo main.cpp)
target_link_libraries(sowilo PRIVATE sowilo_options sowilo_device sowilo_scene sowilo_render)
foreach(target IN ITEMS sowilo sowilo_render)
    add_dependencies(${target} sowilo_version)
    target_include_directories(${target} PRIVATE "${PROJECT_BINARY_DIR}/generated")
    target_compile_definitions(${target} PRIVATE SOWILO_VERSION="${PROJECT_VERSION}")
endforeach()
target_compile_definitions(sowilo PRIVATE SOWILO_PROJECT_ROOT="${PROJECT_SOURCE_DIR}")

if(WIN32)
    sowilo_deploy_runtime_dependencies()
endif()
