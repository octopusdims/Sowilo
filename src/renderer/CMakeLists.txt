add_library(sowilo_session_state STATIC session.cpp batch_policy.cpp)
target_link_libraries(sowilo_session_state PUBLIC sowilo_core)

if(SOWILO_CPU_DESCRIPTIONS_ONLY)
    return()
endif()

add_library(sowilo_render_resources STATIC resources.cpp)
target_link_libraries(sowilo_render_resources PUBLIC sowilo_scene_resources sowilo_light_sampler sowilo_sampler sowilo_filter_sampler sowilo_film PRIVATE sowilo_spectral)

add_library(sowilo_path_renderer STATIC path_renderer.cpp)
target_link_libraries(sowilo_path_renderer PUBLIC sowilo_integrator sowilo_render_resources)

add_library(sowilo_aov STATIC aov.cpp)
target_link_libraries(sowilo_aov PUBLIC sowilo_geometry_upload)
