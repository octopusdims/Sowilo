add_library(sowilo_aov STATIC aov.cpp)
target_link_libraries(sowilo_aov PUBLIC sowilo_gpu_scene)

add_library(sowilo_integrator STATIC mega_path.cpp path_tracing.cpp path_volume.cpp path_surface.cpp)
target_link_libraries(sowilo_integrator PUBLIC sowilo_gpu_scene sowilo_gpu_film sowilo_render_resources)
