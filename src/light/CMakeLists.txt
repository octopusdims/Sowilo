add_library(sowilo_environment STATIC environment_distribution.cpp)
target_link_libraries(sowilo_environment PUBLIC sowilo_core Runes::Runtime)

# Majorant direction proposals only. The ordinary light selector stays in sowilo_lights.
add_library(sowilo_emission_proposals STATIC emitter_distribution.cpp)
target_link_libraries(sowilo_emission_proposals PUBLIC sowilo_core)
target_link_libraries(sowilo_volume_assembly PUBLIC sowilo_emission_proposals)

add_library(sowilo_lights STATIC light_set.cpp light_sampler.cpp)
target_link_libraries(sowilo_lights PUBLIC sowilo_gpu_scene sowilo_environment)
