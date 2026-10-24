add_library(sowilo_environment STATIC environment_distribution.cpp)
target_link_libraries(sowilo_environment PUBLIC sowilo_core Runes::Runtime)

# Majorant direction proposals only. Light selection belongs to sowilo_light_sampler.
add_library(sowilo_emission_proposals STATIC emitter_distribution.cpp)
target_link_libraries(sowilo_emission_proposals PUBLIC sowilo_core)

add_library(sowilo_lights STATIC light_set.cpp)
target_link_libraries(sowilo_lights PUBLIC sowilo_mesh_data sowilo_environment)
