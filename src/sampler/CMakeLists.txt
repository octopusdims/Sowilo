add_library(sowilo_sampler STATIC sampler.cpp)
target_link_libraries(sowilo_sampler PUBLIC sowilo_core Runes::Runtime)

add_library(sowilo_light_sampler STATIC light_sampler.cpp)
target_link_libraries(sowilo_light_sampler PUBLIC sowilo_lights)
