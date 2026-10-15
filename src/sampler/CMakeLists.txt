add_library(sowilo_sampler STATIC sequence/sampler.cpp)
target_link_libraries(sowilo_sampler PUBLIC sowilo_core Runes::Runtime)

add_library(sowilo_light_sampler STATIC light/sampler.cpp)
target_link_libraries(sowilo_light_sampler PUBLIC sowilo_core Runes::Runtime)

add_library(sowilo_filter_sampler INTERFACE)
target_link_libraries(sowilo_filter_sampler INTERFACE sowilo_core Runes::Runtime)
