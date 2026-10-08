add_library(sowilo_sampler STATIC sampler.cpp)
target_link_libraries(sowilo_sampler PUBLIC sowilo_core Runes::Runtime)
