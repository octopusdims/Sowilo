add_library(sowilo_sampler STATIC sequence/sampler.cpp)
target_link_libraries(sowilo_sampler PUBLIC sowilo_shader)

add_library(sowilo_light_sampler STATIC light/sampler.cpp)
target_link_libraries(sowilo_light_sampler PUBLIC sowilo_shader)
# MSVC 19.44 uses aligned_storage for stable_sort's temporary BVH items (16-byte alignment).
target_compile_definitions(sowilo_light_sampler PRIVATE
    "$<$<CXX_COMPILER_ID:MSVC>:_ENABLE_EXTENDED_ALIGNED_STORAGE>")

add_library(sowilo_filter_sampler INTERFACE)
target_link_libraries(sowilo_filter_sampler INTERFACE sowilo_shader)
