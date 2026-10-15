cmake_minimum_required(VERSION 3.25)
project(SowiloCpuConsumer LANGUAGES CXX)

# This entry point deliberately performs no package discovery and never adds
# the root build, Runes runtime, JSON, image codecs, NanoVDB or device backends.
get_filename_component(sowilo_root "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
add_library(sowilo_cpu_descriptions STATIC
    "${sowilo_root}/src/field/field.cpp"
    "${sowilo_root}/src/geometry/mesh.cpp"
    "${sowilo_root}/src/film/film.cpp"
    "${sowilo_root}/src/film/response.cpp"
    "${sowilo_root}/src/film/tone_mapping.cpp"
    "${sowilo_root}/src/renderer/batch_policy.cpp"
    "${sowilo_root}/src/renderer/session.cpp")
target_compile_features(sowilo_cpu_descriptions PUBLIC cxx_std_23)
target_include_directories(sowilo_cpu_descriptions PUBLIC "${sowilo_root}/src")
add_executable(sowilo_cpu_consumer main.cpp)
target_link_libraries(sowilo_cpu_consumer PRIVATE sowilo_cpu_descriptions)
# Packed CPU records use only the standalone Runes vector value types.
target_include_directories(sowilo_cpu_consumer PRIVATE "${sowilo_root}/src/runes/include")
enable_testing()
add_test(NAME sowilo.cpu_consumer COMMAND sowilo_cpu_consumer)
