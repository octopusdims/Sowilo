cmake_minimum_required(VERSION 3.25)
project(SowiloCpuConsumer LANGUAGES CXX)

# Use the same module targets and sources as the full renderer. The production
# entry point returns before any runtime, codec or backend package discovery.
get_filename_component(sowilo_root "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(SOWILO_CPU_DESCRIPTIONS_ONLY ON CACHE BOOL "" FORCE)
add_subdirectory("${sowilo_root}" sowilo)
add_executable(sowilo_cpu_consumer main.cpp)
target_link_libraries(sowilo_cpu_consumer PRIVATE sowilo_field sowilo_geometry
    sowilo_film sowilo_session_state sowilo_texture_program sowilo_images)
enable_testing()
add_test(NAME sowilo.cpu_consumer COMMAND sowilo_cpu_consumer)
