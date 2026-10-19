add_library(sowilo_film STATIC film.cpp response.cpp tone_mapping.cpp)
target_link_libraries(sowilo_film PUBLIC sowilo_core)

if(SOWILO_CPU_DESCRIPTIONS_ONLY)
    return()
endif()

add_library(sowilo_film_io STATIC encoded_output.cpp)
target_link_libraries(sowilo_film_io PUBLIC sowilo_film PRIVATE sowilo_exr sowilo_stb)

add_library(sowilo_gpu_film STATIC gpu_film.cpp statistics.cpp)
target_link_libraries(sowilo_gpu_film PUBLIC sowilo_film Runes::Algorithms)

add_library(sowilo_display STATIC display.cpp)
target_link_libraries(sowilo_display PUBLIC sowilo_gpu_film)
