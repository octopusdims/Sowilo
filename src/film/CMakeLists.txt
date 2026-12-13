add_library(sowilo_film STATIC film.cpp response.cpp tone_mapping.cpp)
target_link_libraries(sowilo_film PUBLIC sowilo_core)

if(SOWILO_CPU_DESCRIPTIONS_ONLY)
    return()
endif()

add_library(sowilo_film_io STATIC encoded_output.cpp)
target_link_libraries(sowilo_film_io PUBLIC sowilo_film PRIVATE sowilo_exr sowilo_stb)

add_library(sowilo_device_film STATIC device_film.cpp statistics.cpp)
target_link_libraries(sowilo_device_film PUBLIC sowilo_film sowilo_shader Runes::Algorithms)

add_library(sowilo_display STATIC display.cpp)
target_link_libraries(sowilo_display PUBLIC sowilo_device_film)
