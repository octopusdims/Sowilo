add_library(sowilo_texture_program STATIC program.cpp)
target_link_libraries(sowilo_texture_program PUBLIC sowilo_core)
# CPU record values use Runes math types, without its runtime or code generators.
target_include_directories(sowilo_texture_program PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/../runes/include")

if(SOWILO_CPU_DESCRIPTIONS_ONLY)
    return()
endif()

add_library(sowilo_images STATIC adopt_image.cpp)
target_link_libraries(sowilo_images PUBLIC sowilo_core PRIVATE sowilo_image_io)

add_library(sowilo_gpu_images STATIC upload_images.cpp)
target_link_libraries(sowilo_gpu_images PUBLIC sowilo_core Runes::Runtime)

add_library(sowilo_gpu_textures STATIC upload_textures.cpp)
target_link_libraries(sowilo_gpu_textures PUBLIC sowilo_texture_program sowilo_gpu_images Runes::Runtime)
