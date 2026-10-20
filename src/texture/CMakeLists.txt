add_library(sowilo_texture_program STATIC program.cpp)
target_link_libraries(sowilo_texture_program PUBLIC sowilo_core)
# CPU record values use Runes math types, without its runtime or code generators.
target_include_directories(sowilo_texture_program PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/../runes/include")

add_library(sowilo_images STATIC adopt_image.cpp)
target_link_libraries(sowilo_images PUBLIC sowilo_core)

if(SOWILO_CPU_DESCRIPTIONS_ONLY)
    return()
endif()

add_library(sowilo_image_upload STATIC upload_images.cpp)
target_link_libraries(sowilo_image_upload PUBLIC sowilo_core Runes::Runtime)

add_library(sowilo_texture_upload STATIC upload_textures.cpp)
target_link_libraries(sowilo_texture_upload PUBLIC sowilo_texture_program sowilo_image_upload Runes::Runtime)
