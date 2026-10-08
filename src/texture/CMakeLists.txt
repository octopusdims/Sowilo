add_library(sowilo_images STATIC pfm_loader.cpp image_loader.cpp)
target_link_libraries(sowilo_images PUBLIC sowilo_core PRIVATE sowilo_exr sowilo_stb)
