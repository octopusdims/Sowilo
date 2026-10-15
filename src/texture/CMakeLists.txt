add_library(sowilo_images STATIC adopt_image.cpp)
target_link_libraries(sowilo_images PUBLIC sowilo_core PRIVATE sowilo_image_io)

add_library(sowilo_gpu_images STATIC upload_images.cpp)
target_link_libraries(sowilo_gpu_images PUBLIC sowilo_core Runes::Runtime)
