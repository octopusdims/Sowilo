add_library(sowilo_gpu_materials STATIC gpu_materials.cpp)
target_link_libraries(sowilo_gpu_materials PUBLIC sowilo_core Runes::Runtime)
