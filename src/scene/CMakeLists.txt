add_library(sowilo_scene STATIC
    scene_file.cpp
    io/json.cpp
    io/settings.cpp
    io/textures.cpp
    io/materials.cpp
    io/geometry.cpp
    io/volumes.cpp
    io/lighting.cpp)
target_link_libraries(sowilo_scene
    PUBLIC sowilo_core sowilo_geometry sowilo_images sowilo_volume_data
    PRIVATE nlohmann_json::nlohmann_json Threads::Threads sowilo_volume_io)

add_library(sowilo_gpu_scene STATIC gpu_scene.cpp)
target_link_libraries(sowilo_gpu_scene PUBLIC sowilo_core Runes::Runtime Runes::RayTracing)
