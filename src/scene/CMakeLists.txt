add_library(sowilo_scene STATIC
    scene_file.cpp
    io/json.cpp
    io/settings.cpp
    io/textures.cpp
    io/materials.cpp
    io/geometry.cpp
    io/curves.cpp
    io/point_instances.cpp
    io/volumes.cpp
    io/lighting.cpp)
target_link_libraries(sowilo_scene
    PUBLIC sowilo_core sowilo_geometry sowilo_images sowilo_volume_data sowilo_medium
    PRIVATE sowilo_mesh_io sowilo_image_io nlohmann_json::nlohmann_json Threads::Threads sowilo_volume_io)

add_library(sowilo_geometry_upload STATIC upload_geometry.cpp)
target_link_libraries(sowilo_geometry_upload PUBLIC sowilo_core Runes::Runtime Runes::RayTracing)

# Scene owns the shared table cursor, validation, aggregate, and device upload.
add_library(sowilo_volume_assembly STATIC
    volume_table_assembly.cpp
    volume_table_validation.cpp
    aggregate.cpp
    volume_resources.cpp
    volume_arena.cpp
    volumes_runtime.cpp)
target_link_libraries(sowilo_volume_assembly
    PUBLIC sowilo_core sowilo_volume_data sowilo_field sowilo_medium sowilo_emission_proposals Runes::Runtime
    PRIVATE sowilo_spectral)

add_library(sowilo_scene_materials STATIC build_materials.cpp)
target_link_libraries(sowilo_scene_materials PUBLIC sowilo_material_resources)

add_library(sowilo_scene_lights STATIC build_lights.cpp)
target_link_libraries(sowilo_scene_lights PUBLIC sowilo_lights PRIVATE sowilo_medium)

add_library(sowilo_scene_resources STATIC resources.cpp)
target_link_libraries(sowilo_scene_resources PUBLIC sowilo_scene_lights sowilo_geometry_upload sowilo_volume_assembly sowilo_scene_materials)
