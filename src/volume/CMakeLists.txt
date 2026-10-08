add_library(sowilo_volume_data STATIC majorant_tree.cpp field_asset.cpp field.cpp density_grid.cpp)
target_link_libraries(sowilo_volume_data PUBLIC sowilo_core PRIVATE sowilo_nanovdb)

add_library(sowilo_volume_io STATIC vdb/vdb_loader.cpp vdb/nvdb_loader.cpp)
target_link_libraries(sowilo_volume_io PUBLIC sowilo_volume_data PRIVATE sowilo_nanovdb ZLIB::ZLIB)
target_compile_definitions(sowilo_volume_io PRIVATE
    NANOVDB_USE_ZIP SOWILO_HAS_OPENVDB=$<BOOL:${SOWILO_ENABLE_OPENVDB}>)
if(SOWILO_ENABLE_OPENVDB)
    target_link_libraries(sowilo_volume_io PRIVATE OpenVDB::openvdb)
    target_compile_definitions(sowilo_volume_io PRIVATE NANOVDB_USE_OPENVDB NANOVDB_USE_TBB)
endif()

add_library(sowilo_gpu_volumes STATIC gpu_volumes.cpp emitter_distribution.cpp
    aggregate.cpp volume_arena.cpp runtime_volumes.cpp)
target_link_libraries(sowilo_gpu_volumes PUBLIC sowilo_core Runes::Runtime PRIVATE sowilo_volume_data)

add_library(sowilo_volume_guiding STATIC direction_guide.cpp)
target_link_libraries(sowilo_volume_guiding PUBLIC sowilo_lights Runes::Runtime)
