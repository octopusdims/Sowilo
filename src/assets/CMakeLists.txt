add_library(sowilo_mesh_data INTERFACE)
target_link_libraries(sowilo_mesh_data INTERFACE sowilo_core)

if(SOWILO_CPU_DESCRIPTIONS_ONLY)
    return()
endif()

add_library(sowilo_volume_data STATIC field_asset.cpp)
target_link_libraries(sowilo_volume_data PUBLIC sowilo_core PRIVATE sowilo_nanovdb)

add_library(sowilo_volume_io STATIC vdb/vdb_loader.cpp vdb/nvdb_loader.cpp)
target_link_libraries(sowilo_volume_io PUBLIC sowilo_volume_data PRIVATE sowilo_nanovdb ZLIB::ZLIB)
target_compile_definitions(sowilo_volume_io PRIVATE
    NANOVDB_USE_ZIP SOWILO_HAS_OPENVDB=$<BOOL:${SOWILO_ENABLE_OPENVDB}>)
if(SOWILO_ENABLE_OPENVDB)
    target_link_libraries(sowilo_volume_io PRIVATE OpenVDB::openvdb)
    target_compile_definitions(sowilo_volume_io PRIVATE NANOVDB_USE_OPENVDB NANOVDB_USE_TBB)
endif()

add_library(sowilo_mesh_io STATIC obj_loader.cpp ply_loader.cpp)
target_link_libraries(sowilo_mesh_io PUBLIC sowilo_mesh_data)

add_library(sowilo_image_io STATIC pfm_loader.cpp image_loader.cpp)
target_link_libraries(sowilo_image_io PUBLIC sowilo_core PRIVATE sowilo_exr sowilo_stb)
