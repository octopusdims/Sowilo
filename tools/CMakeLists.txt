add_executable(sowilo_exr_read exr_read.cpp)
target_link_libraries(sowilo_exr_read PRIVATE sowilo_exr)
if(SOWILO_ENABLE_OPENVDB)
    add_executable(sowilo_volume_fixture volume_fixture.cpp)
    target_link_libraries(sowilo_volume_fixture PRIVATE OpenVDB::openvdb)
endif()
add_executable(sowilo_transmittance_queries transmittance_queries.cpp)
target_link_libraries(sowilo_transmittance_queries PRIVATE sowilo_volume_io sowilo_gpu_volumes
    sowilo_film sowilo_device sowilo_nanovdb nlohmann_json::nlohmann_json)
add_executable(sowilo_volume_sampling_moments volume_sampling_moments.cpp)
target_link_libraries(sowilo_volume_sampling_moments PRIVATE sowilo_volume_data sowilo_gpu_volumes
    sowilo_device sowilo_nanovdb nlohmann_json::nlohmann_json)

if(WIN32)
    sowilo_deploy_runtime_dependencies()
endif()
