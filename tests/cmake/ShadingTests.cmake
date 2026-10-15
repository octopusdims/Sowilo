# Camera, material, light and integrator suites
add_executable(sowilo_path_sample_trace_tests path_sample_trace_tests.cpp)
target_link_libraries(sowilo_path_sample_trace_tests PRIVATE sowilo_path_renderer sowilo_scene sowilo_device Runes::Interpreter)
add_test(NAME sowilo.path_sample_trace.interpreter COMMAND sowilo_path_sample_trace_tests interpreter)
add_executable(sowilo_film_response_tests film_response_tests.cpp)
target_link_libraries(sowilo_film_response_tests PRIVATE sowilo_film Runes::Interpreter sowilo_device)
add_executable(sowilo_numerical_diagnostics_tests numerical_diagnostics_tests.cpp)
target_link_libraries(sowilo_numerical_diagnostics_tests PRIVATE sowilo_core sowilo_device Runes::Interpreter)
foreach(suite IN ITEMS camera matte bsdf conductor dielectric coated_diffuse coating diffuse_transmission checker)
    add_executable(sowilo_${suite}_tests ${suite}_tests.cpp)
    target_link_libraries(sowilo_${suite}_tests PRIVATE sowilo_core Runes::Runtime Runes::Interpreter sowilo_device)
endforeach()
add_executable(sowilo_sampling_tests sampling_tests.cpp)
target_link_libraries(sowilo_sampling_tests PRIVATE sowilo_sampler Runes::Interpreter sowilo_device)
add_executable(sowilo_environment_tests environment_tests.cpp)
target_link_libraries(sowilo_environment_tests PRIVATE sowilo_environment Runes::Interpreter sowilo_device)
add_executable(sowilo_area_tests area_tests.cpp)
target_link_libraries(sowilo_area_tests PRIVATE sowilo_lights sowilo_light_sampler sowilo_sampler sowilo_scene Runes::Interpreter
    sowilo_device)
add_executable(sowilo_material_tests material_tests.cpp)
target_link_libraries(sowilo_material_tests PRIVATE sowilo_gpu_materials sowilo_gpu_scene Runes::Interpreter
    sowilo_device)
add_executable(sowilo_texture_graph_tests texture_graph_tests.cpp)
target_link_libraries(sowilo_texture_graph_tests PRIVATE sowilo_gpu_materials sowilo_gpu_scene sowilo_scene
    sowilo_device Runes::Interpreter nlohmann_json::nlohmann_json sowilo_stb)
add_executable(sowilo_surface_mapping_tests surface_mapping_tests.cpp)
target_link_libraries(sowilo_surface_mapping_tests PRIVATE sowilo_gpu_materials sowilo_gpu_scene sowilo_device
    Runes::Interpreter)
add_executable(sowilo_shared_geometry_tests shared_geometry_tests.cpp)
target_link_libraries(sowilo_shared_geometry_tests PRIVATE sowilo_lights sowilo_device Runes::Interpreter)
if(SOWILO_ENABLE_VULKAN OR SOWILO_ENABLE_METAL OR SOWILO_ENABLE_CPU)
    add_executable(sowilo_aov_tests aov_tests.cpp)
    target_link_libraries(sowilo_aov_tests PRIVATE sowilo_aov sowilo_scene sowilo_film_io Runes::Interpreter
        sowilo_device)
    target_compile_definitions(sowilo_aov_tests PRIVATE SOWILO_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
    foreach(suite IN ITEMS mega_path alpha_visibility)
        add_executable(sowilo_${suite}_tests ${suite}_tests.cpp)
        target_link_libraries(sowilo_${suite}_tests PRIVATE sowilo_path_renderer sowilo_scene Runes::Interpreter
            sowilo_device)
    endforeach()
    target_compile_definitions(sowilo_mega_path_tests PRIVATE SOWILO_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
endif()
foreach(suite IN ITEMS film_response numerical_diagnostics camera sampling matte bsdf conductor dielectric
        coated_diffuse coating diffuse_transmission checker environment area material texture_graph
        surface_mapping shared_geometry)
    add_test(NAME sowilo.${suite}.interpreter COMMAND sowilo_${suite}_tests interpreter)
endforeach()
