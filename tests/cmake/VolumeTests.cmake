# The descriptor uploader and DSL oracle are test-only. Production consumers
# see only runtime tables and the CPU region/emission planners.
add_library(sowilo_volume_reference STATIC reference/volumes.cpp
    reference/emitter_distribution.cpp reference/field_sampling.cpp)
target_include_directories(sowilo_volume_reference PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(sowilo_volume_reference PUBLIC sowilo_volume_assembly PRIVATE sowilo_volume_data)

# Keep the migrated table and query headers self-contained without inheriting
# NanoVDB/OpenVDB include directories from scene assembly or test consumers.
set(volume_headers
    core/pdf_types.hpp
    core/pdf.hpp
    surface/scattering_types.hpp
    surface/scattering.hpp
    surface/bsdf.hpp
    light/analytic_sampling.hpp
    film/filter_evaluation.hpp
    film/device_film.hpp
    sampler/sequence/sampler.hpp
    sampler/light/selection.hpp
    sampler/filter/sampling.hpp
    light/prepare_lights.hpp
    texture/resources.hpp
    texture/upload_textures.hpp
    surface/prepare_materials.hpp
    phasefunction/distribution.hpp
    phasefunction/model.hpp
    phasefunction/phase.hpp
    phasefunction/coating_hg.hpp
    phasefunction/phase_closure.hpp
    integrator/direct_lighting.hpp
    geometry/resources.hpp
    geometry/ray_query.hpp
    surface/material_resources.hpp
    surface/emission_resources.hpp
    light/light_sample_reference.hpp
    light/light_set.hpp
    texture/image_resources.hpp
    texture/upload_images.hpp
    renderer/resources.hpp
    renderer/path_renderer.hpp
    scene/aggregate.hpp
    scene/volume_tables.hpp
    scene/volume_resources.hpp
    scene/placed_volume.hpp
    scene/region.hpp
    scene/region_plan.hpp
    scene/region_record.hpp
    scene/volumes_runtime.hpp
    scene/volume_arena.hpp
    scene/volume_table_cursor.hpp
    light/emitter_table.hpp
    field/table_view.hpp
    field/field_record.hpp
    field/upload_fields.hpp
    field/field_runtime.hpp
    medium/control_cell.hpp
    transport/interval.hpp
    transport/traversal.hpp
    medium/data_view.hpp
    medium/material_record.hpp
    medium/upload_programs.hpp
    medium/density_runtime.hpp
    medium/material_runtime.hpp
    medium/extinction_interval.hpp
    medium/interval_bounds.hpp)
file(GLOB scene_query_headers CONFIGURE_DEPENDS RELATIVE "${PROJECT_SOURCE_DIR}/src"
    "${PROJECT_SOURCE_DIR}/src/scene/query/*.hpp")
list(APPEND volume_headers ${scene_query_headers})
add_library(sowilo_scene_volume_headers OBJECT)
set_target_properties(sowilo_scene_volume_headers PROPERTIES UNITY_BUILD OFF DISABLE_PRECOMPILE_HEADERS ON)
target_link_libraries(sowilo_scene_volume_headers PRIVATE sowilo_core Runes::Runtime)
foreach(header IN LISTS volume_headers)
    string(REPLACE "/" "_" header_name "${header}")
    set(header_check "${PROJECT_BINARY_DIR}/generated/scene_volume_headers/${header_name}.cpp")
    file(GENERATE OUTPUT "${header_check}" CONTENT "#include \"${header}\"\n")
    target_sources(sowilo_scene_volume_headers PRIVATE "${header_check}")
endforeach()

# Volume suites
add_executable(sowilo_volume_data_tests volume_data_tests.cpp)
target_link_libraries(sowilo_volume_data_tests PRIVATE sowilo_medium sowilo_volume_io sowilo_nanovdb sowilo_device
    Runes::Interpreter ZLIB::ZLIB)
target_compile_definitions(sowilo_volume_data_tests PRIVATE
    NANOVDB_USE_ZIP SOWILO_HAS_OPENVDB=$<BOOL:${SOWILO_ENABLE_OPENVDB}>)
if(SOWILO_ENABLE_OPENVDB)
    target_link_libraries(sowilo_volume_data_tests PRIVATE OpenVDB::openvdb)
    target_compile_definitions(sowilo_volume_data_tests PRIVATE NANOVDB_USE_OPENVDB NANOVDB_USE_TBB)
endif()
add_executable(sowilo_volume_field_tests volume_field_tests.cpp)
target_link_libraries(sowilo_volume_field_tests PRIVATE sowilo_volume_io sowilo_volume_assembly sowilo_nanovdb
    sowilo_device Runes::Interpreter ZLIB::ZLIB)
target_compile_definitions(sowilo_volume_field_tests PRIVATE
    NANOVDB_USE_ZIP SOWILO_HAS_OPENVDB=$<BOOL:${SOWILO_ENABLE_OPENVDB}>)
if(SOWILO_ENABLE_OPENVDB)
    target_link_libraries(sowilo_volume_field_tests PRIVATE OpenVDB::openvdb)
endif()
foreach(suite IN ITEMS volume_material volume_phase volume_traversal volume_aggregate volume_arena volume_runtime)
    add_executable(sowilo_${suite}_tests ${suite}_tests.cpp)
    target_link_libraries(sowilo_${suite}_tests PRIVATE sowilo_volume_assembly sowilo_volume_data sowilo_nanovdb
        sowilo_device Runes::Interpreter)
endforeach()
foreach(suite IN ITEMS volume_transport volume_light)
    add_executable(sowilo_${suite}_tests ${suite}_tests.cpp)
    target_link_libraries(sowilo_${suite}_tests PRIVATE sowilo_path_renderer sowilo_scene sowilo_nanovdb
        sowilo_device Runes::Interpreter)
endforeach()
foreach(suite IN ITEMS volume_field volume_material volume_phase volume_transport
        volume_traversal volume_light volume_runtime)
    target_link_libraries(sowilo_${suite}_tests PRIVATE sowilo_volume_reference)
endforeach()
# Preserve buildable compact targets and executable names while compiling
# each runtime-only suite once. An ALIAS is not a command-line build target.
foreach(suite IN ITEMS volume_transport volume_light)
    set(test_target sowilo_${suite}_tests)
    get_target_property(test_sources ${test_target} SOURCES)
    get_target_property(test_libraries ${test_target} LINK_LIBRARIES)
    add_library(sowilo_${suite}_test_objects OBJECT ${test_sources})
    target_link_libraries(sowilo_${suite}_test_objects PRIVATE ${test_libraries})
    set_property(TARGET ${test_target} PROPERTY SOURCES
        "$<TARGET_OBJECTS:sowilo_${suite}_test_objects>")
    add_executable(sowilo_${suite}_compact_tests
        $<TARGET_OBJECTS:sowilo_${suite}_test_objects>)
    target_link_libraries(sowilo_${suite}_compact_tests PRIVATE ${test_libraries})
endforeach()
if(SOWILO_TEST_EXTENDED)
    foreach(suite IN ITEMS volume_data volume_field volume_material volume_phase volume_transport
            volume_traversal volume_light volume_aggregate
            volume_arena volume_runtime)
        add_test(NAME sowilo.${suite}.interpreter COMMAND sowilo_${suite}_tests interpreter)
    endforeach()
else()
    set(backend interpreter)
    include(${CMAKE_CURRENT_LIST_DIR}/VolumeQuickTests.cmake)
    unset(backend)
endif()
