cmake_minimum_required(VERSION 3.25)
project(SowiloCpuConsumer LANGUAGES CXX)

# Use the same module targets and sources as the full renderer. The production
# entry point returns before any runtime, codec or backend package discovery.
get_filename_component(sowilo_root "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(SOWILO_CPU_DESCRIPTIONS_ONLY ON CACHE BOOL "" FORCE)
add_subdirectory("${sowilo_root}" sowilo)
add_executable(sowilo_cpu_consumer main.cpp)
target_link_libraries(sowilo_cpu_consumer PRIVATE sowilo_field sowilo_geometry
    sowilo_film sowilo_session_state sowilo_texture_program sowilo_images)
enable_testing()
add_test(NAME sowilo.cpu_consumer COMMAND sowilo_cpu_consumer)

add_library(sowilo_cpu_headers OBJECT)
target_link_libraries(sowilo_cpu_headers PRIVATE sowilo_core)
target_include_directories(sowilo_cpu_headers PRIVATE "${sowilo_root}/src/runes/include")
set_target_properties(sowilo_cpu_headers PROPERTIES UNITY_BUILD OFF DISABLE_PRECOMPILE_HEADERS ON)
foreach(header IN ITEMS surface/validation.hpp surface/scattering_types.hpp surface/material_types.hpp
        core/pdf_types.hpp texture/program_types.hpp scene/region_record.hpp light/emitter_record.hpp
        assets/asset_record.hpp field/field_record.hpp medium/material_record.hpp medium/cell_record.hpp
        transport/settings.hpp integrator/settings.hpp
        sampler/sequence/settings.hpp sampler/light/settings.hpp light/selection_input.hpp
        texture/adopt_image.hpp texture/program.hpp texture/image_asset.hpp film/filter.hpp
        medium/validation.hpp medium/material_table.hpp field/field_table.hpp assets/asset_table.hpp
        assets/mesh.hpp renderer/session.hpp medium/cell_table.hpp medium/local_plan.hpp
        medium/support.hpp medium/medium.hpp medium/local_record.hpp medium/interval_bounds.hpp)
    string(REPLACE "/" "_" name "${header}")
    set(source "${CMAKE_CURRENT_BINARY_DIR}/headers/${name}.cpp")
    file(GENERATE OUTPUT "${source}" CONTENT "#include \"${header}\"\n")
    target_sources(sowilo_cpu_headers PRIVATE "${source}")
endforeach()
