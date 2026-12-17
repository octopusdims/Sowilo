add_test(NAME sowilo.display.${backend} COMMAND sowilo_display_tests ${backend})
add_test(NAME sowilo.light_link_paths.${backend} COMMAND sowilo_mega_path_tests ${backend} links)
set_tests_properties(sowilo.light_link_paths.${backend} PROPERTIES TIMEOUT 180)
add_test(NAME sowilo.principled.${backend} COMMAND sowilo_principled_tests ${backend})
set_tests_properties(sowilo.principled.${backend} PROPERTIES TIMEOUT 120)
add_test(NAME sowilo.texture_expression.${backend} COMMAND sowilo_texture_expression_tests ${backend})
add_test(NAME sowilo.curve_scene.${backend} COMMAND sowilo_curve_scene_tests ${backend})
add_test(NAME sowilo.layered.${backend} COMMAND sowilo_layered_tests ${backend})
set_tests_properties(sowilo.layered.${backend} PROPERTIES TIMEOUT 600)
add_test(NAME sowilo.film_statistics.${backend} COMMAND sowilo_film_statistics_tests ${backend})
add_test(NAME sowilo.path_sample_trace.${backend} COMMAND sowilo_path_sample_trace_tests ${backend})
add_test(NAME sowilo.spectral.${backend} COMMAND sowilo_spectral_tests ${backend})
add_test(NAME sowilo.material_spectral.${backend} COMMAND sowilo_material_tests ${backend} spectral)
add_test(NAME sowilo.spectral_path.${backend} COMMAND sowilo_spectral_path_tests ${backend})
set_tests_properties(sowilo.spectral_path.${backend} PROPERTIES TIMEOUT 180)
sowilo_add_budgeted_test(sowilo.spectral_volume.${backend} RELEASE_TIMEOUT 180
    COMMAND sowilo_spectral_volume_tests ${backend})
sowilo_add_budgeted_test(sowilo.spectral_grid_density.${backend} RELEASE_TIMEOUT 180
    COMMAND sowilo_spectral_grid_tests ${backend} density)
sowilo_add_budgeted_test(sowilo.spectral_grid_fields.${backend} RELEASE_TIMEOUT 180
    COMMAND sowilo_spectral_grid_tests ${backend} fields)
sowilo_add_budgeted_test(sowilo.spectral_grid_thermal.${backend} RELEASE_TIMEOUT 180
    COMMAND sowilo_spectral_grid_tests ${backend} thermal)
sowilo_add_budgeted_test(sowilo.spectral_grid_path.${backend} RELEASE_TIMEOUT 300
    COMMAND sowilo_spectral_path_tests ${backend} spatial)
add_test(NAME sowilo.compiler_reuse.${backend} COMMAND sowilo_compiler_reuse_tests ${backend})
add_test(NAME sowilo.material_candidates.${backend} COMMAND sowilo_material_tests ${backend} candidates)
foreach(suite IN ITEMS film_response numerical_diagnostics camera sampling matte bsdf conductor dielectric coated_diffuse
        coating diffuse_transmission checker environment area material texture_graph surface_mapping
        shared_geometry aov mega_path alpha_visibility manifold)
    add_test(NAME sowilo.${suite}.${backend} COMMAND sowilo_${suite}_tests ${backend})
endforeach()
set_tests_properties(sowilo.mega_path.${backend} PROPERTIES TIMEOUT 180)
if(NOT SOWILO_TEST_EXTENDED)
    include(${CMAKE_CURRENT_LIST_DIR}/VolumeQuickTests.cmake)
    return()
endif()

foreach(suite IN ITEMS volume_data volume_field volume_material volume_phase volume_traversal)
    add_test(NAME sowilo.${suite}.${backend} COMMAND sowilo_${suite}_tests ${backend})
endforeach()
sowilo_add_budgeted_test(sowilo.volume_transport.${backend} RELEASE_TIMEOUT 300
    COMMAND sowilo_volume_transport_tests ${backend} transport)
# These production renderer contracts retain their full checks in
# individual tests, alongside every transport contract below.
foreach(contract IN ITEMS renders mesh_boundaries absorption_primary)
    sowilo_add_budgeted_test(sowilo.volume_transport_${contract}.${backend} RELEASE_TIMEOUT 300
        COMMAND sowilo_volume_transport_tests ${backend} ${contract})
endforeach()
sowilo_add_budgeted_test(sowilo.volume_light.${backend} RELEASE_TIMEOUT 600
    COMMAND sowilo_volume_light_tests ${backend} core)
foreach(contract IN ITEMS boundary_thermal_material_proposal native_integration scattering_integration direct_volume_scattering)
    sowilo_add_budgeted_test(sowilo.volume_light_${contract}.${backend} RELEASE_TIMEOUT 300
        COMMAND sowilo_volume_light_tests ${backend} ${contract})
endforeach()
foreach(suite IN ITEMS volume_aggregate)
    add_test(NAME sowilo.${suite}.${backend} COMMAND sowilo_${suite}_tests ${backend})
    set_tests_properties(sowilo.${suite}.${backend} PROPERTIES TIMEOUT 400)
endforeach()
add_test(NAME sowilo.volume_arena.${backend} COMMAND sowilo_volume_arena_tests ${backend} original)
set_tests_properties(sowilo.volume_arena.${backend} PROPERTIES TIMEOUT 400)
foreach(contract IN ITEMS field-opcodes-color-single field-opcodes-color-dual field-opcodes-scalar
        field-capacity-2 field-capacity-7 field-capacity-64)
    sowilo_add_budgeted_test(sowilo.volume_arena_${contract}.${backend} RELEASE_TIMEOUT 400
        COMMAND sowilo_volume_arena_tests ${backend} ${contract})
endforeach()
# Keep independent runtime contracts bounded and individually visible.
# The parity contract keeps the original native test name.
foreach(contract IN ITEMS phase-capabilities-cached phase-capabilities-overflow phase-capabilities-dual
        region-capacity-1 region-capacity-7 region-capacity-64 region-capacity-96
        overflow-capabilities-7 overflow-capabilities-64 overflow-capabilities-96
        parity overflow constant scaling large-thin emitter phase geometry cursor-ownership query-roles
        query-cache query-cache-overflow)
    if(contract STREQUAL "phase")
        foreach(phase_case RANGE 0 6)
            set(test_name sowilo.volume_runtime_phase_${phase_case}.${backend})
            if(phase_case EQUAL 0)
                set(test_name sowilo.volume_runtime_phase.${backend})
            endif()
            sowilo_add_budgeted_test(${test_name} RELEASE_TIMEOUT 400
                COMMAND sowilo_volume_runtime_tests ${backend} phase ${phase_case})
        endforeach()
        continue()
    endif()
    set(test_name sowilo.volume_runtime_${contract}.${backend})
    if(contract STREQUAL "parity")
        set(test_name sowilo.volume_runtime.${backend})
    endif()
    sowilo_add_budgeted_test(${test_name} RELEASE_TIMEOUT 400
        COMMAND sowilo_volume_runtime_tests ${backend} ${contract})
endforeach()
# Every original transport core case remains individually registered
# under its historical compact name, with the same workload and timeout.
foreach(contract IN ITEMS stratified_distance residual_tracking signed_collision_and_emission shadow_roulette paper_control
        hg phase_mixture majorant_violation tracking_contracts inactive_regions upload_contract
        traversal_intervals density_queries volume_emission emission_independent_transport)
    set(test_name sowilo.volume_transport_compact_${contract}.${backend})
    sowilo_add_budgeted_test(${test_name} RELEASE_TIMEOUT 600
        COMMAND sowilo_volume_transport_compact_tests ${backend} ${contract})
endforeach()
