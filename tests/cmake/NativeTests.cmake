add_test(NAME sowilo.sms_curved.${backend} COMMAND sowilo_manifold_roots_tests ${backend} local)
add_test(NAME sowilo.sms_rough_queue.${backend} COMMAND sowilo_sms_rough_tests ${backend} queue)
add_test(NAME sowilo.sms_mapped_constraints.${backend} COMMAND sowilo_mapping_differential_tests ${backend} walk)
add_test(NAME sowilo.sms_mapped.${backend} COMMAND sowilo_sms_rough_tests ${backend} mapped)
add_test(NAME sowilo.sms_mapped_queue.${backend} COMMAND sowilo_sms_tests ${backend} mapped)
add_test(NAME sowilo.manifold_configuration.${backend} COMMAND sowilo_manifold_configuration_tests ${backend})
add_test(NAME sowilo.display.${backend} COMMAND sowilo_display_tests ${backend})
foreach(suite IN ITEMS film_response camera sampling matte bsdf conductor dielectric coated_diffuse
        coating diffuse_transmission checker environment area material texture_graph surface_mapping
        shared_geometry mapping_differential aov mega_path alpha_visibility manifold manifold_roots sms sms_endpoints sms_solver sms_rough sms_color)
    add_test(NAME sowilo.${suite}.${backend} COMMAND sowilo_${suite}_tests ${backend})
endforeach()
set_tests_properties(sowilo.mega_path.${backend} PROPERTIES TIMEOUT 180)
if(NOT SOWILO_TEST_EXTENDED)
    include(${CMAKE_CURRENT_LIST_DIR}/VolumeQuickTests.cmake)
    return()
endif()

if(backend STREQUAL "vulkan")
    foreach(contract IN ITEMS low-taps endpoint-taps biased)
        sowilo_add_budgeted_test(sowilo.volume_urm_fold_${contract}.vulkan RELEASE_TIMEOUT 600
            COMMAND sowilo_volume_urm_fold_tests vulkan ${contract})
    endforeach()
    foreach(contract IN ITEMS proof functional-rrt functional-urm urm urm-prepared)
        sowilo_add_budgeted_test(sowilo.volume_extinction_capability_${contract}.vulkan RELEASE_TIMEOUT 600
            COMMAND sowilo_volume_extinction_capability_tests vulkan ${contract})
    endforeach()
endif()
foreach(suite IN ITEMS volume_data volume_field volume_material volume_phase volume_traversal
        volume_direct_numeric)
    add_test(NAME sowilo.${suite}.${backend} COMMAND sowilo_${suite}_tests ${backend})
endforeach()
sowilo_add_budgeted_test(sowilo.volume_transport.${backend} RELEASE_TIMEOUT 300
    COMMAND sowilo_volume_transport_tests ${backend} transport)
# These production renderer contracts retain their full checks in
# individual tests, alongside every transport contract below.
foreach(contract IN ITEMS urm_batch_publication sms_urm_publication sms_urm_scattering renders mesh_boundaries absorption_primary)
    sowilo_add_budgeted_test(sowilo.volume_transport_${contract}.${backend} RELEASE_TIMEOUT 300
        COMMAND sowilo_volume_transport_tests ${backend} ${contract})
endforeach()
sowilo_add_budgeted_test(sowilo.volume_light.${backend} RELEASE_TIMEOUT 600
    COMMAND sowilo_volume_light_tests ${backend} core)
# Bound each adapter's original direct core selectors separately.
# The original test names keep rgb; production contracts below remain
# registered once and retain their original arguments and budgets.
foreach(suite IN ITEMS volume_direct)
    foreach(contract IN ITEMS rgb spot zero grid-overlap source degenerate split)
        set(test_name sowilo.${suite}_${contract}.${backend})
        if(contract STREQUAL "rgb")
            set(test_name sowilo.${suite}.${backend})
        endif()
        sowilo_add_budgeted_test(${test_name} RELEASE_TIMEOUT 600
            COMMAND sowilo_${suite}_tests ${backend} ${contract})
    endforeach()
endforeach()
foreach(contract IN ITEMS native-area native-interface native-multisource native-source native-replay-mis
        native-replay-collision)
    set(test_name sowilo.volume_direct_${contract}.${backend})
    if(contract STREQUAL "native-replay-mis")
        set(test_name sowilo.volume_direct_native-replay.${backend})
    elseif(contract STREQUAL "native-replay-collision")
        set(test_name sowilo.volume_direct_native-replay_collision.${backend})
    endif()
    sowilo_add_budgeted_test(${test_name} RELEASE_TIMEOUT 600
        COMMAND sowilo_volume_direct_tests ${backend} ${contract})
endforeach()
foreach(method_case RANGE 0 9)
    set(test_name sowilo.volume_direct_native-methods_${method_case}.${backend})
    if(method_case EQUAL 0)
        set(test_name sowilo.volume_direct_native-methods.${backend})
    endif()
    sowilo_add_budgeted_test(${test_name} RELEASE_TIMEOUT 300
        COMMAND sowilo_volume_direct_tests ${backend} native-methods 32768 ${method_case})
endforeach()
foreach(contract IN ITEMS boundary_thermal_material_proposal native_integration scattering_integration)
    sowilo_add_budgeted_test(sowilo.volume_light_${contract}.${backend} RELEASE_TIMEOUT 300
        COMMAND sowilo_volume_light_tests ${backend} ${contract})
endforeach()
foreach(suite IN ITEMS volume_direction_guide volume_guided_phase volume_aggregate)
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
foreach(contract IN ITEMS residual_tracking poisson_cmf_orders loose_majorant_series
        paper_series_statistics cmf_guiding voxel_aligned_controls urm_physical_endpoints
        marching_common_shift optical_depth_reuse physical_optical_depth_range urm_tail_and_polynomial
        urm_scratch_replay signed_collision_and_emission shadow_roulette paper_control
        hg phase_mixture majorant_violation tracking_contracts
        inactive_regions upload_contract traversal_intervals density_queries
        volume_emission emission_independent_transport)
    set(test_name sowilo.volume_transport_compact_${contract}.${backend})
    sowilo_add_budgeted_test(${test_name} RELEASE_TIMEOUT 600
        COMMAND sowilo_volume_transport_compact_tests ${backend} ${contract})
endforeach()
# Preserve every physical extinction contract and historical test name.
# Keep the original test names for bounds; shadow methods retain
# their original indices, controls, grid modes, seeds and samples.
foreach(suite IN ITEMS volume_extinction)
    foreach(contract IN ITEMS bounds shadows continuation underflow-source replay)
        if(contract STREQUAL "shadows")
            foreach(method_case RANGE 0 11)
                sowilo_add_budgeted_test(sowilo.${suite}_shadows_${method_case}.${backend} RELEASE_TIMEOUT 300
                    COMMAND sowilo_${suite}_tests ${backend} shadows ${method_case})
            endforeach()
            continue()
        endif()
        set(test_name sowilo.${suite}_${contract}.${backend})
        if(contract STREQUAL "bounds")
            set(test_name sowilo.${suite}.${backend})
        endif()
        sowilo_add_budgeted_test(${test_name} RELEASE_TIMEOUT 600
            COMMAND sowilo_${suite}_tests ${backend} ${contract})
    endforeach()
endforeach()
foreach(suite IN ITEMS volume_function volume_function_compact)
    foreach(contract IN ITEMS tiny_proposal sampling_homogeneous sampling_grid sampling_source
            sampling_without_emission sampling_settings sampling_continuous sampling_discontinuous
            phase_position_homogeneous phase_position_grid trilinear_integral trilinear_integral_tiny
            homogeneous_source estimator_guided_sampling functional_parameters
            homogeneous_estimator_extension long_homogeneous_source)
        # Complete and per-configuration invocations use the same runtime implementation.
        # Each parameter configuration retains all six variants and their shared comparisons.
        if(suite STREQUAL "volume_function_compact" AND contract STREQUAL "functional_parameters")
            foreach(parameter_configuration RANGE 0 3)
                set(test_name
                    sowilo.volume_function_compact_functional_parameters_${parameter_configuration}.${backend})
                if(parameter_configuration EQUAL 0)
                    set(test_name sowilo.volume_function_compact_functional_parameters.${backend})
                endif()
                sowilo_add_budgeted_test(${test_name} RELEASE_TIMEOUT 600
                    COMMAND sowilo_volume_function_compact_tests ${backend} ${contract} ${parameter_configuration})
            endforeach()
            continue()
        endif()
        # Complete and per-configuration invocations use the same runtime implementation.
        # Each extension configuration retains the piece0 -> piece1 state and scratch contract.
        if(suite STREQUAL "volume_function_compact" AND contract STREQUAL "homogeneous_estimator_extension")
            foreach(extension_configuration RANGE 0 11)
                set(test_name
                    sowilo.volume_function_compact_homogeneous_estimator_extension_${extension_configuration}.${backend})
                if(extension_configuration EQUAL 0)
                    set(test_name sowilo.volume_function_compact_homogeneous-extension.${backend})
                endif()
                sowilo_add_budgeted_test(${test_name} RELEASE_TIMEOUT 600
                    COMMAND sowilo_volume_function_compact_tests ${backend} ${contract} ${extension_configuration})
            endforeach()
            continue()
        endif()
        # The compact executable repeats these contracts with the same arguments.
        # Per-configuration tests above already cover the two split contracts.
        if(suite STREQUAL "volume_function_compact" OR contract STREQUAL "functional_parameters" OR
                contract STREQUAL "homogeneous_estimator_extension")
            continue()
        endif()
        if(contract STREQUAL "estimator_guided_sampling")
            foreach(guiding_configuration RANGE 0 5)
                set(test_name sowilo.${suite}_estimator_guided_sampling_${guiding_configuration}.${backend})
                if(guiding_configuration EQUAL 0)
                    set(test_name sowilo.${suite}_guiding.${backend})
                endif()
                sowilo_add_budgeted_test(${test_name} RELEASE_TIMEOUT 600
                    COMMAND sowilo_${suite}_tests ${backend} ${contract} ${guiding_configuration})
            endforeach()
            continue()
        endif()
        set(test_name sowilo.${suite}_${contract}.${backend})
        # Retain the five original CTest identities for one exact
        # contract each; the remaining names are new registrations.
        if(contract STREQUAL "tiny_proposal")
            set(test_name sowilo.${suite}.${backend})
        elseif(contract STREQUAL "sampling_settings")
            set(test_name sowilo.${suite}_controls.${backend})
        elseif(contract STREQUAL "phase_position_homogeneous")
            set(test_name sowilo.${suite}_phase-source.${backend})
        elseif(contract STREQUAL "homogeneous_estimator_extension")
            set(test_name sowilo.${suite}_homogeneous-extension.${backend})
        endif()
        sowilo_add_budgeted_test(${test_name} RELEASE_TIMEOUT 600
            COMMAND sowilo_${suite}_tests ${backend} ${contract})
    endforeach()
endforeach()
sowilo_add_budgeted_test(sowilo.volume_guiding_replay.${backend} RELEASE_TIMEOUT 600
    COMMAND sowilo_volume_guiding_replay_tests ${backend} collision-rrt)
sowilo_add_budgeted_test(sowilo.volume_guiding_replay_mis.${backend} RELEASE_TIMEOUT 600
    COMMAND sowilo_volume_guiding_replay_tests ${backend} mis-rrt)
sowilo_add_budgeted_test(sowilo.volume_guiding_replay_functional.${backend} RELEASE_TIMEOUT 600
    COMMAND sowilo_volume_guiding_replay_tests ${backend} functional-urm)
foreach(replay_case IN ITEMS collision-rrt functional-rrt mis-rrt functional-urm)
    sowilo_add_budgeted_test(sowilo.volume_rayleigh_replay_${replay_case}.${backend} RELEASE_TIMEOUT 600
        COMMAND sowilo_volume_guiding_replay_tests ${backend} rayleigh-${replay_case})
endforeach()
sowilo_add_budgeted_test(sowilo.volume_guiding_manifold.${backend} RELEASE_TIMEOUT 600
    COMMAND sowilo_manifold_tests ${backend} volume-guiding)
