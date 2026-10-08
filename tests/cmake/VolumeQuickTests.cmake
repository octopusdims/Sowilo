# Deterministic contracts retain their original inputs, assertions and seeds.
# Expensive estimator/guide combinations remain in SOWILO_TEST_EXTENDED.
# This file is included once for the interpreter and each enabled native backend.
foreach(suite IN ITEMS volume_data volume_field volume_traversal volume_direct_numeric
        volume_aggregate volume_arena volume_direction_guide)
    sowilo_add_budgeted_test(sowilo.${suite}.${backend} RELEASE_TIMEOUT 60
        COMMAND sowilo_${suite}_tests ${backend})
endforeach()
sowilo_add_budgeted_test(sowilo.volume_material_contracts.${backend} RELEASE_TIMEOUT 60
    COMMAND sowilo_volume_material_tests ${backend} contracts)
foreach(contract IN ITEMS poisson_cmf_orders voxel_aligned_controls urm_tail_and_polynomial
        urm_scratch_replay inactive_regions upload_contract traversal_intervals density_queries)
    sowilo_add_budgeted_test(sowilo.volume_transport_${contract}.${backend} RELEASE_TIMEOUT 60
        COMMAND sowilo_volume_transport_tests ${backend} ${contract})
endforeach()
foreach(contract IN ITEMS tiny_proposal trilinear_integral trilinear_integral_tiny)
    sowilo_add_budgeted_test(sowilo.volume_function_${contract}.${backend} RELEASE_TIMEOUT 60
        COMMAND sowilo_volume_function_tests ${backend} ${contract})
endforeach()
foreach(contract IN ITEMS parity overflow geometry query-roles query-cache)
    sowilo_add_budgeted_test(sowilo.volume_runtime_${contract}.${backend} RELEASE_TIMEOUT 60
        COMMAND sowilo_volume_runtime_tests ${backend} ${contract})
endforeach()
if(backend STREQUAL "interpreter")
    sowilo_add_budgeted_test(sowilo.volume_phase_contracts.${backend} RELEASE_TIMEOUT 60
        COMMAND sowilo_volume_phase_tests ${backend} contracts)
    # These formulas and state transitions are cheap on the reference backend;
    # the exhaustive matrix checks their native implementations as well.
    foreach(contract IN ITEMS urm_physical_endpoints tracking_contracts signed_collision_and_emission)
        sowilo_add_budgeted_test(sowilo.volume_transport_${contract}.${backend} RELEASE_TIMEOUT 60
            COMMAND sowilo_volume_transport_tests ${backend} ${contract})
    endforeach()
else()
    foreach(contract IN ITEMS urm_batch_publication renders mesh_boundaries absorption_primary)
        sowilo_add_budgeted_test(sowilo.volume_transport_${contract}.${backend} RELEASE_TIMEOUT 60
            COMMAND sowilo_volume_transport_tests ${backend} ${contract})
    endforeach()
    # Keep native phase statistics, including Rayleigh and overflow, at full size.
    sowilo_add_budgeted_test(sowilo.volume_phase.${backend} RELEASE_TIMEOUT 60
        COMMAND sowilo_volume_phase_tests ${backend})
endif()
