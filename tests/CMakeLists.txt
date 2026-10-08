find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(python "${Python3_EXECUTABLE}" -B)

# Debug builds receive twice the Release budget.
function(sowilo_add_budgeted_test name)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "RELEASE_TIMEOUT" "COMMAND")
    math(EXPR debug_timeout "2 * ${arg_RELEASE_TIMEOUT}")
    add_test(NAME ${name} COMMAND ${arg_COMMAND})
    set_tests_properties(${name} PROPERTIES TIMEOUT "$<IF:$<CONFIG:Debug>,${debug_timeout},${arg_RELEASE_TIMEOUT}>")
endfunction()

# The descriptor uploader and DSL oracle are test-only. Production consumers
# see only runtime tables and the CPU region/emission planners.
add_library(sowilo_volume_reference STATIC reference/gpu_volumes.cpp
    reference/emitter_distribution.cpp reference/field_sampling.cpp)
target_include_directories(sowilo_volume_reference PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(sowilo_volume_reference PUBLIC sowilo_gpu_volumes PRIVATE sowilo_volume_data)
# Each public volume header must compile without another header preceding it
# or NanoVDB/OpenVDB include directories leaking in from a scene consumer.
add_library(sowilo_volume_headers OBJECT)
target_link_libraries(sowilo_volume_headers PRIVATE sowilo_core Runes::Runtime)
file(GLOB_RECURSE volume_headers CONFIGURE_DEPENDS RELATIVE "${PROJECT_SOURCE_DIR}/src"
    "${PROJECT_SOURCE_DIR}/src/volume/*.hpp")
foreach(header IN LISTS volume_headers)
    string(REGEX REPLACE "\\.hpp$" "" header_name "${header}")
    string(REPLACE "/" "_" header_name "${header_name}")
    set(header_check "${PROJECT_BINARY_DIR}/generated/volume_headers/${header_name}.cpp")
    file(GENERATE OUTPUT "${header_check}" CONTENT "#include \"${header}\"\n")
    target_sources(sowilo_volume_headers PRIVATE "${header_check}")
endforeach()

# Volume suites
add_executable(sowilo_volume_data_tests volume_data_tests.cpp)
target_link_libraries(sowilo_volume_data_tests PRIVATE sowilo_volume_io sowilo_nanovdb sowilo_device
    Runes::Interpreter ZLIB::ZLIB)
target_compile_definitions(sowilo_volume_data_tests PRIVATE
    NANOVDB_USE_ZIP SOWILO_HAS_OPENVDB=$<BOOL:${SOWILO_ENABLE_OPENVDB}>)
if(SOWILO_ENABLE_OPENVDB)
    target_link_libraries(sowilo_volume_data_tests PRIVATE OpenVDB::openvdb)
    target_compile_definitions(sowilo_volume_data_tests PRIVATE NANOVDB_USE_OPENVDB NANOVDB_USE_TBB)
endif()
add_executable(sowilo_volume_field_tests volume_field_tests.cpp)
target_link_libraries(sowilo_volume_field_tests PRIVATE sowilo_volume_io sowilo_gpu_volumes sowilo_nanovdb
    sowilo_device Runes::Interpreter ZLIB::ZLIB)
target_compile_definitions(sowilo_volume_field_tests PRIVATE
    NANOVDB_USE_ZIP SOWILO_HAS_OPENVDB=$<BOOL:${SOWILO_ENABLE_OPENVDB}>)
if(SOWILO_ENABLE_OPENVDB)
    target_link_libraries(sowilo_volume_field_tests PRIVATE OpenVDB::openvdb)
endif()
# volume_urm_fold holds one frozen pre-fold reference and the actual production
# URM entry. It and volume_extinction_capability link the Interpreter for
# test_device, but register only focused Vulkan checks.
foreach(suite IN ITEMS volume_material volume_phase volume_extinction volume_urm_fold
        volume_extinction_capability volume_traversal volume_function volume_aggregate volume_arena volume_runtime)
    add_executable(sowilo_${suite}_tests ${suite}_tests.cpp)
    target_link_libraries(sowilo_${suite}_tests PRIVATE sowilo_gpu_volumes sowilo_volume_data sowilo_nanovdb
        sowilo_device Runes::Interpreter)
endforeach()
foreach(suite IN ITEMS volume_transport volume_direct volume_light)
    add_executable(sowilo_${suite}_tests ${suite}_tests.cpp)
    target_link_libraries(sowilo_${suite}_tests PRIVATE sowilo_integrator sowilo_scene sowilo_nanovdb
        sowilo_device Runes::Interpreter)
endforeach()
add_executable(sowilo_volume_direct_numeric_tests volume_direct_numeric_tests.cpp)
target_link_libraries(sowilo_volume_direct_numeric_tests PRIVATE sowilo_gpu_volumes sowilo_volume_data
    sowilo_device Runes::Interpreter)
foreach(suite IN ITEMS volume_field volume_material volume_phase volume_extinction volume_transport
        volume_traversal volume_direct_numeric volume_light volume_runtime)
    target_link_libraries(sowilo_${suite}_tests PRIVATE sowilo_volume_reference)
endforeach()
# Preserve buildable compact targets and executable names while compiling
# each runtime-only suite once. An ALIAS is not a command-line build target.
foreach(suite IN ITEMS volume_extinction volume_transport volume_direct volume_function volume_light)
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
add_executable(sowilo_volume_direct_strategy_tests volume_direct_strategy_tests.cpp)
target_link_libraries(sowilo_volume_direct_strategy_tests PRIVATE sowilo_volume_guiding sowilo_volume_data
    sowilo_nanovdb)
foreach(suite IN ITEMS volume_direction_guide volume_guided_phase)
    add_executable(sowilo_${suite}_tests ${suite}_tests.cpp)
    target_link_libraries(sowilo_${suite}_tests PRIVATE sowilo_volume_guiding sowilo_gpu_volumes
        sowilo_volume_data sowilo_nanovdb sowilo_device Runes::Interpreter)
endforeach()
if(SOWILO_ENABLE_VULKAN)
    add_executable(sowilo_volume_guiding_replay_tests volume_guiding_replay_tests.cpp)
    target_link_libraries(sowilo_volume_guiding_replay_tests PRIVATE
        sowilo_integrator sowilo_scene sowilo_nanovdb sowilo_device Runes::Interpreter)
endif()

foreach(suite IN ITEMS volume_data volume_field volume_material volume_phase volume_extinction volume_transport
        volume_traversal volume_direct volume_direct_numeric volume_function volume_light volume_aggregate
        volume_arena volume_runtime)
    add_test(NAME sowilo.${suite}.interpreter COMMAND sowilo_${suite}_tests interpreter)
endforeach()
add_test(NAME sowilo.volume_direct_strategy COMMAND sowilo_volume_direct_strategy_tests)
foreach(suite IN ITEMS volume_direction_guide volume_guided_phase)
    add_test(NAME sowilo.${suite}.interpreter COMMAND sowilo_${suite}_tests interpreter)
endforeach()

# Application, film and script suites
foreach(suite IN ITEMS texture_encoding mip_rows)
    add_executable(sowilo_${suite}_tests ${suite}_tests.cpp)
    target_link_libraries(sowilo_${suite}_tests PRIVATE sowilo_core)
    add_test(NAME sowilo.${suite} COMMAND sowilo_${suite}_tests)
endforeach()
add_test(NAME sowilo.exr.color COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/exr_color_tests.py
    $<TARGET_FILE:sowilo_exr_read>)
add_test(NAME sowilo.exr.comparison COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/exr_comparison_tests.py)
add_test(NAME sowilo.baseline.contract COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/render_baseline_tests.py)
add_test(NAME sowilo.benchmark.backend COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/benchmark_backend_tests.py)
add_test(NAME sowilo.benchmark.volume_guiding COMMAND ${python}
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmark_volume_guiding_tests.py)
add_executable(sowilo_display_tests display_tests.cpp)
target_link_libraries(sowilo_display_tests PRIVATE sowilo_display sowilo_device Runes::Interpreter)
add_test(NAME sowilo.display.interpreter COMMAND sowilo_display_tests interpreter)
add_executable(sowilo_device_tests device_tests.cpp)
target_link_libraries(sowilo_device_tests PRIVATE sowilo_device Runes::Interpreter)
add_test(NAME sowilo.device COMMAND sowilo_device_tests)
add_executable(sowilo_render_session_tests render_session_tests.cpp)
target_link_libraries(sowilo_render_session_tests PRIVATE sowilo_render_session)
add_test(NAME sowilo.render_session COMMAND sowilo_render_session_tests)
add_executable(sowilo_output_plan_tests output_plan_tests.cpp)
target_link_libraries(sowilo_output_plan_tests PRIVATE sowilo_output_plan)
add_test(NAME sowilo.output_plan COMMAND sowilo_output_plan_tests)
add_executable(sowilo_options_tests options_tests.cpp)
target_link_libraries(sowilo_options_tests PRIVATE sowilo_options sowilo_output_plan)
add_test(NAME sowilo.options COMMAND sowilo_options_tests)
add_executable(sowilo_app_support_tests app_support_tests.cpp)
target_link_libraries(sowilo_app_support_tests PRIVATE sowilo_app_support)
add_test(NAME sowilo.app_support COMMAND sowilo_app_support_tests)
add_executable(sowilo_render_record_tests render_record_tests.cpp)
target_link_libraries(sowilo_render_record_tests PRIVATE sowilo_render_record Runes::Core)
add_test(NAME sowilo.render_record COMMAND sowilo_render_record_tests)
add_executable(sowilo_preview_tests preview_tests.cpp)
target_link_libraries(sowilo_preview_tests PRIVATE sowilo_preview sowilo_device)
if(SOWILO_BUILD_PREVIEW AND SOWILO_ENABLE_METAL AND APPLE)
    target_compile_definitions(sowilo_preview_tests PRIVATE SOWILO_TEST_PREVIEW_METAL=1)
elseif(SOWILO_BUILD_PREVIEW AND SOWILO_ENABLE_VULKAN AND NOT APPLE)
    target_compile_definitions(sowilo_preview_tests PRIVATE SOWILO_TEST_PREVIEW_VULKAN=1)
endif()
add_test(NAME sowilo.preview COMMAND sowilo_preview_tests)
set_tests_properties(sowilo.preview PROPERTIES TIMEOUT 15
    FAIL_REGULAR_EXPRESSION "Vulkan validation error:|SYNC-HAZARD")
add_test(NAME sowilo.geometry.obj_repair COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/obj_repair_tests.py)
add_executable(sowilo_scene_tests scene_tests.cpp)
target_link_libraries(sowilo_scene_tests PRIVATE sowilo_scene nlohmann_json::nlohmann_json sowilo_stb sowilo_exr
    sowilo_nanovdb ZLIB::ZLIB)
target_compile_definitions(sowilo_scene_tests PRIVATE SOWILO_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
add_test(NAME sowilo.scene COMMAND sowilo_scene_tests)
add_executable(sowilo_ply_tests ply_tests.cpp)
target_link_libraries(sowilo_ply_tests PRIVATE sowilo_scene nlohmann_json::nlohmann_json)
target_compile_definitions(sowilo_ply_tests PRIVATE SOWILO_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
add_test(NAME sowilo.ply COMMAND sowilo_ply_tests)
add_executable(sowilo_film_tests film_tests.cpp image_decode.cpp)
target_link_libraries(sowilo_film_tests PRIVATE sowilo_film sowilo_exr sowilo_stb)
add_test(NAME sowilo.film COMMAND sowilo_film_tests)

# Camera, material, light and integrator suites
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
target_link_libraries(sowilo_area_tests PRIVATE sowilo_lights sowilo_sampler sowilo_scene Runes::Interpreter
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
if(SOWILO_ENABLE_VULKAN OR SOWILO_ENABLE_METAL)
    add_executable(sowilo_aov_tests aov_tests.cpp)
    target_link_libraries(sowilo_aov_tests PRIVATE sowilo_aov sowilo_scene sowilo_film Runes::Interpreter
        sowilo_device)
    target_compile_definitions(sowilo_aov_tests PRIVATE SOWILO_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
    foreach(suite IN ITEMS mega_path alpha_visibility manifold manifold_roots)
        add_executable(sowilo_${suite}_tests ${suite}_tests.cpp)
        target_link_libraries(sowilo_${suite}_tests PRIVATE sowilo_integrator sowilo_scene Runes::Interpreter
            sowilo_device)
    endforeach()
    target_compile_definitions(sowilo_mega_path_tests PRIVATE SOWILO_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
endif()
foreach(suite IN ITEMS film_response numerical_diagnostics camera sampling matte bsdf conductor dielectric
        coated_diffuse coating diffuse_transmission checker environment area material texture_graph
        surface_mapping shared_geometry)
    add_test(NAME sowilo.${suite}.interpreter COMMAND sowilo_${suite}_tests interpreter)
endforeach()

# Native backend suites
foreach(backend IN ITEMS vulkan metal)
    string(TOUPPER "${backend}" backend_option)
    if(NOT SOWILO_ENABLE_${backend_option})
        continue()
    endif()
    add_test(NAME sowilo.display.${backend} COMMAND sowilo_display_tests ${backend})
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
            volume_direct_numeric film_response camera sampling matte bsdf conductor dielectric coated_diffuse
            coating diffuse_transmission checker environment area material texture_graph surface_mapping
            shared_geometry aov mega_path alpha_visibility manifold manifold_roots)
        add_test(NAME sowilo.${suite}.${backend} COMMAND sowilo_${suite}_tests ${backend})
    endforeach()
    sowilo_add_budgeted_test(sowilo.volume_transport.${backend} RELEASE_TIMEOUT 300
        COMMAND sowilo_volume_transport_tests ${backend} transport)
    # These production renderer contracts retain their full checks in
    # individual tests, alongside every transport contract below.
    foreach(contract IN ITEMS urm_batch_publication renders mesh_boundaries absorption_primary)
        sowilo_add_budgeted_test(sowilo.volume_transport_${contract}.${backend} RELEASE_TIMEOUT 300
            COMMAND sowilo_volume_transport_tests ${backend} ${contract})
    endforeach()
    sowilo_add_budgeted_test(sowilo.volume_light.${backend} RELEASE_TIMEOUT 600
        COMMAND sowilo_volume_light_tests ${backend} core)
    # Bound each adapter's original direct core selectors separately.
    # The original test names keep rgb; production contracts below remain
    # registered once and retain their original arguments and budgets.
    foreach(suite IN ITEMS volume_direct volume_direct_compact)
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
    set_tests_properties(sowilo.mega_path.${backend} PROPERTIES TIMEOUT 180)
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
    sowilo_add_budgeted_test(sowilo.volume_light_compact.${backend} RELEASE_TIMEOUT 600
        COMMAND sowilo_volume_light_compact_tests ${backend} core)
    # Every original transport core case remains individually registered
    # under its historical compact name, with the same workload and timeout.
    foreach(contract IN ITEMS transport residual_tracking poisson_cmf_orders loose_majorant_series
            paper_series_statistics cmf_guiding voxel_aligned_controls urm_physical_endpoints
            marching_common_shift optical_depth_reuse physical_optical_depth_range urm_tail_and_polynomial
            urm_scratch_replay signed_collision_and_emission shadow_roulette paper_control
            hg phase_mixture majorant_violation tracking_contracts
            inactive_regions upload_contract traversal_intervals density_queries
            volume_emission emission_independent_transport)
        set(test_name sowilo.volume_transport_compact_${contract}.${backend})
        if(contract STREQUAL "transport")
            set(test_name sowilo.volume_transport_compact.${backend})
        endif()
        sowilo_add_budgeted_test(${test_name} RELEASE_TIMEOUT 600
            COMMAND sowilo_volume_transport_compact_tests ${backend} ${contract})
    endforeach()
    # Preserve every physical extinction contract and historical test name.
    # Keep the original test names for bounds; shadow methods retain
    # their original indices, controls, grid modes, seeds and samples.
    foreach(suite IN ITEMS volume_extinction volume_extinction_compact)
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
    if(backend STREQUAL "vulkan")
        sowilo_add_budgeted_test(sowilo.volume_guiding_replay.vulkan RELEASE_TIMEOUT 600
            COMMAND sowilo_volume_guiding_replay_tests vulkan collision-rrt)
        sowilo_add_budgeted_test(sowilo.volume_guiding_replay_mis.vulkan RELEASE_TIMEOUT 600
            COMMAND sowilo_volume_guiding_replay_tests vulkan mis-rrt)
        sowilo_add_budgeted_test(sowilo.volume_guiding_replay_functional.vulkan RELEASE_TIMEOUT 600
            COMMAND sowilo_volume_guiding_replay_tests vulkan functional-urm)
        foreach(replay_case IN ITEMS collision-rrt functional-rrt mis-rrt functional-urm)
            sowilo_add_budgeted_test(sowilo.volume_rayleigh_replay_${replay_case}.vulkan RELEASE_TIMEOUT 600
                COMMAND sowilo_volume_guiding_replay_tests vulkan rayleigh-${replay_case})
        endforeach()
        sowilo_add_budgeted_test(sowilo.volume_guiding_manifold.vulkan RELEASE_TIMEOUT 600
            COMMAND sowilo_manifold_tests vulkan volume-guiding)
    endif()

    set(cli_preview_argument)
    set(cli_preview_option)
    if(SOWILO_BUILD_PREVIEW AND
       ((backend STREQUAL "vulkan" AND NOT APPLE) OR
        (backend STREQUAL "metal" AND APPLE)))
        set(cli_preview_argument preview)
        set(cli_preview_option --preview)
    endif()
    add_test(NAME sowilo.cli.render.${backend} COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/cli_render_tests.py
        $<TARGET_FILE:sowilo> ${PROJECT_SOURCE_DIR}/scenes/cornell_box/scene.json ${backend} ${cli_preview_argument})
    set_tests_properties(sowilo.cli.render.${backend} PROPERTIES TIMEOUT 400)
    if(SOWILO_ENABLE_OPENVDB)
        # Keep the complete CLI render comparisons in one process.
        # Six renders, plus two preview renders when requested; every
        # child process and the whole script have explicit deadlines.
        set(volume_cli_max_renders 6)
        if(cli_preview_argument)
            set(volume_cli_max_renders 8)
        endif()
        math(EXPR volume_cli_timeout "${volume_cli_max_renders} * 150 + 30 + 30 + 30")
        sowilo_add_budgeted_test(sowilo.volume_cli.${backend} RELEASE_TIMEOUT ${volume_cli_timeout}
            COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/volume_cli_tests.py $<TARGET_FILE:sowilo>
            $<TARGET_FILE:sowilo_volume_fixture> ${PROJECT_SOURCE_DIR}/scenes/volumes/smoke.json
            ${backend} ${cli_preview_argument}
            --process-seconds "$<IF:$<CONFIG:Debug>,300,150>"
            --fixture-seconds "$<IF:$<CONFIG:Debug>,60,30>"
            --margin-seconds "$<IF:$<CONFIG:Debug>,60,30>")
        sowilo_add_budgeted_test(sowilo.volume_material_cli.${backend} RELEASE_TIMEOUT 1520
            COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/volume_material_cli_tests.py $<TARGET_FILE:sowilo>
            $<TARGET_FILE:sowilo_volume_fixture> ${PROJECT_SOURCE_DIR}/scenes/volumes/spatial-smoke.json
            ${backend} ${cli_preview_option}
            --render-timeout-seconds "$<IF:$<CONFIG:Debug>,360,180>"
            --fixture-timeout-seconds "$<IF:$<CONFIG:Debug>,60,30>"
            --total-timeout-seconds "$<IF:$<CONFIG:Debug>,3000,1500>")
        set(coefficient_cli_renders_per_scene 9)
        if(cli_preview_option)
            set(coefficient_cli_renders_per_scene 13)
        endif()
        # Two complete scenes, measured 210s per-render bound, scene
        # margins, one fixture, total margin, then 60s CTest overhead.
        math(EXPR coefficient_cli_timeout
            "2 * ${coefficient_cli_renders_per_scene} * 210 + 2 * 60 + 60 + 60 + 60")
        sowilo_add_budgeted_test(sowilo.volume_coefficient_cli.${backend} RELEASE_TIMEOUT ${coefficient_cli_timeout}
            COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/volume_coefficient_cli_tests.py $<TARGET_FILE:sowilo>
            $<TARGET_FILE:sowilo_volume_fixture> ${PROJECT_SOURCE_DIR}/scenes/volumes/spatial-extinction.json
            ${PROJECT_SOURCE_DIR}/scenes/volumes/dual-hg-smoke.json
            ${backend} ${cli_preview_option}
            --render-timeout-seconds "$<IF:$<CONFIG:Debug>,420,210>"
            --fixture-timeout-seconds "$<IF:$<CONFIG:Debug>,120,60>"
            --scene-margin-seconds "$<IF:$<CONFIG:Debug>,120,60>"
            --total-margin-seconds "$<IF:$<CONFIG:Debug>,120,60>"
            --output-directory "${PROJECT_BINARY_DIR}/volume-coefficient-cli-${backend}-$<CONFIG>")
    endif()
    if(backend STREQUAL "vulkan")
        add_test(NAME sowilo.volume_guiding_cli.vulkan COMMAND ${python}
            ${CMAKE_CURRENT_SOURCE_DIR}/volume_guiding_cli_tests.py $<TARGET_FILE:sowilo> vulkan ${cli_preview_option}
            --output-directory "${PROJECT_BINARY_DIR}/volume-guiding-cli-vulkan-$<CONFIG>")
        set_tests_properties(sowilo.volume_guiding_cli.vulkan PROPERTIES TIMEOUT 1800)
        foreach(rayleigh_case IN ITEMS collision-rrt functional-rrt mis-rrt functional-urm)
            set(test_name sowilo.volume_rayleigh_cli_${rayleigh_case}.vulkan)
            add_test(NAME ${test_name} COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/volume_rayleigh_cli_tests.py
                $<TARGET_FILE:sowilo> vulkan --mode ${rayleigh_case} ${cli_preview_option}
                --output-directory "${PROJECT_BINARY_DIR}/volume-rayleigh-cli-${rayleigh_case}-$<CONFIG>")
            set_tests_properties(${test_name} PROPERTIES TIMEOUT 600)
        endforeach()
    endif()
    add_test(NAME sowilo.cli.contract.${backend} COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/cli_contract_tests.py
        $<TARGET_FILE:sowilo> ${PROJECT_SOURCE_DIR}/scenes/cornell_box/scene.json ${backend})
    set_tests_properties(sowilo.cli.contract.${backend} PROPERTIES TIMEOUT 180)
    add_test(NAME sowilo.cli.cancel.${backend} COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/cli_cancel_tests.py
        $<TARGET_FILE:sowilo> ${PROJECT_SOURCE_DIR}/scenes/cornell_box/scene.json ${backend})
    set_tests_properties(sowilo.cli.cancel.${backend} PROPERTIES TIMEOUT 240)
endforeach()

add_test(NAME sowilo.cli.help COMMAND sowilo --help)
add_test(NAME sowilo.cli.version COMMAND sowilo --version)
add_test(NAME sowilo.cli.validate COMMAND sowilo --validate ${PROJECT_SOURCE_DIR}/scenes/cornell_box/scene.json)
add_test(NAME sowilo.cli.invalid COMMAND sowilo --unknown)
set_tests_properties(sowilo.cli.invalid PROPERTIES WILL_FAIL TRUE)
if(WIN32)
    # Verify deployment even when the build shell has dependency DLLs on PATH.
    set_tests_properties(sowilo.cli.help sowilo.cli.version sowilo.cli.validate PROPERTIES
        ENVIRONMENT "PATH=$ENV{SystemRoot}/System32")
endif()

# Tests run beside the executables and their deployed DLLs.
get_property(sowilo_tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${sowilo_tests} PROPERTIES WORKING_DIRECTORY "${PROJECT_BINARY_DIR}")
foreach(test_name IN LISTS sowilo_tests)
    if(test_name MATCHES "vulkan$")
        set_tests_properties(${test_name} PROPERTIES
            FAIL_REGULAR_EXPRESSION "Vulkan validation error:|SYNC-HAZARD")
    endif()
endforeach()

if(WIN32)
    sowilo_deploy_runtime_dependencies()
endif()
