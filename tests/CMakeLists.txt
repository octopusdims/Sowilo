find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(python "${Python3_EXECUTABLE}" -B)
add_test(NAME sowilo.pfm_comparison COMMAND ${python} "${PROJECT_SOURCE_DIR}/tests/pfm_comparison_tests.py")

add_test(NAME sowilo.layer_contracts COMMAND ${python} "${PROJECT_SOURCE_DIR}/tools/check_layers.py"
    --root "${PROJECT_SOURCE_DIR}" --targets "${PROJECT_BINARY_DIR}/sowilo-target-layers.txt")
add_test(NAME sowilo.layer_contract_negatives COMMAND ${python} "${PROJECT_SOURCE_DIR}/tests/layer_contract_tests.py")
add_test(NAME sowilo.render_parity_contracts COMMAND ${python} "${PROJECT_SOURCE_DIR}/tests/render_parity_contract_tests.py")
add_test(NAME sowilo.cpu_consumer COMMAND ${python} "${PROJECT_SOURCE_DIR}/tools/check_cpu_consumer.py"
    --root "${PROJECT_SOURCE_DIR}" --build "${PROJECT_BINARY_DIR}/cpu-consumer"
    --generator "${CMAKE_GENERATOR}" --platform "${CMAKE_GENERATOR_PLATFORM}" --config "$<CONFIG>")
set_tests_properties(sowilo.cpu_consumer PROPERTIES TIMEOUT 180)

# The exhaustive volume matrix recompiles many production shaders and runs
# Monte Carlo convergence checks in the interpreter. Keep it opt-in.
option(SOWILO_TEST_EXTENDED "Register exhaustive volume statistics and native render matrices" OFF)

# Debug builds receive twice the Release budget.
function(sowilo_add_budgeted_test name)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "RELEASE_TIMEOUT" "COMMAND")
    math(EXPR debug_timeout "2 * ${arg_RELEASE_TIMEOUT}")
    add_test(NAME ${name} COMMAND ${arg_COMMAND})
    set_tests_properties(${name} PROPERTIES TIMEOUT "$<IF:$<CONFIG:Debug>,${debug_timeout},${arg_RELEASE_TIMEOUT}>")
endfunction()

# Include in this directory so target source paths, test working directories,
# and Windows runtime deployment share one scope. Each file owns one test domain.
include(cmake/VolumeTests.cmake)
include(cmake/HostTests.cmake)
include(cmake/ShadingTests.cmake)

add_executable(sowilo_spectral_path_tests spectral_path_tests.cpp)
target_link_libraries(sowilo_spectral_path_tests PRIVATE sowilo_path_renderer sowilo_scene sowilo_nanovdb
    sowilo_device Runes::Interpreter)
add_test(NAME sowilo.spectral_path.interpreter COMMAND sowilo_spectral_path_tests interpreter)
add_executable(sowilo_spectral_volume_tests spectral_volume_tests.cpp)
target_link_libraries(sowilo_spectral_volume_tests PRIVATE sowilo_volume_assembly sowilo_spectral sowilo_device
    Runes::Interpreter)
sowilo_add_budgeted_test(sowilo.spectral_volume.interpreter RELEASE_TIMEOUT 180
    COMMAND sowilo_spectral_volume_tests interpreter)
add_executable(sowilo_spectral_grid_tests spectral_grid_tests.cpp)
target_link_libraries(sowilo_spectral_grid_tests PRIVATE sowilo_volume_assembly sowilo_spectral sowilo_nanovdb
    sowilo_device Runes::Interpreter)
sowilo_add_budgeted_test(sowilo.spectral_grid_density.interpreter RELEASE_TIMEOUT 180
    COMMAND sowilo_spectral_grid_tests interpreter density_contracts)
# Keep every statistical sample, but give each estimator/wavelength pair its
# own result and deadline. Both ray directions retain their original seeds.
foreach(estimator IN ITEMS dt rt rrt)
    foreach(wavelength RANGE 0 3)
        sowilo_add_budgeted_test(sowilo.spectral_grid_density_${estimator}_${wavelength}.interpreter RELEASE_TIMEOUT 180
            COMMAND sowilo_spectral_grid_tests interpreter density_${estimator} ${wavelength})
    endforeach()
endforeach()
sowilo_add_budgeted_test(sowilo.spectral_grid_fields.interpreter RELEASE_TIMEOUT 180
    COMMAND sowilo_spectral_grid_tests interpreter fields)
sowilo_add_budgeted_test(sowilo.spectral_grid_thermal.interpreter RELEASE_TIMEOUT 180
    COMMAND sowilo_spectral_grid_tests interpreter thermal)

# Native backend suites
set(sowilo_test_backends)
foreach(backend IN ITEMS metal vulkan cpu)
    string(TOUPPER "${backend}" backend_option)
    if(SOWILO_ENABLE_${backend_option})
        list(APPEND sowilo_test_backends ${backend})
    endif()
endforeach()
list(JOIN sowilo_test_backends "," sowilo_test_backends_argument)
foreach(backend IN ITEMS vulkan metal cpu)
    string(TOUPPER "${backend}" backend_option)
    if(NOT SOWILO_ENABLE_${backend_option})
        continue()
    endif()
    # Both registration files consume the enabled backend selected by this loop.
    include(cmake/NativeTests.cmake)
    include(cmake/CliTests.cmake)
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
    set(sowilo_test_uses_gpu FALSE)
    if(test_name MATCHES "\\.(vulkan|metal)$" OR
       (test_name STREQUAL "sowilo.preview" AND sowilo_preview_uses_gpu))
        set(sowilo_test_uses_gpu TRUE)
    endif()
    get_property(sowilo_test_requires_window TEST ${test_name} PROPERTY SOWILO_REQUIRES_WINDOW)
    if(sowilo_test_requires_window)
        set_property(TEST ${test_name} APPEND PROPERTY LABELS window)
    endif()
    if(sowilo_test_uses_gpu)
        set_property(TEST ${test_name} APPEND PROPERTY LABELS gpu)
    elseif(NOT sowilo_test_requires_window)
        set_property(TEST ${test_name} APPEND PROPERTY LABELS host)
    endif()
    if(test_name MATCHES "^sowilo\\.volume")
        if(SOWILO_TEST_EXTENDED AND NOT test_name STREQUAL "sowilo.volume_direct_strategy")
            set_property(TEST ${test_name} APPEND PROPERTY LABELS "volume;extended")
        else()
            set_property(TEST ${test_name} APPEND PROPERTY LABELS "volume;quick")
        endif()
    else()
        set_property(TEST ${test_name} APPEND PROPERTY LABELS quick)
    endif()
    if(sowilo_test_uses_gpu)
        # Native shader compilation and rendering share a GPU device even with -j.
        set_tests_properties(${test_name} PROPERTIES RESOURCE_LOCK sowilo_native_gpu)
    endif()
    if(test_name MATCHES "vulkan$")
        set_tests_properties(${test_name} PROPERTIES
            FAIL_REGULAR_EXPRESSION "Vulkan validation error:|SYNC-HAZARD")
    endif()
endforeach()

if(WIN32)
    sowilo_deploy_runtime_dependencies()
endif()
