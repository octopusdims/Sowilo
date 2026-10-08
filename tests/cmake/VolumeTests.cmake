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
if(SOWILO_ENABLE_VULKAN OR SOWILO_ENABLE_METAL OR SOWILO_ENABLE_CPU)
    add_executable(sowilo_volume_guiding_replay_tests volume_guiding_replay_tests.cpp)
    target_link_libraries(sowilo_volume_guiding_replay_tests PRIVATE
        sowilo_integrator sowilo_scene sowilo_nanovdb sowilo_device Runes::Interpreter)
endif()

if(SOWILO_TEST_EXTENDED)
    foreach(suite IN ITEMS volume_data volume_field volume_material volume_phase volume_extinction volume_transport
            volume_traversal volume_direct volume_direct_numeric volume_function volume_light volume_aggregate
            volume_arena volume_runtime)
        add_test(NAME sowilo.${suite}.interpreter COMMAND sowilo_${suite}_tests interpreter)
    endforeach()
    foreach(suite IN ITEMS volume_direction_guide volume_guided_phase)
        add_test(NAME sowilo.${suite}.interpreter COMMAND sowilo_${suite}_tests interpreter)
    endforeach()
else()
    set(backend interpreter)
    include(${CMAKE_CURRENT_LIST_DIR}/VolumeQuickTests.cmake)
    unset(backend)
endif()
add_test(NAME sowilo.volume_direct_strategy COMMAND sowilo_volume_direct_strategy_tests)
