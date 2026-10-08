set(cli_preview_argument)
set(cli_preview_option)
if(SOWILO_BUILD_PREVIEW AND
   (((backend STREQUAL "vulkan" OR backend STREQUAL "cpu") AND NOT APPLE) OR
    (backend STREQUAL "metal" AND APPLE)))
    set(cli_preview_argument preview)
    set(cli_preview_option --preview)
endif()
add_test(NAME sowilo.cli.render.${backend} COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/cli_render_tests.py
    $<TARGET_FILE:sowilo> ${PROJECT_SOURCE_DIR}/scenes/cornell_box/scene.json ${backend} ${cli_preview_argument})
set_tests_properties(sowilo.cli.render.${backend} PROPERTIES TIMEOUT 400)
if(SOWILO_TEST_EXTENDED AND SOWILO_ENABLE_OPENVDB)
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
if(SOWILO_TEST_EXTENDED)
    add_test(NAME sowilo.volume_guiding_cli.${backend} COMMAND ${python}
        ${CMAKE_CURRENT_SOURCE_DIR}/volume_guiding_cli_tests.py $<TARGET_FILE:sowilo> ${backend} ${cli_preview_option}
        --output-root "${PROJECT_BINARY_DIR}/volume-guiding-cli-${backend}-$<CONFIG>")
    set_tests_properties(sowilo.volume_guiding_cli.${backend} PROPERTIES TIMEOUT 1800)
    foreach(rayleigh_case IN ITEMS collision-rrt functional-rrt mis-rrt functional-urm)
        set(test_name sowilo.volume_rayleigh_cli_${rayleigh_case}.${backend})
        add_test(NAME ${test_name} COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/volume_rayleigh_cli_tests.py
            $<TARGET_FILE:sowilo> ${backend} --mode ${rayleigh_case} ${cli_preview_option}
            --output-root "${PROJECT_BINARY_DIR}/volume-rayleigh-cli-${rayleigh_case}-${backend}-$<CONFIG>")
        set_tests_properties(${test_name} PROPERTIES TIMEOUT 600)
    endforeach()
endif()
add_test(NAME sowilo.cli.contract.${backend} COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/cli_contract_tests.py
    $<TARGET_FILE:sowilo> ${PROJECT_SOURCE_DIR}/scenes/cornell_box/scene.json ${backend})
set_tests_properties(sowilo.cli.contract.${backend} PROPERTIES TIMEOUT 180)
add_test(NAME sowilo.cli.cancel.${backend} COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/cli_cancel_tests.py
    $<TARGET_FILE:sowilo> ${PROJECT_SOURCE_DIR}/scenes/cornell_box/scene.json ${backend})
set_tests_properties(sowilo.cli.cancel.${backend} PROPERTIES TIMEOUT 240)
