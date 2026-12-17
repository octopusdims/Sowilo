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
set(cli_window_tests sowilo.cli.render.${backend})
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
    set(coefficient_cli_renders_per_scene 3)
    if(cli_preview_option)
        set(coefficient_cli_renders_per_scene 4)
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
    list(APPEND cli_window_tests sowilo.volume_cli.${backend}
        sowilo.volume_material_cli.${backend} sowilo.volume_coefficient_cli.${backend})
endif()
if(cli_preview_argument)
    set_tests_properties(${cli_window_tests} PROPERTIES SOWILO_REQUIRES_WINDOW TRUE)
endif()
add_test(NAME sowilo.mnee.${backend} COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/mnee_tests.py
    $<TARGET_FILE:sowilo> ${backend})
set_tests_properties(sowilo.mnee.${backend} PROPERTIES TIMEOUT 900)
add_test(NAME sowilo.cli.contract.${backend} COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/cli_contract_tests.py
    $<TARGET_FILE:sowilo> ${PROJECT_SOURCE_DIR}/scenes/cornell_box/scene.json ${backend} ${sowilo_test_backends_argument})
set_tests_properties(sowilo.cli.contract.${backend} PROPERTIES TIMEOUT 180)
sowilo_add_budgeted_test(sowilo.cli.sppm.${backend} RELEASE_TIMEOUT 480
    COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/sppm_cli_tests.py $<TARGET_FILE:sowilo> ${backend})
add_test(NAME sowilo.cli.cancel.${backend} COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/cli_cancel_tests.py
    $<TARGET_FILE:sowilo> ${PROJECT_SOURCE_DIR}/scenes/cornell_box/scene.json ${backend})
set_tests_properties(sowilo.cli.cancel.${backend} PROPERTIES TIMEOUT 240)
add_test(NAME sowilo.cli.spectral_cancel.${backend} COMMAND ${python} ${CMAKE_CURRENT_SOURCE_DIR}/cli_cancel_tests.py
    $<TARGET_FILE:sowilo> ${PROJECT_SOURCE_DIR}/scenes/cornell_box/scene.json ${backend} spectral)
set_tests_properties(sowilo.cli.spectral_cancel.${backend} PROPERTIES TIMEOUT 240)
