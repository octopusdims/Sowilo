add_library(sowilo_core INTERFACE)
target_include_directories(sowilo_core INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/runes/include")
target_compile_features(sowilo_core INTERFACE cxx_std_23)
# Without an override, numerical diagnostics follow NDEBUG, like Runes.
# Use -DSOWILO_ENABLE_NUMERICAL_CHECKS=ON/OFF to override any configuration.
if(DEFINED SOWILO_ENABLE_NUMERICAL_CHECKS)
    target_compile_definitions(sowilo_core INTERFACE
        SOWILO_ENABLE_NUMERICAL_CHECKS=$<BOOL:${SOWILO_ENABLE_NUMERICAL_CHECKS}>)
endif()

# Targets live beside their implementations. Header-only helpers share the
# core include/configuration contract; module CMake files declare link boundaries.
if(SOWILO_CPU_DESCRIPTIONS_ONLY)
    add_subdirectory(assets)
    add_subdirectory(field)
    add_subdirectory(geometry)
    add_subdirectory(film)
    add_subdirectory(texture)
    add_subdirectory(renderer)
    return()
endif()
add_subdirectory(field)
add_subdirectory(medium)
add_subdirectory(assets)
add_subdirectory(film)
add_subdirectory(geometry)
add_subdirectory(texture)
add_subdirectory(scene)
add_subdirectory(sampler)
add_subdirectory(light)
add_subdirectory(surface)
add_subdirectory(renderer)
add_subdirectory(integrator)
add_subdirectory(app)
