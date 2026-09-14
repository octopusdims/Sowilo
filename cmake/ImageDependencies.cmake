include(FetchContent)

# Build small, private codec targets. Upstream TinyEXR's project-wide compiler
# settings are intended for its own development rather than embedding.
find_path(SOWILO_TINYEXR_INCLUDE_DIR tinyexr.h)
find_library(SOWILO_TINYEXR_LIBRARY tinyexr)
if(SOWILO_TINYEXR_INCLUDE_DIR AND SOWILO_TINYEXR_LIBRARY)
    add_library(sowilo_exr UNKNOWN IMPORTED)
    set_target_properties(sowilo_exr PROPERTIES
        IMPORTED_LOCATION "${SOWILO_TINYEXR_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${SOWILO_TINYEXR_INCLUDE_DIR}")
else()
    if(NOT SOWILO_FETCH_DEPENDENCIES)
        message(FATAL_ERROR "Install TinyEXR or set SOWILO_FETCH_DEPENDENCIES=ON")
    endif()
    FetchContent_Declare(sowilo_tinyexr
        URL https://github.com/syoyo/tinyexr/archive/1b106618644dbf8a0935c2348ba51a2d863dd7c2.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE SOURCE_SUBDIR sowilo-unused)
    FetchContent_MakeAvailable(sowilo_tinyexr)
    add_library(sowilo_exr STATIC
        "${sowilo_tinyexr_SOURCE_DIR}/tinyexr.cc"
        "${sowilo_tinyexr_SOURCE_DIR}/deps/miniz/miniz.c")
    target_include_directories(sowilo_exr SYSTEM PUBLIC "${sowilo_tinyexr_SOURCE_DIR}"
        PRIVATE "${sowilo_tinyexr_SOURCE_DIR}/deps/miniz")
    target_compile_definitions(sowilo_exr PRIVATE TINYEXR_USE_MINIZ=1)
endif()

find_path(SOWILO_STB_INCLUDE_DIR stb_image_write.h PATH_SUFFIXES stb)
if(NOT SOWILO_STB_INCLUDE_DIR)
    if(NOT SOWILO_FETCH_DEPENDENCIES)
        message(FATAL_ERROR "Install stb headers or set SOWILO_FETCH_DEPENDENCIES=ON")
    endif()
    FetchContent_Declare(sowilo_stb
        URL https://github.com/nothings/stb/archive/31c1ad37456438565541f4919958214b6e762fb4.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE SOURCE_SUBDIR sowilo-unused)
    FetchContent_MakeAvailable(sowilo_stb)
    set(SOWILO_STB_INCLUDE_DIR "${sowilo_stb_SOURCE_DIR}")
endif()
add_library(sowilo_stb STATIC src/film/image_codecs.cpp)
target_include_directories(sowilo_stb SYSTEM PUBLIC "${SOWILO_STB_INCLUDE_DIR}")
