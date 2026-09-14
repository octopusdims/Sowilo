include(FetchContent)

find_package(nlohmann_json 3.12.0 EXACT CONFIG QUIET)
if(NOT TARGET nlohmann_json::nlohmann_json)
    if(NOT SOWILO_FETCH_DEPENDENCIES)
        message(FATAL_ERROR "Install nlohmann_json 3.12.0 or set SOWILO_FETCH_DEPENDENCIES=ON")
    endif()
    set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
    set(JSON_Install OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(nlohmann_json
        URL https://github.com/nlohmann/json/archive/65ee68451d8eb2b5f3a30b410476ab83deb3289b.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(nlohmann_json)
endif()
