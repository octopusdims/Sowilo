foreach(component SOWILO RUNES)
    execute_process(COMMAND "${GIT}" rev-parse HEAD
        WORKING_DIRECTORY "${${component}_SOURCE}"
        OUTPUT_VARIABLE ${component}_SHA OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND "${GIT}" status --porcelain --untracked-files=normal
        WORKING_DIRECTORY "${${component}_SOURCE}"
        OUTPUT_VARIABLE changes OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)
    if(changes)
        set(${component}_DIRTY true)
    else()
        set(${component}_DIRTY false)
    endif()
endforeach()
set(content "#pragma once\n#define SOWILO_REVISION \"${SOWILO_SHA}\"\n#define SOWILO_RUNES_REVISION \"${RUNES_SHA}\"\n#define SOWILO_REVISION_DIRTY ${SOWILO_DIRTY}\n#define SOWILO_RUNES_REVISION_DIRTY ${RUNES_DIRTY}\n")
if(EXISTS "${OUTPUT}")
    file(READ "${OUTPUT}" previous)
endif()
if(NOT content STREQUAL previous)
    file(WRITE "${OUTPUT}" "${content}")
endif()
