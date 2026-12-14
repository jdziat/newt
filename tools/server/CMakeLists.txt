include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

# server-context containing the core server logic, used by llama-server and CLI

set(TARGET server-context)

add_library(${TARGET} STATIC
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-spec-escalate.cpp
    server-spec-escalate.h
    server-context.cpp
    server-context.h
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

target_include_directories(${TARGET} PRIVATE ../mtmd)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(${TARGET} PUBLIC common mtmd ${CMAKE_THREAD_LIBS_INIT})
if (LLAMA_HTTPLIB)
    target_link_libraries(${TARGET} PUBLIC cpp-httplib)
endif()


# llama-server executable

set(TARGET llama-server)

if (NOT LLAMA_HTTPLIB)
    message(FATAL_ERROR "LLAMA_HTTPLIB is OFF, cannot build llama-server. Hint: to skip building server, set -DLLAMA_BUILD_SERVER=OFF")
endif()

set(TARGET_SRCS
    server.cpp
    server-http.cpp
    server-http.h
    server-models.cpp
    server-model-kind.cpp
    server-models.h
    server-image-artifacts.cpp
    server-image-artifacts.h
    server-diffusion.cpp
    server-diffusion.h
    server-diffusion-models.cpp
    server-diffusion-models.h
    server-diffusion-train.cpp
    server-diffusion-train.h
    server-video.cpp
    server-video.h
    server-ltx2-training.cpp
    server-ltx2-training.h
    server-chronos.cpp
    server-chronos.h
    chronos-model-pool.cpp
    chronos-model-pool.h
    server-collections.cpp
    server-collections.h
    server-training.cpp
    server-training.h
    server-db.cpp
    server-db.h
    server-video-artifacts.cpp
    server-thumbnails.cpp
    server-thumbnails.h
    server-video-artifacts.h
)
# WebUI build output (SvelteKit adapter writes here, may clean the directory)
set(PUBLIC_ASSETS
    index.html.gz
)

# Static server assets (kept separate from webui output to survive rebuilds)
set(STATIC_ASSETS
    loading.html
    docs.html
    openapi.json
)

foreach(asset ${PUBLIC_ASSETS})
    set(input "${CMAKE_CURRENT_SOURCE_DIR}/public/${asset}")
    set(output "${CMAKE_CURRENT_BINARY_DIR}/${asset}.hpp")
    list(APPEND TARGET_SRCS ${output})
    add_custom_command(
        DEPENDS "${input}"
        OUTPUT "${output}"
        COMMAND "${CMAKE_COMMAND}" "-DINPUT=${input}" "-DOUTPUT=${output}" -P "${PROJECT_SOURCE_DIR}/scripts/xxd.cmake"
    )
    set_source_files_properties(${output} PROPERTIES GENERATED TRUE)
endforeach()

foreach(asset ${STATIC_ASSETS})
    set(input "${CMAKE_CURRENT_SOURCE_DIR}/assets/${asset}")
    set(output "${CMAKE_CURRENT_BINARY_DIR}/${asset}.hpp")
    list(APPEND TARGET_SRCS ${output})
    add_custom_command(
        DEPENDS "${input}"
        OUTPUT "${output}"
        COMMAND "${CMAKE_COMMAND}" "-DINPUT=${input}" "-DOUTPUT=${output}" -P "${PROJECT_SOURCE_DIR}/scripts/xxd.cmake"
    )
    set_source_files_properties(${output} PROPERTIES GENERATED TRUE)
endforeach()

add_executable(${TARGET} ${TARGET_SRCS})
install(TARGETS ${TARGET} RUNTIME)

target_include_directories(${TARGET} PRIVATE ../mtmd)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(${TARGET} PRIVATE server-context llama-diffusion llama-video-diffusion llama-media llama-chronos PUBLIC common cpp-httplib ${CMAKE_THREAD_LIBS_INIT})

if (WIN32)
    TARGET_LINK_LIBRARIES(${TARGET} PRIVATE ws2_32)
endif()

target_compile_features(${TARGET} PRIVATE cxx_std_17)

# Optional PostgreSQL persistence
find_package(PostgreSQL QUIET)
if(PostgreSQL_FOUND)
    target_link_libraries(${TARGET} PRIVATE PostgreSQL::PostgreSQL)
    target_compile_definitions(${TARGET} PRIVATE LLAMA_USE_POSTGRES)
    message(STATUS "PostgreSQL found - database persistence enabled")
else()
    message(STATUS "PostgreSQL not found - database persistence disabled (install libpq-dev to enable)")
endif()
