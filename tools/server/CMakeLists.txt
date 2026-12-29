include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

# server-context containing the core server logic, used by llama-server and CLI

set(TARGET server-context)

add_library(${TARGET} STATIC
    server-chat.cpp
    server-chat.h
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-spec-escalate.cpp
    server-spec-escalate.h
    server-decision.cpp
    server-decision.h
    server-context.cpp
    server-context.h
    server-realtime.cpp
    server-realtime.h
    server-stream.cpp
    server-stream.h
    server-tools.cpp
    server-tools.h
    server-mcp.cpp
    server-mcp.h
    server-schema.cpp
    server-schema.h
    server-slot-sched.cpp
    server-slot-sched.h
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

target_include_directories(${TARGET} PRIVATE ../mtmd)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(${TARGET} PUBLIC llama-common mtmd cpp-httplib ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(${TARGET} PRIVATE vendor::hash)

# llama-server-impl: server logic, reusable by app

set(TARGET llama-server-impl)

set(SERVER_IMPL_SRCS
    server.cpp
    server-cluster-router.cpp
    server-cluster-router.h
    server-connect.cpp
    server-connect.h
    server-http.cpp
    server-http.h
    server-models.cpp
    server-model-kind.cpp
    server-models.h
    server-models-sched.cpp
    server-models-sched.h
    server-service.cpp
    server-service.h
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

# Static server assets (kept separate from webui output to survive rebuilds)
set(STATIC_ASSETS
    docs.html
    openapi.json
)

foreach(asset ${STATIC_ASSETS})
    set(input "${CMAKE_CURRENT_SOURCE_DIR}/assets/${asset}")
    set(output "${CMAKE_CURRENT_BINARY_DIR}/${asset}.hpp")
    list(APPEND SERVER_IMPL_SRCS ${output})
    add_custom_command(
        DEPENDS "${input}"
        OUTPUT "${output}"
        COMMAND "${CMAKE_COMMAND}" "-DINPUT=${input}" "-DOUTPUT=${output}" -P "${PROJECT_SOURCE_DIR}/scripts/xxd.cmake"
    )
    set_source_files_properties(${output} PROPERTIES GENERATED TRUE)
endforeach()

add_library(${TARGET} ${SERVER_IMPL_SRCS})
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ../mtmd ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(${TARGET} PUBLIC server-context llama-ui llama-diffusion llama-video-diffusion llama-media llama-chronos cpp-httplib ${CMAKE_THREAD_LIBS_INIT})

if (WIN32)
    target_link_libraries(${TARGET} PRIVATE ws2_32)
endif()

# Optional PostgreSQL persistence
find_package(PostgreSQL QUIET)
if(PostgreSQL_FOUND)
    target_link_libraries(${TARGET} PRIVATE PostgreSQL::PostgreSQL)
    target_compile_definitions(${TARGET} PRIVATE LLAMA_USE_POSTGRES)
    message(STATUS "PostgreSQL found - database persistence enabled")
else()
    message(STATUS "PostgreSQL not found - database persistence disabled (install libpq-dev to enable)")
endif()

add_dependencies(${TARGET} llama-ui-assets)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# llama-server executable

set(TARGET llama-server)

add_executable(${TARGET} main.cpp)
install(TARGETS ${TARGET} RUNTIME)

target_link_libraries(${TARGET} PRIVATE llama-server-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
