set(CORE_TARGET newt-core)
add_library(${CORE_TARGET} STATIC
    newt-chat.h
    newt-chat.cpp
    newt-config.h
    newt-config.cpp
    newt-gguf.h
    newt-gguf.cpp
    newt-hardware.h
    newt-hardware.cpp
    newt-models.h
    newt-models.cpp
    newt-runner.h
    newt-runner.cpp
    tui-screen.h
    tui-screen.cpp
    newt-tui.h
    newt-tui.cpp
)
target_include_directories(${CORE_TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(${CORE_TARGET} PUBLIC llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${CORE_TARGET} PUBLIC cxx_std_17)
if (BUILD_SHARED_LIBS)
    set_target_properties(${CORE_TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

set(TARGET newt)
add_executable(${TARGET} main.cpp)
if (LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
target_link_libraries(${TARGET} PRIVATE ${CORE_TARGET})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
