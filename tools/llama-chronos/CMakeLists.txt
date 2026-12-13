set(TARGET llama-chronos-cli)
add_executable(${TARGET} main.cpp)
target_link_libraries(${TARGET} PRIVATE llama-chronos ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

# The --train-smoke path (T6) drives the internal training API
# (chronos_build_forward / chronos_opt_init) declared in src/llama-chronos-internal.h.
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/src)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
