set(TARGET llama-tp-latency)
add_executable(${TARGET} tp-latency.cpp ${PROJECT_SOURCE_DIR}/src/llama-tp.cpp)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(${TARGET} PRIVATE ggml Threads::Threads)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()

# the worker process of a tensor-parallel group: the same command loop the tests run, behind the server's device flags
set(TARGET llama-tp-worker)
add_executable(${TARGET} tp-worker.cpp)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()

# Stage-1 microbenchmark of the GPU-resident all-reduce handshake (raw Vulkan, local only, bounded spins).
# The SPIR-V is embedded (tp-gpu-latency-spv.h, regenerate from tp-gpu-latency.comp with glslc --target-env=vulkan1.3 -O).
if (GGML_VULKAN AND NOT WIN32)
    find_package(Vulkan)
    if (Vulkan_FOUND)
        set(TARGET llama-tp-gpu-latency)
        add_executable(${TARGET} tp-gpu-latency.cpp)
        target_link_libraries(${TARGET} PRIVATE Vulkan::Vulkan Threads::Threads)
        if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC)
            target_compile_options(${TARGET} PRIVATE -msse4.1)
        endif()
        target_compile_features(${TARGET} PRIVATE cxx_std_17)
        if(LLAMA_TOOLS_INSTALL)
            install(TARGETS ${TARGET} RUNTIME)
        endif()
    endif()
endif()
