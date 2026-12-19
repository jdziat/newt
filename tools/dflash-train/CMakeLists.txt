set(TARGET dflash-train)
add_executable(${TARGET} main.cpp)
if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
target_link_libraries(${TARGET} PRIVATE llama-common ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

# Optional NCCL support for multi-GPU AllReduce + GPU-side AdamW
if(GGML_CUDA)
    find_package(CUDAToolkit QUIET)
    find_library(NCCL_LIB nccl)
    find_path(NCCL_INCLUDE nccl.h PATH_SUFFIXES include)
    if(NCCL_LIB AND NCCL_INCLUDE AND CUDAToolkit_FOUND)
        enable_language(CUDA)
        # Re-use the adamw_kernel from eagle3-train (identical implementation)
        target_sources(${TARGET} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../eagle3-train/adamw_kernel.cu)
        target_include_directories(${TARGET} PRIVATE ${NCCL_INCLUDE}
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/../eagle3-train)
        target_link_libraries(${TARGET} PRIVATE ${NCCL_LIB} CUDA::cudart)
        target_compile_definitions(${TARGET} PRIVATE DFLASH_USE_NCCL)
        if(CMAKE_CUDA_ARCHITECTURES)
            set_source_files_properties(
                ${CMAKE_CURRENT_SOURCE_DIR}/../eagle3-train/adamw_kernel.cu
                PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
        endif()
        message(STATUS "dflash-train: NCCL enabled (${NCCL_LIB})")
    else()
        message(STATUS "dflash-train: NCCL not found, using CPU gradient sync")
    endif()
endif()
