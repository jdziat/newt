if (GGML_AMDOSS_PATH)
    if (NOT EXISTS "${GGML_AMDOSS_PATH}/CMakeLists.txt")
        message(FATAL_ERROR "GGML_AMDOSS_PATH (${GGML_AMDOSS_PATH}) does not contain a CMakeLists.txt")
    endif()
    message(STATUS "AMDOSS backend: using in-tree amd-gpu-npu-oss at ${GGML_AMDOSS_PATH}")
    set(AMDOSS_SAVED_BUILD_TESTING ${BUILD_TESTING})
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
    add_subdirectory(${GGML_AMDOSS_PATH} ${CMAKE_CURRENT_BINARY_DIR}/amdoss EXCLUDE_FROM_ALL)
    set(BUILD_TESTING ${AMDOSS_SAVED_BUILD_TESTING} CACHE BOOL "" FORCE)
    foreach(t amdoss_npu amdoss_gpu amdoss_kfd amdoss_hetero amdoss_asm)
        if (TARGET ${t})
            set_target_properties(${t} PROPERTIES POSITION_INDEPENDENT_CODE ON)
            target_compile_options(${t} PRIVATE -Wno-error)
        endif()
    endforeach()
else()
    find_package(amdoss REQUIRED)
    message(STATUS "AMDOSS backend: using installed amdoss ${amdoss_VERSION}")
endif()

ggml_add_backend_library(ggml-amdoss
    ggml-amdoss.cpp
    amdoss-kernels.hpp
    amdoss-kernels-fast.hpp
    amdoss-kernels-ops.hpp
    amdoss-kernels-qwen.hpp
    amdoss-kernels-zaya.hpp
    amdoss-kernels-quant.hpp
    amdoss-kernels-bitcos.hpp
)

target_link_libraries(ggml-amdoss PRIVATE
    amdoss::hetero
    amdoss::gpu
    amdoss::kfd
    amdoss::npu
    amdoss::asm
)
