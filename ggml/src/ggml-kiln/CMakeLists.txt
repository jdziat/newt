if (GGML_KILN_PATH)
    if (NOT EXISTS "${GGML_KILN_PATH}/CMakeLists.txt")
        message(FATAL_ERROR "GGML_KILN_PATH (${GGML_KILN_PATH}) does not contain a CMakeLists.txt")
    endif()
    message(STATUS "KILN backend: using in-tree kiln at ${GGML_KILN_PATH}")
    set(KILN_SAVED_BUILD_TESTING ${BUILD_TESTING})
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
    add_subdirectory(${GGML_KILN_PATH} ${CMAKE_CURRENT_BINARY_DIR}/kiln EXCLUDE_FROM_ALL)
    set(BUILD_TESTING ${KILN_SAVED_BUILD_TESTING} CACHE BOOL "" FORCE)
    foreach(t kiln_npu kiln_gpu kiln_kfd kiln_hetero kiln_asm kiln_ir kiln_coll kiln_ops)
        if (TARGET ${t})
            set_target_properties(${t} PROPERTIES POSITION_INDEPENDENT_CODE ON)
            target_compile_options(${t} PRIVATE -Wno-error)
        endif()
    endforeach()
else()
    find_package(kiln REQUIRED)
    message(STATUS "KILN backend: using installed kiln ${kiln_VERSION}")
endif()

ggml_add_backend_library(ggml-kiln
    ggml-kiln.cpp
    kiln-kernels.hpp
    kiln-kernels-fast.hpp
    kiln-kernels-gfx11-gdn.hpp
    kiln-kernels-dp4a.hpp
    kiln-kernels-ops.hpp
    kiln-kernels-qwen.hpp
    kiln-kernels-zaya.hpp
    kiln-kernels-quant.hpp
    kiln-kernels-bitcos.hpp
    kiln-kernels-pq4.hpp
    kiln-kernels-pq4-2.hpp
    kiln-kernels-head-screen.hpp
    kiln-kernels-inkling.hpp
    kiln-kernels-kv-compress.hpp
    kiln-kernels-kv-graph.hpp
    kiln-kernels-kv-graph-ext.hpp
)

target_link_libraries(ggml-kiln PRIVATE
    kiln::hetero
    kiln::gpu
    kiln::kfd
    kiln::npu
    kiln::asm
)
