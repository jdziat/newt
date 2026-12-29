# Bare-metal kiln_npu is the default whenever GGML_KILN=ON or GGML_NPU_XRT=OFF.
# Set -DGGML_NPU_XRT=ON (with NPU_TILE_GEN_PATH) to build the legacy XRT backend.
option(GGML_NPU_XRT "ggml-npu: use legacy XRT / npu-tile-generator backend instead of bare-metal kiln_npu" OFF)

set(_GGML_NPU_USE_LEGACY_XRT OFF)
if (GGML_NPU_XRT)
    set(_GGML_NPU_USE_LEGACY_XRT ON)
elseif (NPU_TILE_GEN_PATH AND NOT GGML_KILN)
    # Preserve backwards compatibility when caller explicitly sets NPU_TILE_GEN_PATH
    # without GGML_KILN=ON.
    set(_GGML_NPU_USE_LEGACY_XRT ON)
endif()

if (_GGML_NPU_USE_LEGACY_XRT)
    if (NOT NPU_TILE_GEN_PATH)
        message(FATAL_ERROR "NPU_TILE_GEN_PATH must be set when GGML_NPU_XRT=ON")
    endif()

    if (NOT EXISTS "${NPU_TILE_GEN_PATH}/CMakeLists.txt")
        message(FATAL_ERROR "NPU_TILE_GEN_PATH (${NPU_TILE_GEN_PATH}) does not contain a CMakeLists.txt")
    endif()

    message(STATUS "NPU backend: using legacy XRT npu-tile-generator at ${NPU_TILE_GEN_PATH}")

    # Build npu_tile_gen as a subdirectory, disabling tests/cli/experiments
    set(NPU_TILE_GEN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(NPU_TILE_GEN_BUILD_CLI OFF CACHE BOOL "" FORCE)
    set(NPU_TILE_GEN_BUILD_EXPERIMENTS OFF CACHE BOOL "" FORCE)

    add_subdirectory(${NPU_TILE_GEN_PATH} ${CMAKE_CURRENT_BINARY_DIR}/npu-tile-gen)

    # npu_tile_gen is a static library that gets linked into a shared library,
    # so it must be compiled with position-independent code
    set_target_properties(npu_tile_gen PROPERTIES POSITION_INDEPENDENT_CODE ON)

    ggml_add_backend_library(ggml-npu
        ggml-npu.cpp
    )

    target_link_libraries(ggml-npu PRIVATE npu_tile_gen)
    target_include_directories(ggml-npu PRIVATE ${NPU_TILE_GEN_PATH}/include)

    # Propagate XRT availability from npu_tile_gen (add_compile_definitions is directory-scoped,
    # so NPU_TILE_GEN_HAS_XRT does not propagate to consumers automatically)
    if (NPU_TILE_GEN_USE_XRT AND XRT_FOUND)
        target_compile_definitions(ggml-npu PRIVATE NPU_TILE_GEN_HAS_XRT)
    endif()

    # npu_tile_gen requires C++23 (std::expected, std::span)
    target_compile_features(ggml-npu PRIVATE cxx_std_23)
else()
    if (GGML_KILN_PATH AND EXISTS "${GGML_KILN_PATH}/CMakeLists.txt")
        get_filename_component(GGML_NPU_KILN_RESOLVED "${GGML_KILN_PATH}" REALPATH)
    else()
        set(GGML_NPU_KILN_VENDOR_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../vendor/kiln")
        get_filename_component(GGML_NPU_KILN_RESOLVED "${GGML_NPU_KILN_VENDOR_DIR}" REALPATH)
    endif()

    message(STATUS "NPU backend: using bare-metal kiln_npu (AMDXDNA, zero XRT)")

    ggml_add_backend_library(ggml-npu
        ggml-npu-kiln.cpp
    )

    target_compile_features(ggml-npu PRIVATE cxx_std_17)
    target_compile_definitions(ggml-npu PRIVATE GGML_NPU_KILN=1)

    if (TARGET kiln_npu AND TARGET kiln_ir)
        target_compile_definitions(ggml-npu PRIVATE GGML_NPU_KILN_HAS_KILN=1)
        target_link_libraries(ggml-npu PRIVATE kiln_npu kiln_ir)
    elseif (GGML_KILN AND EXISTS "${GGML_NPU_KILN_RESOLVED}/include/kiln/npu.h")
        # ggml-kiln is added immediately after ggml-npu and registers kiln_npu/kiln_ir.
        target_compile_definitions(ggml-npu PRIVATE GGML_NPU_KILN_HAS_KILN=1)
        target_include_directories(ggml-npu PRIVATE "${GGML_NPU_KILN_RESOLVED}/include")
        target_link_libraries(ggml-npu PRIVATE kiln_npu kiln_ir)
    elseif (EXISTS "${GGML_NPU_KILN_RESOLVED}/CMakeLists.txt")
        set(KILN_SAVED_BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS})
        set(KILN_SAVED_BUILD_TESTING     ${BUILD_TESTING})
        set(BUILD_SHARED_LIBS OFF)
        set(BUILD_TESTING     OFF)

        add_subdirectory("${GGML_NPU_KILN_RESOLVED}" "${CMAKE_CURRENT_BINARY_DIR}/kiln" EXCLUDE_FROM_ALL)

        set(BUILD_SHARED_LIBS ${KILN_SAVED_BUILD_SHARED_LIBS})
        set(BUILD_TESTING     ${KILN_SAVED_BUILD_TESTING})

        foreach(t kiln_npu kiln_gpu kiln_kfd kiln_hetero kiln_asm kiln_ir)
            if (TARGET ${t})
                set_target_properties(${t} PROPERTIES POSITION_INDEPENDENT_CODE ON)
                target_compile_options(${t} PRIVATE -Wno-error)
            endif()
        endforeach()

        if (TARGET kiln_npu AND TARGET kiln_ir)
            target_compile_definitions(ggml-npu PRIVATE GGML_NPU_KILN_HAS_KILN=1)
            target_link_libraries(ggml-npu PRIVATE kiln_npu kiln_ir)
        endif()
    else()
        target_compile_definitions(ggml-npu PRIVATE GGML_NPU_KILN_HAS_KILN=0)
    endif()
endif()
