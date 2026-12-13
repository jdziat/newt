if (NOT NPU_TILE_GEN_PATH)
    message(FATAL_ERROR "NPU_TILE_GEN_PATH must be set to the npu-tile-generator source directory")
endif()

if (NOT EXISTS "${NPU_TILE_GEN_PATH}/CMakeLists.txt")
    message(FATAL_ERROR "NPU_TILE_GEN_PATH (${NPU_TILE_GEN_PATH}) does not contain a CMakeLists.txt")
endif()

message(STATUS "NPU backend: using npu-tile-generator at ${NPU_TILE_GEN_PATH}")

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
