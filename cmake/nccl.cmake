# NCCL collective provider (plan P2c). Default OFF; the provider layer (src/llama-collective-nccl.cpp) is always built and is unavailable at run time
# without the real backend. With -DLLAMA_NCCL=ON the real backend is compiled; nccl.h, libnccl and the CUDA toolkit must then be found (an explicit request
# that cannot be met is a configure error, never a silent downgrade).
#
# Sets: LLAMA_NCCL_REAL_SRCS (sources), LLAMA_NCCL_LIBS (link libraries), LLAMA_NCCL_INCLUDES, LLAMA_NCCL_DEFS (compile definitions)
option(LLAMA_NCCL "llama: build the NCCL collective provider backend (needs nccl.h, libnccl, CUDA toolkit)" OFF)
set(LLAMA_NCCL_REAL_SRCS "")
set(LLAMA_NCCL_LIBS "")
set(LLAMA_NCCL_INCLUDES "")
set(LLAMA_NCCL_DEFS "")
if (LLAMA_NCCL)
    find_package(CUDAToolkit REQUIRED)
    find_path(LLAMA_NCCL_INCLUDE_DIR nccl.h HINTS ${NCCL_ROOT} $ENV{NCCL_ROOT} ${CUDAToolkit_INCLUDE_DIRS} PATH_SUFFIXES include)
    find_library(LLAMA_NCCL_LIBRARY NAMES nccl libnccl.so.2 HINTS ${NCCL_ROOT} $ENV{NCCL_ROOT} ${CUDAToolkit_LIBRARY_DIR} PATH_SUFFIXES lib lib64)
    if (NOT LLAMA_NCCL_INCLUDE_DIR OR NOT LLAMA_NCCL_LIBRARY)
        message(FATAL_ERROR "LLAMA_NCCL=ON but NCCL was not found (nccl.h: '${LLAMA_NCCL_INCLUDE_DIR}', libnccl: '${LLAMA_NCCL_LIBRARY}'). Install libnccl-dev or set NCCL_ROOT.")
    endif()
    set(LLAMA_NCCL_REAL_SRCS ${CMAKE_CURRENT_LIST_DIR}/../src/llama-collective-nccl-real.cpp)
    set(LLAMA_NCCL_LIBS ${LLAMA_NCCL_LIBRARY} CUDA::cudart)
    set(LLAMA_NCCL_INCLUDES ${LLAMA_NCCL_INCLUDE_DIR})
    set(LLAMA_NCCL_DEFS LLAMA_HAVE_NCCL)
    message(STATUS "NCCL collective provider: ON (${LLAMA_NCCL_LIBRARY})")
endif()
