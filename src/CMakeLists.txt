llama_add_compile_flags()

if (WIN32 AND BUILD_SHARED_LIBS)
    set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")
list(REMOVE_ITEM LLAMA_MODELS_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/models/openai-moe-iswa.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/models/qwen3vl-moe.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/models/gemma4-iswa.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/models/gemma4-moe.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/models/step35-iswa.cpp"
)

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    llama-vocab-regex.cpp
    unicode-data.cpp
    unicode.cpp
    llama-embed-train.cpp
    llama-loop-kv.cpp
    llama-memory-dsv4.cpp
    llama-memory-dsv4-draft.cpp
    llama-spec-dsv4.cpp
    llama-spec-dsv4-c.cpp
    llama-zaya-draft.cpp
    llama-spec-escalate.cpp
    llama-dynaexq.cpp
    llama-dynaexq-gguf.cpp
    llama-turboquant-qjl.cpp
    llama-kv-compress.cpp
    llama-hkv-l4.cpp
    llama-statequant.cpp
    llama-cacheblend.cpp
    llama-kvzip.cpp
    llama-deepconf.cpp
    llama-cls-v2.cpp
    llama-duo-shadowkv.cpp
    llama-nvfp4-scalesearch.cpp
    llama-paroquant.cpp
    llama-moe-skip.cpp
    llama-ecospec.cpp
    llama-suffix-tree.cpp
    llama-saguaro.cpp
    llama-judi-verify.cpp
    llama-lowrank-head.cpp
    llama-tp-overlap.cpp
    llama-sinkstate.cpp
    llama-pearl-spec.cpp
    llama-tidar.cpp
    llama-tp.cpp
    llama-tp-rdma.h
    llama-collective.cpp
    llama-collective-tcp.cpp
    llama-collective-nccl.cpp
    ${LLAMA_NCCL_REAL_SRCS}
    llama-dp.cpp
    llama-hash.cpp
    llama-ckpt.cpp
    llama-ckpt-opt.cpp
    llama-ckpt-dist.cpp
    llama-ckpt-ep.cpp
    llama-train-progress.cpp
    llama-ep.cpp
    llama-tp-shard.cpp
    llama-tp-ops.cpp
    llama-tp-train.cpp
    llama-tp-cmd.cpp
    llama-npu-coop.cpp
    llama-rlvr-sdpo.cpp
)

add_library(llama
            ../include/llama.h
            ../include/llama-embed-train.h
            ../include/llama-loop-kv.h
            ../include/llama-spec-escalate.h
            ../include/llama-dynaexq.h
            llama-dynaexq-gguf.h
            ../include/llama-turboquant-qjl.h
            ../include/llama-kv-compress.h
            ../include/llama-hkv-l4.h
            ../include/llama-cls-v2.h
            ../include/llama-duo-shadowkv.h
            ../include/llama-nvfp4-scalesearch.h
            ../include/llama-paroquant.h
            ../include/llama-moe-skip.h
            ../include/llama-tp-overlap.h
            ../include/llama-sinkstate.h
            ../include/llama-pearl-spec.h
            ../include/llama-rlvr-sdpo.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(
    ${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    models/deepseek4.cpp models/deepseek4-dspark.cpp models/glm-dsa.cpp
    models/inkling2-loop.cpp models/qwen4exp.cpp models/qwen35moe.cpp
    models/zaya.cpp models/gemma4-iswa-landmark.cpp models/jetspec.cpp
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)
if (GGML_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(llama PRIVATE CUDA::cudart)
    target_compile_definitions(llama PRIVATE GGML_USE_CUDA)
elseif (GGML_HIP)
    find_package(hip REQUIRED)
    target_link_libraries(llama PRIVATE hip::host)
    target_compile_definitions(llama PRIVATE GGML_USE_HIP)
endif()
if (LLAMA_NCCL)
    target_link_libraries(llama PRIVATE ${LLAMA_NCCL_LIBS})
    target_include_directories(llama PRIVATE ${LLAMA_NCCL_INCLUDES})
    target_compile_definitions(llama PRIVATE ${LLAMA_NCCL_DEFS})
endif()

# Bare-metal kiln_npu (XDNA2) cooperative hybrid engine & ggml-npu-kiln wiring
if (TARGET kiln::npu AND TARGET kiln::ir AND TARGET kiln::hetero)
    target_compile_definitions(llama PRIVATE LLAMA_HAVE_KILN_NPU=1)
    target_link_libraries(llama PRIVATE kiln::npu kiln::ir kiln::hetero kiln::gpu kiln::kfd)
endif()
if (NOT TARGET ggml-npu OR GGML_NPU_XRT OR GGML_BACKEND_DL)
    target_sources(llama PRIVATE ../ggml/src/ggml-npu/ggml-npu-kiln.cpp)
    set_source_files_properties(../ggml/src/ggml-npu/ggml-npu-kiln.cpp
        PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    target_include_directories(llama PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    set(_NPU_KILN_DEFS GGML_NPU_KILN=1 GGML_BACKEND_BUILD)
    if (TARGET kiln::npu AND TARGET kiln::ir)
        list(APPEND _NPU_KILN_DEFS GGML_NPU_KILN_HAS_KILN=1)
    else()
        list(APPEND _NPU_KILN_DEFS GGML_NPU_KILN_HAS_KILN=0)
    endif()
    if (GGML_NPU_XRT OR (TARGET ggml-npu AND GGML_BACKEND_DL))
        list(APPEND _NPU_KILN_DEFS GGML_NPU_KILN_NO_BACKEND_ALIAS=1)
    endif()
    set_source_files_properties(../ggml/src/ggml-npu/ggml-npu-kiln.cpp
        PROPERTIES COMPILE_DEFINITIONS "${_NPU_KILN_DEFS}")
endif()

# Optional libibverbs RDMA fast path for multi-node TP (USB4 thunderbolt-ibverbs / RoCE)
find_library(LLAMA_IBVERBS_LIB ibverbs)
find_path(LLAMA_IBVERBS_INC infiniband/verbs.h)
if (LLAMA_IBVERBS_LIB AND LLAMA_IBVERBS_INC)
    message(STATUS "llama-tp: libibverbs found (${LLAMA_IBVERBS_LIB}) - USB4/RDMA transport enabled")
    target_link_libraries(llama PRIVATE ${LLAMA_IBVERBS_LIB})
    target_include_directories(llama PRIVATE ${LLAMA_IBVERBS_INC})
    target_compile_definitions(llama PRIVATE LLAMA_HAVE_IBVERBS=1)
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()

#
# llama-media library (image/video I/O)
#

add_library(llama-media
            ../include/llama-media.h
            llama-media.cpp
            )

set_target_properties(llama-media PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-media PRIVATE .)
target_include_directories(llama-media PUBLIC ../include)
target_include_directories(llama-media PRIVATE ../vendor/stb)
target_compile_features   (llama-media PRIVATE cxx_std_17)

target_link_libraries(llama-media PUBLIC llama PRIVATE vendor::wuffs)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-media PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-media PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-media PUBLIC  LLAMA_SHARED)
endif()

# Optional FFmpeg support
option(LLAMA_FFMPEG "llama: enable FFmpeg video support" OFF)

if (LLAMA_FFMPEG)
    find_package(PkgConfig QUIET)
    if (PkgConfig_FOUND)
        pkg_check_modules(AVCODEC QUIET libavcodec)
        pkg_check_modules(AVFORMAT QUIET libavformat)
        pkg_check_modules(SWSCALE QUIET libswscale)
        pkg_check_modules(AVUTIL QUIET libavutil)
        # libswresample is required by the audio-muxing path
        # (llama_video_write_open_av): it converts the decoder's
        # interleaved float PCM into whatever the AAC encoder wants. It is
        # listed as its own hard requirement rather than assumed to ride along
        # with libavcodec, because a build that has the other four and not this
        # one would otherwise fail at link time instead of falling back
        # cleanly to the no-FFmpeg stubs.
        pkg_check_modules(SWRESAMPLE QUIET libswresample)
    endif()

    if (AVCODEC_FOUND AND AVFORMAT_FOUND AND SWSCALE_FOUND AND AVUTIL_FOUND AND SWRESAMPLE_FOUND)
        target_compile_definitions(llama-media PRIVATE LLAMA_FFMPEG)
        target_include_directories(llama-media PRIVATE
            ${AVCODEC_INCLUDE_DIRS}
            ${AVFORMAT_INCLUDE_DIRS}
            ${SWSCALE_INCLUDE_DIRS}
            ${AVUTIL_INCLUDE_DIRS}
            ${SWRESAMPLE_INCLUDE_DIRS}
        )
        target_link_libraries(llama-media PRIVATE
            ${AVCODEC_LIBRARIES}
            ${AVFORMAT_LIBRARIES}
            ${SWSCALE_LIBRARIES}
            ${AVUTIL_LIBRARIES}
            ${SWRESAMPLE_LIBRARIES}
        )
        message(STATUS "FFmpeg support enabled for llama-media (with audio muxing)")
    else()
        message(WARNING "LLAMA_FFMPEG is ON but the FFmpeg libraries were not all found "
                        "(libavcodec=${AVCODEC_FOUND} libavformat=${AVFORMAT_FOUND} "
                        "libswscale=${SWSCALE_FOUND} libavutil=${AVUTIL_FOUND} "
                        "libswresample=${SWRESAMPLE_FOUND}). Video support disabled.")
    endif()
endif()

#
# llama-scheduler library (noise schedulers for diffusion models)
#

add_library(llama-scheduler
            ../include/llama-scheduler.h
            llama-scheduler.cpp
            )

set_target_properties(llama-scheduler PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-scheduler PRIVATE .)
target_include_directories(llama-scheduler PUBLIC ../include)
target_compile_features   (llama-scheduler PRIVATE cxx_std_17)

target_link_libraries(llama-scheduler PUBLIC llama)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-scheduler PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-scheduler PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-scheduler PUBLIC  LLAMA_SHARED)
endif()

#
# llama-vae library (VAE encoder/decoder for diffusion models)
#

add_library(llama-vae
            ../include/llama-vae.h
            llama-vae.cpp
            )

set_target_properties(llama-vae PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-vae PRIVATE .)
target_include_directories(llama-vae PUBLIC ../include)
target_compile_features   (llama-vae PRIVATE cxx_std_17)

target_link_libraries(llama-vae PUBLIC llama)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-vae PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-vae PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-vae PUBLIC  LLAMA_SHARED)
endif()

#
# llama-text-encoder library (text encoders for diffusion models)
#

add_library(llama-text-encoder
            ../include/llama-text-encoder.h
            llama-text-encoder.cpp
            )

set_target_properties(llama-text-encoder PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-text-encoder PRIVATE .)
target_include_directories(llama-text-encoder PUBLIC ../include)
target_compile_features   (llama-text-encoder PRIVATE cxx_std_17)

target_link_libraries(llama-text-encoder PUBLIC llama)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-text-encoder PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-text-encoder PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-text-encoder PUBLIC  LLAMA_SHARED)
endif()

#
# llama-clip-tokenizer library (CLIP tokenizer for diffusion models)
#

add_library(llama-clip-tokenizer
            ../include/llama-clip-tokenizer.h
            llama-clip-tokenizer.cpp
            )

set_target_properties(llama-clip-tokenizer PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-clip-tokenizer PRIVATE .)
target_include_directories(llama-clip-tokenizer PUBLIC ../include)
target_compile_features   (llama-clip-tokenizer PRIVATE cxx_std_17)

target_link_libraries(llama-clip-tokenizer PUBLIC llama)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-clip-tokenizer PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-clip-tokenizer PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-clip-tokenizer PUBLIC  LLAMA_SHARED)
endif()

#
# llama-unet library (U-Net denoiser for diffusion models)
#

add_library(llama-unet
            ../include/llama-unet.h
            llama-unet.cpp
            )

set_target_properties(llama-unet PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-unet PRIVATE .)
target_include_directories(llama-unet PUBLIC ../include)
target_compile_features   (llama-unet PRIVATE cxx_std_17)

target_link_libraries(llama-unet PUBLIC llama)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-unet PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-unet PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-unet PUBLIC  LLAMA_SHARED)
endif()

#
# llama-dit library (DiT/MMDiT denoiser for FLUX and SD3)
#

add_library(llama-dit
            ../include/llama-dit.h
            llama-dit.cpp
            )

set_target_properties(llama-dit PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-dit PRIVATE .)
target_include_directories(llama-dit PUBLIC ../include)
target_compile_features   (llama-dit PRIVATE cxx_std_17)

target_link_libraries(llama-dit PUBLIC llama)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-dit PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-dit PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-dit PUBLIC  LLAMA_SHARED)
endif()

#
# llama-ltx2 library (LTX-2.5 audio/video transformer primitives)
#
# Deliberately separate from llama-dit: that translation unit is already
# ~13k lines with 20 block builders, and LTX-2.5 is a distinct unit (two
# modalities, six gated attention modules per block).
#

add_library(llama-ltx2
            llama-ltx2.h
            llama-ltx2.cpp
            llama-ltx2-gpu.h
            llama-ltx2-gpu.cpp
            llama-gpu-reset.h
            llama-gpu-reset.cpp
            llama-ltx2-encoder.cpp
            llama-ltx2-vae.cpp
            llama-ltx2-audio.cpp
            )

set_target_properties(llama-ltx2 PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-ltx2 PRIVATE
    .
    ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src/ggml-kiln
    ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src/ggml-cuda)
target_include_directories(llama-ltx2 PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR} ../include)
target_compile_features   (llama-ltx2 PRIVATE cxx_std_17)

# llama-lora: ltx2_lora_merge (merge-on-load) calls the LoRA loader, so
# every dependent of this library needs it on its link line too.
target_link_libraries(llama-ltx2 PUBLIC llama llama-lora)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-ltx2 PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-ltx2 PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-ltx2 PUBLIC  LLAMA_SHARED)
endif()

#
# llama-mtp library (Multi-Token Prediction for GLM-OCR)
#

add_library(llama-mtp
            ../include/llama-mtp.h
            llama-mtp.cpp
            )

set_target_properties(llama-mtp PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-mtp PRIVATE .)
target_include_directories(llama-mtp PUBLIC ../include)
target_compile_features   (llama-mtp PRIVATE cxx_std_17)

target_link_libraries(llama-mtp PUBLIC llama)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-mtp PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-mtp PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-mtp PUBLIC  LLAMA_SHARED)
endif()

#
# llama-eagle3 library (EAGLE3 speculative decoding)
#

add_library(llama-eagle3
            ../include/llama-eagle3.h
            llama-eagle3.cpp
            )

set_target_properties(llama-eagle3 PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-eagle3 PRIVATE .)
target_include_directories(llama-eagle3 PUBLIC ../include)
target_compile_features   (llama-eagle3 PRIVATE cxx_std_17)

target_link_libraries(llama-eagle3 PUBLIC llama)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-eagle3 PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-eagle3 PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-eagle3 PUBLIC  LLAMA_SHARED)
endif()

#
# llama-medusa library (Medusa-style speculative decoding)
#

add_library(llama-medusa
            ../include/llama-medusa.h
            llama-medusa.cpp
            )

set_target_properties(llama-medusa PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-medusa PRIVATE .)
target_include_directories(llama-medusa PUBLIC ../include)
target_compile_features   (llama-medusa PRIVATE cxx_std_17)

target_link_libraries(llama-medusa PUBLIC llama)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-medusa PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-medusa PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-medusa PUBLIC  LLAMA_SHARED)
endif()

#
# llama-dflash library (DFlash block diffusion speculative decoding)
#

add_library(llama-dflash
            ../include/llama-dflash.h
            llama-dflash.cpp
            )

set_target_properties(llama-dflash PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-dflash PRIVATE .)
target_include_directories(llama-dflash PUBLIC ../include)
target_compile_features   (llama-dflash PRIVATE cxx_std_17)

target_link_libraries(llama-dflash PUBLIC llama)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-dflash PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-dflash PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-dflash PUBLIC  LLAMA_SHARED)
endif()

#
# llama-deagle library (DEagle hybrid speculative decoding: EAGLE3 features + DFlash block decoder)
#

add_library(llama-deagle
            ../include/llama-deagle.h
            llama-deagle.cpp
            )

set_target_properties(llama-deagle PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-deagle PRIVATE .)
target_include_directories(llama-deagle PUBLIC ../include)
target_compile_features   (llama-deagle PRIVATE cxx_std_17)

target_link_libraries(llama-deagle PUBLIC llama)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-deagle PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-deagle PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-deagle PUBLIC  LLAMA_SHARED)
endif()

#
# llama-diffusion library (image diffusion pipeline)
#

add_library(llama-diffusion
            ../include/llama-diffusion.h
            ../include/llama-diffusion-train.h
            llama-diffusion.cpp
            llama-diffusion-train.cpp
            llama-sdcpp-compat.cpp
            )

set_target_properties(llama-diffusion PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-diffusion PRIVATE .)
target_include_directories(llama-diffusion PUBLIC ../include)
target_compile_features   (llama-diffusion PRIVATE cxx_std_17)

# Link to all component libraries
target_link_libraries(llama-diffusion PUBLIC
    llama
    llama-media
    llama-vae
    llama-text-encoder
    llama-clip-tokenizer
    llama-unet
    llama-dit
    llama-scheduler
    llama-taesd
    llama-lora
    llama-controlnet
    llama-ip-adapter
    mtmd
)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-diffusion PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-diffusion PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-diffusion PUBLIC  LLAMA_SHARED)
endif()

#
# llama-chronos library (Chronos-2 time-series inference)
#

add_library(llama-chronos
            ../include/llama-chronos.h
            llama-chronos.cpp
            llama-chronos-train.cpp
            llama-chronos-categorical.h
            llama-chronos-categorical.cpp
            llama-chronos-quantile.h
            llama-chronos-quantile.cpp
            )

# Compile the quantile interpolation TU with -ffp-contract=off so that the
# expression `Vlo + w*(Vhi-Vlo)` is NOT fused into an FMA by the compiler.
# torch CPU emits separate add/mul/sub nodes (no FMA), so contraction would
# introduce a spurious ~1-ULP difference that breaks the bit-parity requirement
# for interior quantile levels.  The rest of the library is unaffected.
if (NOT MSVC)
    set_source_files_properties(llama-chronos-quantile.cpp
        PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
else()
    set_source_files_properties(llama-chronos-quantile.cpp
        PROPERTIES COMPILE_OPTIONS "/fp:precise")
endif()

set_target_properties(llama-chronos PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-chronos PRIVATE .)
target_include_directories(llama-chronos PUBLIC ../include)
target_compile_features   (llama-chronos PRIVATE cxx_std_17)

target_link_libraries(llama-chronos PUBLIC llama)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-chronos PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-chronos PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-chronos PUBLIC  LLAMA_SHARED)
endif()


#
# llama-embed library (embedding fine-tuning)
#

# The embed-train sources are compiled into the main llama library
# (llama-context.cpp calls llama_embd_infonce_loss for the
# llama_opt_embd_* training API). llama-embed remains as an
# interface target so existing consumers keep linking against it.
add_library(llama-embed INTERFACE)

target_include_directories(llama-embed INTERFACE ../include)
target_link_libraries(llama-embed INTERFACE llama)


#
# llama-video-diffusion library (video diffusion pipeline)
#

add_library(llama-video-diffusion
            ../include/llama-video-diffusion.h
            llama-video-diffusion.cpp
            # CogVideoX's causal 3-D VAE decoder is its own translation unit:
            # llama-video-diffusion.cpp is already 11k lines, and this
            # decoder shares no code with the DiT beyond the public header.
            llama-cogvideox-vae.cpp
            )

set_target_properties(llama-video-diffusion PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-video-diffusion PRIVATE .)
target_include_directories(llama-video-diffusion PUBLIC ../include)
target_compile_features   (llama-video-diffusion PRIVATE cxx_std_17)

# Link to all component libraries (includes llama-diffusion for shared components)
target_link_libraries(llama-video-diffusion PUBLIC
    llama
    llama-diffusion
    llama-media
    llama-vae
    llama-text-encoder
    llama-unet
    llama-scheduler
    # LTX-2.5 is a four-file architecture whose transformer, Gemma-4 text tower
    # and two VAEs all live behind one ltx2_ctx (Task 9). No cycle: llama-ltx2
    # links only the core `llama` target.
    llama-ltx2
)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-video-diffusion PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-video-diffusion PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-video-diffusion PUBLIC  LLAMA_SHARED)
endif()

#
# llama-lora library (LoRA loading for diffusion models)
#

add_library(llama-lora
            ../include/llama-lora.h
            llama-lora.cpp
            )

set_target_properties(llama-lora PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-lora PRIVATE .)
target_include_directories(llama-lora PUBLIC ../include)
target_compile_features   (llama-lora PRIVATE cxx_std_17)

target_link_libraries(llama-lora PUBLIC ggml llama)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-lora PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-lora PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-lora PUBLIC  LLAMA_SHARED)
endif()

#
# llama-controlnet library (ControlNet loading for diffusion models)
#

add_library(llama-controlnet
            ../include/llama-controlnet.h
            llama-controlnet.cpp
            )

set_target_properties(llama-controlnet PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-controlnet PRIVATE .)
target_include_directories(llama-controlnet PUBLIC ../include)
target_compile_features   (llama-controlnet PRIVATE cxx_std_17)

target_link_libraries(llama-controlnet PUBLIC ggml llama)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-controlnet PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-controlnet PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-controlnet PUBLIC  LLAMA_SHARED)
endif()

#
# llama-ip-adapter library (IP-Adapter image conditioning for diffusion models)
#

add_library(llama-ip-adapter
            ../include/llama-ip-adapter.h
            llama-ip-adapter.cpp
            )

set_target_properties(llama-ip-adapter PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-ip-adapter PRIVATE .)
target_include_directories(llama-ip-adapter PUBLIC ../include)
target_compile_features   (llama-ip-adapter PRIVATE cxx_std_17)

target_link_libraries(llama-ip-adapter PUBLIC ggml llama)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-ip-adapter PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-ip-adapter PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-ip-adapter PUBLIC  LLAMA_SHARED)
endif()

#
# llama-upscale library (ESRGAN upscaling for diffusion models)
#

add_library(llama-upscale
            ../include/llama-upscale.h
            llama-upscale.cpp
            )

set_target_properties(llama-upscale PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-upscale PRIVATE .)
target_include_directories(llama-upscale PUBLIC ../include)
target_compile_features   (llama-upscale PRIVATE cxx_std_17)

target_link_libraries(llama-upscale PUBLIC ggml llama)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-upscale PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-upscale PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-upscale PUBLIC  LLAMA_SHARED)
endif()

#
# llama-taesd library (TAESD fast decoder for diffusion models)
#

add_library(llama-taesd
            ../include/llama-taesd.h
            llama-taesd.cpp
            )

set_target_properties(llama-taesd PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-taesd PRIVATE .)
target_include_directories(llama-taesd PUBLIC ../include)
target_compile_features   (llama-taesd PRIVATE cxx_std_17)

target_link_libraries(llama-taesd PUBLIC ggml llama)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-taesd PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-taesd PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-taesd PUBLIC  LLAMA_SHARED)
endif()

#
# llama-photomaker library (PhotoMaker identity-preserving generation)
#

add_library(llama-photomaker
            ../include/llama-photomaker.h
            llama-photomaker.cpp
            )

set_target_properties(llama-photomaker PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0
)

target_include_directories(llama-photomaker PRIVATE .)
target_include_directories(llama-photomaker PUBLIC ../include)
target_compile_features   (llama-photomaker PRIVATE cxx_std_17)

target_link_libraries(llama-photomaker PUBLIC ggml llama)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama-photomaker PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama-photomaker PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama-photomaker PUBLIC  LLAMA_SHARED)
endif()
