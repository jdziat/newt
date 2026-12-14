# dependencies

find_package(Threads REQUIRED)

# third-party

# ...

# flags

llama_add_compile_flags()

# tools

if (EMSCRIPTEN)
else()
    add_subdirectory(batched-bench)
    add_subdirectory(gguf-split)
    add_subdirectory(imatrix)
    add_subdirectory(llama-bench)
    add_subdirectory(completion)
    add_subdirectory(perplexity)
    add_subdirectory(quantize)
    if (LLAMA_BUILD_SERVER)
        add_subdirectory(cli)
        add_subdirectory(server)
    endif()
    add_subdirectory(tokenize)
    add_subdirectory(tts)
    add_subdirectory(mtmd)
    add_subdirectory(llama-diffusion)
    add_subdirectory(llama-chronos)
    add_subdirectory(llama-chronos-cat)
    add_subdirectory(llama-convert)
    if (GGML_RPC)
        add_subdirectory(rpc)
    endif()
    if (NOT GGML_BACKEND_DL)
        # these examples use the backends directly and cannot be built with dynamic loading
        add_subdirectory(cvector-generator)
        add_subdirectory(export-lora)
    endif()
    add_subdirectory(fit-params)
    add_subdirectory(newt)
    add_subdirectory(lbqat)
    add_subdirectory(ltx2-train)
    add_subdirectory(cogvideox-render)
    if (NOT WIN32)
        add_subdirectory(eagle3-extract)
        add_subdirectory(eagle3-train)
        add_subdirectory(medusa-train)
        add_subdirectory(dflash-train)
        add_subdirectory(deagle-train)
        add_subdirectory(sketch-extract)
        add_subdirectory(sketch-train)
        add_subdirectory(tp-worker)
    endif()
    if (GGML_NPU)
        add_subdirectory(llama-npu-bench)
    endif()
endif()
