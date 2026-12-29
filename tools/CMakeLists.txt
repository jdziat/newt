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
    add_subdirectory(kv-calibrate)
    add_subdirectory(llama-bench)
    add_subdirectory(completion)
    add_subdirectory(perplexity)
    add_subdirectory(quantize)
    if (LLAMA_BUILD_SERVER)
        # the chat app lives in ui/apps/chat, outside tools/
        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../ui/apps/chat ${CMAKE_BINARY_DIR}/ui/apps/chat)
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
    if (LLAMA_CONNECT)
        add_subdirectory(connect)
    endif()
    if (NOT GGML_BACKEND_DL AND GGML_CPU)
        # these tools use backends directly (no dynamic loading) and depend on CPU backend symbols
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
        add_subdirectory(posttrain)
        add_subdirectory(sketch-extract)
        add_subdirectory(sketch-train)
        add_subdirectory(tp-worker)
    endif()
    if (GGML_NPU AND TARGET npu_tile_gen)
        add_subdirectory(llama-npu-bench)
    endif()
    if (GGML_METAL)
        add_subdirectory(tuning)
    endif()
    add_subdirectory(results)
endif()
