set(TARGET cogvideox-render)
add_executable(${TARGET} cogvideox-render.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_link_libraries(${TARGET} PRIVATE
    llama-video-diffusion llama-text-encoder llama-media ggml)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
