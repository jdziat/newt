set(TARGET llama-convert)

add_executable(${TARGET}
    main.cpp
    safetensors.cpp
    tensor-map.cpp
    tensor-map-vae.cpp
    tensor-map-unet.cpp
    tensor-map-dit.cpp
    tensor-map-misc.cpp
    arch-detect.cpp
    convert.cpp
)

target_link_libraries(${TARGET} PRIVATE
    ggml
    llama-common
    ${CMAKE_THREAD_LIBS_INIT}
)

target_include_directories(${TARGET} PRIVATE
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_SOURCE_DIR}/vendor
)

target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
